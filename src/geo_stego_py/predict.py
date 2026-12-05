"""Posterior predictions and their summaries."""

import numpy as np
import pandas as pd

from .config import STATE_NAMES
from .logs import logger

# I_1 + I_2 + Y_m1_c: the infections that show up as cases.
INFECTED_STATE_NAMES = ("I_1", "I_2", "Y_m1_c")


def predict_in_chunks(
    model, inputs, samples, processes, pde_fn=None, chunk_size=20000, label="predictions"
):
    """model.predict over `inputs` in chunks of time points, to bound peak memory.

    Evaluating all 200 HMC samples on the full 280k-point grid at once made TensorFlow
    hold several GB of hidden-layer activations, and the run was killed for lack of
    memory. Every time point (and its time derivative) is independent, so chunking
    gives the same result. Each chunk is logged as "<label> chunk i/n".
    """
    starts = range(0, len(inputs), chunk_size)
    chunks = []
    for n, i in enumerate(starts, start=1):
        chunks.append(model.predict(inputs[i:i + chunk_size], samples, processes, pde_fn=pde_fn))
        logger.info(f"{label} chunk {n}/{len(starts)}: points {i}-{min(i + chunk_size, len(inputs))}")
    return [np.concatenate(parts, axis=1) for parts in zip(*chunks)]


def split_states(u_pred):
    """Splits (samples, points, 12) predictions into one (samples, points, 1) array per state."""
    return dict(zip(STATE_NAMES, np.split(u_pred, len(STATE_NAMES), axis=-1)))


def state_statistics(u_pred, scale):
    """Posterior mean and std of each state, undoing the scaling."""
    pred_by_name = split_states(u_pred)
    mu = {name: np.mean(pred, axis=0) * scale for name, pred in pred_by_name.items()}
    std = {name: np.std(pred, axis=0) * scale for name, pred in pred_by_name.items()}
    return mu, std


def infected_statistics(u_pred, scale):
    """Posterior mean and std of I_1 + I_2 + Y_m1_c.

    Sums within each HMC sample before taking statistics: the variables are correlated
    across the posterior, so their individual stds can't simply be added.
    """
    pred_by_name = split_states(u_pred)
    infected_pred = sum(pred_by_name[name] for name in INFECTED_STATE_NAMES)
    return np.mean(infected_pred, axis=0) * scale, np.std(infected_pred, axis=0) * scale


def infected_sum(u):
    """I_1 + I_2 + Y_m1_c of states laid out as (points, 12)."""
    return sum(u[:, [STATE_NAMES.index(name)]] for name in INFECTED_STATE_NAMES)


def functions_summary(t_functions, function_mu, function_std, t_train_end, initial, reference):
    """Summarizes each function separately over the training range and the held-out range."""
    in_train = t_functions.reshape([-1]) <= t_train_end
    return pd.DataFrame(
        [
            {
                "function": name,
                "range": range_name,
                "mean_of_mean": np.mean(function_mu[name][mask]),
                "min_of_mean": np.min(function_mu[name][mask]),
                "max_of_mean": np.max(function_mu[name][mask]),
                "mean_std": np.mean(function_std[name][mask]),
                "initial": initial[name],
                "reference": reference[name],
            }
            for name in function_mu
            for range_name, mask in [("train", in_train), ("heldout", ~in_train)]
        ]
    )


def mse_by_sample(u_pred, u_test, in_train, scale, f_pred):
    """Data MSE on the training and held-out ranges, and ODE residual MSE, per HMC sample.

    HMC has no epochs; the closest analogue is the sample index. Each state is divided by
    its own std so the large compartments (M_s, S) don't hide the small ones.
    """
    pred_by_name = split_states(u_pred)
    mse_train = np.zeros(len(u_pred))
    mse_heldout = np.zeros(len(u_pred))
    for i, name in enumerate(STATE_NAMES):
        target = u_test[:, i] / scale
        sq_err = ((pred_by_name[name][..., 0] - target) / np.std(target)) ** 2
        mse_train += np.mean(sq_err[:, in_train], axis=1) / len(STATE_NAMES)
        mse_heldout += np.mean(sq_err[:, ~in_train], axis=1) / len(STATE_NAMES)
    mse_pde = np.mean(f_pred ** 2, axis=(1, 2))
    return pd.DataFrame(
        {
            "sample": np.arange(1, len(u_pred) + 1),
            "mse_train": mse_train,
            "mse_heldout": mse_heldout,
            "mse_pde": mse_pde,
        }
    )
