"""Posterior predictions and their summaries."""

import numpy as np
import pandas as pd

from .config import STATE_NAMES
from .logs import logger
from .neuraluq import config as neuq_config
from .neuraluq import surrogates
from .neuraluq.config import tf


class Predictor:
    """model.predict over `processes` (or `pde_fn` of them), with its graph built only once.

    In NeuraLUQ's TF1 backend every model.predict call adds new operations, holding the
    inputs and the samples as constants, to the graph, which never shrinks. Predicting
    10,000 samples a block at a time takes about a thousand calls, and the graph grew by
    about 0.35 GB every 8 samples. This builds the same computation as model.predict once,
    with placeholders for the inputs and the samples, and runs it on each block.

    NeuraLUQ's networks need the number of samples when the graph is built, so the
    placeholders hold `block_size` samples; a smaller block is padded, and the padding
    dropped from the result.
    """

    def __init__(self, model, samples, processes, block_size, pde_fn=None):
        self.sess = model.sess
        self.block_size = block_size
        self.inputs = tf.placeholder(neuq_config.dtype, [None, 1])
        self.samples = [
            tf.placeholder(tf.float32, [block_size, *np.shape(s)[1:]]) for s in samples
        ]
        samples_dict = model.global_processes.assign(self.samples)
        if pde_fn is None:
            self.outputs = [p.surrogate(self.inputs, samples_dict[p.key])[1] for p in processes]
        else:
            # as in model.predict: the first process gives the tiled inputs for the others
            p_inp, args = None, []
            for p in processes:
                if p_inp is None:
                    p_inp, p_out = p.surrogate(self.inputs, samples_dict[p.key])
                else:
                    _, p_out = p.surrogate(p_inp, samples_dict[p.key])
                    if isinstance(p.surrogate, surrogates.Identity):
                        p_out = p_out[..., None, None] if len(p_out.shape) == 1 else p_out[..., None]
                args.append(p_out)
            self.outputs = [pde_fn(p_inp, *args)]

    def __call__(self, inputs, samples):
        """Predictions for up to `block_size` samples, with the samples on the first axis."""
        k = len(samples[0])
        if k > self.block_size:
            raise ValueError(f"{k} samples, but this Predictor takes at most {self.block_size}")
        padded = [np.concatenate([s, np.repeat(s[-1:], self.block_size - k, axis=0)])
                  for s in samples]
        feed = {self.inputs: inputs, **dict(zip(self.samples, padded))}
        return [out[:k] for out in self.sess.run(self.outputs, feed_dict=feed)]


def predict_in_chunks(predictor, inputs, samples, chunk_size=20000, label="predictions"):
    """`predictor` (a Predictor) over `inputs` in chunks of time points, to bound peak memory.

    Evaluating all 200 HMC samples on the full 280k-point grid at once made TensorFlow
    hold several GB of hidden-layer activations, and the run was killed for lack of
    memory. Every time point (and its time derivative) is independent, so chunking
    gives the same result. Each chunk is logged (at debug level) as "<label> chunk i/n".
    """
    starts = range(0, len(inputs), chunk_size)
    chunks = []
    for n, i in enumerate(starts, start=1):
        chunks.append(predictor(inputs[i:i + chunk_size], samples))
        logger.debug(f"{label} chunk {n}/{len(starts)}: points {i}-{min(i + chunk_size, len(inputs))}")
    return [np.concatenate(parts, axis=1) for parts in zip(*chunks)]


def sample_chunks(samples, chunk_size):
    """Splits the HMC samples (a list of arrays, one per variable, each with the samples on
    the first axis) into consecutive blocks. Yields (index of the first sample, block)."""
    num_samples = len(samples[0])
    for i in range(0, num_samples, chunk_size):
        yield i, [s[i:i + chunk_size] for s in samples]


def split_states(u_pred):
    """Splits (samples, points, 12) predictions into one (samples, points, 1) array per state."""
    return dict(zip(STATE_NAMES, np.split(u_pred, len(STATE_NAMES), axis=-1)))


class StateMoments:
    """Posterior mean and std of each state, accumulated over blocks of samples.

    With 10,000 samples the (samples, 280k points, 12) state predictions would take over
    100 GB, so they are predicted a block of samples at a time and only these running
    moments are kept (Chan et al.'s pairwise update of the mean and the sum of squared
    deviations, in float64). The result equals np.mean and np.std over all samples.
    """

    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None

    def add(self, u_pred):
        """Adds a (samples, points, 12) block of scaled predictions."""
        k = len(u_pred)
        if self.mean is None:
            self.mean = np.zeros(u_pred.shape[1:])
            self.m2 = np.zeros(u_pred.shape[1:])
        total = self.count + k
        for i in range(u_pred.shape[-1]):  # one state at a time bounds the float64 copy
            x = u_pred[..., i].astype(np.float64)
            block_mean = np.mean(x, axis=0)
            delta = block_mean - self.mean[:, i]
            self.mean[:, i] += delta * k / total
            self.m2[:, i] += np.sum((x - block_mean) ** 2, axis=0) + delta ** 2 * self.count * k / total
        self.count = total

    def statistics(self, scale):
        """Posterior mean and std of each state as (points, 1) columns, undoing the scaling."""
        std = np.sqrt(self.m2 / self.count)
        mu = {name: self.mean[:, [i]] * scale for i, name in enumerate(STATE_NAMES)}
        std = {name: std[:, [i]] * scale for i, name in enumerate(STATE_NAMES)}
        return mu, std


def functions_summary(t_functions, function_mu, function_std, in_train, initial, reference):
    """Summarizes each function separately over the training range and the held-out range.

    `in_train` marks the points of `t_functions` in the training range.
    """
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


def mse_by_sample(u_pred, u_test, in_train, scale, f_pred, first_sample=1):
    """Data MSE on the training and held-out ranges, and ODE residual MSE, per HMC sample.

    HMC has no epochs; the closest analogue is the sample index. Each state is divided by
    its own std so the large compartments (M_s, S) don't hide the small ones. For a block
    of samples, `first_sample` is the number of its first sample.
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
            "sample": np.arange(first_sample, first_sample + len(u_pred)),
            "mse_train": mse_train,
            "mse_heldout": mse_heldout,
            "mse_pde": mse_pde,
        }
    )
