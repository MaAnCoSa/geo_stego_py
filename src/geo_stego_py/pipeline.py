"""One full experiment: load the data, sample with HMC, predict, and write the outputs."""

from pathlib import Path

import numpy as np

from . import plotting
from .config import INITIAL_VALUES, ODE_CONSTANTS, REFERENCE_VALUES, STATE_NAMES, ExperimentConfig
from .data import load_data, make_training_set
from .logs import logger, stage
from .model import build_and_sample, residual_fn
from .predict import (
    functions_summary,
    infected_statistics,
    infected_sum,
    mse_by_sample,
    predict_in_chunks,
    state_statistics,
)

FUNCTION_NAMES = ("beta_H", "beta_M")
OUTPUT_FILES = (
    "predictions.npz",
    "functions_summary.csv",
    *(f"{name}.png" for name in FUNCTION_NAMES),
    "comparison_grid.png",
    "infected_sum.png",
    "M_s_test.png",
    "mse_by_sample.csv",
    "mse_by_sample.png",
)


def run_experiment(
    data_path,
    out_dir,
    config=ExperimentConfig(),
    constants=ODE_CONSTANTS,
    initial_values=INITIAL_VALUES,
    reference_values=REFERENCE_VALUES,
):
    """Runs the whole pipeline and writes every file in OUTPUT_FILES to `out_dir`.

    Each step is logged with its duration and memory use (see `logs`). Returns a dict
    with the acceptance rate, the functions summary and the MSE table.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = config.scale
    logger.info(f"Output folder: {out_dir.resolve()}")
    logger.info(f"Settings: {config}")

    with stage("loading data"):
        dataset = load_data(data_path)
        training = make_training_set(dataset, config.n_train_points, scale)
        t_train_end = training.t_train[-1, 0]
        logger.info(
            f"{len(dataset.t)} rows from {data_path}; {len(training.t_train)} training points "
            f"up to t={t_train_end:.2f} (row {training.train_idx})"
        )

    with stage("building the model and HMC sampling"):
        processes, samples, model, acceptance_rate = build_and_sample(
            training, config, initial_values, constants
        )

    # model.predict returns a list with one array per entry in `processes`.
    t_test, u_test = dataset.t, dataset.u
    with stage("predicting the states"):
        u_pred = predict_in_chunks(
            model, t_test, samples, processes[:1], chunk_size=config.state_chunk_size,
            label="states",
        )[0]
        logger.info(f"State predictions: shape {u_pred.shape}, {u_pred.nbytes / 1024 ** 3:.2f} GB")

    with stage("predicting the functions"):
        t_functions = t_test[::config.function_stride]
        function_preds = dict(
            zip(FUNCTION_NAMES, model.predict(t_functions, samples, processes[1:], pde_fn=None))
        )

    with stage("statistics and predictions.npz"):
        test_by_name = {name: dataset.state(name) for name in STATE_NAMES}
        mu_by_name, std_by_name = state_statistics(u_pred, scale)
        infected_mu, infected_std = infected_statistics(u_pred, scale)
        infected_test = infected_sum(u_test)
        function_mu = {name: np.mean(pred, axis=0) for name, pred in function_preds.items()}
        function_std = {name: np.std(pred, axis=0) for name, pred in function_preds.items()}

        # cache predictions so plots/metrics can be re-derived without re-running HMC
        np.savez(
            out_dir / "predictions.npz",
            t_test=t_test,
            **{f"{name}_test": test_by_name[name] for name in STATE_NAMES},
            **{f"{name}_mu": mu_by_name[name] for name in STATE_NAMES},
            **{f"{name}_std": std_by_name[name] for name in STATE_NAMES},
            t_functions=t_functions,
            **{f"{name}_mu": function_mu[name] for name in function_mu},
            **{f"{name}_std": function_std[name] for name in function_std},
            **{f"{name}_pred": function_preds[name] for name in function_preds},
            infected_test=infected_test,
            infected_mu=infected_mu,
            infected_std=infected_std,
        )

        functions_table = functions_summary(
            t_functions, function_mu, function_std, t_train_end, initial_values, reference_values
        )
        functions_table.to_csv(out_dir / "functions_summary.csv", index=False)
        print(functions_table.to_string(index=False))

    with stage("plots"):
        for name in FUNCTION_NAMES:
            plotting.plot_function(
                out_dir / f"{name}.png", name, t_functions, function_mu[name], function_std[name],
                reference_values[name], initial_values[name], t_train_end,
            )
        plotting.plot_comparison_grid(
            out_dir / "comparison_grid.png", t_test, test_by_name, mu_by_name, std_by_name
        )
        plotting.plot_single_state(
            out_dir / "infected_sum.png", "I_1 + I_2 + Y_m1_c",
            t_test, infected_test, infected_mu, infected_std,
        )
        plotting.plot_single_state(
            out_dir / "M_s_test.png", "M_s",
            t_test, test_by_name["M_s"], mu_by_name["M_s"], std_by_name["M_s"],
            figsize=(6.4, 4.8),
        )

    with stage("predicting the ODE residual"):
        f_pred = predict_in_chunks(
            model, training.t_f_train, samples, processes,
            pde_fn=residual_fn(training.N, scale, constants),
            chunk_size=config.residual_chunk_size, label="ODE residual",
        )[0]

    with stage("MSE by sample"):
        in_train = t_test.reshape([-1]) <= t_train_end
        mse_table = mse_by_sample(u_pred, u_test, in_train, scale, f_pred)
        mse_table.to_csv(out_dir / "mse_by_sample.csv", index=False)
        plotting.plot_mse_by_sample(out_dir / "mse_by_sample.png", mse_table)
        logger.info(
            f"Mean MSE over samples: data (training) {mse_table['mse_train'].mean():.3g}, "
            f"data (held-out) {mse_table['mse_heldout'].mean():.3g}, "
            f"ODE residual {mse_table['mse_pde'].mean():.3g}"
        )

    return {
        "acceptance_rate": acceptance_rate,
        "functions_summary": functions_table,
        "mse_by_sample": mse_table,
    }
