"""One full experiment: load the data, sample with HMC (or train the deterministic PINN),
predict, and write the outputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import diagnostics, plotting
from .config import (
    INITIAL_VALUES,
    ODE_CONSTANTS,
    REFERENCE_VALUES,
    STATE_NAMES,
    ExperimentConfig,
)
from .data import load_data, make_training_set
from .logs import logger, stage
from .model import build_and_sample, build_and_train, residual_fn
from .r_zero import r_zero_functions
from .predict import (
    Predictor,
    StateMoments,
    functions_summary,
    mse_by_sample,
    predict_in_chunks,
    sample_chunks,
)


def run_experiment(
    data_path,
    out_dir,
    config=ExperimentConfig(),
    constants=ODE_CONSTANTS,
    initial_values=INITIAL_VALUES,
    reference_values=REFERENCE_VALUES,
):
    """Runs the whole pipeline and writes every file in `config.output_files` to `out_dir`.

    Each step is logged with its duration and memory use (see `logs`). Returns a dict
    with the acceptance rate (HMC) or the final loss (PINN), the functions summary, the
    MSE table and (HMC) the convergence diagnostics of this single chain.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = config.scale
    function_names = config.function_names()
    logger.info(f"Output folder: {out_dir.resolve()}")
    logger.info(f"Settings: {config}")
    logger.info(f"Inferred functions: {', '.join(function_names)}")

    with stage("loading data"):
        dataset = load_data(data_path)
        training = make_training_set(
            dataset, config.n_train_points, scale, config.train_sampling,
            config.training_split_seed(),
            config.weekly_states,
        )
        in_train = training.in_train
        # Only a split by time has an end of training data to mark in the plots.
        t_train_end = training.t_train[-1, 0] if config.train_sampling == "first" else None
        logger.info(
            f"{len(dataset.t)} rows from {data_path}; {config.train_sampling} split: "
            f"{in_train.sum()} rows in the training range, {len(training.t_train)} training "
            f"points from t={training.t_train[0, 0]:.2f} to t={training.t_train[-1, 0]:.2f}"
        )
        if config.weekly_states:
            logger.info(
                f"{', '.join(config.weekly_states)}: data likelihood on "
                f"{len(training.t_weekly)} weekly points only, at t = "
                + " ".join(f"{t:g}" for t in training.t_weekly[:, 0])
            )

    if config.method == "pinn":
        # The trained weights are one "sample": the predictions below then give the PINN's
        # curves, with zero std.
        with stage("building the model and PINN training"):
            processes, samples, model, final_loss = build_and_train(
                training, config, initial_values, constants
            )
        accepted = acceptance_rate = None
        # In the order of the HMC state, so that an HMC run can start from them.
        np.savez(out_dir / "weights.npz", *[np.asarray(s[0]) for s in samples])
    else:
        with stage("building the model and HMC sampling"):
            processes, samples, model, accepted = build_and_sample(
                training, config, initial_values, constants
            )
        acceptance_rate = float(np.mean(accepted))
        final_loss = None

    # A Predictor returns a list with one array per entry in `processes`. The states and
    # the ODE residual are predicted a block of samples at a time, keeping only their running
    # mean and std and the MSE of each sample: all samples at once would need about 27 MB
    # per sample for the states alone.
    t_test, u_test = dataset.t, dataset.u
    num_samples = len(samples[0])
    block_size = min(config.sample_chunk_size, num_samples)
    state_predictor = Predictor(model, samples, processes[:1], block_size)
    residual_predictor = Predictor(
        model, samples, processes, block_size,
        pde_fn=residual_fn(training.N, scale, constants, config),
    )
    function_predictor = Predictor(model, samples, processes[1:], block_size)
    with stage("predicting the states and the ODE residual"):
        moments = StateMoments()
        mse_tables = []
        for first, block in sample_chunks(samples, block_size):
            u_pred = predict_in_chunks(
                state_predictor, t_test, block, chunk_size=config.state_chunk_size,
                label="states",
            )[0]
            f_pred = predict_in_chunks(
                residual_predictor, training.t_f_train, block,
                chunk_size=config.residual_chunk_size, label="ODE residual",
            )[0]
            moments.add(u_pred)
            mse_tables.append(
                mse_by_sample(u_pred, u_test, in_train, scale, f_pred, first_sample=first + 1)
            )
            logger.info(f"samples {first + 1}-{first + len(u_pred)} of {num_samples} predicted")
            del u_pred, f_pred
        mse_table = pd.concat(mse_tables, ignore_index=True)

    with stage("predicting the functions"):
        t_functions = t_test[::config.function_stride]
        blocks = [
            function_predictor(t_functions, block)
            for _, block in sample_chunks(samples, block_size)
        ]
        function_preds = dict(
            zip(function_names, [np.concatenate(parts, axis=0) for parts in zip(*blocks)])
        )
        # R_0 varies in time because the inferred functions do; it is computed per sample.
        r_zero_preds = r_zero_functions(function_preds, constants)
        initial_values = {**initial_values, **_r_zero_at(initial_values, function_names, constants)}
        reference_values = {
            **reference_values, **_r_zero_at(reference_values, function_names, constants)
        }

    with stage("statistics and predictions.npz"):
        test_by_name = {name: dataset.state(name) for name in STATE_NAMES}
        mu_by_name, std_by_name = moments.statistics(scale)
        function_preds = {**function_preds, **r_zero_preds}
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
        )

        functions_table = functions_summary(
            t_functions, function_mu, function_std, in_train[::config.function_stride],
            initial_values, reference_values,
        )
        functions_table.to_csv(out_dir / "functions_summary.csv", index=False)
        print(functions_table.to_string(index=False))

    with stage("plots"):
        for name in function_names:
            if name in config.inferred_constants and not config.constant_networks:
                # A scalar: the same at every time, so its distribution is plotted instead.
                plotting.plot_constant(
                    out_dir / f"{name}.png", name, function_preds[name][:, 0, 0],
                    reference_values[name], initial_values[name],
                )
                continue
            plotting.plot_function(
                out_dir / f"{name}.png", name, t_functions, function_mu[name], function_std[name],
                reference_values[name], initial_values[name], t_train_end,
            )
        r_zero_average = plotting.plot_r_zero(
            out_dir / "R_0.png", t_functions, function_mu["R_0"], function_std["R_0"],
            reference_values["R_0"], t_train_end,
        )
        logger.info(f"Average of the mean R_0(t): {r_zero_average:.3f}")
        for name in ("R_0c", "R_0h"):
            plotting.plot_function(
                out_dir / f"{name}.png", name, t_functions, function_mu[name], function_std[name],
                reference_values[name], initial_values[name], t_train_end,
            )
        # R_0² = R_0c² + R_0h²: the hemorrhagic share of R_0², per sample, then averaged.
        share_h = np.mean(function_preds["R_0h"] ** 2 / function_preds["R_0"] ** 2, axis=0)
        plotting.plot_r_zero_contributions(
            out_dir / "R_0_contributions.png", t_functions, function_mu, function_std, share_h,
            t_train_end,
        )
        logger.info(
            f"Average of the mean R_0c(t): {np.mean(function_mu['R_0c']):.3f}, "
            f"R_0h(t): {np.mean(function_mu['R_0h']):.3f}; share of R_0^2: classic "
            f"{np.mean(1 - share_h):.3f}, hemorrhagic {np.mean(share_h):.3f}"
        )
        plotting.plot_comparison_grid(
            out_dir / "comparison_grid.png", t_test, test_by_name, mu_by_name, std_by_name
        )
        # The two states compared with registered cases: z = p * (I_1 + I_2 + Y_m1_c), the
        # reported classic fever (DF) cases, and Y_m1_h, the hemorrhagic (DHF) cases.
        plotting.plot_single_state(
            out_dir / "z.png", "z (reported classic fever cases)",
            t_test, test_by_name["z"], mu_by_name["z"], std_by_name["z"],
        )
        plotting.plot_single_state(
            out_dir / "y_m1_h.png", "Y_m1_h (hemorrhagic fever cases)",
            t_test, test_by_name["Y_m1_h"], mu_by_name["Y_m1_h"], std_by_name["Y_m1_h"],
        )

    with stage("MSE by sample"):
        mse_table.to_csv(out_dir / "mse_by_sample.csv", index=False)
        plotting.plot_mse_by_sample(out_dir / "mse_by_sample.png", mse_table)
        logger.info(
            f"Mean MSE over samples: data (training) {mse_table['mse_train'].mean():.3g}, "
            f"data (held-out) {mse_table['mse_heldout'].mean():.3g}, "
            f"ODE residual {mse_table['mse_pde'].mean():.3g}"
        )

    diagnostics_table = None
    if accepted is not None:
        with stage("convergence diagnostics"):
            chain = diagnostics.chain_scalars(function_preds, mse_table, accepted, constants)
            chain.to_csv(out_dir / "chain_samples.csv", index=False)
            diagnostics_table = diagnostics.summarize([chain])
            diagnostics_table.to_csv(out_dir / "diagnostics.csv", index=False)
            plotting.plot_traces(out_dir / "traces.png", [chain], diagnostics_table)
            plotting.plot_densities(out_dir / "densities.png", [chain], diagnostics_table)
            print(diagnostics_table.to_string(index=False))
            diagnostics.log_r_hat(diagnostics_table, "this chain split in halves")

    return {
        "acceptance_rate": acceptance_rate,
        "final_loss": final_loss,
        "functions_summary": functions_table,
        "mse_by_sample": mse_table,
        "diagnostics": diagnostics_table,
    }


def _r_zero_at(values, function_names, constants):
    """R_0c, R_0h and R_0 with each inferred function at its value in `values` (e.g. the
    initial or the reference values) and the other constants fixed."""
    return {
        name: float(value)
        for name, value in r_zero_functions(
            {name: values[name] for name in function_names}, constants
        ).items()
    }
