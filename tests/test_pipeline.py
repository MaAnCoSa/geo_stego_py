"""End-to-end checks. Both are slow: deselect them with `pytest -m "not slow"`."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geo_stego_py.cli import main
from geo_stego_py.config import ExperimentConfig
from geo_stego_py.config import output_files
from geo_stego_py.pipeline import run_experiment


@pytest.mark.slow
def test_smoke_run_writes_every_output(data_path, tmp_path, fresh_graph, caplog):
    caplog.set_level("INFO", logger="geo_stego_py")
    # blocks of 4, 4 and 2 samples exercise the streamed post-processing
    config = ExperimentConfig(n_train_points=2000, num_samples=10, num_burnin=20,
                              sample_chunk_size=4)
    result = run_experiment(data_path, tmp_path, config)
    for name in output_files(config.function_names()):
        assert (tmp_path / name).is_file(), name
    assert 0.0 <= result["acceptance_rate"] <= 1.0
    table = pd.read_csv(tmp_path / "mse_by_sample.csv")
    assert len(table) == 10 and list(table["sample"]) == list(range(1, 11))
    # z.png shows z, the reported classic cases; I_1 + I_2 + Y_m1_c is gone.
    assert not any(key.startswith("infected") for key in np.load(tmp_path / "predictions.npz"))
    predictions = np.load(tmp_path / "predictions.npz")
    for name in ("R_0", "R_0c", "R_0h"):
        assert predictions[f"{name}_mu"].shape == predictions["beta_H_mu"].shape
        assert predictions[f"{name}_pred"].shape == predictions["beta_H_pred"].shape
    summary = pd.read_csv(tmp_path / "functions_summary.csv")
    assert list(summary["function"].unique()) == ["beta_H", "beta_M", "R_0c", "R_0h", "R_0"]
    # The diagnostics of this single chain: one row per scalar summary of the samples.
    chain = pd.read_csv(tmp_path / "chain_samples.csv")
    assert len(chain) == 10 and chain["accepted"].mean() == pytest.approx(result["acceptance_rate"])
    diagnostics = pd.read_csv(tmp_path / "diagnostics.csv")
    assert list(diagnostics["quantity"]) == [
        "beta_H_avg", "beta_M_avg", "R_0c_avg", "R_0h_avg", "R_0_avg",
        "mse_train", "mse_heldout", "mse_pde",
    ]
    assert "r_hat" in diagnostics and "mean_chain_2" not in diagnostics
    starts = [r.getMessage() for r in caplog.records if r.getMessage().startswith("START")]
    assert starts == [
        "START loading data",
        "START building the model and HMC sampling",
        "START predicting the states and the ODE residual",
        "START predicting the functions",
        "START statistics and predictions.npz",
        "START plots",
        "START MSE by sample",
        "START convergence diagnostics",
    ]


@pytest.mark.slow
def test_pinn_smoke_run_writes_every_output(data_path, tmp_path, fresh_graph, caplog):
    caplog.set_level("INFO", logger="geo_stego_py")
    config = ExperimentConfig(method="pinn", n_train_points=2000, num_iterations=20)
    result = run_experiment(data_path, tmp_path, config)
    for name in output_files(config.function_names(), "pinn"):
        assert (tmp_path / name).is_file(), name
    assert not (tmp_path / "diagnostics.csv").exists()
    assert result["acceptance_rate"] is None and result["diagnostics"] is None
    assert np.isfinite(result["final_loss"])
    # The trained weights are one "sample", with zero std.
    assert len(pd.read_csv(tmp_path / "mse_by_sample.csv")) == 1
    assert np.all(np.load(tmp_path / "predictions.npz")["beta_H_std"] == 0)
    starts = [r.getMessage() for r in caplog.records if r.getMessage().startswith("START")]
    assert starts[1] == "START building the model and PINN training"


def test_cli_passes_the_pinn_settings():
    from geo_stego_py.cli import build_config, parse_args

    _, args = parse_args(["--method", "pinn", "--num-iterations", "50", "--learning-rate", "0.01"])
    config = build_config(args)
    assert (config.method, config.num_iterations, config.learning_rate) == ("pinn", 50, 0.01)


def test_cli_refuses_to_overwrite_results(data_path, tmp_path):
    (tmp_path / "functions_summary.csv").write_text("old")
    with pytest.raises(SystemExit):
        main(["--data", str(data_path), "--out-dir", str(tmp_path)])


# Regression baseline: the full run of 2026-11-27 (results/betas_2026-11-27). Point
# GEO_STEGO_RESULTS at the output folder of a full-size run to compare it (that run used
# the split by time, so make the run with --train-sampling first).
BASELINE_RESULTS = os.environ.get("GEO_STEGO_RESULTS")


@pytest.mark.skipif(BASELINE_RESULTS is None, reason="set GEO_STEGO_RESULTS to a full run")
def test_full_run_matches_the_baseline():
    results = Path(BASELINE_RESULTS)
    table = pd.read_csv(results / "functions_summary.csv").set_index(["function", "range"])
    assert table.loc[("beta_H", "train"), "mean_of_mean"] == pytest.approx(0.040255, rel=0.02)
    assert table.loc[("beta_M", "train"), "mean_of_mean"] == pytest.approx(0.018978, rel=0.02)
    mse = pd.read_csv(results / "mse_by_sample.csv")
    assert mse["mse_train"].mean() == pytest.approx(7.7e-4, rel=0.5)
    assert mse["mse_heldout"].mean() == pytest.approx(0.15, rel=0.5)
    assert mse["mse_pde"].mean() == pytest.approx(1.3e-6, rel=0.5)


@pytest.mark.slow
def test_smoke_run_with_inferred_constants(data_path, tmp_path, fresh_graph):
    config = ExperimentConfig(
        n_train_points=1000, num_samples=5, num_burnin=10,
        inferred_constants=("theta", "alpha_c", "alpha_h"),
    )
    run_experiment(data_path, tmp_path, config)
    for name in ("theta.png", "alpha_c.png", "alpha_h.png", "beta_H.png"):
        assert (tmp_path / name).is_file(), name
    table = pd.read_csv(tmp_path / "functions_summary.csv")
    assert list(table["function"].unique()) == [
        "beta_H", "beta_M", "theta", "alpha_c", "alpha_h", "R_0c", "R_0h", "R_0",
    ]
    assert (tmp_path / "R_0.png").is_file()
    # theta and the alphas are scalars: the same at every time in each sample
    preds = np.load(tmp_path / "predictions.npz")
    for name in ("theta", "alpha_c", "alpha_h"):
        pred = preds[f"{name}_pred"]
        np.testing.assert_allclose(pred, np.repeat(pred[:, :1], pred.shape[1], axis=1))


def test_output_files_include_one_figure_per_function():
    files = output_files(("beta_H", "beta_M", "theta"))
    assert "theta.png" in files and "functions_summary.csv" in files
    assert "R_0.png" in files
    assert {"R_0c.png", "R_0h.png", "R_0_contributions.png"} <= set(files)
    assert {"chain_samples.csv", "diagnostics.csv", "traces.png", "densities.png"} <= set(files)
    assert "diagnostics.csv" not in output_files(("beta_H", "beta_M"), "pinn")
    assert "weights.npz" in output_files(("beta_H", "beta_M"), "pinn")
    assert "weights.npz" not in files
    assert "z.png" in files and "y_m1_h.png" in files
    assert "infected_sum.png" not in files and "M_s_test.png" not in files


@pytest.mark.slow
def test_pinn_smoke_run_with_scalar_constants(data_path, tmp_path, fresh_graph):
    config = ExperimentConfig(
        method="pinn", n_train_points=2000, num_iterations=20,
        inferred_constants=("theta", "alpha_c", "alpha_h"),
    )
    run_experiment(data_path, tmp_path, config)
    table = pd.read_csv(tmp_path / "functions_summary.csv").set_index(["function", "range"])
    for name in ("theta", "alpha_c", "alpha_h"):
        row = table.loc[(name, "train")]
        assert row["min_of_mean"] == pytest.approx(row["max_of_mean"])  # constant in time


@pytest.mark.slow
def test_smoke_run_with_windowed_adaptation(data_path, tmp_path, fresh_graph, caplog):
    caplog.set_level("INFO", logger="geo_stego_py")
    config = ExperimentConfig(
        n_train_points=1000, num_samples=5, num_burnin=100, hmc_adaptation="windowed",
        inferred_constants=("theta", "alpha_c", "alpha_h"),
    )
    result = run_experiment(data_path, tmp_path, config)
    assert 0 <= result["acceptance_rate"] <= 1
    assert len(pd.read_csv(tmp_path / "chain_samples.csv")) == 5
    assert "windowed adaptation" in caplog.text


@pytest.mark.slow
def test_hmc_starts_at_the_pinn_weights(data_path, tmp_path):
    from geo_stego_py.neuraluq.config import tf

    constants = ("theta", "alpha_c", "alpha_h")
    pinn = ExperimentConfig(method="pinn", n_train_points=1000, num_iterations=300,
                            learning_rate=0.01, inferred_constants=constants)
    tf.reset_default_graph()
    run_experiment(data_path, tmp_path / "pinn", pinn)
    pinn_mse = pd.read_csv(tmp_path / "pinn" / "mse_by_sample.csv")["mse_train"][0]
    tf.reset_default_graph()
    hmc = ExperimentConfig(n_train_points=1000, num_samples=3, num_burnin=2,
                           inferred_constants=constants,
                           init_weights=str(tmp_path / "pinn" / "weights.npz"))
    run_experiment(data_path, tmp_path / "hmc", hmc)
    tf.reset_default_graph()
    # A few tiny HMC steps stay at the PINN's fit, far from the fit of all-zero weights.
    hmc_mse = pd.read_csv(tmp_path / "hmc" / "mse_by_sample.csv")["mse_train"]
    assert hmc_mse[0] == pytest.approx(pinn_mse, rel=0.05)


def test_cli_init_weights_flag():
    from geo_stego_py.cli import build_config, parse_args

    assert build_config(parse_args([])[1]).init_weights is None
    _, args = parse_args(["--init-weights", "results/pinn/weights.npz"])
    assert build_config(args).init_weights == "results/pinn/weights.npz"


def test_cli_leapfrog_steps_flag():
    from geo_stego_py.cli import build_config, parse_args

    assert build_config(parse_args([])[1]).leapfrog_step == 50
    _, args = parse_args(["--leapfrog-steps", "150"])
    assert build_config(args).leapfrog_step == 150


def test_leapfrog_step_must_be_positive():
    with pytest.raises(ValueError, match="leapfrog_step"):
        ExperimentConfig(leapfrog_step=0)


def test_init_weights_needs_hmc():
    with pytest.raises(ValueError, match="init_weights"):
        ExperimentConfig(method="pinn", init_weights="weights.npz")


def test_cli_hmc_adaptation_flag():
    from geo_stego_py.cli import build_config, parse_args

    assert build_config(parse_args([])[1]).hmc_adaptation == "simple"
    _, args = parse_args(["--hmc-adaptation", "windowed", "--num-burnin", "200"])
    assert build_config(args).hmc_adaptation == "windowed"


def test_cli_constant_networks_flag():
    from geo_stego_py.cli import build_config, parse_args

    assert not build_config(parse_args(["--infer", "theta"])[1]).constant_networks
    _, args = parse_args(["--infer", "theta", "--constant-networks"])
    assert build_config(args).constant_networks


def test_cli_infer_flag():
    from geo_stego_py.cli import build_config, parse_args

    _, args = parse_args(["--infer", "alpha_h", "theta"])
    assert build_config(args).function_names() == ("beta_H", "beta_M", "theta", "alpha_h")
    _, args = parse_args([])
    assert build_config(args).inferred_constants == ()


def test_cli_train_sampling_flag():
    from geo_stego_py.cli import build_config, parse_args

    assert build_config(parse_args([])[1]).train_sampling == "random"
    assert build_config(parse_args(["--train-sampling", "first"])[1]).train_sampling == "first"
    with pytest.raises(SystemExit):
        parse_args(["--train-sampling", "last"])


def test_cli_logs_to_run_log(data_path, tmp_path, monkeypatch):
    """A failing run still leaves a run.log with the environment and the error."""
    from geo_stego_py import cli, logs

    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("geo_stego_py.pipeline.run_experiment", fail)
    handlers_before = list(logs.logger.handlers)
    try:
        with pytest.raises(RuntimeError):
            cli.main(["--data", str(data_path), "--out-dir", str(tmp_path)])
    finally:
        for handler in set(logs.logger.handlers) - set(handlers_before):
            logs.logger.removeHandler(handler)
            handler.close()
    text = (tmp_path / "run.log").read_text()
    assert "device: cpu" in text
    assert "Run failed" in text and "RuntimeError: boom" in text


def test_cli_exits_with_0_after_a_successful_run(data_path, tmp_path, monkeypatch):
    """The console script passes main()'s return value to sys.exit."""
    from geo_stego_py import cli, logs

    monkeypatch.setattr("geo_stego_py.pipeline.run_experiment", lambda *a, **k: {"acceptance_rate": 0.7})
    handlers_before = list(logs.logger.handlers)
    try:
        assert cli.main(["--data", str(data_path), "--out-dir", str(tmp_path)]) == 0
    finally:
        for handler in set(logs.logger.handlers) - set(handlers_before):
            logs.logger.removeHandler(handler)
            handler.close()


def test_cli_seed_flag():
    from geo_stego_py.cli import build_config, parse_args

    _, args = parse_args(["--seed", "2026"])
    assert build_config(args).seed == 2026
    _, args = parse_args([])
    assert build_config(args).seed == ExperimentConfig().seed



def test_cli_split_seed_flag():
    from geo_stego_py.cli import build_config, parse_args

    config = build_config(parse_args(["--seed", "2027", "--split-seed", "1234"])[1])
    assert (config.seed, config.training_split_seed()) == (2027, 1234)
    # without it the split follows --seed, as before
    assert build_config(parse_args(["--seed", "2027"])[1]).training_split_seed() == 2027


def test_cli_state_noise_flag():
    from geo_stego_py.cli import build_config, parse_args

    _, args = parse_args(["--state-noise", "z=0.3", "Y_m1_h=0.25"])
    assert build_config(args).state_noise == (("z", 0.3), ("Y_m1_h", 0.25))
    _, args = parse_args([])
    assert build_config(args).state_noise == ()


def test_cli_pde_sigma_flag():
    from geo_stego_py.cli import build_config, parse_args

    _, args = parse_args(["--pde-sigma", "f12=2e-4", "f10=0.001"])
    assert build_config(args).equation_sigma == (("f12", 2e-4), ("f10", 0.001))
    _, args = parse_args([])
    assert build_config(args).equation_sigma == ()
