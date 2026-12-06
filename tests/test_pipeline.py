"""End-to-end checks. Both are slow: deselect them with `pytest -m "not slow"`."""

import os
from pathlib import Path

import pandas as pd
import pytest

from geo_stego_py.cli import main
from geo_stego_py.config import ExperimentConfig
from geo_stego_py.config import output_files
from geo_stego_py.pipeline import run_experiment


@pytest.mark.slow
def test_smoke_run_writes_every_output(data_path, tmp_path, fresh_graph, caplog):
    caplog.set_level("INFO", logger="geo_stego_py")
    config = ExperimentConfig(n_train_points=2000, num_samples=10, num_burnin=20)
    result = run_experiment(data_path, tmp_path, config)
    for name in output_files(config.function_names()):
        assert (tmp_path / name).is_file(), name
    assert 0.0 <= result["acceptance_rate"] <= 1.0
    table = pd.read_csv(tmp_path / "mse_by_sample.csv")
    assert len(table) == 10
    starts = [r.getMessage() for r in caplog.records if r.getMessage().startswith("START")]
    assert starts == [
        "START loading data",
        "START building the model and HMC sampling",
        "START predicting the states",
        "START predicting the functions",
        "START statistics and predictions.npz",
        "START plots",
        "START predicting the ODE residual",
        "START MSE by sample",
    ]


def test_cli_refuses_to_overwrite_results(data_path, tmp_path):
    (tmp_path / "functions_summary.csv").write_text("old")
    with pytest.raises(SystemExit):
        main(["--data", str(data_path), "--out-dir", str(tmp_path)])


# Regression baseline: the full run of 2026-11-27 (results/betas_2026-11-27). Point
# GEO_STEGO_RESULTS at the output folder of a full-size run to compare it.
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
    assert list(table["function"].unique()) == ["beta_H", "beta_M", "theta", "alpha_c", "alpha_h"]


def test_output_files_include_one_figure_per_function():
    files = output_files(("beta_H", "beta_M", "theta"))
    assert "theta.png" in files and "functions_summary.csv" in files


def test_cli_infer_flag():
    from geo_stego_py.cli import build_config, parse_args

    _, args = parse_args(["--infer", "alpha_h", "theta"])
    assert build_config(args).function_names() == ("beta_H", "beta_M", "theta", "alpha_h")
    _, args = parse_args([])
    assert build_config(args).inferred_constants == ()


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
