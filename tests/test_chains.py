import numpy as np
import pandas as pd
import pytest

from geo_stego_py import chains, logs


@pytest.fixture
def remove_log_handlers():
    """chains.main adds log handlers; remove them so later tests don't write to closed files."""
    handlers_before = list(logs.logger.handlers)
    yield
    for handler in set(logs.logger.handlers) - set(handlers_before):
        logs.logger.removeHandler(handler)
        handler.close()


def write_chain(folder, rng, n=300):
    folder.mkdir()
    pd.DataFrame({
        "sample": np.arange(1, n + 1),
        "accepted": rng.integers(0, 2, n),
        "beta_H_avg": 0.048 + 0.001 * rng.standard_normal(n),
        "R_0_avg": 1.6 + 0.01 * rng.standard_normal(n),
        "mse_train": np.exp(rng.standard_normal(n)),
    }).to_csv(folder / "chain_samples.csv", index=False)
    return folder


def test_main_writes_the_diagnostics_next_to_the_chains(tmp_path, remove_log_handlers):
    rng = np.random.default_rng(0)
    dirs = [write_chain(tmp_path / f"seed_{seed}", rng) for seed in (1234, 2027, 31415)]
    assert chains.main([str(d) for d in dirs]) == 0
    for name in chains.OUTPUT_FILES:
        assert (tmp_path / name).is_file(), name
    summary = pd.read_csv(tmp_path / "diagnostics.csv")
    assert list(summary["quantity"]) == ["beta_H_avg", "R_0_avg", "mse_train"]
    assert (summary["r_hat"] < 1.05).all()
    table = pd.read_csv(tmp_path / "chains.csv")
    assert list(table["chain"]) == [1, 2, 3]
    assert "3 chains" in (tmp_path / "chains.log").read_text()


def test_main_needs_two_chains_with_their_samples(tmp_path, remove_log_handlers):
    one = write_chain(tmp_path / "one", np.random.default_rng(1))
    with pytest.raises(SystemExit):
        chains.main([str(one)])
    with pytest.raises(SystemExit):
        chains.main([str(one), str(tmp_path / "missing")])


def test_combine_refuses_chains_with_different_functions(tmp_path):
    rng = np.random.default_rng(2)
    a, b = write_chain(tmp_path / "a", rng), write_chain(tmp_path / "b", rng)
    pd.read_csv(b / "chain_samples.csv").drop(columns="R_0_avg").to_csv(
        b / "chain_samples.csv", index=False
    )
    with pytest.raises(ValueError, match="different columns"):
        chains.combine([a, b], tmp_path)
