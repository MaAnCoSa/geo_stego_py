import numpy as np
import pandas as pd
import pytest

from geo_stego_py import diagnostics
from geo_stego_py.config import ODE_CONSTANTS


def ar1(rng, n, rho, chains=1):
    """`chains` AR(1) series of length n with unit stationary variance."""
    x = np.zeros((chains, n))
    x[:, 0] = rng.standard_normal(chains)
    noise = rng.standard_normal((chains, n)) * np.sqrt(1 - rho ** 2)
    for i in range(1, n):
        x[:, i] = rho * x[:, i - 1] + noise[:, i]
    return x


def test_independent_chains_have_r_hat_near_1_and_full_ess():
    draws = np.random.default_rng(0).standard_normal((4, 1000))
    assert diagnostics.r_hat(draws) < 1.01
    assert diagnostics.r_hat_classic(draws) < 1.01
    assert diagnostics.ess_bulk(draws) == pytest.approx(4000, rel=0.15)
    assert diagnostics.ess_mean(draws) == pytest.approx(4000, rel=0.15)


def test_ess_of_an_ar1_chain():
    # The integrated autocorrelation time of AR(1) is (1 + rho) / (1 - rho).
    draws = ar1(np.random.default_rng(1), 20000, 0.9)
    assert diagnostics.ess_mean(draws) == pytest.approx(20000 * 0.1 / 1.9, rel=0.25)


def test_chains_at_different_places_have_a_large_r_hat():
    rng = np.random.default_rng(2)
    draws = rng.standard_normal((3, 500)) + np.array([[0.0], [0.0], [3.0]])
    assert diagnostics.r_hat(draws) > 1.1
    assert diagnostics.r_hat_classic(draws) > 1.1


def test_a_drifting_single_chain_has_a_large_r_hat():
    # Like theta in job 2281742: one chain whose level keeps moving.
    rng = np.random.default_rng(3)
    draws = (np.linspace(0, 3, 4000) + rng.standard_normal(4000))[None, :]
    assert diagnostics.r_hat(draws) > 1.1
    assert diagnostics.r_hat_classic(draws) > 1.1


def test_classic_r_hat_by_hand():
    draws = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]])
    # split: [1, 2], [2, 3], [3, 4], [4, 5]; n = 2, W = 0.5, B = 2 * var(1.5, 2.5, 3.5, 4.5)
    within, between = 0.5, 2 * np.var([1.5, 2.5, 3.5, 4.5], ddof=1)
    expected = np.sqrt((0.5 * within + between / 2) / within)
    assert diagnostics.r_hat_classic(draws) == pytest.approx(expected)


def test_split_chains_drops_the_middle_draw_of_an_odd_chain():
    split = diagnostics.split_chains(np.arange(5.0)[None, :])
    np.testing.assert_array_equal(split, [[0, 1], [3, 4]])


def test_rank_normalize_gives_ties_the_same_score():
    # HMC repeats a sample each time it rejects a proposal.
    scores = diagnostics.rank_normalize(np.array([[1.0, 1.0, 2.0, 3.0]]))
    assert scores[0, 0] == scores[0, 1]
    assert scores[0, 1] < scores[0, 2] < scores[0, 3]
    np.testing.assert_allclose(
        diagnostics.rank_normalize(np.array([[1.0, 2.0, 3.0]]))[0], [-0.8694, 0.0, 0.8694],  # Φ⁻¹((r - 3/8) / (3 + 1/4))
        atol=1e-4,
    )


def test_a_constant_quantity_has_no_r_hat_or_ess():
    draws = np.ones((2, 100))
    assert np.isnan(diagnostics.r_hat(draws))
    assert np.isnan(diagnostics.r_hat_classic(draws))
    assert np.isnan(diagnostics.ess_mean(draws))


def fake_chain(rng, n=200, shift=0.0):
    return pd.DataFrame({
        "sample": np.arange(1, n + 1),
        "accepted": rng.integers(0, 2, n),
        "beta_H_avg": 0.048 + 0.001 * rng.standard_normal(n) + shift,
        "mse_train": np.exp(rng.standard_normal(n)),
    })


def test_chain_scalars_averages_each_function_over_time():
    n, times = 3, 5
    preds = {
        "beta_H": np.full((n, times, 1), 0.05),
        "theta": np.linspace(0.01, 0.03, n * times).reshape(n, times, 1),
        "alpha_h": np.full((n, times, 1), 1.0),
        "R_0": np.arange(n * times, dtype=float).reshape(n, times, 1),
    }
    mse = pd.DataFrame({"sample": [1, 2, 3], "mse_train": [1.0, 2, 3], "mse_heldout": [4.0, 5, 6],
                        "mse_pde": [7.0, 8, 9]})
    table = diagnostics.chain_scalars(preds, mse, [True, False, True])
    assert list(table.columns) == [
        "sample", "accepted", "beta_H_avg", "theta_avg", "alpha_h_avg", "R_0_avg",
        "theta_ratio_avg", "mse_train", "mse_heldout", "mse_pde",
    ]
    assert list(table["accepted"]) == [1, 0, 1]
    np.testing.assert_allclose(table["R_0_avg"], [2.0, 7.0, 12.0])
    expected_ratio = np.mean(preds["theta"][0] / (1.0 + ODE_CONSTANTS.mu_H))
    assert table["theta_ratio_avg"][0] == pytest.approx(expected_ratio)


def test_chain_scalars_has_no_ratio_without_theta_and_alpha_h():
    preds = {"beta_H": np.ones((2, 4, 1)), "beta_M": np.ones((2, 4, 1))}
    mse = pd.DataFrame({"sample": [1, 2], "mse_train": [1.0, 2], "mse_heldout": [1.0, 2],
                        "mse_pde": [1.0, 2]})
    assert "theta_ratio_avg" not in diagnostics.chain_scalars(preds, mse, [1, 1])


def test_summarize_one_row_per_quantity():
    rng = np.random.default_rng(4)
    tables = [fake_chain(rng), fake_chain(rng), fake_chain(rng, shift=0.01)]
    summary = diagnostics.summarize(tables).set_index("quantity")
    assert list(summary.index) == ["beta_H_avg", "mse_train"]
    assert {"mean", "sd", "mcse_mean", "mcse_over_sd", "ess_bulk", "ess_mean", "r_hat",
            "r_hat_classic", "mean_chain_1", "mean_chain_2", "mean_chain_3"} <= set(summary.columns)
    assert summary.loc["beta_H_avg", "r_hat"] > 1.1  # the third chain is elsewhere
    assert summary.loc["mse_train", "r_hat"] < 1.05
    assert summary.loc["beta_H_avg", "mean_chain_3"] == pytest.approx(0.058, abs=1e-3)


def test_summarize_refuses_chains_of_different_lengths():
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError, match="same number of samples"):
        diagnostics.summarize([fake_chain(rng, 100), fake_chain(rng, 90)])


def test_acceptance_rates():
    tables = [pd.DataFrame({"accepted": [1, 0, 1, 0]}), pd.DataFrame({"accepted": [1, 1, 1, 0]})]
    assert diagnostics.acceptance_rates(tables) == [0.5, 0.75]
