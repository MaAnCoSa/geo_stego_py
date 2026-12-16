import dataclasses

import numpy as np
import pytest

from geo_stego_py.config import ODE_CONSTANTS, REFERENCE_VALUES
from geo_stego_py.r_zero import basic_reproduction_number, r_zero_functions

BETA_H, BETA_M = REFERENCE_VALUES["beta_H"], REFERENCE_VALUES["beta_M"]


def test_value_at_the_reference_parameters():
    # Hand-computed from the LaTeX in data/unused/r_0_equation.txt with the constants of
    # synthetic_cols.csv.
    R_0c, R_0h, R_0 = basic_reproduction_number(BETA_H, BETA_M)
    assert R_0c == pytest.approx(1.6131238, rel=1e-6)
    assert R_0h == pytest.approx(0.0994850, rel=1e-5)
    assert R_0 == pytest.approx(1.6161886, rel=1e-6)


def test_r_zero_combines_its_two_parts():
    R_0c, R_0h, R_0 = basic_reproduction_number(BETA_H, BETA_M)
    assert R_0 ** 2 == pytest.approx(R_0c ** 2 + R_0h ** 2)


def test_no_hemorrhagic_part_without_theta():
    c = ODE_CONSTANTS
    R_0c, R_0h, R_0 = basic_reproduction_number(BETA_H, BETA_M, theta=0.0)
    N_S, N_S_m1 = c.Lambda_S / c.mu_H, c.Lambda_S_m1 / c.mu_H
    N_H = N_S + N_S_m1
    vector = BETA_M * c.b * (c.Lambda_M / c.mu_M) / (c.mu_M * N_H)
    host = BETA_H * c.b * (N_S + c.sigma * N_S_m1) / ((c.alpha_c + c.mu_H) * N_H)
    assert R_0h == 0.0
    assert R_0 == pytest.approx(R_0c) and R_0c == pytest.approx(np.sqrt(vector * host))


def test_scales_with_the_square_root_of_the_betas():
    _, _, R_0 = basic_reproduction_number(BETA_H, BETA_M)
    _, _, R_0_scaled = basic_reproduction_number(4 * BETA_H, 9 * BETA_M)
    assert R_0_scaled == pytest.approx(6 * R_0)


def test_depends_on_b_only_through_beta_times_b():
    # b is not identifiable; R_0 must be the same for any b with the same beta * b.
    constants = dataclasses.replace(ODE_CONSTANTS, b=2 * ODE_CONSTANTS.b)
    assert basic_reproduction_number(BETA_H / 2, BETA_M / 2, constants=constants)[2] == (
        pytest.approx(basic_reproduction_number(BETA_H, BETA_M)[2])
    )


def test_inferred_alphas_lower_r_zero():
    _, _, R_0 = basic_reproduction_number(BETA_H, BETA_M)
    alpha_c, alpha_h = 2 * ODE_CONSTANTS.alpha_c, 2 * ODE_CONSTANTS.alpha_h
    assert basic_reproduction_number(BETA_H, BETA_M, alpha_c=alpha_c, alpha_h=alpha_h)[2] < R_0


def test_r_zero_functions_works_per_sample_and_time():
    # Shaped like model.predict output: (samples, times, 1).
    rng = np.random.default_rng(0)
    preds = {
        "beta_H": BETA_H * rng.uniform(0.5, 1.5, (4, 7, 1)),
        "beta_M": BETA_M * rng.uniform(0.5, 1.5, (4, 7, 1)),
        "theta": rng.uniform(0.01, 0.1, (4, 7, 1)),
    }
    out = r_zero_functions(preds)
    assert set(out) == {"R_0c", "R_0h", "R_0"}
    assert out["R_0"].shape == (4, 7, 1)
    expected = basic_reproduction_number(
        preds["beta_H"][2, 3, 0], preds["beta_M"][2, 3, 0], theta=preds["theta"][2, 3, 0]
    )[2]
    assert out["R_0"][2, 3, 0] == pytest.approx(expected)


def test_r_zero_plot_shows_the_average_of_the_mean(tmp_path):
    from geo_stego_py.plotting import plot_r_zero

    t = np.linspace(27, 53, 50).reshape(-1, 1)
    mu = 1.5 + 0.1 * np.sin(t)
    average = plot_r_zero(tmp_path / "R_0.png", t, mu, 0.02 * np.ones_like(mu), 1.616, 47.8)
    assert (tmp_path / "R_0.png").is_file()
    assert average == pytest.approx(np.mean(mu))
