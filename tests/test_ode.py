import numpy as np
import pytest

from geo_stego_py.config import ODE_CONSTANTS, REFERENCE_VALUES, STATE_NAMES
from geo_stego_py.neuraluq.config import tf
from geo_stego_py.ode import ode_residuals, sird


def _residuals_on_data(dataset, beta_H, beta_M):
    t = dataset.t[:, 0]
    states = [dataset.u[:, i] for i in range(12)]
    derivatives = [np.gradient(s, t) for s in states]
    f = ode_residuals(states, derivatives, beta_H, beta_M, N=dataset.n)
    # Relative to each equation's own scale, ignoring the one-sided end points.
    scales = [np.max(np.abs(d)) for d in derivatives] + [dataset.n]
    return [np.max(np.abs(fi[1:-1])) / s for fi, s in zip(f, scales)]


def test_residual_is_zero_on_the_true_data(dataset):
    errors = _residuals_on_data(dataset, REFERENCE_VALUES["beta_H"], REFERENCE_VALUES["beta_M"])
    assert len(errors) == 13
    assert max(errors) < 1e-4


@pytest.mark.parametrize("which", ["beta_H", "beta_M"])
def test_residual_detects_wrong_betas(dataset, which):
    betas = dict(REFERENCE_VALUES)
    betas[which] *= 1.5
    assert max(_residuals_on_data(dataset, betas["beta_H"], betas["beta_M"])) > 1e-2


def test_scale_only_rescales_the_residual(dataset):
    states = [dataset.u[:1000, i] for i in range(12)]
    derivatives = [np.ones(1000)] * 12
    args = (REFERENCE_VALUES["beta_H"], REFERENCE_VALUES["beta_M"])
    f = ode_residuals(states, derivatives, *args, N=dataset.n)
    scale = 1e5
    f_scaled = ode_residuals(
        [s / scale for s in states], [d / scale for d in derivatives], *args,
        N=dataset.n / scale, scale=scale,
    )
    for fi, fsi in zip(f, f_scaled):
        np.testing.assert_allclose(fsi * scale, fi, rtol=1e-9, atol=1e-6)


def test_sird_graph_matches_numpy(fresh_graph):
    # u(t) = c * t**2 per column, so du/dt = 2 c t.
    t_np = np.linspace(1.0, 2.0, 7, dtype=np.float32).reshape([-1, 1])
    c = np.linspace(0.1, 1.2, 12, dtype=np.float32)
    t = tf.constant(t_np)
    u = t ** 2 * tf.constant(c)
    f = sird(t, u, 0.04, 0.02, N=np.float32(2.5), scale=1e5)
    with tf.Session() as sess:
        f_tf = sess.run(f)
    assert f_tf.shape == (7, 13)
    states = [c[i] * t_np[:, 0] ** 2 for i in range(12)]
    derivatives = [2 * c[i] * t_np[:, 0] for i in range(12)]
    f_np = np.stack(
        ode_residuals(states, derivatives, 0.04, 0.02, N=2.5, scale=1e5), axis=-1
    )
    np.testing.assert_allclose(f_tf, f_np, rtol=1e-4, atol=1e-4)


def test_constants_are_those_of_synthetic_cols():
    assert ODE_CONSTANTS.sigma == 0.94970564
    assert ODE_CONSTANTS.theta == 0.037768581
    assert ODE_CONSTANTS.b == 16.528529
    assert len(STATE_NAMES) == 12


def _residuals_with(dataset, **inferred):
    states = [dataset.u[:500, i] for i in range(12)]
    derivatives = [np.full(500, 0.3)] * 12
    return np.stack(ode_residuals(
        states, derivatives, REFERENCE_VALUES["beta_H"], REFERENCE_VALUES["beta_M"],
        N=dataset.n, **inferred,
    ))


def test_inferred_constants_default_to_the_fixed_values(dataset):
    c = ODE_CONSTANTS
    fixed = _residuals_with(dataset)
    passed = _residuals_with(dataset, theta=c.theta, alpha_c=c.alpha_c, alpha_h=c.alpha_h)
    np.testing.assert_array_equal(passed, fixed)


@pytest.mark.parametrize("name, equations", [
    ("theta", {9, 10}),
    ("alpha_c", {5, 6, 7, 9, 11}),
    ("alpha_h", {10, 11}),
])
def test_inferred_constants_enter_the_right_equations(dataset, name, equations):
    fixed = _residuals_with(dataset)
    changed = _residuals_with(dataset, **{name: getattr(ODE_CONSTANTS, name) * 1.3})
    differs = {i + 1 for i in range(13) if not np.allclose(changed[i], fixed[i])}
    assert differs == equations
