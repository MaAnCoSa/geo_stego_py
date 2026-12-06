import numpy as np
import pytest

from geo_stego_py.config import INITIAL_VALUES, ExperimentConfig
from geo_stego_py.model import anchored_softplus, build_processes, make_hmc, scaled_softplus
from geo_stego_py.neuraluq.config import tf


def _run(x):
    with tf.Session() as sess:
        return sess.run(x)


def test_anchored_softplus_is_the_anchor_at_zero(fresh_graph):
    assert _run(anchored_softplus(0.95)(tf.zeros([3, 1])))[:, 0] == pytest.approx(0.95)


def test_scaled_softplus_is_ln2_times_channel_scale_at_zero(fresh_graph):
    scale = np.array([1.0, 1e-3, 5.0], dtype=np.float32)
    out = _run(scaled_softplus(scale)(tf.zeros([2, 3])))
    np.testing.assert_allclose(out, np.log(2.0) * np.tile(scale, (2, 1)), rtol=1e-6)


def test_processes_start_at_their_anchors(fresh_graph):
    config = ExperimentConfig()
    u_train = np.random.default_rng(0).uniform(0, 1, size=(50, 12))
    processes, channel_scale = build_processes(u_train, config, INITIAL_VALUES)
    assert len(processes) == 3
    np.testing.assert_allclose(channel_scale, np.std(u_train, axis=0).astype(np.float32))
    t = tf.constant(np.linspace(27, 53, 5, dtype=np.float32).reshape([-1, 1]))
    outputs = [p.surrogate(t, p.prior.initial_values)[1] for p in processes]
    u0, beta_H0, beta_M0 = _run(outputs)
    np.testing.assert_allclose(u0, np.log(2.0) * np.tile(channel_scale, (5, 1)), rtol=1e-6)
    np.testing.assert_allclose(beta_H0, INITIAL_VALUES["beta_H"], rtol=1e-6)
    np.testing.assert_allclose(beta_M0, INITIAL_VALUES["beta_M"], rtol=1e-6)


def test_hmc_settings_are_unchanged():
    params = make_hmc(ExperimentConfig()).params
    assert params["num_samples"] == 200
    assert params["num_burnin"] == 300
    assert params["init_time_step"] == 1e-4
    assert params["leapfrog_step"] == 50
    assert params["seed"] == 666


def test_likelihood_sigmas_are_unchanged():
    config = ExperimentConfig()
    sigma_f = config.pde_sigmas()
    assert sigma_f.shape == (13,)
    assert sigma_f[9] == np.float32(0.0005)
    assert np.all(np.delete(sigma_f, 9) == np.float32(0.02))
    assert config.noise == 0.1
    assert config.prior_sigma_u == 0.5
    assert config.prior_sigma_functions == 1.0


def test_anchored_sigmoid_is_the_anchor_at_zero_and_stays_in_0_1(fresh_graph):
    from geo_stego_py.model import anchored_sigmoid

    out = _run(anchored_sigmoid(0.05)(tf.constant([[0.0], [5.0], [-5.0]])))[:, 0]
    assert out[0] == pytest.approx(0.05)
    assert 0 < out[2] < out[0] < out[1] < 1


def test_default_config_infers_only_the_betas():
    config = ExperimentConfig()
    assert config.inferred_constants == ()
    assert config.function_names() == ("beta_H", "beta_M")


def test_inferred_constants_are_put_in_a_fixed_order():
    config = ExperimentConfig(inferred_constants=("alpha_h", "theta", "alpha_c"))
    assert config.function_names() == ("beta_H", "beta_M", "theta", "alpha_c", "alpha_h")


@pytest.mark.parametrize("bad", [("p",), ("beta_H",), ("theta", "theta")])
def test_only_theta_and_the_alphas_can_be_inferred(bad):
    with pytest.raises(ValueError):
        ExperimentConfig(inferred_constants=bad)


def test_every_inferable_function_has_initial_and_reference_values():
    from geo_stego_py.config import INFERABLE_CONSTANTS, REFERENCE_VALUES

    for name in ("beta_H", "beta_M") + INFERABLE_CONSTANTS:
        assert name in INITIAL_VALUES and name in REFERENCE_VALUES


def test_inferred_constants_start_at_their_initial_values(fresh_graph):
    config = ExperimentConfig(inferred_constants=("theta", "alpha_c", "alpha_h"))
    u_train = np.random.default_rng(0).uniform(0, 1, size=(50, 12))
    processes, _ = build_processes(u_train, config, INITIAL_VALUES)
    assert len(processes) == 6
    t = tf.constant(np.linspace(27, 53, 5, dtype=np.float32).reshape([-1, 1]))
    outputs = _run([p.surrogate(t, p.prior.initial_values)[1] for p in processes[1:]])
    for name, out in zip(config.function_names(), outputs):
        np.testing.assert_allclose(out, INITIAL_VALUES[name], rtol=1e-6, err_msg=name)


def test_residual_fn_passes_each_function_to_its_parameter(fresh_graph, dataset):
    from geo_stego_py.model import residual_fn
    from geo_stego_py.ode import ode_residuals

    config = ExperimentConfig(inferred_constants=("theta", "alpha_c", "alpha_h"))
    values = {"beta_H": 0.04, "beta_M": 0.019, "theta": 0.2, "alpha_c": 0.9, "alpha_h": 0.5}
    t_np = np.linspace(30.0, 31.0, 5, dtype=np.float32).reshape([-1, 1])
    c = dataset.u[0].astype(np.float32) / 1e5
    t = tf.constant(t_np)
    u = t * tf.constant(c)  # du/dt = c
    functions = [tf.fill([5, 1], np.float32(values[n])) for n in config.function_names()]
    f_tf = _run(residual_fn(np.float32(dataset.n / 1e5), 1e5, config=config)(t, u, *functions))
    states = [c[i] * t_np[:, 0] for i in range(12)]
    derivatives = [np.full(5, c[i]) for i in range(12)]
    f_np = np.stack(ode_residuals(states, derivatives, N=dataset.n / 1e5, scale=1e5, **values), axis=-1)
    np.testing.assert_allclose(f_tf, f_np, rtol=1e-3, atol=1e-5)
