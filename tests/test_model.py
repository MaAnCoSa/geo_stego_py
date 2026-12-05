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
