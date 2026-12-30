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


def test_scaled_softplus_is_the_channel_mean_at_zero(fresh_graph):
    # M_s in synthetic_cols.csv has mean/std of about 38: plain softplus(x) * std needed
    # x of about 38, which saturated the hidden layer.
    mean = np.array([1.34, 2e-4, 5.0], dtype=np.float32)
    scale = np.array([0.035, 1e-3, 5.0], dtype=np.float32)
    out = _run(scaled_softplus(mean, scale)(tf.zeros([2, 3])))
    np.testing.assert_allclose(out, np.tile(mean, (2, 1)), rtol=1e-5)


def test_scaled_softplus_moves_about_one_std_per_unit_and_stays_positive(fresh_graph):
    mean = np.array([1.34, 2e-4], dtype=np.float32)
    scale = np.array([0.035, 1e-3], dtype=np.float32)
    out = _run(scaled_softplus(mean, scale)(tf.constant([[0.0, 0.0], [0.01, 0.01], [-50.0, -50.0]])))
    slope = (out[1] - out[0]) / 0.01
    assert slope[0] == pytest.approx(scale[0], rel=1e-2)  # mean >> std: one std per unit
    assert 0 < slope[1] <= scale[1]
    assert np.all(out[2] > 0)


def test_processes_start_at_their_anchors(fresh_graph):
    config = ExperimentConfig()
    u_train = np.random.default_rng(0).uniform(0, 1, size=(50, 12))
    processes, channel_scale = build_processes(u_train, config, INITIAL_VALUES)
    assert len(processes) == 3
    np.testing.assert_allclose(channel_scale, np.std(u_train, axis=0).astype(np.float32))
    channel_mean = np.mean(u_train, axis=0)
    t = tf.constant(np.linspace(27, 53, 5, dtype=np.float32).reshape([-1, 1]))
    outputs = [p.surrogate(t, p.prior.initial_values)[1] for p in processes]
    u0, beta_H0, beta_M0 = _run(outputs)
    np.testing.assert_allclose(u0, np.tile(channel_mean, (5, 1)), rtol=1e-5)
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


def test_input_transform_maps_the_time_range_to_about_minus_1_to_1(fresh_graph):
    from geo_stego_py.model import input_transform

    t = tf.constant([[27.0], [40.0], [53.0]])
    out = _run(input_transform(ExperimentConfig())(t))[:, 0]
    np.testing.assert_allclose(out, [-1.0, 0.0, 1.0], atol=1e-6)


def test_input_transform_can_reproduce_the_old_scaling(fresh_graph):
    from geo_stego_py.model import input_transform

    config = ExperimentConfig(input_shift=0.0, input_scale=0.01)
    out = _run(input_transform(config)(tf.constant([[27.0], [53.0]])))[:, 0]
    np.testing.assert_allclose(out, [0.27, 0.53], rtol=1e-6)


def test_data_sigmas_default_to_noise_times_std():
    scale = np.linspace(1.0, 12.0, 12, dtype=np.float32)
    np.testing.assert_allclose(ExperimentConfig().data_sigmas(scale), 0.1 * scale, rtol=1e-6)


def test_state_noise_overrides_the_noise_of_named_states():
    config = ExperimentConfig(state_noise=(("z", 0.3), ("Y_m1_h", 0.3)))
    scale = np.ones(12, dtype=np.float32)
    sigmas = config.data_sigmas(scale)
    assert sigmas[11] == pytest.approx(0.3) and sigmas[9] == pytest.approx(0.3)
    assert np.delete(sigmas, [9, 11]) == pytest.approx(0.1)
    assert sigmas.dtype == np.float32


def test_state_noise_must_name_states():
    with pytest.raises(ValueError):
        ExperimentConfig(state_noise=(("infected", 0.3),))


def test_equation_sigma_overrides_the_pde_sigma_of_named_equations():
    sigma_f = ExperimentConfig(equation_sigma=(("f12", 2e-4),)).pde_sigmas()
    assert sigma_f[11] == np.float32(2e-4)
    assert sigma_f[9] == np.float32(0.0005)
    assert np.all(np.delete(sigma_f, [9, 11]) == np.float32(0.02))
    assert ExperimentConfig(equation_sigma=(("f10", 1e-3),)).pde_sigmas()[9] == np.float32(1e-3)


def test_equation_sigma_must_name_equations():
    for name in ("f0", "f14", "z"):
        with pytest.raises(ValueError):
            ExperimentConfig(equation_sigma=((name, 1e-4),))


def test_weekly_states_must_be_distinct_states():
    for bad in (("infected",), ("z", "z")):
        with pytest.raises(ValueError):
            ExperimentConfig(weekly_states=bad)


def _data_likelihoods(training, config):
    from geo_stego_py.model import build_model

    model, _ = build_model(training, config)
    return model.likelihoods[:-1]


def test_default_data_likelihood_uses_every_state_at_every_training_point(fresh_graph, dataset):
    from geo_stego_py.data import make_training_set

    training = make_training_set(dataset, n_train_points=100, scale=1e5)
    (likelihood,) = _data_likelihoods(training, ExperimentConfig(n_train_points=100))
    assert likelihood.out_dims == [None]
    assert likelihood.targets.shape == (100, 12)


def test_weekly_states_get_their_own_likelihood_on_weekly_points(fresh_graph, dataset):
    from geo_stego_py.data import make_training_set

    config = ExperimentConfig(
        n_train_points=100, weekly_states=("z", "Y_m1_h"),
        state_noise=(("z", 0.3), ("Y_m1_h", 0.3)),
    )
    training = make_training_set(dataset, 100, 1e5, weekly_states=config.weekly_states)
    dense, weekly = _data_likelihoods(training, config)
    assert dense.out_dims == [[0, 1, 2, 3, 4, 5, 6, 7, 8, 10]]
    assert dense.targets.shape == (100, 10)
    assert weekly.out_dims == [[11, 9]]
    assert weekly.targets.shape == (len(training.t_weekly), 2)
    with pytest.raises(ValueError):
        _data_likelihoods(make_training_set(dataset, 100, 1e5), config)


def test_method_must_be_hmc_or_pinn():
    assert ExperimentConfig().method == "hmc"
    with pytest.raises(ValueError):
        ExperimentConfig(method="adam")


def test_pinn_losses_are_the_negative_log_likelihoods(fresh_graph, dataset):
    """Each weighted MSE of the deterministic PINN equals sum((error / sigma)^2) / 2, the
    negative log-density of the matching Normal likelihood of the HMC model (up to a
    constant), so its minimum is the MAP estimate of the same posterior."""
    from geo_stego_py.data import make_training_set
    from geo_stego_py.model import build_model, residual_fn

    config = ExperimentConfig(
        method="pinn", n_train_points=100, inferred_constants=("theta",),
        weekly_states=("z", "Y_m1_h"), state_noise=(("z", 0.3), ("Y_m1_h", 0.3)),
        equation_sigma=(("f12", 2e-5),),
    )
    training = make_training_set(dataset, 100, 1e5, weekly_states=config.weekly_states)
    model, processes = build_model(training, config)
    assert all(p.trainable_variables is not None and p.prior is None for p in processes)
    dense_loss, weekly_loss, ode_loss = model.sess.run([l.loss() for l in model.likelihoods])

    sigma_u = config.data_sigmas(np.maximum(np.std(training.u_train, axis=0), 1e-6))
    dense = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    t = tf.constant(training.t_train, tf.float32)
    t_in, u = processes[0].surrogate(t, processes[0].trainable_variables)
    functions = [p.surrogate(t_in, p.trainable_variables)[1] for p in processes[1:]]
    residual = residual_fn(training.N, config.scale, config=config)(t_in, u, *functions)
    u_weekly = processes[0].surrogate(
        tf.constant(training.t_weekly, tf.float32), processes[0].trainable_variables
    )[1]
    u, u_weekly, residual = model.sess.run([u, u_weekly, residual])

    expected_dense = np.sum(((u[:, dense] - training.u_train[:, dense]) / sigma_u[dense]) ** 2) / 2
    expected_weekly = np.sum(((u_weekly[:, [11, 9]] - training.u_weekly) / sigma_u[[11, 9]]) ** 2) / 2
    expected_ode = np.sum((residual / config.pde_sigmas()) ** 2) / 2
    assert dense_loss == pytest.approx(expected_dense, rel=1e-4)
    assert weekly_loss == pytest.approx(expected_weekly, rel=1e-4)
    assert ode_loss == pytest.approx(expected_ode, rel=1e-4)


def test_pinn_penalty_is_the_prior_on_the_weights(fresh_graph):
    config = ExperimentConfig(method="pinn")
    u_train = np.random.default_rng(0).uniform(0, 1, size=(50, 12))
    processes, _ = build_processes(u_train, config, INITIAL_VALUES)
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        for p, sigma in zip(processes, [config.prior_sigma_u] + [config.prior_sigma_functions] * 2):
            penalty, weights = sess.run([tf.reduce_sum(p.posterior.losses), p.posterior.weights])
            expected = sum(np.sum(w ** 2) for w in weights) / (2 * sigma ** 2)
            assert penalty == pytest.approx(expected, rel=1e-5)


def test_inferred_constants_are_scalars_by_default(fresh_graph):
    from geo_stego_py.model import Constant

    config = ExperimentConfig(inferred_constants=("theta", "alpha_c", "alpha_h"))
    processes, _ = build_processes(np.random.default_rng(0).uniform(0, 1, size=(50, 12)), config, INITIAL_VALUES)
    kinds = [type(p.surrogate).__name__ for p in processes]
    assert kinds == ["FNN", "FNN", "FNN", "Constant", "Constant", "Constant"]
    assert all(p.num_variables == 1 for p in processes[3:])
    assert all(isinstance(p.surrogate, Constant) for p in processes[3:])
    networks = ExperimentConfig(inferred_constants=("theta",), constant_networks=True)
    processes, _ = build_processes(np.random.default_rng(0).uniform(0, 1, size=(50, 12)), networks, INITIAL_VALUES)
    assert type(processes[-1].surrogate).__name__ == "FNN"


def test_a_constant_is_the_same_at_every_time_and_tiles_like_fnn(fresh_graph):
    from geo_stego_py.model import Constant

    constant = Constant(anchored_softplus(1.1655))
    t = tf.constant(np.linspace(27, 53, 4, dtype=np.float32).reshape([-1, 1]))
    # one HMC state: [1, 1]; prediction samples: [samples, 1, 1]
    _, single = constant(t, [tf.zeros([1, 1])])
    inputs, several = constant(t, [tf.constant([[[0.0]], [[1.0]], [[-1.0]]])])
    single, inputs, several = _run([single, inputs, several])
    np.testing.assert_allclose(single, np.full((4, 1), 1.1655), rtol=1e-6)
    assert inputs.shape == (3, 4, 1) and several.shape == (3, 4, 1)
    assert np.all(several == several[:, :1])  # constant in time
    assert several[2, 0, 0] < several[0, 0, 0] < several[1, 0, 0]


def test_scalar_prior_is_a_normal_on_the_unconstrained_value(fresh_graph):
    from geo_stego_py.model import ScalarSamplable

    prior = ScalarSamplable(sigma=2.0)
    assert prior.num_tensors == 1 and prior.initial_values[0].shape == (1, 1)
    log_prob = _run(prior.log_prob([tf.constant([[1.0]])]))
    assert log_prob == pytest.approx(-np.log(2.0 * np.sqrt(2 * np.pi)) - 1.0 / 8)


def test_make_hmc_picks_the_sampler_of_the_adaptation():
    from geo_stego_py import neuraluq as neuq

    assert type(make_hmc(ExperimentConfig())) is neuq.inferences.HMC
    windowed = make_hmc(ExperimentConfig(hmc_adaptation="windowed"))
    assert type(windowed) is neuq.inferences.WindowedHMC
    assert windowed.params["num_burnin"] == 300 and windowed.params["leapfrog_step"] == 50


@pytest.mark.parametrize("bad", [
    {"hmc_adaptation": "nuts"},
    {"hmc_adaptation": "windowed", "num_burnin": 50},
])
def test_bad_hmc_adaptation_settings(bad):
    with pytest.raises(ValueError):
        ExperimentConfig(**bad)


def test_windowed_pinn_ignores_the_burnin_check():
    ExperimentConfig(method="pinn", hmc_adaptation="windowed", num_burnin=0)


def _sample_two_scales(sampler_class):
    """A Gaussian whose two parts have standard deviations 0.01 and 10."""
    sd = [np.full((1, 3), 0.01, np.float32), np.full((2, 2), 10.0, np.float32)]

    def log_prob(a, b):
        return -0.5 * tf.reduce_sum((a / sd[0]) ** 2) - 0.5 * tf.reduce_sum((b / sd[1]) ** 2)

    sampler = sampler_class(num_samples=2000, num_burnin=1000, init_time_step=1e-3,
                            leapfrog_step=10, seed=1)
    sampler.make_sampler(log_prob, [tf.zeros([1, 3]), tf.zeros([2, 2])])
    with tf.Session() as sess:
        (a, b), accepted = sess.run(sampler.sampler())
    return np.std(a, axis=0).mean(), np.std(b, axis=0).mean(), np.mean(accepted)


def test_windowed_hmc_explores_both_scales(fresh_graph):
    # One step size for both parts has to suit the narrow one, so plain HMC barely moves
    # along the wide one; the mass matrix rescales each part.
    from geo_stego_py.neuraluq.inferences import WindowedHMC

    sd_narrow, sd_wide, acceptance = _sample_two_scales(WindowedHMC)
    assert sd_narrow == pytest.approx(0.01, rel=0.3)
    assert sd_wide == pytest.approx(10, rel=0.3)
    assert acceptance > 0.5


def test_simple_hmc_misses_the_wide_scale(fresh_graph):
    from geo_stego_py.neuraluq.inferences import HMC

    _, sd_wide, _ = _sample_two_scales(HMC)
    assert sd_wide < 5


def test_initial_state_from_refuses_weights_of_other_networks(tmp_path):
    from geo_stego_py.model import initial_state_from

    path = tmp_path / "weights.npz"
    np.savez(path, np.ones((1, 20)), np.ones((1, 1)))
    initial = [tf.zeros([1, 20]), tf.zeros([1, 1])]
    state = initial_state_from(path, initial)
    assert [tuple(int(d) for d in s.shape) for s in state] == [(1, 20), (1, 1)]
    with pytest.raises(ValueError, match="same networks"):
        initial_state_from(path, [tf.zeros([1, 20]), tf.zeros([1, 2])])
