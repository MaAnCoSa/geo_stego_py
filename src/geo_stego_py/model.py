"""The Bayesian PINN: processes, likelihoods and the HMC sampler."""

import numpy as np

from . import neuraluq as neuq
from .config import (
    FRACTION_FUNCTIONS,
    INFERABLE_CONSTANTS,
    INITIAL_VALUES,
    ODE_CONSTANTS,
    STATE_NAMES,
)
from .logs import logger
from .neuraluq import variables as neuq_vars
from .neuraluq.config import tf, tfp
from .ode import sird


def scaling(inputs, a=1, b=0):
    """Applies linear transformation, i.e. a*inputs + b."""
    return a * inputs + b


def input_transform(config):
    """Maps time t to the networks' input, (t - input_shift) * input_scale."""
    return lambda inputs: scaling(
        inputs, a=config.input_scale, b=-config.input_shift * config.input_scale
    )


def scaled_softplus(channel_mean, channel_scale):
    """Softplus rescaled and shifted per output channel: positive, equal to the channel's
    mean at x=0, and moving about one channel std per unit of x near the mean.

    `u_train`'s 12 columns differ by ~4 orders of magnitude (e.g. M_s vs. Y_m1_h). With
    plain softplus, every column starts at softplus(0)=0.69 regardless of its true scale,
    so the loss is dominated by the few large-magnitude columns and the small ones never
    get a usable gradient. Rescaling by each column's training std makes each channel
    start near its own natural magnitude.

    Without the shift, the network needed x = mean/std to reach a channel's mean: about 38
    for M_s in synthetic_cols.csv. Its tanh layer could only get there by saturating,
    which made every state constant in time.
    """
    # softplus^-1(y) = log(expm1(y)); the floor keeps it finite for a channel of mean 0.
    ratio = np.maximum(np.asarray(channel_mean, np.float64) / channel_scale, 1e-6)
    shift_tf = tf.constant(np.log(np.expm1(ratio)), tf.float32)
    channel_scale_tf = tf.constant(channel_scale, tf.float32)
    return lambda x: tf.math.softplus(x + shift_tf) * channel_scale_tf


def anchored_softplus(value):
    """Positive output equal to `value` when the network's output is 0.

    Plain softplus would start every function at softplus(0)=0.69; the networks' weights
    start at zero, so this anchors each function at its initial value instead.
    """
    softplus_0 = np.log(2.0)
    return lambda x: value * tf.math.softplus(x) / softplus_0


def anchored_sigmoid(value):
    """Output in (0, 1), equal to `value` when the network's output is 0.

    For inferred functions that are fractions, such as theta.
    """
    logit = np.log(value / (1.0 - value))
    return lambda x: tf.math.sigmoid(logit + x)


class ScalarSamplable(neuq_vars._Samplable):
    """One scalar with a N(0, sigma^2) prior, to sample with HMC; it starts at 0, like the
    networks' weights."""

    def __init__(self, sigma):
        super().__init__()
        self._num_tensors = 1
        self._initial_values = [tf.zeros([1, 1], tf.float32)]
        self.dist = tfp.distributions.Normal(loc=0.0, scale=float(sigma))

    def log_prob(self, samples):
        return tf.reduce_sum(self.dist.log_prob(samples[0]), axis=[-1, -2])

    def sample(self, sample_shape=[]):
        return [self.dist.sample(sample_shape=list(sample_shape) + [1, 1])]


class ScalarTrainable(neuq_vars._Trainable):
    """One trainable scalar, starting at 0, with the L2 penalty of its prior."""

    def __init__(self, regularizer=None):
        super().__init__()
        self._num_tensors = 1
        self.value = tf.Variable(tf.zeros([1, 1]), dtype=tf.float32)
        self._trainable_variables = [self.value]
        self.regularizer = regularizer

    @property
    def losses(self):
        return [] if self.regularizer is None else [self.regularizer(self.value)]


class Constant(neuq.surrogates.Surrogate):
    """A function of time that is the same at every time: `output_transform` of one scalar.

    Like FNN, with a sample axis on the scalar ([samples, 1, 1]) it tiles 2-D inputs to
    [samples, points, 1] and returns them.
    """

    def __init__(self, output_transform):
        self._input_transform = None
        self._output_transform = output_transform

    def __call__(self, inputs, var_list):
        value = var_list[0]
        if len(value.shape) == 3 and len(inputs.shape) == 2:
            inputs = tf.tile(inputs[None, ...], [value.shape[0], 1, 1])
        ones = tf.ones_like(inputs[..., :1], dtype=value.dtype)
        return inputs, self.output_transform(value) * ones


def scalar_variables(prior_sigma, config):
    """The variable of an inferred constant: a N(0, prior_sigma^2) scalar to sample with
    HMC or, for the deterministic PINN, a trainable scalar with the matching L2 penalty."""
    if config.method == "hmc":
        return {"prior": ScalarSamplable(prior_sigma)}
    return {
        "posterior": ScalarTrainable(regularizer=lambda w: tf.reduce_sum(w ** 2) / (2 * prior_sigma ** 2))
    }


def network_variables(layers, prior_sigma, config):
    """The weights of one network: a N(0, prior_sigma^2) prior to sample with HMC, or, for
    the deterministic PINN, trainable weights with the matching L2 penalty.

    The penalty sum(w^2) / (2 prior_sigma^2) is the prior's negative log-density, but
    NeuraLUQ's Trainable applies it to the weights only, not to the biases. Trainable
    weights start at random (Glorot) values: from all-zero weights, as HMC starts, every
    hidden unit would get the same gradient and stay equal to the others.
    """
    if config.method == "hmc":
        return {"prior": neuq_vars.fnn.Samplable(layers=layers, mean=0, sigma=prior_sigma)}
    return {
        "posterior": neuq_vars.fnn.Trainable(
            layers=layers,
            initializer=tf.glorot_normal_initializer(),
            regularizer=lambda w: tf.reduce_sum(w ** 2) / (2 * prior_sigma ** 2),
        )
    }


def function_process(name, config, initial_values=INITIAL_VALUES):
    """The process of one inferred function, with its output anchored at its initial value.

    The betas are networks of time. theta and the alphas are scalars (`Constant`), unless
    config.constant_networks makes them networks of time too, as in the runs before
    2026-12-29: a 61-weight network for one number gave HMC many redundant directions.
    """
    output_transform = (
        anchored_sigmoid(initial_values[name]) if name in FRACTION_FUNCTIONS
        else anchored_softplus(initial_values[name])
    )
    if name in INFERABLE_CONSTANTS and not config.constant_networks:
        return neuq.process.Process(
            surrogate=Constant(output_transform),
            **scalar_variables(config.prior_sigma_constants, config),
        )
    layers_functions = list(config.layers_functions)
    return neuq.process.Process(
        surrogate=neuq.surrogates.FNN(
            layers=layers_functions,
            input_transform=input_transform(config),
            output_transform=output_transform,
        ),
        **network_variables(layers_functions, config.prior_sigma_functions, config),
    )


def build_processes(u_train, config, initial_values=INITIAL_VALUES):
    """The state network u(t) and one process per inferred function (see function_process).

    Returns the processes, in the order [u, *config.function_names()], and the
    per-channel scale of the state network's output.
    """
    input_scaling = input_transform(config)
    channel_mean = np.mean(u_train, axis=0)
    channel_scale = np.maximum(np.std(u_train, axis=0), 1e-6).astype(np.float32)
    layers_u = list(config.layers_u)
    process_u = neuq.process.Process(
        surrogate=neuq.surrogates.FNN(
            layers=layers_u,
            input_transform=input_scaling,
            output_transform=scaled_softplus(channel_mean, channel_scale),
        ),
        **network_variables(layers_u, config.prior_sigma_u, config),
    )
    function_processes = [
        function_process(name, config, initial_values) for name in config.function_names()
    ]
    return [process_u] + function_processes, channel_scale


def build_model(training, config, initial_values=INITIAL_VALUES, constants=ODE_CONSTANTS):
    """The model: priors on the networks, a data likelihood and an ODE likelihood.

    With config.method == "pinn", the same model with trainable weights and MSE losses
    (see build_pinn_model).
    """
    if config.method == "pinn":
        return build_pinn_model(training, config, initial_values, constants)
    processes, channel_scale = build_processes(training.u_train, config, initial_values)
    # scaled_softplus starts each channel at its own mean, so a per-channel sigma tied
    # to the channel's own std doesn't explode at initialization, and preserves the
    # information needed to fit the small-magnitude columns.
    sigma_u = config.data_sigmas(channel_scale)
    weekly = [STATE_NAMES.index(name) for name in config.weekly_states]
    dense = [i for i in range(len(STATE_NAMES)) if i not in weekly]
    data_likelihoods = [
        neuq.likelihoods.Normal(
            inputs=training.t_train, targets=training.u_train[:, dense],
            processes=[processes[0]], out_dims=[dense if weekly else None],
            sigma=sigma_u[dense],
        )
    ]
    if weekly:
        # The weekly states are observed only at their weekly points (see
        # ExperimentConfig.weekly_states).
        if training.weekly_states != tuple(config.weekly_states):
            raise ValueError(
                f"the training set has weekly points of {training.weekly_states}, "
                f"the config asks for {config.weekly_states}"
            )
        data_likelihoods.append(
            neuq.likelihoods.Normal(
                inputs=training.t_weekly, targets=training.u_weekly,
                processes=[processes[0]], out_dims=[weekly], sigma=sigma_u[weekly],
            )
        )
    likelihood_f = neuq.likelihoods.Normal(
        inputs=training.t_f_train,
        targets=training.f_train,
        processes=processes,
        pde=residual_fn(training.N, config.scale, constants, config),
        sigma=config.pde_sigmas(),
    )
    model = neuq.models.Model(
        processes=processes,
        likelihoods=data_likelihoods + [likelihood_f],
    )
    return model, processes


def build_pinn_model(training, config, initial_values=INITIAL_VALUES, constants=ODE_CONSTANTS):
    """The deterministic PINN: the networks of build_model, trained to the minimum of the
    same negative log-posterior.

    NeuraLUQ's MSE loss is multiplier * mean((out - targets)^2) with one scalar multiplier,
    so each term is divided by its per-channel sigma inside `pde`, and the multiplier
    turns the mean into a sum over points and channels, halved. Each loss then equals the
    negative log-density of the matching Normal likelihood of build_model, up to a constant.
    """
    processes, channel_scale = build_processes(training.u_train, config, initial_values)
    sigma_u = config.data_sigmas(channel_scale)
    weekly = [STATE_NAMES.index(name) for name in config.weekly_states]
    dense = [i for i in range(len(STATE_NAMES)) if i not in weekly]
    if weekly and training.weekly_states != tuple(config.weekly_states):
        raise ValueError(
            f"the training set has weekly points of {training.weekly_states}, "
            f"the config asks for {config.weekly_states}"
        )

    def data_loss(t, u, channels):
        sigma = tf.constant(sigma_u[channels], tf.float32)
        return neuq.likelihoods.MSE(
            inputs=t, targets=u / sigma_u[channels], processes=[processes[0]],
            pde=lambda _, u_out: tf.gather(u_out, channels, axis=-1) / sigma,
            multiplier=u.size / 2,
        )

    losses = [data_loss(training.t_train, training.u_train[:, dense], dense)]
    if weekly:
        losses.append(data_loss(training.t_weekly, training.u_weekly, weekly))
    residual = residual_fn(training.N, config.scale, constants, config)
    sigma_f = config.pde_sigmas()
    sigma_f_tf = tf.constant(sigma_f, tf.float32)
    losses.append(
        neuq.likelihoods.MSE(
            inputs=training.t_f_train, targets=training.f_train, processes=processes,
            pde=lambda *args: residual(*args) / sigma_f_tf,
            multiplier=len(training.t_f_train) * len(sigma_f) / 2,
        )
    )
    model = neuq.models.Model(processes=processes, likelihoods=losses)
    return model, processes


def residual_fn(N, scale, constants=ODE_CONSTANTS, config=None):
    """The ODE residual as a function of (t, u, *functions).

    `functions` are the outputs of the function networks, in the order of
    `config.function_names()` (beta_H and beta_M when `config` is None).
    """
    names = ("beta_H", "beta_M") if config is None else config.function_names()

    def residual(t, u, *functions):
        return sird(t, u, N=N, scale=scale, constants=constants, **dict(zip(names, functions)))

    return residual


def initial_state_from(path, initial_values):
    """The weights saved by a PINN run (weights.npz), as the initial state of HMC.

    They must match `initial_values`, the HMC state of all-zero weights, tensor by tensor:
    the PINN has to have the same networks and inferred functions.
    """
    with np.load(path) as saved:
        arrays = [saved[f"arr_{i}"] for i in range(len(saved.files))]
    shapes = [tuple(int(d) for d in value.shape) for value in initial_values]
    if [a.shape for a in arrays] != shapes:
        raise ValueError(
            f"{path} has tensors of shapes {[a.shape for a in arrays]}, but this model's HMC "
            f"state has {shapes}: the PINN must have the same networks and inferred functions"
        )
    return [tf.constant(a, tf.float32) for a in arrays]


def make_hmc(config):
    """Adaptive HMC: with one shared step size ("simple"), or with a diagonal mass matrix
    and a dual-averaging step size ("windowed"), as config.hmc_adaptation says."""
    sampler = neuq.inferences.HMC if config.hmc_adaptation == "simple" else neuq.inferences.WindowedHMC
    return sampler(
        num_samples=config.num_samples,
        num_burnin=config.num_burnin,
        init_time_step=config.init_time_step,
        leapfrog_step=config.leapfrog_step,
        seed=config.seed,
    )


@neuq.utils.timer
def build_and_train(training, config, initial_values=INITIAL_VALUES, constants=ODE_CONSTANTS):
    """Builds the deterministic PINN and trains it with Adam.

    NeuraLUQ's deep ensemble (DEns) with one member trains the networks once. Returns the
    processes, the trained weights (as one "sample", in the layout of HMC samples), the
    model and the final loss.
    """
    # Graph-level seed: the random starting weights depend on `config.seed`.
    tf.set_random_seed(config.seed)
    model, processes = build_model(training, config, initial_values, constants)
    method = neuq.inferences.DEns(
        num_samples=1,
        num_iterations=config.num_iterations,
        optimizer=tf.train.AdamOptimizer(config.learning_rate),
    )
    model.compile(method)
    logger.info(
        f"PINN training: {config.num_iterations} Adam iterations (learning rate "
        f"{config.learning_rate:g}) on {len(training.t_train)} points. The loss is printed "
        "every 1000 iterations to stdout."
    )
    samples = model.run()
    loss = float(model.sess.run(method.params["optimizer"].loss_op))
    logger.info(f"PINN training finished; final loss {loss:.6g}")
    return processes, samples, model, loss


@neuq.utils.timer
def build_and_sample(training, config, initial_values=INITIAL_VALUES, constants=ODE_CONSTANTS):
    """Builds the model and draws posterior samples with HMC.

    Returns the processes, the samples, the model and whether each sample was accepted.
    """
    model, processes = build_model(training, config, initial_values, constants)
    if config.init_weights is not None:
        # compile hands these to the sampler as its starting state.
        model.global_processes._initial_values = initial_state_from(
            config.init_weights, model.global_processes.initial_values
        )
        logger.info(f"HMC starts at the weights of {config.init_weights}")
    logger.info("Model built; compiling HMC")
    model.compile(make_hmc(config))
    steps = config.num_burnin + config.num_samples
    logger.info(
        f"HMC sampling ({config.hmc_adaptation} adaptation): {steps} steps "
        f"({config.num_burnin} burn-in) x {config.leapfrog_step} "
        f"leapfrog steps on {len(training.t_train)} points. No progress is shown until it ends."
    )
    samples, accepted = model.run()
    acceptance_rate = float(np.mean(accepted))
    print("Acceptance rate: ", acceptance_rate)
    logger.info(f"HMC finished; acceptance rate {acceptance_rate:.3f}")
    return processes, samples, model, np.asarray(accepted)
