"""The Bayesian PINN: processes, likelihoods and the HMC sampler."""

import numpy as np

from . import neuraluq as neuq
from .config import FRACTION_FUNCTIONS, INITIAL_VALUES, ODE_CONSTANTS, STATE_NAMES
from .logs import logger
from .neuraluq import variables as neuq_vars
from .neuraluq.config import tf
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


def build_processes(u_train, config, initial_values=INITIAL_VALUES):
    """The state network u(t) and one network per inferred function.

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
        prior=neuq_vars.fnn.Samplable(layers=layers_u, mean=0, sigma=config.prior_sigma_u),
    )
    layers_functions = list(config.layers_functions)
    function_processes = [
        neuq.process.Process(
            surrogate=neuq.surrogates.FNN(
                layers=layers_functions,
                input_transform=input_scaling,
                output_transform=(
                    anchored_sigmoid(initial_values[name]) if name in FRACTION_FUNCTIONS
                    else anchored_softplus(initial_values[name])
                ),
            ),
            prior=neuq_vars.fnn.Samplable(
                layers=layers_functions, mean=0, sigma=config.prior_sigma_functions
            ),
        )
        for name in config.function_names()
    ]
    return [process_u] + function_processes, channel_scale


def build_model(training, config, initial_values=INITIAL_VALUES, constants=ODE_CONSTANTS):
    """The model: priors on the networks, a data likelihood and an ODE likelihood."""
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


def residual_fn(N, scale, constants=ODE_CONSTANTS, config=None):
    """The ODE residual as a function of (t, u, *functions).

    `functions` are the outputs of the function networks, in the order of
    `config.function_names()` (beta_H and beta_M when `config` is None).
    """
    names = ("beta_H", "beta_M") if config is None else config.function_names()

    def residual(t, u, *functions):
        return sird(t, u, N=N, scale=scale, constants=constants, **dict(zip(names, functions)))

    return residual


def make_hmc(config):
    """Adaptive HMC with one shared step size."""
    return neuq.inferences.HMC(
        num_samples=config.num_samples,
        num_burnin=config.num_burnin,
        init_time_step=config.init_time_step,
        leapfrog_step=config.leapfrog_step,
        seed=config.seed,
    )


@neuq.utils.timer
def build_and_sample(training, config, initial_values=INITIAL_VALUES, constants=ODE_CONSTANTS):
    """Builds the model and draws posterior samples with HMC.

    Returns the processes, the samples, the model and the acceptance rate.
    """
    model, processes = build_model(training, config, initial_values, constants)
    logger.info("Model built; compiling HMC")
    model.compile(make_hmc(config))
    steps = config.num_burnin + config.num_samples
    logger.info(
        f"HMC sampling: {steps} steps ({config.num_burnin} burn-in) x {config.leapfrog_step} "
        f"leapfrog steps on {len(training.t_train)} points. No progress is shown until it ends."
    )
    samples, results = model.run()
    acceptance_rate = float(np.mean(results))
    print("Acceptance rate: ", acceptance_rate)
    logger.info(f"HMC finished; acceptance rate {acceptance_rate:.3f}")
    return processes, samples, model, acceptance_rate
