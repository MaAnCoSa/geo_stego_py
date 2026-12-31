"""Fixed constants of the dengue ODE and settings of the B-PINN experiment."""

from dataclasses import dataclass

import numpy as np

# Columns of the data file (e.g. synthetic_cols.csv), in the order of the 12 outputs.
STATE_NAMES = (
    "M_s", "M_I1", "M_I2", "S", "I_1", "I_2",
    "R_s", "S_m1", "Y_m1_c", "Y_m1_h", "R_s_m1", "z",
)
# Host compartments; their sum is the conserved total host population N.
HOST_STATE_NAMES = ("S", "I_1", "I_2", "R_s", "S_m1", "Y_m1_c", "Y_m1_h", "R_s_m1")


@dataclass(frozen=True)
class ODEConstants:
    """Fixed constants: the parameters that generated synthetic_cols.csv.

    That file is the best sample of the stochastic search in Two-Strains-Dengue-HMS-Model
    (branch fix-duplicated-cases, parameters_20261210T061004.json), fitted to the registered
    2010 DF and DHF cases (data/unused/real_cols.csv).

    The older data/solution.csv was fitted to case counts that were each counted 9 times;
    its constants were Lambda_M=53157.259, Lambda_S=9.1999013, Lambda_S_m1=1.0130136,
    b=21.875, mu_M=0.38584903, alpha_c=0.83432462, alpha_h=0.76889649, sigma=0.841938,
    p=0.025965745, theta=0.112116 (reference betas 0.0403569 and 0.0189560).

    These are never tuned. `sigma` here is the ODE's reinfection constant, not a prior or
    likelihood sigma.
    """

    Lambda_M: float = 60064.543
    Lambda_S: float = 9.1847445
    Lambda_S_m1: float = 1.0281606
    b: float = 16.528529  # not identifiable: the ODE only contains beta * b / N_H
    mu_M: float = 0.43598647
    mu_H: float = 0.000273
    alpha_c: float = 1.7260950
    alpha_h: float = 1.6530903
    sigma: float = 0.94970564
    p: float = 0.022618685
    theta: float = 0.037768581


ODE_CONSTANTS = ODEConstants()

# beta_H(t) and beta_M(t) are always inferred. These ODE constants can be inferred too,
# instead of being fixed at their ODE_CONSTANTS value.
INFERABLE_CONSTANTS = ("theta", "alpha_c", "alpha_h")
# Inferred functions bounded in (0, 1), rather than only positive.
FRACTION_FUNCTIONS = ("theta",)

# Inferred functions: these are only the starting values of the HMC chain, and the
# anchors of the networks' outputs. alpha_c and alpha_h start at the literature value,
# not at the regressed ones, as in the six-function run of 2026-11-27.
INITIAL_VALUES = {
    "beta_H": 0.95, "beta_M": 0.01503,
    "theta": 0.05, "alpha_c": 1.1655, "alpha_h": 1.1655,
}

# The values that generated synthetic_cols.csv, used only as reference lines to judge the
# estimates, never by the sampler. The ODE only contains beta * b / N_H, so the betas are
# conditional on b=16.528529 (the data fixes beta_H*b=0.79771 and beta_M*b=0.67254).
REFERENCE_VALUES = {
    "beta_H": 0.048262761, "beta_M": 0.040689871,
    "theta": ODE_CONSTANTS.theta, "alpha_c": ODE_CONSTANTS.alpha_c, "alpha_h": ODE_CONSTANTS.alpha_h,
}


def output_files(function_names, method="hmc"):
    """Every file a run writes, given the names of its inferred functions and its method.

    Only HMC writes the convergence diagnostics: the PINN has a single "sample". Only the
    PINN writes its trained weights, which can start an HMC chain (`init_weights`).
    """
    return (
        "predictions.npz",
        "functions_summary.csv",
        *(f"{name}.png" for name in function_names),
        "R_0.png",
        "R_0c.png",
        "R_0h.png",
        "R_0_contributions.png",
        "comparison_grid.png",
        "z.png",
        "y_m1_h.png",
        "mse_by_sample.csv",
        "mse_by_sample.png",
        *(("chain_samples.csv", "diagnostics.csv", "traces.png", "densities.png") if method == "hmc"
          else ("weights.npz",)),
    )


TRAIN_SAMPLINGS = ("random", "first")
# "hmc": the B-PINN, sampled with HMC. "pinn": the deterministic PINN, trained with Adam to
# the minimum of the same negative log-posterior (the MAP estimate).
METHODS = ("hmc", "pinn")
# How HMC adapts during burn-in. "simple": one step size for every variable, raised or
# lowered by 1% after each step of the first 80% of the burn-in (the runs up to
# 2026-12-30). "windowed": a diagonal mass matrix and a dual-averaging step size, in
# Stan-like windows over the whole burn-in (neuraluq.inferences.WindowedHMC).
HMC_ADAPTATIONS = ("simple", "windowed")
# The windowed adaptation's slow windows start at 5% of the burn-in; with fewer steps
# than this they hold too few samples to estimate a variance, and the chain gets stuck.
MIN_WINDOWED_BURNIN = 100


@dataclass(frozen=True)
class ExperimentConfig:
    """Network, likelihood, HMC and post-processing settings of one run."""

    # States are divided by `scale` before training.
    scale: float = 1e5
    # neuraluq's Normal.log_prob sums log-likelihood over every single training point
    # (no batching/averaging), so the HMC step size and leapfrog count below (tuned for
    # ~200 points in the inverse_sird.py example this is based on) need a comparably
    # sized training set, not the full 224k-point ODE grid. Using all of it makes the
    # posterior far too sharp for this step size, and HMC rejects every proposal (0%
    # acceptance), so the chain never leaves its initial draw.
    n_train_points: int = 10000
    # "random": the training points are drawn from a random 80% of the rows, over the whole
    # time range (seeded by `split_seed`). "first": the first 80% of the rows, the split of runs
    # before 2026-12-20, which left the states unconstrained after t = 47.8.
    train_sampling: str = "random"

    layers_u: tuple = (1, 20, 20, 12)  # state network
    layers_functions: tuple = (1, 20, 1)  # beta_H(t), beta_M(t) (and constant_networks)
    # The networks see (t - input_shift) * input_scale: weeks 27 to 53 become -1 to 1.
    # The old t * 0.01 squeezed them into 0.27 to 0.53, so an epidemic curve needed
    # weights far outside the prior (input_shift=0, input_scale=0.01 reproduces it).
    input_shift: float = 40.0
    input_scale: float = 1 / 13

    # Prior sigmas of the network weights.
    prior_sigma_u: float = 0.5
    prior_sigma_functions: float = 1.0
    # Prior sigma of each inferred constant's unconstrained scalar (0 is its initial value):
    # with 1.0, alpha_c and alpha_h have a prior 90% range of about 0.30 to 3.1, and theta
    # of about 0.01 to 0.21.
    prior_sigma_constants: float = 1.0

    # Data likelihood: per-channel sigma = noise * the channel's training std.
    noise: float = 0.1
    # (state name, noise) pairs that replace `noise` for those states, e.g. for columns of
    # real, noisy data: (("z", 0.3), ("Y_m1_h", 0.3)) for combined_cols.csv.
    state_noise: tuple = ()
    # States of weekly real data, e.g. ("z", "Y_m1_h") for combined_cols.csv: their data
    # likelihood only uses the observed weekly points (data.weekly_points), not the
    # training points, which are mostly a linear interpolation between them. The default
    # () uses every training point for every state, as the runs up to 2026-12-24 did; with
    # 10,000 points that weights each real week about 385 times and let Y_m1_h follow the
    # week-to-week noise (job 2274398).
    weekly_states: tuple = ()
    # ODE likelihood sigma, the same for every equation except f10 (Y_m1_h), which is
    # tightened because its terms are far smaller than 0.02. This was tuned when theta was
    # also inferred (f10 is theta's most direct evidence); tightening every equation, or f9
    # as well, sent the constants to degenerate values.
    pde_sigma: float = 0.02
    pde_sigma_f10: float = 0.0005
    # (equation name, sigma) pairs that replace the sigmas above for those equations,
    # f1 to f13. In scaled units the z equation f12 is of order 1e-4, so 0.02 leaves z
    # free to follow its data; (("f12", 2e-4),) makes it follow p·(I_1 + I_2 + Y_m1_c).
    equation_sigma: tuple = ()

    method: str = "hmc"

    # Deterministic PINN (method="pinn"): Adam iterations and learning rate, as in the
    # Trainable setup of inverse_sird.py.
    num_iterations: int = 20000
    learning_rate: float = 1e-3

    # HMC. Change these to make the acceptance rate close to 0.6.
    hmc_adaptation: str = "simple"
    num_samples: int = 200
    num_burnin: int = 300
    init_time_step: float = 0.0001
    leapfrog_step: int = 50
    seed: int = 666
    # The weights.npz of a deterministic PINN run with the same networks, to start the HMC
    # chain at the PINN's minimum instead of at all-zero weights. From zero weights, chain 2
    # of job 2304137 (windowed) never left the start and froze there.
    init_weights: str | None = None
    # Seed of the random split; None uses `seed`, as runs before 2026-12-29 did. Chains
    # compared with R-hat must sample the same posterior, so they share the split seed
    # and differ only in `seed`.
    split_seed: int | None = None

    # ODE constants to infer (any of INFERABLE_CONSTANTS). The others stay fixed at their
    # ODE_CONSTANTS value. Each is one scalar, unless `constant_networks` is True: then each
    # is a network of time like the betas, as in the runs before 2026-12-29.
    inferred_constants: tuple = ()
    constant_networks: bool = False

    # Post-processing. The functions are smooth, so a thinned time grid is enough for
    # them. Chunk sizes bound the peak memory of predictions (see predict_in_chunks):
    # `sample_chunk_size` HMC samples at a time, each over `state_chunk_size` time points
    # (or `residual_chunk_size` for the ODE residual).
    sample_chunk_size: int = 200
    function_stride: int = 100
    state_chunk_size: int = 20000
    residual_chunk_size: int = 2000

    def __post_init__(self):
        if self.train_sampling not in TRAIN_SAMPLINGS:
            raise ValueError(
                f"train_sampling must be one of {TRAIN_SAMPLINGS}, got {self.train_sampling!r}"
            )
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.hmc_adaptation not in HMC_ADAPTATIONS:
            raise ValueError(
                f"hmc_adaptation must be one of {HMC_ADAPTATIONS}, got {self.hmc_adaptation!r}"
            )
        if (self.method == "hmc" and self.hmc_adaptation == "windowed"
                and self.num_burnin < MIN_WINDOWED_BURNIN):
            raise ValueError(
                f"hmc_adaptation='windowed' needs num_burnin >= {MIN_WINDOWED_BURNIN}, "
                f"got {self.num_burnin}"
            )
        if self.leapfrog_step < 1:
            raise ValueError(f"leapfrog_step must be at least 1, got {self.leapfrog_step}")
        if self.init_weights is not None and self.method != "hmc":
            raise ValueError("init_weights starts an HMC chain; it needs method='hmc'")
        unknown_states = [name for name, _ in self.state_noise if name not in STATE_NAMES]
        if unknown_states:
            raise ValueError(f"state_noise names must be states, got {unknown_states}")
        unknown_weekly = [name for name in self.weekly_states if name not in STATE_NAMES]
        if unknown_weekly or len(set(self.weekly_states)) != len(self.weekly_states):
            raise ValueError(
                f"weekly_states must be distinct state names, got {self.weekly_states}"
            )
        equations = [f"f{i}" for i in range(1, 14)]
        unknown_equations = [name for name, _ in self.equation_sigma if name not in equations]
        if unknown_equations:
            raise ValueError(f"equation_sigma names must be f1 to f13, got {unknown_equations}")
        names = tuple(self.inferred_constants)
        unknown = [name for name in names if name not in INFERABLE_CONSTANTS]
        if unknown or len(set(names)) != len(names):
            raise ValueError(
                f"inferred_constants must be distinct names from {INFERABLE_CONSTANTS}, "
                f"got {names}"
            )

    def training_split_seed(self):
        """The seed of the random split: `split_seed`, or `seed` when it is None."""
        return self.seed if self.split_seed is None else self.split_seed

    def function_names(self):
        """All inferred functions, in the order of their networks: the betas first."""
        return ("beta_H", "beta_M") + tuple(
            name for name in INFERABLE_CONSTANTS if name in self.inferred_constants
        )

    def data_sigmas(self, channel_scale):
        """Likelihood sigma of each of the 12 states: its noise times its training std."""
        noise = np.full(len(STATE_NAMES), self.noise)
        for name, value in self.state_noise:
            noise[STATE_NAMES.index(name)] = value
        return (noise * channel_scale).astype(np.float32)

    def pde_sigmas(self):
        """Likelihood sigma of each of the 13 ODE residuals."""
        sigma_f = np.full(13, self.pde_sigma, dtype=np.float32)
        sigma_f[9] = self.pde_sigma_f10
        for name, value in self.equation_sigma:
            sigma_f[int(name[1:]) - 1] = value
        return sigma_f
