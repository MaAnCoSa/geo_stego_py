"""Fixed constants of the dengue ODE and settings of the B-PINN experiment."""

from dataclasses import dataclass

import numpy as np

# Columns of solution.csv, in the order of the state network's 12 outputs.
STATE_NAMES = (
    "M_s", "M_I1", "M_I2", "S", "I_1", "I_2",
    "R_s", "S_m1", "Y_m1_c", "Y_m1_h", "R_s_m1", "z",
)
# Host compartments; their sum is the conserved total host population N.
HOST_STATE_NAMES = ("S", "I_1", "I_2", "R_s", "S_m1", "Y_m1_c", "Y_m1_h", "R_s_m1")


@dataclass(frozen=True)
class ODEConstants:
    """Fixed constants. Regressed from solution.csv, equation by equation; integrating the
    ODE with these reproduces all 12 states to ~1e-8 relative error. The previous literature
    values did not generate this data (~100% error): Lambda_M=60910.15, Lambda_S=76.89246,
    Lambda_S_m1=1.13762149148, mu_M=0.5075, mu_H=0.000273937, alpha_c=alpha_h=1.1655,
    sigma=2.5, p=0.025.

    These are never tuned. `sigma` here is the ODE's reinfection constant, not a prior or
    likelihood sigma.
    """

    Lambda_M: float = 53157.259
    Lambda_S: float = 9.1999013
    Lambda_S_m1: float = 1.0130136
    b: float = 21.875  # not identifiable: the ODE only contains beta * b / N_H
    mu_M: float = 0.38584903
    mu_H: float = 0.000273
    alpha_c: float = 0.83432462
    alpha_h: float = 0.76889649
    sigma: float = 0.841938
    p: float = 0.025965745
    theta: float = 0.112116


ODE_CONSTANTS = ODEConstants()

# beta_H(t) and beta_M(t) are always inferred. These ODE constants can be inferred too,
# each as a function of time, instead of being fixed at their ODE_CONSTANTS value.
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

# Values regressed from solution.csv, used only as reference lines to judge the estimates,
# never by the sampler. The ODE only contains beta * b / N_H, so the betas are conditional
# on b=21.875 (the data fixes beta_H*b=0.88281 and beta_M*b=0.41466).
REFERENCE_VALUES = {
    "beta_H": 0.0403569, "beta_M": 0.0189560,
    "theta": ODE_CONSTANTS.theta, "alpha_c": ODE_CONSTANTS.alpha_c, "alpha_h": ODE_CONSTANTS.alpha_h,
}


def output_files(function_names):
    """Every file a run writes, given the names of its inferred functions."""
    return (
        "predictions.npz",
        "functions_summary.csv",
        *(f"{name}.png" for name in function_names),
        "comparison_grid.png",
        "infected_sum.png",
        "M_s_test.png",
        "mse_by_sample.csv",
        "mse_by_sample.png",
    )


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

    layers_u: tuple = (1, 20, 20, 12)  # state network
    layers_functions: tuple = (1, 20, 1)  # beta_H(t) and beta_M(t)
    input_scale: float = 0.01

    # Prior sigmas of the network weights.
    prior_sigma_u: float = 0.5
    prior_sigma_functions: float = 1.0

    # Data likelihood: per-channel sigma = noise * the channel's training std.
    noise: float = 0.1
    # ODE likelihood sigma, the same for every equation except f10 (Y_m1_h), which is
    # tightened because its terms are far smaller than 0.02. This was tuned when theta was
    # also inferred (f10 is theta's most direct evidence); tightening every equation, or f9
    # as well, sent the constants to degenerate values.
    pde_sigma: float = 0.02
    pde_sigma_f10: float = 0.0005

    # HMC. Change these to make the acceptance rate close to 0.6.
    num_samples: int = 200
    num_burnin: int = 300
    init_time_step: float = 0.0001
    leapfrog_step: int = 50
    seed: int = 666

    # ODE constants to infer as functions of time, like the betas (any of
    # INFERABLE_CONSTANTS). The others stay fixed at their ODE_CONSTANTS value.
    inferred_constants: tuple = ()

    # Post-processing. The functions are smooth, so a thinned time grid is enough for
    # them. Chunk sizes bound the peak memory of predictions (see predict_in_chunks).
    function_stride: int = 100
    state_chunk_size: int = 20000
    residual_chunk_size: int = 2000

    def __post_init__(self):
        names = tuple(self.inferred_constants)
        unknown = [name for name in names if name not in INFERABLE_CONSTANTS]
        if unknown or len(set(names)) != len(names):
            raise ValueError(
                f"inferred_constants must be distinct names from {INFERABLE_CONSTANTS}, "
                f"got {names}"
            )

    def function_names(self):
        """All inferred functions, in the order of their networks: the betas first."""
        return ("beta_H", "beta_M") + tuple(
            name for name in INFERABLE_CONSTANTS if name in self.inferred_constants
        )

    def pde_sigmas(self):
        """Likelihood sigma of each of the 13 ODE residuals."""
        sigma_f = np.full(13, self.pde_sigma, dtype=np.float32)
        sigma_f[9] = self.pde_sigma_f10
        return sigma_f
