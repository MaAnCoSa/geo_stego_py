"""Basic reproduction number R_0 of the two-strain dengue model (next-generation operator,
Feng 1997). The LaTeX is in data/unused/r_0_equation.txt.

The populations are those of the disease-free equilibrium: N_M = Lambda_M / mu_M,
N_S = Lambda_S / mu_H, N_S_m1 = Lambda_S_m1 / mu_H and N_H = N_S + N_S_m1, the same N_H
as in the ODE's forces of infection. With beta_H(t), beta_M(t) (and theta, alpha_c,
alpha_h when inferred) as functions of time, R_0 is a function of time too.
"""

import numpy as np

from .config import ODE_CONSTANTS, INFERABLE_CONSTANTS


def basic_reproduction_number(
    beta_H, beta_M, constants=ODE_CONSTANTS, theta=None, alpha_c=None, alpha_h=None,
):
    """(R_0c, R_0h, R_0): the classic and hemorrhagic parts, and R_0 = sqrt(R_0c² + R_0h²).

    Elementwise, so the arguments may be NumPy arrays of any matching shape. `theta`,
    `alpha_c` and `alpha_h` default to their fixed value in `constants`.
    """
    c = constants
    theta = c.theta if theta is None else theta
    alpha_c = c.alpha_c if alpha_c is None else alpha_c
    alpha_h = c.alpha_h if alpha_h is None else alpha_h
    N_M = c.Lambda_M / c.mu_M
    N_S = c.Lambda_S / c.mu_H
    N_S_m1 = c.Lambda_S_m1 / c.mu_H
    N_H = N_S + N_S_m1

    # New mosquito infections caused by one infected host, and new host infections
    # (classic, then hemorrhagic) caused by one infected mosquito.
    host_to_vector = beta_M * c.b * N_M / (c.mu_M * N_H)
    vector_to_classic = (
        beta_H * c.b * (N_S + (1.0 - theta) * c.sigma * N_S_m1) / ((alpha_c + c.mu_H) * N_H)
    )
    vector_to_hemorrhagic = beta_H * c.b * theta * c.sigma * N_S_m1 / ((alpha_h + c.mu_H) * N_H)

    R_0c = np.sqrt(host_to_vector * vector_to_classic)
    R_0h = np.sqrt(host_to_vector * vector_to_hemorrhagic)
    return R_0c, R_0h, np.sqrt(R_0c ** 2 + R_0h ** 2)


def r_zero_functions(function_preds, constants=ODE_CONSTANTS):
    """R_0c, R_0h and R_0 for every sample and time of the inferred functions.

    `function_preds` maps each function name to its prediction (e.g. samples x times x 1);
    constants that aren't in it keep their fixed value.
    """
    inferred = {name: function_preds[name] for name in INFERABLE_CONSTANTS if name in function_preds}
    R_0c, R_0h, R_0 = basic_reproduction_number(
        function_preds["beta_H"], function_preds["beta_M"], constants, **inferred
    )
    return {"R_0c": R_0c, "R_0h": R_0h, "R_0": R_0}
