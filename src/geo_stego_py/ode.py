"""Residuals of the two-strain dengue ODE (host-mosquito model with secondary hosts).

Mirrors `compute_ode_rhs` in Two-Strains-Dengue-HMS-Model, which generated
synthetic_cols.csv (and the older solution.csv).
"""

from .config import ODE_CONSTANTS
from .neuraluq.config import tf


def ode_residuals(
    states, derivatives, beta_H, beta_M, N, scale=1.0, constants=ODE_CONSTANTS,
    theta=None, alpha_c=None, alpha_h=None,
):
    """The 13 residuals f1..f13, given the 12 states and their time derivatives.

    Plain arithmetic, so it works on TensorFlow tensors and on NumPy arrays alike.
    f13 is the conservation of the total host population N. `theta`, `alpha_c` and
    `alpha_h` are given when they are inferred; otherwise their fixed value in
    `constants` is used.
    """
    c = constants
    theta = c.theta if theta is None else theta
    alpha_c = c.alpha_c if alpha_c is None else alpha_c
    alpha_h = c.alpha_h if alpha_h is None else alpha_h
    M_s, M_I1, M_I2, S, I_1, I_2, R_s, S_m1, Y_m1_c, Y_m1_h, R_s_m1, z = states
    (M_s_t, M_I1_t, M_I2_t, S_t, I_1_t, I_2_t,
     R_s_t, S_m1_t, Y_m1_c_t, Y_m1_h_t, R_s_m1_t, z_t) = derivatives

    primary_host_population = c.Lambda_S / c.mu_H
    secondary_host_population = c.Lambda_S_m1 / c.mu_H
    # The states are divided by `scale`, so N_H has to be too: otherwise every bilinear
    # infection term below is `scale` times too small and the betas leave no trace in
    # the residual.
    N_H = (primary_host_population + secondary_host_population) / scale

    vector_to_host_force = beta_H * c.b / N_H
    host_to_vector_force = beta_M * c.b / N_H
    A_I1 = host_to_vector_force * I_1
    A_I2 = host_to_vector_force * I_2
    A_Y_m1_c = host_to_vector_force * Y_m1_c
    A_Y_m1_h = host_to_vector_force * Y_m1_h
    A_total = A_I1 + A_I2 + A_Y_m1_c + A_Y_m1_h
    B_M1 = vector_to_host_force * M_I1
    B_M2 = vector_to_host_force * M_I2
    reinfection_incidence = c.sigma * B_M2 * S_m1

    f1 = M_s_t - c.Lambda_M / scale + A_total * M_s + c.mu_M * M_s
    f2 = M_I1_t - A_I1 * M_s + c.mu_M * M_I1
    f3 = M_I2_t - (A_I2 + A_Y_m1_c + A_Y_m1_h) * M_s + c.mu_M * M_I2

    f4 = S_t - c.Lambda_S / scale + (B_M1 + B_M2) * S + c.mu_H * S
    f5 = I_1_t - B_M1 * S + (alpha_c + c.mu_H) * I_1
    f6 = I_2_t - B_M2 * S + (alpha_c + c.mu_H) * I_2
    f7 = R_s_t - alpha_c * (I_1 + I_2) + c.mu_H * R_s

    f8 = S_m1_t - c.Lambda_S_m1 / scale + reinfection_incidence + c.mu_H * S_m1
    f9 = Y_m1_c_t - (1.0 - theta) * reinfection_incidence + (alpha_c + c.mu_H) * Y_m1_c
    f10 = Y_m1_h_t - theta * reinfection_incidence + (alpha_h + c.mu_H) * Y_m1_h
    f11 = R_s_m1_t - alpha_c * Y_m1_c - alpha_h * Y_m1_h + c.mu_H * R_s_m1
    f12 = z_t - c.p * (I_1_t + I_2_t + Y_m1_c_t)

    # Total host population is conserved (Lambda_S + Lambda_S_m1 = mu_H * N).
    f13 = N - (S + I_1 + I_2 + R_s + S_m1 + Y_m1_c + Y_m1_h + R_s_m1)

    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13]


def sird(t, u, beta_H, beta_M, N=None, scale=1.0, constants=ODE_CONSTANTS, **inferred):
    """ODE residual as a tensor of 13 columns, with time derivatives taken by autodiff.

    This is the `pde` callable of the ODE likelihood: `u`, `beta_H`, `beta_M` and any
    inferred constants (`theta`, `alpha_c`, `alpha_h`, as keywords) are the outputs of the
    processes at `t`.
    """
    states = tf.split(u, 12, axis=-1)
    derivatives = [tf.gradients(state, t)[0] for state in states]
    residuals = ode_residuals(
        states, derivatives, beta_H, beta_M, N, scale, constants, **inferred
    )
    return tf.concat(residuals, axis=-1)
