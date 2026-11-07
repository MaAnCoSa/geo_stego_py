"""NeuralUQ for COVID19 inverse problem"""

import neuraluq as neuq
import neuraluq.variables as neuq_vars
from neuraluq.config import tf

import pandas as pd
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt


# Fixed constants. Regressed from solution.csv, equation by equation; integrating the
# ODE with these reproduces all 12 states to ~1e-8 relative error. The previous literature
# values did not generate this data (~100% error): Lambda_M=60910.15, Lambda_S=76.89246,
# Lambda_S_m1=1.13762149148, mu_M=0.5075, mu_H=0.000273937, alpha_c=alpha_h=1.1655,
# sigma=2.5, p=0.025.
Lambda_M = 53157.259
Lambda_S = 9.1999013
Lambda_S_m1 = 1.0130136
b = 21.875
mu_M = 0.38584903
mu_H = 0.000273
alpha_c = 0.83432462
alpha_h = 0.76889649
sigma = 0.841938
p = 0.025965745

# Inferred constants: these are only the starting values of the HMC chain.
beta_M = 0.01503
beta_H = 0.95
theta = 0.05

# Values regressed from solution.csv, used only as reference lines to judge the estimates,
# never by the sampler. The ODE only contains beta * b / N_H, so the betas are conditional
# on b=21.875 (the data fixes beta_H*b=0.88281 and beta_M*b=0.41466).
reference_values = {"beta_H": 0.0403569, "beta_M": 0.0189560, "theta": 0.112116}


# peak_df_cases = 550.0

# M_s0 = 120000.0
# M_10 = 10.0
# M_20 = 10.0
# I_10 = 120.0
# I_20 = 40.0
# S_0 = 278931.0
# S_m1_0 = 4152.0
# Y_m1_c0 = 0.0
# Y_m1_h0 = 1.0
# R_s0 = 0.0
# R_s_m1_0 = 0.0
# Rec_0 = 0.0
# z0 = 4.00

# N_S = 280694.0
# N_S_m1 = 4153.0
# N_M = 120020
# t0 = 25.0
# T = 53.0
# grid_size = 280000
# h = 0.00018928571428571428
# r_01 = 0.0
# r_02 = 0.0
# r_zero = 0.0


def load_data(): 
    #data = sio.loadmat("../../data/COVID19_Italy_train.mat")
    data = pd.read_csv("../../data/solution.csv")
    # TODO: Poner la poblacion total n
    n = data[["S", "I_1", "I_2", "R_s", "S_m1", "Y_m1_c", "Y_m1_h", "R_s_m1"]].iloc[0].sum()
    t = data["time_grid"].to_numpy().reshape([-1,1])
    M_s = data["M_s"].to_numpy().reshape([-1,1])
    M_I1 = data["M_I1"].to_numpy().reshape([-1,1])
    M_I2 = data["M_I2"].to_numpy().reshape([-1,1])
    S = data["S"].to_numpy().reshape([-1,1])
    I_1 = data["I_1"].to_numpy().reshape([-1,1])
    I_2 = data["I_2"].to_numpy().reshape([-1,1])
    R_s = data["R_s"].to_numpy().reshape([-1,1])
    S_m1 = data["S_m1"].to_numpy().reshape([-1,1])
    Y_m1_c = data["Y_m1_c"].to_numpy().reshape([-1,1])
    Y_m1_h = data["Y_m1_h"].to_numpy().reshape([-1,1])
    R_s_m1 = data["R_s_m1"].to_numpy().reshape([-1,1])
    z = data["z"].to_numpy().reshape([-1,1])


    #I, D, R = data["infectious"], data["death"], data["recovered"]
    #I, D, R = I.reshape([-1, 1]), D.reshape([-1, 1]), R.reshape([-1, 1])
    #t = np.arange(len(I)).astype(np.float32).reshape([-1, 1])
    # only consider the first 200 days, i.e. the first outbusrt of COVID-19
    #return n, t[:200], I[:200], R[:200], D[:200]

    return n, t, M_s, M_I1, M_I2, S, I_1, I_2, R_s, S_m1, Y_m1_c, Y_m1_h, R_s_m1, z


def sird(t, u, beta_H, beta_M, theta, N=None, scale=1.0):
    #I, R, D = tf.split(u, 3, axis=-1)
    M_s, M_I1, M_I2, S, I_1, I_2, R_s, S_m1, Y_m1_c, Y_m1_h, R_s_m1, z = tf.split(u, 12, axis=-1)
    
    #S = N - I - R - D
    # I_t = tf.gradients(I, t)[0]
    # R_t = tf.gradients(R, t)[0]
    # D_t = tf.gradients(D, t)[0]

    M_s_t = tf.gradients(M_s, t)[0]
    M_I1_t = tf.gradients(M_I1, t)[0]
    M_I2_t = tf.gradients(M_I2, t)[0]

    S_t = tf.gradients(S, t)[0]
    I_1_t = tf.gradients(I_1, t)[0]
    I_2_t = tf.gradients(I_2, t)[0]
    R_s_t = tf.gradients(R_s, t)[0]

    S_m1_t = tf.gradients(S_m1, t)[0]
    Y_m1_c_t = tf.gradients(Y_m1_c, t)[0]
    Y_m1_h_t = tf.gradients(Y_m1_h, t)[0]
    R_s_m1_t = tf.gradients(R_s_m1, t)[0]
    z_t = tf.gradients(z, t)[0]

    # f1 = I_t - beta * I * S / N + gamma * I + nu * I
    # f2 = R_t - gamma * I
    # f3 = D_t - nu * I


    primary_host_population = Lambda_S / mu_H
    secondary_host_population = Lambda_S_m1 / mu_H
    # The states are divided by `scale`, so N_H has to be too: otherwise every bilinear
    # infection term below is `scale` times too small and the betas leave no trace in
    # the residual.
    N_H = (primary_host_population + secondary_host_population) / scale

    vector_to_host_force = beta_H * b / N_H
    host_to_vector_force = beta_M * b / N_H
    A_I1 = host_to_vector_force * I_1
    A_I2 = host_to_vector_force * I_2
    A_Y_m1_c = host_to_vector_force * Y_m1_c
    A_Y_m1_h = host_to_vector_force * Y_m1_h
    A_total = A_I1 + A_I2 + A_Y_m1_c + A_Y_m1_h
    B_M1 = vector_to_host_force * M_I1
    B_M2 = vector_to_host_force * M_I2
    reinfection_incidence = sigma * B_M2 * S_m1

    f1 = M_s_t - Lambda_M / scale + A_total * M_s + mu_M * M_s
    f2 = M_I1_t - A_I1 * M_s + mu_M * M_I1
    f3 = M_I2_t - (A_I2 + A_Y_m1_c + A_Y_m1_h) * M_s + mu_M * M_I2

    f4 = S_t - Lambda_S / scale + (B_M1 + B_M2) * S + mu_H * S
    f5 = I_1_t - B_M1 * S + (alpha_c + mu_H) * I_1
    f6 = I_2_t - B_M2 * S + (alpha_c + mu_H) * I_2
    f7 = R_s_t - alpha_c * (I_1 + I_2 ) + mu_H * R_s

    f8 = S_m1_t - Lambda_S_m1 / scale + reinfection_incidence + mu_H * S_m1
    f9 = Y_m1_c_t - (1.0 - theta) * reinfection_incidence + (alpha_c + mu_H) * Y_m1_c
    f10 = Y_m1_h_t - theta * reinfection_incidence + (alpha_h + mu_H) * Y_m1_h
    f11 = R_s_m1_t - alpha_c * Y_m1_c - alpha_h * Y_m1_h + mu_H * R_s_m1
    f12 = z_t - p * (I_1_t + I_2_t + Y_m1_c_t)

    # Total host population is conserved (Lambda_S + Lambda_S_m1 = mu_H * N).
    f13 = N - (S + I_1 + I_2 + R_s + S_m1 + Y_m1_c + Y_m1_h + R_s_m1)

    return tf.concat([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13], axis=-1)


def scaling(inputs, a=1, b=0):
    """Applies linear transformation, i.e. a*inputs + b."""
    return a * inputs + b


@neuq.utils.timer
def Samplable(t_u_train, u_train, t_f_train, f_train, noise, N, layers_u, layers_bgn, scale=1.0):
    # build processes
    input_scaling = lambda inputs: scaling(inputs, a=0.01)
    # `u_train`'s 12 columns differ by ~4 orders of magnitude (e.g. M_s vs. Y_m1_h).
    # With plain softplus, every column starts at softplus(0)=0.69 regardless of its
    # true scale, so the loss is dominated by the few large-magnitude columns and the
    # small ones never get a usable gradient. Rescale softplus's output per-column by
    # its own training std, so each channel starts near its own natural magnitude.
    channel_scale = np.maximum(np.std(u_train, axis=0), 1e-6).astype(np.float32)
    channel_scale_tf = tf.constant(channel_scale, tf.float32)
    scaled_softplus = lambda x: tf.math.softplus(x) * channel_scale_tf
    process_u = neuq.process.Process(
        surrogate=neuq.surrogates.FNN(
            layers=layers_u,
            input_transform=input_scaling,
            output_transform=scaled_softplus,  # to enforce positivity, per-channel scaled
        ),
        prior=neuq_vars.fnn.Samplable(layers=layers_u, mean=0, sigma=0.5),
    )
    # beta_H(t), beta_M(t) and theta(t) are each a small FNN of time, as in inverse_sird.py.
    # Plain softplus would start all three at softplus(0)=0.69, so anchor each output at its
    # value at the top of this file (the networks' weights start at zero).
    softplus_0 = np.log(2.0)
    theta_logit = np.log(theta / (1.0 - theta))
    process_beta_H = neuq.process.Process(
        surrogate=neuq.surrogates.FNN(
            layers=layers_bgn,
            input_transform=input_scaling,
            output_transform=lambda x: beta_H * tf.math.softplus(x) / softplus_0,  # to enforce positivity
        ),
        prior=neuq_vars.fnn.Samplable(layers=layers_bgn, mean=0, sigma=1),
    )
    process_beta_M = neuq.process.Process(
        surrogate=neuq.surrogates.FNN(
            layers=layers_bgn,
            input_transform=input_scaling,
            output_transform=lambda x: beta_M * tf.math.softplus(x) / softplus_0,  # to enforce positivity
        ),
        prior=neuq_vars.fnn.Samplable(layers=layers_bgn, mean=0, sigma=1),
    )
    process_theta = neuq.process.Process(
        surrogate=neuq.surrogates.FNN(
            layers=layers_bgn,
            input_transform=input_scaling,
            output_transform=lambda x: tf.math.sigmoid(theta_logit + x),  # theta is in (0, 1)
        ),
        prior=neuq_vars.fnn.Samplable(layers=layers_bgn, mean=0, sigma=1),
    )
    # process_gamma = neuq.process.Process(
    #     surrogate=neuq.surrogates.FNN(
    #         layers=layers_gamma,
    #         input_transform=input_scaling,
    #         output_transform=tf.math.softplus,  # to enforce positivity
    #     ),
    #     prior=neuq_vars.fnn.Samplable(layers=layers_gamma, mean=0, sigma=1),
    # )
    # process_nu = neuq.process.Process(
    #     surrogate=neuq.surrogates.FNN(
    #         layers=layers_nu,
    #         input_transform=input_scaling,
    #         output_transform=tf.math.softplus,  # to enforce positivity
    #     ),
    #     prior=neuq_vars.fnn.Samplable(layers=layers_nu, mean=0, sigma=1),
    # )
    # build likelihood
    # Now that scaled_softplus starts each channel near its own scale (not a shared
    # ~0.69 regardless of column), a per-channel sigma tied to the channel's own std
    # no longer explodes at initialization, and preserves the information needed to
    # fit the small-magnitude columns instead of being dominated by the large ones.
    sigma_u = (noise * channel_scale).astype(np.float32)
    likelihood_u = neuq.likelihoods.Normal(
        inputs=t_u_train, targets=u_train, processes=[process_u], sigma=sigma_u,
    )
    # theta's most direct evidence is f10 (Y_m1_h), whose terms are far smaller than 0.02,
    # so at the shared noise level that equation says almost nothing about theta. Tighten
    # f10 only: tightening every equation, or f9 as well, sends the constants to degenerate
    # values (beta_H ~ 1e-23, or theta ~ 0.999).
    sigma_f = np.full(13, 0.02, dtype=np.float32)
    sigma_f[9] = 0.0005
    likelihood_f = neuq.likelihoods.Normal(
        inputs=t_f_train,
        targets=f_train,
        processes=[process_u, process_beta_H, process_beta_M, process_theta],
        pde=lambda *args: sird(*args, N=N, scale=scale),
        sigma=sigma_f,
    )

    # build model
    model = neuq.models.Model(
        processes=[process_u, process_beta_H, process_beta_M, process_theta],
        likelihoods=[likelihood_u, likelihood_f],
    )
    # assign and compile method
    # Change the parameters to make the acceptance rate close to 0.6.
    method = neuq.inferences.HMC(
        num_samples=200,
        num_burnin=300,
        init_time_step=0.0001,
        leapfrog_step=50,
        seed=666,
    )
    model.compile(method)
    # obtain posterior samples
    samples, results = model.run()
    print("Acceptance rate: ", np.mean(results))

    processes = [process_u, process_beta_H, process_beta_M, process_theta]
    return processes, samples, model


# @neuq.utils.timer
# def Trainable(t_u_train, u_train, t_f_train, f_train, noise, N, layers_u, layers_bgn):
#     layers_beta = layers_gamma = layers_nu = layers_bgn
#     # build processes
#     input_scaling = lambda inputs: scaling(inputs, a=0.01)
#     process_u = neuq.process.Process(
#         surrogate=neuq.surrogates.FNN(
#             layers=layers_u,
#             input_transform=input_scaling,
#             output_transform=tf.math.softplus,  # to enforce positivity
#         ),
#         posterior=neuq_vars.fnn.Trainable(layers=layers_u),
#     )
#     process_beta = neuq.process.Process(
#         surrogate=neuq.surrogates.FNN(
#             layers=layers_beta,
#             input_transform=input_scaling,
#             output_transform=tf.math.softplus,  # to enforce positivity
#         ),
#         posterior=neuq_vars.fnn.Trainable(layers=layers_beta),
#     )
#     process_gamma = neuq.process.Process(
#         surrogate=neuq.surrogates.FNN(
#             layers=layers_gamma,
#             input_transform=input_scaling,
#             output_transform=tf.math.softplus,  # to enforce positivity
#         ),
#         posterior=neuq_vars.fnn.Trainable(layers=layers_gamma),
#     )
#     process_nu = neuq.process.Process(
#         surrogate=neuq.surrogates.FNN(
#             layers=layers_nu,
#             input_transform=input_scaling,
#             output_transform=tf.math.softplus,  # to enforce positivity
#         ),
#         posterior=neuq_vars.fnn.Trainable(layers=layers_nu),
#     )
#     # build losses
#     loss_u = neuq.likelihoods.MSE(
#         inputs=t_u_train, targets=u_train, processes=[process_u], multiplier=1.0,
#     )
#     loss_f = neuq.likelihoods.MSE(
#         inputs=t_f_train,
#         targets=f_train,
#         processes=[process_u, process_beta, process_gamma, process_nu],
#         pde=lambda *args: sird(*args, N=N),
#         multiplier=1.0,
#     )
#     # build model
#     model = neuq.models.Model(
#         processes=[process_u, process_beta, process_gamma, process_nu],
#         likelihoods=[loss_u, loss_f],
#     )
#     # assign and compile method
#     method = neuq.inferences.DEns(
#         num_samples=20, num_iterations=20000, optimizer=tf.train.AdamOptimizer(1e-3),
#     )
#     model.compile(method)
#     # obtain posterior samples
#     samples = model.run()

#     processes = [process_u, process_beta, process_gamma, process_nu]
#     return processes, samples, model


if __name__ == "__main__":
    ################## Load data and specify some hyperparameters ####################
    n, t, M_s, M_I1, M_I2, S, I_1, I_2, R_s, S_m1, Y_m1_c, Y_m1_h, R_s_m1, z = load_data()
    # use the first 160 days' data to train

    # TODO: Samplear para train random

    train_idx = int(len(t) - (len(t) / 5))
    print(train_idx)

    # neuraluq's Normal.log_prob sums log-likelihood over every single training
    # point (no batching/averaging), so the HMC step size and leapfrog count below
    # (tuned for ~200 points in the inverse_sird.py example this is based on) need
    # a comparably sized training set, not the full 224k-point ODE grid. Using all
    # of it makes the posterior far too sharp for this step size, and HMC rejects
    # every proposal (0% acceptance), so the chain never leaves its initial draw.
    n_train_points = 10000
    train_stride = max(1, train_idx // n_train_points)

    t_train = t[:train_idx:train_stride]
    M_s_train = M_s[:train_idx:train_stride]
    M_I1_train = M_I1[:train_idx:train_stride]
    M_I2_train = M_I2[:train_idx:train_stride]
    S_train = S[:train_idx:train_stride]
    I_1_train = I_1[:train_idx:train_stride]
    I_2_train = I_2[:train_idx:train_stride]
    R_s_train = R_s[:train_idx:train_stride]
    S_m1_train = S_m1[:train_idx:train_stride]
    Y_m1_c_train = Y_m1_c[:train_idx:train_stride]
    Y_m1_h_train = Y_m1_h[:train_idx:train_stride]
    R_s_m1_train = R_s_m1[:train_idx:train_stride]
    z_train = z[:train_idx:train_stride]

    t_f_train, f_train = t_train.copy(), np.zeros_like(t_train)

    t_test = t
    M_s_test = M_s
    M_I1_test = M_I1
    M_I2_test = M_I2
    S_test = S
    I_1_test = I_1
    I_2_test = I_2
    R_s_test = R_s
    S_m1_test = S_m1
    Y_m1_c_test = Y_m1_c
    Y_m1_h_test = Y_m1_h
    R_s_m1_test = R_s_m1
    z_test = z

    # re-scaling
    scale = 1e5
    N = (n / scale).astype(np.float32)
    #I_train, R_train, D_train = I_train / scale, R_train / scale, D_train / scale
    
    M_s_train = M_s_train / scale
    M_I1_train = M_I1_train / scale
    M_I2_train = M_I2_train / scale
    S_train = S_train / scale
    I_1_train = I_1_train / scale
    I_2_train = I_2_train / scale
    R_s_train = R_s_train / scale
    S_m1_train = S_m1_train / scale
    Y_m1_c_train = Y_m1_c_train / scale
    Y_m1_h_train = Y_m1_h_train / scale
    R_s_m1_train = R_s_m1_train / scale
    z_train = z_train / scale
    
    # t_train, I_train, R_train, D_train = t_train[::4], I_train[::4], R_train[::4], D_train[::4]
    u_train = np.concatenate([M_s_train, M_I1_train, M_I2_train, S_train, I_1_train, I_2_train, R_s_train, S_m1_train, Y_m1_c_train, Y_m1_h_train, R_s_m1_train, z_train], axis=-1)

    layers_u = [1, 20, 20, 12]  # layers for SIRD
    layers_bgn = [1, 20, 1]  # layers for beta_H, beta_M and theta
    noise = 0.1

    ############################### Choose framework #################################
    processes, samples, model = Samplable(
        t_train, u_train, t_f_train, f_train, noise, N, layers_u, layers_bgn, scale,
    )
    # processes, samples, model = Trainable(
    #     t_train, u_train, t_f_train, f_train, noise, N, layers_u, layers_bgn,
    # )

    ################################# Predictions ####################################
    #u_pred, beta_pred, gamma_pred, nu_pred = model.predict(
    # model.predict returns a list with one array per entry in `processes`. The three
    # functions are smooth, so a thinned time grid is enough and saves a lot of memory.
    u_pred = model.predict(t_test, samples, processes[:1], pde_fn=None)[0]
    t_functions = t_test[::100]
    beta_H_pred, beta_M_pred, theta_pred = model.predict(
        t_functions, samples, processes[1:], pde_fn=None
    )

    M_s_pred, M_I1_pred, M_I2_pred, S_pred, I_1_pred, I_2_pred, R_s_pred, S_m1_pred, Y_m1_c_pred, Y_m1_h_pred, R_s_m1_pred, z_pred = np.split(u_pred, 12, axis=-1)

    print("FINISHED")

    ############################### Postprocessing ###################################
    var_names = [
        "M_s", "M_I1", "M_I2", "S", "I_1", "I_2",
        "R_s", "S_m1", "Y_m1_c", "Y_m1_h", "R_s_m1", "z",
    ]
    pred_by_name = {
        "M_s": M_s_pred, "M_I1": M_I1_pred, "M_I2": M_I2_pred, "S": S_pred,
        "I_1": I_1_pred, "I_2": I_2_pred, "R_s": R_s_pred, "S_m1": S_m1_pred,
        "Y_m1_c": Y_m1_c_pred, "Y_m1_h": Y_m1_h_pred, "R_s_m1": R_s_m1_pred, "z": z_pred,
    }
    test_by_name = {
        "M_s": M_s_test, "M_I1": M_I1_test, "M_I2": M_I2_test, "S": S_test,
        "I_1": I_1_test, "I_2": I_2_test, "R_s": R_s_test, "S_m1": S_m1_test,
        "Y_m1_c": Y_m1_c_test, "Y_m1_h": Y_m1_h_test, "R_s_m1": R_s_m1_test, "z": z_test,
    }
    mu_by_name = {name: np.mean(pred_by_name[name], axis=0) * scale for name in var_names}
    std_by_name = {name: np.std(pred_by_name[name], axis=0) * scale for name in var_names}

    # Sum within each HMC sample before taking statistics: the variables are correlated
    # across the posterior, so their individual stds can't simply be added.
    infected_pred = I_1_pred + I_2_pred + Y_m1_c_pred
    infected_mu = np.mean(infected_pred, axis=0) * scale
    infected_std = np.std(infected_pred, axis=0) * scale
    infected_test = I_1_test + I_2_test + Y_m1_c_test

    function_preds = {"beta_H": beta_H_pred, "beta_M": beta_M_pred, "theta": theta_pred}
    function_mu = {name: np.mean(pred, axis=0) for name, pred in function_preds.items()}
    function_std = {name: np.std(pred, axis=0) for name, pred in function_preds.items()}
    initial_values = {"beta_H": beta_H, "beta_M": beta_M, "theta": theta}

    # cache predictions so plots/metrics can be re-derived without re-running HMC
    np.savez(
        "predictions.npz",
        t_test=t_test,
        **{f"{name}_test": test_by_name[name] for name in var_names},
        **{f"{name}_mu": mu_by_name[name] for name in var_names},
        **{f"{name}_std": std_by_name[name] for name in var_names},
        t_functions=t_functions,
        **{f"{name}_mu": function_mu[name] for name in function_mu},
        **{f"{name}_std": function_std[name] for name in function_std},
        **{f"{name}_pred": function_preds[name] for name in function_preds},
        infected_test=infected_test,
        infected_mu=infected_mu,
        infected_std=infected_std,
    )

    # Summarize each function separately over the training range and the held-out range.
    in_train = t_functions.reshape([-1]) <= t_train[-1, 0]
    functions_table = pd.DataFrame(
        [
            {
                "function": name,
                "range": range_name,
                "mean_of_mean": np.mean(function_mu[name][mask]),
                "min_of_mean": np.min(function_mu[name][mask]),
                "max_of_mean": np.max(function_mu[name][mask]),
                "mean_std": np.mean(function_std[name][mask]),
                "initial": initial_values[name],
                "reference": reference_values[name],
            }
            for name in function_preds
            for range_name, mask in [("train", in_train), ("heldout", ~in_train)]
        ]
    )
    functions_table.to_csv("functions_summary.csv", index=False)
    print(functions_table.to_string(index=False))

    for name in function_preds:
        mu, std = function_mu[name].reshape([-1]), function_std[name].reshape([-1])
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(t_functions, mu, label="pred (mean)", color="C1")
        ax.fill_between(
            t_functions.reshape([-1]), mu + 2 * std, mu - 2 * std,
            alpha=0.3, color="C1", label="pred (±2 std)",
        )
        ax.axhline(reference_values[name], color="0.25", linestyle="--", label="reference (regressed)")
        ax.axvline(t_train[-1, 0], color="0.6", linestyle=":", label="end of training data")
        ax.set_title(f"{name}(t)  (initial {initial_values[name]:.5g})")
        ax.set_xlabel("t")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{name}.png")
        plt.close(fig)

    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    for ax, name in zip(axes.flat, var_names):
        mu, std, test = mu_by_name[name], std_by_name[name], test_by_name[name]
        ax.plot(t_test, test, label="test", color="C0")
        ax.plot(t_test, mu, label="pred (mean)", color="C1")
        ax.fill_between(
            t_test.reshape([-1]),
            (mu + 2 * std).reshape([-1]),
            (mu - 2 * std).reshape([-1]),
            alpha=0.3, color="C1", label="pred (±2 std)",
        )
        ax.set_title(name)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("comparison_grid.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t_test, infected_test, label="test", color="C0")
    ax.plot(t_test, infected_mu, label="pred (mean)", color="C1")
    ax.fill_between(
        t_test.reshape([-1]),
        (infected_mu + 2 * infected_std).reshape([-1]),
        (infected_mu - 2 * infected_std).reshape([-1]),
        alpha=0.3, color="C1", label="pred (±2 std)",
    )
    ax.set_title("I_1 + I_2 + Y_m1_c")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("infected_sum.png")
    plt.close(fig)

    plt.plot(t_test, mu_by_name["M_s"], label="M_s_pred (mean)")
    plt.plot(t_test, test_by_name["M_s"], label="M_s_test")
    plt.fill_between(
        t_test.reshape([-1]),
        (mu_by_name["M_s"] + 2 * std_by_name["M_s"]).reshape([-1]),
        (mu_by_name["M_s"] - 2 * std_by_name["M_s"]).reshape([-1]),
        alpha=0.3,
        label="M_s_pred (±2 std)",
    )
    plt.legend()
    plt.savefig("M_s_test.png")
    #M_s_test = M_s
    #M_I1_test = M_I1
    #M_I2_test = M_I2
    
    # mu_I = np.mean(I_pred, axis=0) * scale
    # std_I = np.std(I_pred, axis=0) * scale
    # mu_R = np.mean(R_pred, axis=0) * scale
    # std_R = np.std(R_pred, axis=0) * scale
    # mu_D = np.mean(D_pred, axis=0) * scale
    # std_D = np.std(D_pred, axis=0) * scale
    # plt.plot(t_test, mu_I, label="mean of I")
    # plt.plot(t_train, I_train * scale, ".", label="observations")
    # plt.fill_between(
    #     t_test.reshape([-1]),
    #     (mu_I + 2 * std_I).reshape([-1]),
    #     (mu_I - 2 * std_I).reshape([-1]),
    #     alpha=0.3,
    # )
    # plt.plot(t_test, I, label="reference of I")
    # plt.plot(t_test, mu_R, label="mean of R")
    # plt.plot(t_train, R_train * scale, ".", label="observations")
    # plt.fill_between(
    #     t_test.reshape([-1]),
    #     (mu_R + 2 * std_R).reshape([-1]),
    #     (mu_R - 2 * std_R).reshape([-1]),
    #     alpha=0.3,
    # )
    # plt.plot(t_test, R, label="reference of R")
    # plt.plot(t_test, mu_D, label="mean of D (re-scaled)")
    # plt.plot(t_train, D_train * scale, ".", label="observations")
    # plt.fill_between(
    #     t_test.reshape([-1]),
    #     (mu_D + 2 * std_D).reshape([-1]),
    #     (mu_D - 2 * std_D).reshape([-1]),
    #     alpha=0.3,
    # )
    # plt.plot(t_test, D, label="reference of D")
    # plt.legend()
    # plt.show()

    # mu_gamma = np.mean(gamma_pred, axis=0)
    # std_gamma = np.std(gamma_pred, axis=0)
    # mu_beta = np.mean(beta_pred, axis=0)
    # std_beta = np.std(beta_pred, axis=0)
    # mu_nu = np.mean(nu_pred, axis=0)
    # std_nu = np.std(nu_pred, axis=0)

    # plt.plot(t_test, mu_beta, label="$\\beta$")
    # plt.fill_between(
    #     t_test.reshape([-1]),
    #     (mu_beta + 2 * std_beta).reshape([-1]),
    #     (mu_beta - 2 * std_beta).reshape([-1]),
    #     alpha=0.3,
    # )
    # plt.plot(t_test, mu_gamma, label="$\\gamma$")
    # plt.fill_between(
    #     t_test.reshape([-1]),
    #     (mu_gamma + 2 * std_gamma).reshape([-1]),
    #     (mu_gamma - 2 * std_gamma).reshape([-1]),
    #     alpha=0.3,
    # )
    # plt.plot(t_test, mu_nu, label="$\\nu$")
    # plt.fill_between(
    #     t_test.reshape([-1]),
    #     (mu_nu + 2 * std_nu).reshape([-1]),
    #     (mu_nu - 2 * std_nu).reshape([-1]),
    #     alpha=0.3,
    # )
    # plt.ylim([-0.5, 2])
    # plt.legend()
    # plt.show()







    # save data
    # sio.savemat(
    #     "./out/sird/DEns_dense.mat",
    #     {
    #         "t_test": t_test, "I_test": I, "R_test": R, "D_test": D,
    #         "t_train": t_train, "I_train": I_train, "R_train": R_train, "D_train": D_train,
    #         "I_pred": I_pred, "R_pred": R_pred, "D_pred": D_pred, "beta_pred": beta_pred,
    #         "gamma_pred": gamma_pred, "nu_pred": nu_pred, "scale": scale, "noise": noise,
    #     },
    # )
