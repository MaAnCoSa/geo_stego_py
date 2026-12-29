"""Convergence diagnostics of HMC chains: R-hat, effective sample size (ESS) and the Monte
Carlo standard error (MCSE) of the mean.

The diagnostics are computed for scalar summaries of each sample (the average over time of
each inferred function and of R_0c, R_0h and R_0, and the MSEs), because the sampled
network weights themselves are not interpretable.

`r_hat` is the rank-normalized split-R-hat of Vehtari et al. (2021, Bayesian Analysis 16(2),
667-718): the larger of the bulk and the tail (folded) versions; they suggest r_hat < 1.01.
`r_hat_classic` is the split-R-hat of Gelman & Shirley (Handbook of MCMC, 2011, ch. 6), who
suggest r_hat_classic < 1.1. Each chain is split in halves, so with a single chain R-hat
compares its first and second halves and detects a drift. The ESS follows Geyer's initial
monotone sequence, as in Stan; `mcse_mean` is sd / sqrt(ess_mean).
"""

from statistics import NormalDist

import numpy as np
import pandas as pd

from .config import ODE_CONSTANTS
from .logs import logger

# Columns of a chain table that are not diagnosed.
NOT_DIAGNOSED = ("sample", "accepted")


def chain_scalars(function_preds, mse_table, accepted, constants=ODE_CONSTANTS):
    """One row per HMC sample with the scalar summaries the diagnostics use.

    `function_preds` maps each function (R_0c, R_0h and R_0 included) to its
    (samples, times, 1) prediction; each becomes its average over time, "<name>_avg". When
    theta and alpha_h are both inferred, "theta_ratio_avg" is the average of
    theta / (alpha_h + mu_H), the combination of the two that the data identifies.
    `mse_table` is the output of predict.mse_by_sample and `accepted` HMC's is_accepted.
    """
    table = {"sample": np.asarray(mse_table["sample"]), "accepted": np.asarray(accepted, dtype=int)}
    for name, pred in function_preds.items():
        table[f"{name}_avg"] = np.mean(pred.reshape(len(pred), -1), axis=1)
    if "theta" in function_preds and "alpha_h" in function_preds:
        ratio = function_preds["theta"] / (function_preds["alpha_h"] + constants.mu_H)
        table["theta_ratio_avg"] = np.mean(ratio.reshape(len(ratio), -1), axis=1)
    for name in ("mse_train", "mse_heldout", "mse_pde"):
        table[name] = np.asarray(mse_table[name])
    return pd.DataFrame(table)


def split_chains(draws):
    """(chains, n) draws as (2 * chains, n // 2): each chain split in halves (the middle draw
    of an odd n is dropped)."""
    half = draws.shape[1] // 2
    return np.concatenate([draws[:, :half], draws[:, draws.shape[1] - half:]])


def _r_hat(draws):
    """Potential scale reduction of (chains, n) draws, without splitting them."""
    n = draws.shape[1]
    within = np.mean(np.var(draws, axis=1, ddof=1))
    if not within > 0:
        return np.nan
    between = n * np.var(np.mean(draws, axis=1), ddof=1)
    var_plus = (n - 1) / n * within + between / n
    return float(np.sqrt(var_plus / within))


def rank_normalize(draws):
    """Normal scores of the pooled ranks (ties get their average rank), in the shape of `draws`."""
    flat = draws.ravel()
    _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    inv_cdf = np.vectorize(NormalDist().inv_cdf)
    return inv_cdf((ranks - 0.375) / (flat.size + 0.25)).reshape(draws.shape)


def r_hat_classic(draws):
    """Split-R-hat of (chains, n) draws."""
    return _r_hat(split_chains(draws))


def r_hat(draws):
    """Rank-normalized split-R-hat of (chains, n) draws: the larger of bulk and tail."""
    split = split_chains(draws)
    bulk = _r_hat(rank_normalize(split))
    tail = _r_hat(rank_normalize(np.abs(split - np.median(split))))
    return float(np.nanmax([bulk, tail])) if np.isfinite([bulk, tail]).any() else np.nan


def _autocovariance(draws):
    """Autocovariance of each chain at lags 0 to n - 1 (divided by n), by FFT."""
    n = draws.shape[1]
    centred = draws - np.mean(draws, axis=1, keepdims=True)
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    transform = np.fft.rfft(centred, n=size)
    return np.fft.irfft(transform * np.conj(transform), n=size)[:, :n] / n


def _ess(draws):
    """Effective sample size of (chains, n) draws (already split), as in Stan."""
    chains, n = draws.shape
    acov = _autocovariance(draws)
    mean_var = np.mean(acov[:, 0]) * n / (n - 1)
    if not mean_var > 0:
        return np.nan
    var_plus = mean_var * (n - 1) / n
    if chains > 1:
        var_plus += np.var(np.mean(draws, axis=1), ddof=1)
    rho = np.zeros(n)
    rho_even, rho_odd = 1.0, 1.0 - (mean_var - np.mean(acov[:, 1])) / var_plus
    rho[0], rho[1] = rho_even, rho_odd
    # Geyer's initial positive sequence: sum the autocorrelations in pairs while positive.
    t = 1
    while t < n - 3 and rho_even + rho_odd > 0:
        rho_even = 1.0 - (mean_var - np.mean(acov[:, t + 1])) / var_plus
        rho_odd = 1.0 - (mean_var - np.mean(acov[:, t + 2])) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1], rho[t + 2] = rho_even, rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    # Geyer's initial monotone sequence: the pair sums may not increase.
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2
        t += 2
    total = chains * n
    tau = -1.0 + 2.0 * np.sum(rho[:max_t + 1]) + np.sum(rho[max_t + 1:max_t + 2])
    return float(total / max(tau, 1 / np.log10(total)))


def ess_bulk(draws):
    """ESS of the rank-normalized split chains: how well the bulk of the posterior is explored."""
    return _ess(rank_normalize(split_chains(draws)))


def ess_mean(draws):
    """ESS of the split chains themselves, for the MCSE of the mean."""
    return _ess(split_chains(draws))


def summarize(tables):
    """Diagnostics of each scalar summary over one or more chains of the same length.

    `tables` are chain tables (see chain_scalars), one per chain. Returns one row per
    quantity with its posterior mean and sd over all chains, mcse_mean, mcse_over_sd, the
    ESSs, both R-hats and the mean of each chain ("mean_chain_1", ...).
    """
    lengths = {len(table) for table in tables}
    if len(lengths) != 1:
        raise ValueError(f"the chains must have the same number of samples, got {sorted(lengths)}")
    quantities = [c for c in tables[0].columns if c not in NOT_DIAGNOSED]
    rows = []
    for name in quantities:
        draws = np.stack([np.asarray(table[name], dtype=float) for table in tables])
        sd = float(np.std(draws, ddof=1))
        ess = ess_mean(draws)
        mcse = sd / np.sqrt(ess) if ess > 0 else np.nan
        rows.append({
            "quantity": name,
            "mean": float(np.mean(draws)),
            "sd": sd,
            "mcse_mean": mcse,
            "mcse_over_sd": mcse / sd if sd > 0 else np.nan,
            "ess_bulk": ess_bulk(draws),
            "ess_mean": ess,
            "r_hat": r_hat(draws),
            "r_hat_classic": r_hat_classic(draws),
            **{f"mean_chain_{i}": float(np.mean(d)) for i, d in enumerate(draws, start=1)},
        })
    return pd.DataFrame(rows)


def acceptance_rates(tables):
    """The acceptance rate of each chain."""
    return [float(np.mean(table["accepted"])) for table in tables]


def log_r_hat(table, chains):
    """Logs the largest R-hats and the quantities above the thresholds of diagnostics."""
    logger.info(
        f"R-hat ({chains}): largest {table['r_hat'].max():.3f} (rank-normalized), "
        f"{table['r_hat_classic'].max():.3f} (classic); smallest bulk ESS "
        f"{table['ess_bulk'].min():.0f}"
    )
    high = table.loc[(table["r_hat"] >= 1.01) | (table["r_hat_classic"] >= 1.1), "quantity"]
    if len(high):
        logger.info(
            "R-hat at or above 1.01 (rank-normalized) or 1.1 (classic): " + ", ".join(high)
        )

