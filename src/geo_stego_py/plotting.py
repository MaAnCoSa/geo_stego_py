"""Figures of a run. Throughout, the data is C0 and the posterior mean ± 2 std is C1."""

import matplotlib.pyplot as plt
import numpy as np


def _plot_prediction(ax, t, test, mu, std):
    """Data, posterior mean and a ±2 std band on one axis."""
    ax.plot(t, test, label="test", color="C0")
    ax.plot(t, mu, label="pred (mean)", color="C1")
    ax.fill_between(
        t.reshape([-1]),
        (mu + 2 * std).reshape([-1]),
        (mu - 2 * std).reshape([-1]),
        alpha=0.3, color="C1", label="pred (±2 std)",
    )


def _mark_train_end(ax, t_train_end):
    """A vertical line at the end of the training data; None (a random split) draws nothing."""
    if t_train_end is not None:
        ax.axvline(t_train_end, color="0.6", linestyle=":", label="end of training data")


def plot_function(path, name, t_functions, mu, std, reference, initial, t_train_end):
    """One inferred function against its reference value."""
    mu, std = mu.reshape([-1]), std.reshape([-1])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t_functions, mu, label="pred (mean)", color="C1")
    ax.fill_between(
        t_functions.reshape([-1]), mu + 2 * std, mu - 2 * std,
        alpha=0.3, color="C1", label="pred (±2 std)",
    )
    ax.axhline(reference, color="0.25", linestyle="--", label="reference (regressed)")
    _mark_train_end(ax, t_train_end)
    ax.set_title(f"{name}(t)  (initial {initial:.5g})")
    ax.set_xlabel("t")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_r_zero(path, t_functions, mu, std, reference, t_train_end):
    """R_0(t) with the average of its posterior mean over all times. Returns the average."""
    mu, std = mu.reshape([-1]), std.reshape([-1])
    average = float(np.mean(mu))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t_functions, mu, label="pred (mean)", color="C1")
    ax.fill_between(
        t_functions.reshape([-1]), mu + 2 * std, mu - 2 * std,
        alpha=0.3, color="C1", label="pred (±2 std)",
    )
    ax.axhline(average, color="C0", linestyle="-.", label=f"average of the mean = {average:.3f}")
    ax.annotate(
        f"average {average:.3f}", (t_functions[0, 0], average), xytext=(4, 4),
        textcoords="offset points", color="C0", fontsize=9,
    )
    ax.axhline(reference, color="0.25", linestyle="--", label=f"reference = {reference:.3f}")
    _mark_train_end(ax, t_train_end)
    ax.set_title("R_0(t)")
    ax.set_xlabel("t")
    ax.set_ylabel("R_0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return average


def plot_comparison_grid(path, t, test_by_name, mu_by_name, std_by_name):
    """All 12 states in a 4x3 grid."""
    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    for ax, name in zip(axes.flat, mu_by_name):
        _plot_prediction(ax, t, test_by_name[name], mu_by_name[name], std_by_name[name])
        ax.set_title(name)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_single_state(path, title, t, test, mu, std, figsize=(7, 5)):
    """One state, or a sum of states, against the data."""
    fig, ax = plt.subplots(figsize=figsize)
    _plot_prediction(ax, t, test, mu, std)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mse_by_sample(path, table):
    """Data MSE and ODE residual MSE against the HMC sample index."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sample = table["sample"]
    axes[0].plot(sample, table["mse_train"], label="training range", color="C0")
    axes[0].plot(sample, table["mse_heldout"], label="held-out range", color="C3")
    axes[0].set_title("Data MSE (states normalized by their std)")
    axes[1].plot(sample, table["mse_pde"], label="ODE residual (training points)", color="C2")
    axes[1].set_title("Physics residual MSE")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("HMC sample (after burn-in)")
        ax.set_ylabel("MSE")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_r_zero_contributions(path, t_functions, mu, std, share_h, t_train_end):
    """R_0c(t), R_0h(t) and R_0(t), and the share of R_0² due to each.

    R_0² = R_0c² + R_0h², so R_0c²/R_0² and R_0h²/R_0² add up to 1. `mu` and `std` map
    "R_0c", "R_0h" and "R_0" to their posterior mean and std; `share_h` is the posterior mean
    of R_0h²/R_0² at each time.
    """
    t = t_functions.reshape([-1])
    share_h = share_h.reshape([-1])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    labels = {"R_0": "R_0", "R_0c": "R_0c (classic)", "R_0h": "R_0h (hemorrhagic)"}
    for color, name in zip(("C1", "C0", "C3"), ("R_0", "R_0c", "R_0h")):
        m, s = mu[name].reshape([-1]), std[name].reshape([-1])
        axes[0].plot(t, m, color=color, label=f"{labels[name]} (mean {np.mean(m):.3f})")
        axes[0].fill_between(t, m + 2 * s, m - 2 * s, alpha=0.2, color=color)
    axes[0].set_title("R_0(t) and its parts (mean ± 2 std)")
    axes[0].set_ylabel("R_0")
    axes[1].stackplot(
        t, 1 - share_h, share_h, colors=("C0", "C3"), alpha=0.6,
        labels=(f"classic, R_0c²/R_0² (mean {np.mean(1 - share_h):.3f})",
                f"hemorrhagic, R_0h²/R_0² (mean {np.mean(share_h):.3f})"),
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Share of R_0² = R_0c² + R_0h² (posterior mean)")
    for ax in axes:
        _mark_train_end(ax, t_train_end)
        ax.set_xlabel("t")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_traces(path, tables, summary):
    """Trace of each diagnosed quantity, one line per chain, and the acceptance rate.

    `tables` are the chain tables (diagnostics.chain_scalars) and `summary` their
    diagnostics.summarize table, whose R-hat and ESS go in the titles.
    """
    rows = summary.set_index("quantity")
    names = list(rows.index) + ["accepted"]
    ncols = 3
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3 * nrows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        for i, table in enumerate(tables, start=1):
            values = np.asarray(table[name], dtype=float)
            if name == "accepted":
                window = min(100, len(values))
                values = np.convolve(values, np.ones(window) / window, mode="valid")
                x = np.asarray(table["sample"])[window - 1:]
            else:
                x = np.asarray(table["sample"])
            ax.plot(x, values, color=f"C{i - 1}", linewidth=0.6, label=f"chain {i}")
        if name == "accepted":
            ax.set_title(f"acceptance (moving average of {window} samples)", fontsize=9)
        else:
            row = rows.loc[name]
            ax.set_title(
                f"{name}: R-hat {row['r_hat']:.3f}, classic {row['r_hat_classic']:.3f}, "
                f"ESS {row['ess_bulk']:.0f}", fontsize=9,
            )
            if name.startswith("mse"):
                ax.set_yscale("log")
        ax.set_xlabel("HMC sample (after burn-in)", fontsize=8)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
