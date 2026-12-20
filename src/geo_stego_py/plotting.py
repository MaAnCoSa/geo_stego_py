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
