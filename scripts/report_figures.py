"""Figures and numbers for section 7 (performance) of the technical report.

Joins the chains of a geo-stego-chains run (the seed_*/ folders with their predictions.npz and
functions_summary.csv) and writes three figures:
  - ajuste_fd_fhd.pdf: weekly DF and DHF with the posterior mean and two bands;
  - tasas_transmision.pdf: beta_H(t) and beta_M(t) with their 95 % credible band;
  - r_cero.pdf: R_0(t) and R_0h(t) with their 95 % credible band.
It also prints the fit metrics on the weekly counts (relative L2 error, band coverage, peak),
the same metrics for the constant-parameter solution, and the function summaries the text
quotes. The figure file names and labels are in Spanish because the report is.

States are saved only as a mean and standard deviation per chain, so the state band is the
mean ± 2 standard deviations of the mixture of the chains; functions are saved per sample and
their band is the one between the 2.5 and 97.5 percentiles.

Usage (from the repository root):
    python scripts/report_figures.py results/leapfrog150_2309936 [out_dir]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geo_stego_py.data import train_split_index

ROOT = Path(__file__).resolve().parent.parent
RUN = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RUN / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)
SPLIT_SEED = 1234  # --split-seed of scripts/chains.sbatch
NOISE = {"z": 0.3, "Y_m1_h": 0.3}  # --state-noise of scripts/chains.sbatch
PLOT_STEP = 200  # the grid has 280000 rows; plotting all of them gives a PDF of several MB

chains = sorted(RUN.glob("seed_*"))
pred = [np.load(c / "predictions.npz") for c in chains]
reference = pd.read_csv(chains[0] / "functions_summary.csv").groupby("function").reference.first()
data = pd.read_csv(ROOT / "data" / "combined_cols.csv")
synthetic = pd.read_csv(ROOT / "data" / "synthetic_cols.csv")
t = pred[0]["t_test"][:, 0]
assert np.allclose(data.time_grid, t) and np.allclose(synthetic.time_grid, t)
print(f"{len(chains)} chains from {RUN}")

# Random split of data.make_training_set and weekly points of data.weekly_points.
in_training = np.zeros(len(t), dtype=bool)
in_training[np.random.default_rng(SPLIT_SEED).permutation(len(t))[:train_split_index(len(t))]] = True
t_week = np.arange(27, 53) + 0.5
nearest = np.clip(np.searchsorted(t, t_week), 1, len(t) - 1)
nearest -= (t_week - t[nearest - 1]) < (t[nearest] - t_week)
held_out = ~in_training[nearest]
print("Held-out weeks:", (t_week[held_out] - 0.5).astype(int).tolist())


def mixture(name):
    """Mean and standard deviation of the mixture of the chains, on the whole grid."""
    means = np.array([p[f"{name}_mu"][:, 0] for p in pred])
    sds = np.array([p[f"{name}_std"][:, 0] for p in pred])
    mean = means.mean(axis=0)
    return mean, np.sqrt((sds**2 + means**2).mean(axis=0) - mean**2)


# --- Fit of DF and DHF (cases per week = 7 x the model's daily series) ---
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, name, title in zip(axes, ["z", "Y_m1_h"], ["FD reportada, $Z$", "FHD, $Y_{-1}^{[h]}$"]):
    mean, sd = mixture(name)
    sigma_u = NOISE[name] * np.std(data[name][in_training])
    sd_pred = np.sqrt(sd**2 + sigma_u**2)
    obs = np.interp(t_week, t, data[name])
    m, d, dp = mean[nearest], sd[nearest], sd_pred[nearest]
    inside = np.abs(obs - m) <= 2 * d
    inside_pred = np.abs(obs - m) <= 2 * dp
    print(f"{name}: relative L2 error {np.linalg.norm(m - obs) / np.linalg.norm(obs):.3f}; "
          f"epistemic band coverage {inside.sum()}/26, with sigma_u {inside_pred.sum()}/26 "
          f"(outside: weeks {(t_week[~inside_pred] - 0.5).astype(int).tolist()}); "
          f"sigma_u = {7 * sigma_u:.1f} cases per week; "
          f"mean half-width of the epistemic band {7 * 2 * d.mean():.1f} cases per week")
    print(f"   peak: data week {int(t_week[obs.argmax()])}, {7 * obs.max():.0f} cases; "
          f"model t = {t[mean.argmax()]:.2f}, {7 * mean.max():.0f} cases per week")
    # Baseline: the ODE solution with the reference parameters (synthetic_cols.csv).
    base = np.interp(t_week, t, synthetic[name])
    print(f"   constant parameters: relative L2 error {np.linalg.norm(base - obs) / np.linalg.norm(obs):.3f}; "
          f"peak in week {int(t_week[base.argmax()])}, {7 * base.max():.0f} cases")
    g = slice(None, None, PLOT_STEP)
    ax.fill_between(t[g], 7 * (mean - 2 * sd_pred)[g], 7 * (mean + 2 * sd_pred)[g], color="C1",
                    alpha=0.2, lw=0, label=r"$\pm 2$ desv. con $\sigma_u$")
    ax.fill_between(t[g], 7 * (mean - 2 * sd)[g], 7 * (mean + 2 * sd)[g], color="C1", alpha=0.5, lw=0,
                    label=r"$\pm 2$ desv. epistémica")
    ax.plot(t[g], 7 * mean[g], color="C1", lw=1.5, label="media posterior")
    ax.plot(t_week[~held_out], 7 * obs[~held_out], "o", color="k", ms=3.5, label="conteo (entrenamiento)")
    ax.plot(t_week[held_out], 7 * obs[held_out], "o", mfc="white", mec="k", ms=4, label="conteo (reservado)")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Semana de 2010")
    ax.set_ylabel("Casos por semana")
axes[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "ajuste_fd_fhd.pdf")
plt.close(fig)

# --- Functions of time, per sample ---
t_f = pred[0]["t_functions"][:, 0]
samples = {n: np.concatenate([p[f"{n}_pred"][:, :, 0] for p in pred]) for n in ["beta_H", "beta_M", "R_0", "R_0h"]}
spans = [(27, 35), (35, 50), (50, 53)]
for name, values in samples.items():
    mean = values.mean(axis=0)
    low, high = np.percentile(values, [2.5, 97.5], axis=0)
    time_average = values.mean(axis=1)
    summary = "; ".join(
        f"[{a}, {b}): mean {mean[(t_f >= a) & (t_f < b)].min():.4f}-{mean[(t_f >= a) & (t_f < b)].max():.4f}, "
        f"mean band width {(high - low)[(t_f >= a) & (t_f < b)].mean():.4f}"
        for a, b in spans)
    print(f"{name} (reference {reference[name]:.4f}): time average {time_average.mean():.4f} "
          f"± {time_average.std():.4f}; {summary}")
dhf_share = (samples["R_0h"] ** 2 / samples["R_0"] ** 2).mean()
below_one = samples["R_0"] < 1
print(f"Share of R_0^2 from DHF: {dhf_share:.4f}; "
      f"(sample, time) pairs with R_0 < 1: {below_one.sum()} of {below_one.size} ({below_one.mean():.5f}), "
      f"with t from {t_f[below_one.any(axis=0)].min():.1f} to {t_f[below_one.any(axis=0)].max():.1f}; "
      f"minimum R_0 {samples['R_0'].min():.2f}")
print("Correlation of the time averages of beta_H and beta_M:",
      round(np.corrcoef(samples["beta_H"].mean(axis=1), samples["beta_M"].mean(axis=1))[0, 1], 3))


def plot_function(ax, name, label):
    values = samples[name]
    low, high = np.percentile(values, [2.5, 97.5], axis=0)
    ax.fill_between(t_f, low, high, color="C0", alpha=0.3, lw=0, label="banda creíble del 95 %")
    ax.plot(t_f, values.mean(axis=0), color="C0", lw=1.5, label="media posterior")
    ax.axhline(reference[name], color="k", ls="--", lw=1, label="valor de referencia")
    ax.set_ylabel(label)
    ax.set_xlabel("Semana de 2010")


fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
plot_function(axes[0], "beta_H", r"$\beta_H(t)$")
plot_function(axes[1], "beta_M", r"$\beta_M(t)$")
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "tasas_transmision.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
plot_function(axes[0], "R_0", r"$\mathcal{R}_0(t)$")
plot_function(axes[1], "R_0h", r"$R_{0h}(t)$")
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "r_cero.pdf")
plt.close(fig)
print("Figures in", OUT)
