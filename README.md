# geo_stego_py

Bayesian physics-informed neural networks (B-PINNs) for a two-strain dengue model with
secondary hosts. From time series of the model's 12 states, the package infers the
transmission rates beta_H(t) and beta_M(t) with Hamiltonian Monte Carlo (HMC), and
quantifies their uncertainty. Optionally, it also infers theta, alpha_c and alpha_h,
which are otherwise fixed constants of the ODE (see
[Inferring theta and the alphas](#inferring-theta-and-the-alphas)).

The repository includes an example dataset, `data/synthetic_cols.csv`: a synthetic
solution of the model, fitted to the dengue fever (DF) and hemorrhagic fever (DHF) cases
registered in 2010, and used in the thesis this package was written for. The default
settings were tuned on an earlier synthetic dataset, `data/solution.csv`, which was fitted
to case counts that had been counted 9 times; it is kept only to reproduce earlier runs. You can run the package on any dataset that follows the same
model (see [Using your own data](#using-your-own-data)), but expect to adjust the settings
for it (see [Tuning the settings](#tuning-the-settings)).

It ships a simplified, vendored copy of [NeuralUQ](https://github.com/Crunch-UQ4MI/neuraluq)
as `geo_stego_py.neuraluq`.

## Requirements

- Python 3.12
- Linux or macOS. TensorFlow runs in TF1 compatibility mode, on the CPU by default, so no
  GPU or CUDA is needed. CUDA warnings at start-up are harmless. An NVIDIA GPU can be used
  instead: see [Running on a GPU](#running-on-a-gpu).
- Enough RAM for your dataset and settings. Memory grows with the number of rows in the
  dataset and the number of HMC samples (see [Memory and run time](#memory-and-run-time)).
  For example, the example dataset with the default settings peaks at about 8 GB.

The Python dependencies (NumPy, pandas, Matplotlib, TensorFlow 2.20–2.21, TensorFlow
Probability 0.25 and tf_keras) are declared in `pyproject.toml` and installed
automatically by either method below.

## Installation

1. Clone the repository. The example dataset, `data/synthetic_cols.csv` (65 MB), comes with it.

    ```bash
    $ git clone git@github.com:MaAnCoSa/geo_stego_py.git
    $ cd geo_stego_py
    ```

2. Install the package, with **either** pip **or** Poetry.

    With pip, in a virtual environment:

    ```bash
    $ python3.12 -m venv .venv
    $ source .venv/bin/activate
    $ pip install -e .
    $ pip install pytest          # only needed to run the tests
    ```

    With [Poetry](https://python-poetry.org/), which also installs the test and docs tools:

    ```bash
    $ poetry install
    $ poetry shell                # or prefix every command below with `poetry run`
    ```

3. Check the installation. The unit tests take a few seconds:

    ```bash
    $ pytest -m "not slow"
    ```

Don't install `NeuralUQ` from pip: the package doesn't need it. If it's already installed
in the environment, it does no harm, because `geo_stego_py` always imports its own copy.

## Usage

### From the command line

Run from the repository root (the default data path, `data/synthetic_cols.csv`, is relative to
it):

```bash
$ geo-stego-py --out-dir results/my_run
```

`python -m geo_stego_py --out-dir results/my_run` does the same. Before a long run, do a
short one with few points and samples. It checks that everything works and gives a first
idea of the acceptance rate and the run time:

```bash
$ geo-stego-py --n-train-points 2000 --num-samples 10 --num-burnin 20 --out-dir results/smoke
```

| Option | Default | Meaning |
|---|---|---|
| `--data` | `data/synthetic_cols.csv` | The dataset (see [Using your own data](#using-your-own-data)) |
| `--out-dir` | `results/run_<timestamp>` | Where the outputs go; created if missing |
| `--overwrite` | off | Allow writing into a folder that already holds results |
| `--device` | `cpu` | `cpu` or `gpu`; see [Running on a GPU](#running-on-a-gpu) |
| `--infer` | none | ODE constants to infer as well as the betas: any of `theta`, `alpha_c`, `alpha_h`, each as one scalar |
| `--constant-networks` | off | Infer the `--infer` constants as networks of time, like the betas, as the runs before 2026-12-29 did |
| `--n-train-points` | 10000 | Training points, taken from the training range (see `--train-sampling`) |
| `--train-sampling` | `random` | `random`: the training range is a random 80% of the rows over the whole time range; `first`: the first 80% of the time range (the split before 2026-12-20) |
| `--method` | `hmc` | `hmc`: the B-PINN, sampled with HMC; `pinn`: the deterministic PINN; see [Deterministic PINN](#deterministic-pinn) |
| `--num-iterations` | 20000 | Adam iterations of the deterministic PINN |
| `--learning-rate` | 0.001 | Adam learning rate of the deterministic PINN |
| `--hmc-adaptation` | `simple` | How HMC adapts during burn-in: `simple` or `windowed` (mass matrix and dual averaging, needs `--num-burnin` of at least 100); see [HMC adaptation](#hmc-adaptation) |
| `--leapfrog-steps` | 50 | Leapfrog steps per HMC step; the trajectory is this many step sizes long, and a step costs this many gradients |
| `--init-weights` | none | Start the HMC chain at the `weights.npz` of a `--method pinn` run with the same networks, instead of at all-zero weights; see [Starting HMC at the PINN](#starting-hmc-at-the-pinn) |
| `--num-samples` | 200 | HMC samples kept |
| `--num-burnin` | 300 | HMC burn-in steps, which are discarded |
| `--seed` | 666 | Random seed of the HMC chain (or of the PINN's starting weights), and of the random training split unless `--split-seed` is given |
| `--split-seed` | `--seed` | Random seed of the random training split only, so that chains with different `--seed` sample the same posterior; see [Convergence diagnostics](#convergence-diagnostics) |
| `--state-noise` | none | Data likelihood noise for single states, as `STATE=NOISE` pairs, replacing `noise` (0.1) for them; see [Real case data](#real-case-data) |
| `--pde-sigma` | none | ODE likelihood sigma for single equations, as `EQUATION=SIGMA` pairs (`f1` to `f13`), replacing `pde_sigma` (0.02, or 0.0005 for f10); e.g. `f12=2e-4` |

The defaults are starting points, tuned for the example dataset. The command line only
exposes the settings above, and always uses the example dataset's ODE constants. To change
anything else, use Python.

To keep earlier results from being lost, a run stops with an error if `--out-dir`
already holds results, unless you pass `--overwrite`.

### From Python

`ExperimentConfig` holds every setting: network layers, prior sigmas, likelihood sigmas,
HMC parameters and chunk sizes. Its defaults are the values tuned for the example dataset.
Change any of them with `dataclasses.replace`:

```python
import dataclasses

from geo_stego_py.config import ExperimentConfig
from geo_stego_py.pipeline import run_experiment

config = dataclasses.replace(ExperimentConfig(), num_samples=100, init_time_step=5e-5)
result = run_experiment("data/synthetic_cols.csv", "results/my_run", config)
print(result["acceptance_rate"])
print(result["functions_summary"])
```

`run_experiment` also takes the ODE constants, the initial values and the reference
values, which you need for your own data (see below). From Python, the device comes from
the `NEURALUQ_DEVICE` environment variable (see [Running on a GPU](#running-on-a-gpu)).

### Inferring theta and the alphas

By default, only beta_H(t) and beta_M(t) are inferred, and every other parameter of the
ODE is fixed at its value in `ODE_CONSTANTS`. With `--infer`, any of `theta`, `alpha_c`
and `alpha_h` is inferred too, with its own starting value and a reference line in the
plots. Each is one scalar, the same at every time: its value is the output transform of the
table below applied to an unconstrained number with a N(0, `prior_sigma_constants`²)
prior, which starts at 0, the starting value. With the default sigma of 1, the prior 90%
range is about 0.30 to 3.1 for the alphas and 0.010 to 0.21 for theta.

Until 2026-12-29 each one was a small network of time like the betas (61 weights for one
number), which gave HMC many redundant directions; `--constant-networks` brings that back,
to reproduce the earlier runs.

```bash
$ geo-stego-py --infer theta alpha_c alpha_h --out-dir results/five_functions
```

From Python, set `inferred_constants` in `ExperimentConfig`:

```python
config = dataclasses.replace(ExperimentConfig(), inferred_constants=("theta", "alpha_c", "alpha_h"))
```

| Function | Starting value (`INITIAL_VALUES`) | Reference (`REFERENCE_VALUES`) | Output |
|---|---|---|---|
| beta_H | 0.95 | 0.048262761 | positive |
| beta_M | 0.01503 | 0.040689871 | positive |
| theta | 0.05 | 0.037768581 | between 0 and 1 |
| alpha_c | 1.1655 | 1.7260950 | positive |
| alpha_h | 1.1655 | 1.6530903 | positive |

The references are the example dataset's values. The alphas start at a literature value
(1.1655) rather than at their reference, so the run has to find the reference on its
own.

Things to expect:

- **Run time.** As networks, each extra function added about 3% to the sampling time;
  as scalars they add less. Nearly all the time goes into the state network.
- **Short runs.** With the inferred constants starting far from their true values, short
  runs often accept no proposals at all (acceptance rate 0), because the step size has no
  time to adapt. The smoke-run command above gives 0 with `--infer theta alpha_c alpha_h`.
  Use a few hundred burn-in steps or more before judging the results.
- **What can be recovered.** In an earlier run on the older dataset (`data/solution.csv`)
  that inferred all three (and also p), alpha_c was recovered (0.836 against 0.834), but
  alpha_h (0.572 against 0.769) and theta (0.085 against 0.112) were not. Both act mainly through the
  equation for Y_m1_h (f10), whose terms are very small. The tighter likelihood sigma for
  f10 (`pde_sigma_f10`) was tuned for this case.

### Deterministic PINN

`--method pinn` trains the same networks without uncertainty, as a baseline for the
B-PINN: Adam minimizes the negative log-posterior that HMC samples, so the result is its
maximum (the MAP estimate). Each loss is a mean squared error divided by the same per-state
and per-equation sigmas as the likelihoods, and the weights get the L2 penalty of their
prior (NeuraLUQ applies it to the weights, not the biases). The weights start at random
(Glorot) values set by `--seed`, not at zero as in HMC.

```console
$ geo-stego-py --method pinn --data data/combined_cols.csv \
    --state-noise z=0.3 Y_m1_h=0.3 --pde-sigma f12=2e-5 --infer theta alpha_c alpha_h \
    --train-sampling random --seed 1234 --num-iterations 20000 --learning-rate 0.01
```

The trained weights are treated as one sample, so the outputs are those of an HMC run with
zero std. The loss is printed to stdout every 1000 iterations, and the final loss goes to
`run.log`. On 4 CPUs an iteration takes about 40 ms with 10,000 training points. In short
tests on `combined_cols.csv` (seed 1234, 5000 iterations), a learning rate of 0.01 reached a
lower loss than 0.001.

With the current setup (scalar constants and `--weekly-states z Y_m1_h`), six starting
seeds (1234 and 1 to 5; 50,000 iterations, learning rate 0.01, 25 to 29 min each on 4 CPUs)
reach the same point: theta / (alpha_h + mu_H) = 0.0206 in all six, theta about 0.025,
alpha_h about 1.22, alpha_c 1.726 and R_0 1.615 to 1.620, close to the B-PINN of job
2303829. With theta and the alphas as networks of time, the same six seeds had all fallen to
theta ≈ 2e-10 and alpha_h ≈ 0.002.

#### Starting HMC at the PINN

A PINN run also writes `weights.npz`: its trained weights, in the order of the HMC state.
`--init-weights PATH` starts an HMC chain there instead of at all-zero weights (the
networks and inferred functions must be the same; a mismatch is an error):

```console
$ geo-stego-py --method pinn ... --seed 1234 --num-iterations 50000 --learning-rate 0.01 \
    --out-dir results/pinn_seed_1234
$ geo-stego-py ... --seed 1234 --hmc-adaptation windowed --num-burnin 10000 \
    --init-weights results/pinn_seed_1234/weights.npz
```

From all-zero weights, chain 2 of job 2304137 (`windowed`) never left the start: the slow
windows estimated tiny variances there, and it froze. `scripts/chains.sbatch` now starts
each chain at the PINN trained with the chain's seed.

### Basic reproduction number

Every run computes R_0 from the next-generation operator (Feng 1997; the LaTeX is in
`data/unused/r_0_equation.txt`), in `r_zero.py`:

    R_0c² = (β_M b N_M / (μ_M N_H)) · β_H b (N_S + (1 − θ) σ N_S_m1) / ((α_c + μ_H) N_H)
    R_0h² = (β_M b N_M / (μ_M N_H)) · β_H b θ σ N_S_m1 / ((α_h + μ_H) N_H)
    R_0   = sqrt(R_0c² + R_0h²)

with the disease-free populations N_M = Λ_M/μ_M, N_S = Λ_S/μ_H, N_S_m1 = Λ_S_m1/μ_H and
N_H = N_S + N_S_m1 (the N_H of the ODE). The betas vary in time (and so do θ, α_c, α_h
with `--constant-networks`), so R_0 does too: it is evaluated for every HMC sample
and time, and the others use their fixed value. R_0 depends on b only through β·b, so it is
identifiable even though b is not. At the reference values of `synthetic_cols.csv`,
R_0 = 1.616 (R_0c = 1.613, R_0h = 0.099).

`R_0c.png` and `R_0h.png` show each part over time, and `R_0_contributions.png` shows the
three together with the share of R_0² due to each part (R_0c²/R_0² and R_0h²/R_0², which add
up to 1; computed per sample, then averaged). `run.log` gives the average of each part and
of each share. In job 2281742 R_0c averaged 1.589 and R_0h 0.100, so the classic part made
up 99.6% of R_0².

The `compute_basic_reproduction_numbers` of the Two-Strains-Dengue-HMS-Model solver still
uses an older form: N_H = N_S there, and α_c + α_h in place of α_h + μ_H in R_0h.

### Convergence diagnostics

Every HMC run writes `chain_samples.csv`, `diagnostics.csv`, `traces.png` and
`densities.png` (module `diagnostics`). The network weights themselves are not interpretable, so the diagnostics
use one scalar summary per sample: the average over time of each inferred function and of
R_0c, R_0h and R_0 (`<name>_avg`), the average of theta / (alpha_h + mu_H) when both are
inferred (`theta_ratio_avg`), and the three MSEs. For each one, `diagnostics.csv` gives:

| Column | Meaning |
|---|---|
| `mean`, `sd` | Posterior mean and sd over all samples (of all chains) |
| `r_hat` | Rank-normalized split-R-hat, the larger of its bulk and tail versions (Vehtari et al. 2021); below 1.01 is their threshold |
| `r_hat_classic` | Split-R-hat (Gelman & Shirley, Handbook of MCMC, ch. 6); below 1.1 is theirs |
| `ess_bulk`, `ess_mean` | Effective sample size of the rank-normalized and of the raw draws (Geyer's initial monotone sequence, as in Stan) |
| `mcse_mean`, `mcse_over_sd` | Monte Carlo standard error of the mean, sd / sqrt(`ess_mean`), and its ratio to the sd |
| `mean_chain_1`, ... | The mean of each chain |

Each chain is split in halves, so a single run's R-hat compares the first and second half
of its chain: it detects a chain that is still drifting, but not one stuck in one mode.
`traces.png` shows the trace of each quantity, with its R-hat and ESS, and the moving
acceptance rate; `densities.png`, the histogram of each quantity. `run.log` lists the quantities at or above either threshold.

For R-hat over several chains, run the chains with the same settings and the same
`--split-seed` but different `--seed`, then combine them:

```bash
geo-stego-chains results/chains/seed_1234 results/chains/seed_2027 results/chains/seed_31415
```

It writes `diagnostics.csv`, `traces.png` (one line per chain), `densities.png` (one
histogram per chain on common bins: chains that sample the same posterior overlap, and a
chain that sits apart is what a high R-hat flags), `chains.csv` (each chain's
folder, samples and acceptance rate) and `chains.log` to the folder that holds the chains'
folders (or `--out-dir`). The chains must have the same number of samples. By default every chain
starts from the same point (NeuraLUQ starts HMC with every weight at zero); with
`--init-weights`, as in `scripts/chains.sbatch`, each starts at the PINN of its seed, but
those PINNs land at nearly the same point. Either way the starting points are not
overdispersed, so their R-hat can understate the problem.

Multi-chain runs so far (3 chains each, 4,000 samples, real data with the flags of
`scripts/chains.sbatch`):

| Job | Change | Result |
|---|---|---|
| 2303466 | burn-in 1,000 | R-hat 1.11–1.54; one chain jumped to Y_m1_h's weekly zigzag |
| 2303530 | `--weekly-states z Y_m1_h`, burn-in 10,000 | R-hat 1.19–2.54; theta / (alpha_h + mu_H) wandered from 0.02 to 2.9 |
| 2303829 | theta and the alphas as scalars | alpha_c converged (R-hat 1.015, ESS 469); theta / (alpha_h + mu_H) and R_0h nearly (classic R-hat 1.03 and 1.05); the betas and R_0 did not (R-hat 1.33–1.56, ESS 5–7) |
| 2304137 | `--hmc-adaptation windowed` | acceptance 0.74–0.77; chain 2 froze near the zero-weight start (beta_H 0.0007, data MSE 1.0), so R-hat 1.72–1.99. Chains 1 and 3 alone: R-hat 1.06–1.10 for the betas and R_0 (ESS 22–26), but 1.18 for alpha_c (ESS 15) |

### HMC adaptation

HMC moves every variable with one step size, and the step size must suit the narrowest
direction of the posterior, so the wide directions barely move. `--hmc-adaptation`
chooses how the sampler adapts during burn-in:

- `simple` (the default, and every run up to 2026-12-30): NeuraLUQ's HMC with TensorFlow
  Probability's `SimpleStepSizeAdaptation`. During the first 80% of the burn-in the step
  size is multiplied by 1.01 after each step accepted with probability above 0.75, and
  divided by 1.01 otherwise; then it stays at its last value. Every variable has mass 1.
- `windowed`: `neuraluq.inferences.WindowedHMC`, TensorFlow Probability's
  `PreconditionedHamiltonianMonteCarlo` with a diagonal mass matrix
  (`DiagonalMassMatrixAdaptation`) and a dual-averaging step size
  (`DualAveragingStepSizeAdaptation`, Hoffman & Gelman 2014, target acceptance 0.75),
  adapted in the windows of `tfp.experimental.mcmc.windowed_adaptive_hmc`, as Stan does.
  The step size adapts over the whole burn-in. The mass of each variable is the inverse
  of its posterior variance, estimated in the slow windows (5%, 10%, 20% and 40% of the
  burn-in, after a first fast window of 15%), and each slow window starts a new
  estimate; a last fast window of 10% tunes the step size to the final mass matrix. After
  the burn-in both stay fixed.

A diagonal mass matrix is the same as dividing each variable by its posterior sd and
running plain HMC, so each variable moves in steps of its own size; it does not straighten
correlations, such as the ridge of theta and alpha_h. The number of leapfrog steps stays
`leapfrog_step`, so a step costs about the same as with `simple`. With fewer than 100
burn-in steps the slow windows hold too few samples, so `windowed` refuses them.

Computed after the fact from its `predictions.npz`, job 2281742 (one chain of 4,000
samples) has an R-hat above 1.1 for every quantity except beta_H's classic R-hat (1.004;
its rank-normalized R-hat is 1.157), and a bulk ESS between 2 and 12: the chain is far
from converged, theta_ratio_avg included (R-hat 1.169).

## Real case data

The registered 2010 cases only measure two of the 12 states:

- `z` is the reported classic fever (DF) cases. In the ODE, z = p · (I_1 + I_2 + Y_m1_c):
  the share p of all classic-fever infections that gets registered.
- `Y_m1_h` is the hemorrhagic fever (DHF) cases.

`data/combined_cols.csv` is `data/synthetic_cols.csv` with those two columns replaced by
the real counts (`data/unused/real_cols.csv`); the other 10 states stay synthetic. The
real counts are weekly totals, while the synthetic `z` and `Y_m1_h` are cases per day (the
convention of the search that generated them), so each week's count is divided by 7,
placed at the middle of its week (t = w + 0.5), and interpolated linearly between weeks.
The weekly totals of the result equal the real counts.

Real counts are noisy, so give those two columns a larger data likelihood noise than the
synthetic ones:

```bash
$ geo-stego-py --data data/combined_cols.csv --state-noise z=0.3 Y_m1_h=0.3 --out-dir results/combined
```

With the default `noise` of 0.1 for every state, the predicted `z` and `Y_m1_h` followed
every week-to-week wiggle of the real data. Over the training weeks, the real counts
scatter by about 0.23–0.27 of their std around a 3-week moving average, and by about
0.32–0.37 around the synthetic fit, so 0.3 is a starting value at that level.

The setup that works best so far also infers theta and the alphas, tightens the z equation
(see `equation_sigma` in [Tuning the settings](#tuning-the-settings)), and uses a longer
burn-in:

```bash
$ geo-stego-py --data data/combined_cols.csv --state-noise z=0.3 Y_m1_h=0.3 \
    --pde-sigma f12=2e-5 --infer theta alpha_c alpha_h \
    --train-sampling random --seed 1234 --num-burnin 1000 --num-samples 4000
```

On the cluster with 4,000 samples (job 2281742) it gave an acceptance rate of 0.452,
beta_H 0.0485 and beta_M 0.0406 (regressed 0.0483 and 0.0407), alpha_c 1.789 (1.726) and
an average R_0 of 1.592 (1.616). The data MSE was 0.0048 on the training rows and 0.0049 on
the held-out rows. The same setup with the default 200 samples (job 2266649) gave
beta_H 0.0476, beta_M 0.0403 and alpha_c 1.724. Even at 4,000 samples the data MSE still
falls slowly, and theta and alpha_h move together along the ratio below (the mean theta of
each block of 500 samples goes from 0.010 to 0.034). Only the ratio
theta / (alpha_h + mu_H) is identifiable, not theta and alpha_h separately. With the old
split (`--train-sampling first`), every state levelled off after the end of training at
t = 47.8, and Y_m1_h showed a tail there. The first random-split run, with the default
burn-in of 300 and seed 666, had not converged and sent beta_H to about 0, so check
`diagnostics.csv` and `traces.png` (see [Convergence diagnostics](#convergence-diagnostics))
before trusting a run.

The real `z` and `Y_m1_h` are only observed once a week; the rows between the week middles
are a linear interpolation. By default every training point is a data point for every
state, so with 10,000 training points each real week counts about 385 times. In the
10,000-sample run of that setup (cluster job 2274398) the chain drifted after about 5,000
samples to a state where Y_m1_h follows the week-to-week noise (two humps around
t = 42–45). The held-out MSE could not show it, because the held-out rows lie on the same
interpolation. `--weekly-states` keeps the data likelihood of the named states to their
observed weekly points (t = w + 0.5) in the training range; the other states keep every
training point:

```bash
$ geo-stego-py --data data/combined_cols.csv --state-noise z=0.3 Y_m1_h=0.3 \
    --weekly-states z Y_m1_h --pde-sigma f12=2e-5 --infer theta alpha_c alpha_h \
    --train-sampling random --seed 1234 --num-burnin 1000
```

With the random split, 23 of the 26 weeks fall in the training range for seed 1234.
Leaving out `--weekly-states` gives the earlier setup, which is still the one of the best
run (job 2281742 above). With weekly points, each real week weighs about 385 times less
than before, so the real data barely informs the parameters, and z and Y_m1_h follow
mostly the ODE. Short local tests (600 burn-in steps, 200 samples) had not converged
either with or without `--weekly-states`; it has not yet been tested with a longer run.

### Using your own data

Your dataset must follow the same model: the 12 states of the two-strain dengue model with
secondary hosts, the ODE in `geo_stego_py.ode`, and the transmission rates beta_H(t) and
beta_M(t) as the unknowns.

**File format.** A CSV file with a `time_grid` column and one column per state, named
exactly `M_s`, `M_I1`, `M_I2`, `S`, `I_1`, `I_2`, `R_s`, `S_m1`, `Y_m1_c`, `Y_m1_h`,
`R_s_m1` and `z`. The rows must be sorted by time. By default a random 80% of the rows is
the training range and the rest is held out; with `--train-sampling first` the first 80% is
used for training and the rest tests the forecast (see `geo_stego_py.data.make_training_set`). The total host population is taken from the first
row.

**Model inputs.** Pass your own values to `run_experiment`:

```python
import dataclasses

from geo_stego_py.config import ExperimentConfig, ODEConstants
from geo_stego_py.pipeline import run_experiment

constants = ODEConstants(
    Lambda_M=..., Lambda_S=..., Lambda_S_m1=..., b=..., mu_M=..., mu_H=...,
    alpha_c=..., alpha_h=..., sigma=..., p=..., theta=...,
)
initial_values = {"beta_H": ..., "beta_M": ...}     # where the HMC chain starts
reference_values = {"beta_H": ..., "beta_M": ...}   # drawn as lines in the plots
config = dataclasses.replace(ExperimentConfig(), scale=..., input_shift=..., input_scale=...)
# To also infer theta, alpha_c or alpha_h, add inferred_constants=(...) to the config,
# and an entry for each one to initial_values and reference_values.

run_experiment("data/my_data.csv", "results/my_data_run", config,
               constants=constants, initial_values=initial_values,
               reference_values=reference_values)
```

- `constants` are the fixed parameters of the ODE. Those you don't infer must be right
  for your data; for those you do infer, the value in `constants` is ignored. The defaults
  (`ODE_CONSTANTS`) are the parameters that generated the example dataset.
- `initial_values` are the starting values of the inferred functions. Each function's
  output (network or scalar) is anchored at its initial value, so choose values of the right order of
  magnitude.
- `reference_values` are only used for the reference lines in the plots and the summary
  table. If you don't know the true values, pass your best estimate, such as the initial
  values.

### Tuning the settings

The defaults in `ExperimentConfig` are the values that worked for the example dataset.
For another dataset, or to improve on the example results, expect to change them. Start
from a short run, look at the acceptance rate in the log and at the plots, adjust, and
repeat with longer runs.

| Setting | Default | What to consider |
|---|---|---|
| `scale` | 1e5 | The states are divided by it. Choose it so that the scaled states are of order 1. |
| `input_shift`, `input_scale` | 40, 1/13 | The networks see `(t - input_shift) * input_scale`. Choose them so that your time range becomes about -1 to 1: the example's times run from 27 to 53. A much narrower input range (the earlier `t * 0.01`, 0.27 to 0.53) needs weights far outside the prior to draw an epidemic curve, and the chain gets stuck. |
| `train_sampling` | `"random"` | `"random"`: the training range is a random 80% of the rows (seeded by `seed`), so the data constrains the whole time range and the held-out rows test interpolation. `"first"`: the first 80% of the rows, so the held-out rows test the forecast; the states then level off after the training end. |
| `n_train_points` | 10000 | Points taken from the training range. The log-likelihood sums over every point, so more points make the posterior sharper and need a smaller HMC step. |
| `layers_u` | (1, 20, 20, 12) | The state network. The first and last sizes must stay 1 and 12. |
| `layers_functions` | (1, 20, 1) | The network of each inferred function (the betas, and theta or the alphas with `--constant-networks`). The first and last sizes must stay 1. |
| `prior_sigma_u`, `prior_sigma_functions` | 0.5, 1.0 | Prior std of the network weights. |
| `prior_sigma_constants` | 1.0 | Prior std of the unconstrained scalar of each inferred constant; see [Inferring theta and the alphas](#inferring-theta-and-the-alphas). |
| `noise` | 0.1 | Data likelihood: each state's sigma is `noise` times its std in the training data. Raise it for noisy data. |
| `state_noise` | () | `(state, noise)` pairs that replace `noise` for single states, e.g. `(("z", 0.3), ("Y_m1_h", 0.3))` for columns of real data. If the predictions follow the noise of a column, raise its value; if they miss its trend, lower it. |
| `weekly_states` | () | States of weekly data (`--weekly-states`), e.g. `("z", "Y_m1_h")`: their data likelihood uses only the observed weekly points in the training range, not every training point. See [Real case data](#real-case-data). |
| `pde_sigma`, `pde_sigma_f10` | 0.02, 0.0005 | ODE likelihood sigmas: one for every equation, and a tighter one for f10 (Y_m1_h). Smaller values enforce the ODE more strictly. |
| `equation_sigma` | () | `(equation, sigma)` pairs that replace the ODE likelihood sigma for single equations, e.g. `(("f12", 2e-4),)`. In scaled units f12 (the z equation) is of order 1e-4, so with 0.02 it places almost no constraint on z. |
| `method` | `"hmc"` | `"hmc"`: the B-PINN, sampled with HMC. `"pinn"`: the deterministic PINN, trained with Adam; see [Deterministic PINN](#deterministic-pinn). |
| `num_iterations`, `learning_rate` | 20000, 1e-3 | Adam iterations and learning rate of the deterministic PINN. |
| `num_samples` | 200 | HMC samples kept. More samples give better statistics, but cost time and memory. |
| `hmc_adaptation` | `"simple"` | `"simple"` or `"windowed"`; see [HMC adaptation](#hmc-adaptation). |
| `num_burnin` | 300 | HMC steps discarded at the start. The step size adapts during the first 80% of them (`"simple"`) or all of them (`"windowed"`). |
| `init_time_step` | 1e-4 | Starting HMC step size. If the acceptance rate is near 0, lower it, or use fewer training points. |
| `leapfrog_step` | 50 | Leapfrog steps per HMC step (`--leapfrog-steps`). More steps explore further per sample, but cost time in proportion. |
| `seed` | 666 | Random seed. Runs with the same seed can still differ slightly. |
| `inferred_constants` | () | ODE constants to infer as well as the betas; see [Inferring theta and the alphas](#inferring-theta-and-the-alphas). |
| `constant_networks` | False | True infers them as networks of time instead of scalars (`--constant-networks`). |
| `function_stride` | 100 | The inferred functions are evaluated on every 100th time point. |
| `sample_chunk_size` | 200 | HMC samples predicted at once after sampling. Only the running mean and std of the states and the MSE of each sample are kept, so memory doesn't grow with `num_samples`. Lower it to save memory; the results don't change. |
| `state_chunk_size`, `residual_chunk_size` | 20000, 2000 | Time points predicted at once (for each block of samples). Lower them to save memory; the results don't change. |

An acceptance rate of roughly 0.6–0.8 is a common target for HMC. For the example
dataset, the defaults give 0.39–0.47.

### Running on a GPU

TensorFlow runs on the CPU unless you ask for the GPU. On a machine with an NVIDIA GPU:

1. Install TensorFlow with its CUDA libraries, in the same environment:

    ```bash
    $ pip install "tensorflow[and-cuda]>=2.20,<2.22"
    $ python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
    ```

    The second command should list at least one GPU.

2. Run with `--device gpu`:

    ```bash
    $ geo-stego-py --device gpu --out-dir results/my_gpu_run
    ```

    The run prints the GPUs it found. If TensorFlow sees none, it prints a warning and
    runs on the CPU.

From Python, set `NEURALUQ_DEVICE=gpu` before `geo_stego_py.neuraluq` (or anything that
imports it, such as `geo_stego_py.pipeline`) is first imported. The device is fixed at
that import:

```bash
$ NEURALUQ_DEVICE=gpu python my_script.py
```

With `gpu`, `CUDA_VISIBLE_DEVICES` is left alone, so a cluster scheduler's choice of
GPUs is kept. With `cpu` (the default), it is set to `-1`, which hides every GPU.

A GPU isn't automatically faster here. HMC runs its gradient evaluations one after
another. When each one is small, as with the default settings (a 20-unit network on 10,000
points), the GPU stays mostly idle. It pays off with more training points, bigger networks,
and in the prediction step. Time a short run on both devices with your own settings before
choosing.

### Outputs

Each run writes these files to its output folder:

| File | Contents |
|---|---|
| `functions_summary.csv` | Mean, range and std of each inferred function, and of R_0c, R_0h and R_0, over the training and held-out ranges, with its initial and reference values. With the random split both ranges cover the whole time range, so their rows are nearly equal. |
| `beta_H.png`, `beta_M.png`, and `theta.png`, `alpha_c.png`, `alpha_h.png` when inferred | Each inferred function of time with a ±2 std band and its reference value. Inferred constants (scalars, the default) are drawn instead as the histogram of their samples, with the mean, ±2 std and the reference value (a single line for the PINN); with `--constant-networks` they are functions of time like the betas |
| `comparison_grid.png` | All 12 states, data against prediction |
| `z.png` | z, the reported classic fever cases (z = p · (I_1 + I_2 + Y_m1_c)) |
| `R_0.png` | The basic reproduction number R_0(t), mean ± 2 std over the HMC samples, with its value at the reference parameters and a labelled line at the average of the mean over all times (also in `run.log`). `predictions.npz` also holds R_0, R_0c and R_0h per sample (`*_pred`), mean and std. See [Basic reproduction number](#basic-reproduction-number) |
| `R_0c.png`, `R_0h.png` | The classic and hemorrhagic parts of R_0, mean ± 2 std, with their reference values |
| `R_0_contributions.png` | R_0, R_0c and R_0h together, and the share of R_0² due to each part |
| `y_m1_h.png` | Y_m1_h, the hemorrhagic fever cases |
| `mse_by_sample.csv`, `.png` | Data MSE (training and held-out) and ODE residual MSE for each HMC sample |
| `chain_samples.csv` | HMC only: one row per sample with whether it was accepted and the scalar summaries of [Convergence diagnostics](#convergence-diagnostics) |
| `diagnostics.csv`, `traces.png`, `densities.png` | HMC only: R-hat, ESS and MCSE of this chain, its traces and the histogram of each scalar summary |
| `predictions.npz` | Every prediction, so you can redraw plots without sampling again |
| `weights.npz` | PINN only: the trained weights, to start HMC there (`--init-weights`) |
| `run.log` | The progress log (command-line runs only; see below) |

### Progress log

A command-line run logs each step to stderr and to `run.log` in the output folder. Every
line shows the time and the process's current and peak memory:

```text
2026-12-19 18:53:42 | mem  2.16 GB (peak  2.16) | START predicting the states and the ODE residual
2026-12-19 18:54:15 | mem  7.98 GB (peak  9.10) | samples 1-200 of 200 predicted
```

The log starts with the machine, the software versions, the device, the job's memory
limit and the Slurm settings. It then lists the settings of the run. Each step logs
`START`, then `DONE` with its duration, or `FAILED` if it raised an error. HMC sampling
can't report progress while it runs, so nothing new appears during that step. If a job is
killed, the last `START` line shows the step that was running, and the memory column shows
how close the run was to the limit.

### Memory and run time

Both depend on the dataset and the settings, so measure them with a short run before a
long one. The `run.log` of a run shows the peak memory and the duration of every step.

Memory is dominated by the state predictions of one block of `sample_chunk_size` samples,
which take `sample_chunk_size × rows in the dataset × 12 × 4` bytes (2.7 GB for 200 samples
of the example dataset). While they are joined from their chunks, two copies exist at once,
and the ODE residual of the block is held as well. The predictions are made a block at a
time and only their running statistics are kept, so the peak (about 10 GB for the example
dataset) doesn't grow with `num_samples`. The HMC samples themselves are small (about 4 KB
each with five inferred functions), as are the per-sample function predictions saved in
`predictions.npz` (about 0.1 GB per 1,000 samples). Run time is dominated by HMC sampling, which grows with
`num_burnin + num_samples`, `leapfrog_step` and `n_train_points`, and by about 3% for
each function inferred besides the betas.

For example, the example dataset (280,000 rows) with the default settings:

| | Example value |
|---|---|
| Peak memory | about 7.6 GB |
| State predictions | 2.7 GB (200 samples) |
| HMC sampling | 10–15 minutes on 4 CPU cores |
| Whole run | 11–18 minutes |
| Acceptance rate | 0.39–0.47 |

### Running on a Slurm cluster

Request more memory than your run's peak. Many clusters give far less by default, and
Slurm kills a job that exceeds its request (`oom_kill event`). Measure the peak with a
short run first, or use the formula above. The script below requests 16 GB, which fits
the example dataset with the default settings. Adjust `--mem`, `--time` and the run's
options to your own case.

```bash
#!/bin/bash
#SBATCH --job-name=geo-stego
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=slurm-%j.out

cd "$SLURM_SUBMIT_DIR"          # the repository root
source .venv/bin/activate
geo-stego-py --out-dir "results/run_$SLURM_JOB_ID"
```

After a job ends, `sacct -j <job id> --format=JobID,State,Elapsed,ReqMem,MaxRSS` shows
how much memory it requested and how much it used.

**Several chains.** `scripts/chains.sbatch` runs eight chains of the current setup (scalar
constants, `--weekly-states z Y_m1_h`, `windowed` adaptation, burn-in 10,000, 4,000
samples) as a job array (seeds 1234, 2027, 31415, 4242, 777, 9001, 2718 and 1618, all with `--split-seed 1234`;
up to job 2307610 it ran only the first three). Each
task first trains the deterministic PINN with its seed, in
`results/chains_<array job id>/pinn_seed_<seed>/`, and starts its chain at the PINN's weights,
in `results/chains_<array job id>/seed_<seed>/`; `PINN_START=0` skips the PINN and starts at
all-zero weights, as runs up to job 2304137 did. `PDE_SIGMA` (default `f12=2e-5`) holds the
`--pde-sigma` pairs and reaches both the PINN and the chain; an ODE sigma given as an
argument would reach only the chain. Submit it from the repository root with

```bash
scripts/submit_chains.sh
```

which also queues `geo-stego-chains` to run once all of them have succeeded, writing the
diagnostics over the chains to `results/chains_<array job id>/`. If the cluster runs the
tasks at once, they take about as long as one run (54 to 62 min for 4,000 samples,
job 2303466). Arguments of `submit_chains.sh` go to `geo-stego-py` (they replace an option
the script already sets), and `OUT_PREFIX` replaces `chains` in the folder name:

```bash
OUT_PREFIX=pinn_start bash scripts/submit_chains.sh
PINN_START=0 OUT_PREFIX=windowed bash scripts/submit_chains.sh   # like job 2304137
OUT_PREFIX=simple bash scripts/submit_chains.sh --hmc-adaptation simple
PDE_SIGMA="f12=2e-5 f10=2e-5" OUT_PREFIX=f10_strict bash scripts/submit_chains.sh --leapfrog-steps 150 --num-burnin 5000
```

Before 2026-12-31 the script set only the data flags and a burn-in of 1,000, and the runs
added the rest: job 2303829 was `--weekly-states z Y_m1_h --num-burnin 10000` on top of it.

The scripts use the account, the partition and the Python module (`python/3.12.3`) of the
cluster they were written for; change them for yours. Submit the R-hat job while the chains
are still queued or running: once they have ended Slurm soon forgets them, refuses the
dependency (`Job dependency problem`), and `geo-stego-chains` has to be run by hand.

**Long runs.** On the cluster, an HMC step of the best setup above (10,000 training points,
50 leapfrog steps, five inferred functions) took about 1.2 s on one CPU, so the sampling
time is about `1.2 s × (num_burnin + num_samples)`. HMC shows no progress while it runs and
a job killed at its time limit loses everything, so ask for about twice that. Predicting
the states and the ODE residual afterwards took about 33 s per 200 samples. Memory does
not grow with `num_samples`, so 10,000 samples need about the same as 200 (about 10 GB;
ask for 32 GB to be safe). For example, `--num-burnin 1000 --num-samples 10000` takes
about 3.7 h of sampling and 30 min of predictions: ask for `--time=08:00:00`. Check
`usable CPUs` at the top of `run.log`: if it says 1, the job got one CPU whatever
`--cpus-per-task` says. With `--cpus-per-task=8` (jobs 2274398 and 2281742) a step took
0.59 s and 200 samples were predicted in about 10.5 s: after 1,000 burn-in steps, 4,000
samples took 54 min in all and 10,000 samples 1 h 57 min, with a peak of about 9.4 GB.

## Layout

| Module | Contents |
|---|---|
| `config` | State names, `ODEConstants`, `ExperimentConfig`, which constants can be inferred, and the defaults for the example dataset |
| `data` | Loading a dataset, the 80% train split (random or by time), thinning and scaling |
| `ode` | The 13 ODE residuals |
| `model` | Processes, likelihoods and the HMC sampler; the deterministic PINN's losses and Adam training |
| `predict` | Predictions (graphs built once, chunked over time points and streamed over blocks of samples), running state statistics and summaries |
| `diagnostics` | R-hat, ESS and MCSE of the scalar summaries of the samples |
| `plotting` | Figures |
| `pipeline`, `cli` | The full experiment and its command line |
| `chains` | `geo-stego-chains`: the diagnostics over several chains |
| `neuraluq` | The vendored NeuraLUQ (see [Differences from NeuralUQ](#differences-from-neuraluq)) |

`scripts/` holds the Slurm scripts for several chains. `results/` holds the outputs of every run, including the earlier experiments. It isn't
tracked by git.

## Differences from NeuralUQ

`src/geo_stego_py/neuraluq/` is a simplified copy of
[NeuralUQ](https://github.com/Crunch-UQ4MI/neuraluq) 0.1.0b0. It uses relative imports
throughout, so it can't be confused with a pip-installed NeuralUQ.

Changes made in this project (code changes are marked `geo_stego_py change` in comments):

| Date | File | Change |
|---|---|---|
| 2026-12-05 | `setup.py` | Removed: the copy is installed as part of `geo_stego_py` |
| 2026-12-24 | `variables/variables.py`, `variables/fnn.py`, `variables/__init__.py` | `_Trainable` and `fnn.Trainable` re-enabled (uncommented), for the deterministic PINN |
| 2026-12-24 | `likelihoods.py` | `MSE` re-enabled (uncommented), for the deterministic PINN |
| 2026-12-24 | `inferences/inference.py`, `inferences/ensemble.py`, `inferences/__init__.py` | `Optimizer` re-enabled (uncommented) and `ensemble.py` copied from NeuralUQ with `SEns` commented out, so that `DEns` can train the deterministic PINN |
| 2026-12-24 | `utils.py` | `batch_samples` re-enabled (uncommented); `DEns` uses it |
| 2026-12-30 | `inferences/mcmc.py`, `inferences/__init__.py` | `WindowedHMC` added: HMC with a diagonal mass matrix and a dual-averaging step size, built from TensorFlow Probability's windowed adaptation kernel; see [HMC adaptation](#hmc-adaptation) |
| 2026-12-05 | `config.py` | `set_device` accepts `"gpu"`, which leaves `CUDA_VISIBLE_DEVICES` as it is. The device is read from the `NEURALUQ_DEVICE` environment variable, with `"cpu"` as the default. Before this change, the copy always ran on the CPU. |

Simplifications the copy already had (the code is commented out, not deleted):

- **Inference:** HMC, `WindowedHMC` (added on 2026-12-30), and `DEns` for the
  deterministic PINN (re-enabled on 2026-12-24).
  Snapshot ensembles (`SEns`), variational inference (`VI`) and the `LD`, `MALA` and
  `NUTS` samplers are disabled.
- **Variables and surrogates:** only FNNs, Bayesian (`variables.fnn.Samplable`) or, since
  2026-12-24, trainable (`variables.fnn.Trainable`), and FNN surrogates. `Variational`,
  `MCD`, `pfnn`, `const` and `pconst` variables and the `Generator` and `DeepONet`
  surrogates are disabled.
- **Other modules:** `calibrations` and `metrics` are not imported, the `MSE_operator` loss
  is disabled (`MSE` was re-enabled on 2026-12-24), and so is the older
  `Process`/`DeterministicProcess` implementation in `process.py`.

Record any further change to the copy in the first table, and mark it in the code.

## Tests

```bash
$ pytest -m "not slow"     # unit tests, a few seconds
$ pytest                   # also a short end-to-end HMC run (~1 min)
$ GEO_STEGO_RESULTS=results/my_run pytest tests/test_pipeline.py   # compare a full run to the baseline
```

The baseline test only applies to the example dataset with the default settings of
2026-11-27, which used the old split by time: compare against a run made with
`--train-sampling first`. It checks that code changes don't change the results.

## Contributing

Interested in contributing? Check out the contributing guidelines. Please note that this project is released with a Code of Conduct. By contributing to this project, you agree to abide by its terms.

## License

`geo_stego_py` was created by Manuel Cota. It is licensed under the terms of the MIT license,
except for `src/geo_stego_py/neuraluq/`. That folder is a modified copy of NeuralUQ, which
belongs to its authors: the MIT license doesn't cover it. NeuralUQ's repository doesn't
state a license.

## Credits

The Bayesian inference in `geo_stego_py` is done by a modified copy of
[NeuralUQ](https://github.com/Crunch-UQ4MI/neuraluq), by Zongren Zou, Xuhui Meng,
Apostolos F. Psaros and George Em Karniadakis (Brown University). The changes are listed in
[Differences from NeuralUQ](#differences-from-neuraluq). If you use this package in your
work, please cite NeuralUQ:

> Z. Zou, X. Meng, A. F. Psaros and G. E. Karniadakis. NeuralUQ: A comprehensive library
> for uncertainty quantification in neural differential equations and operators. *SIAM
> Review* 66(1), 161–190 (2024). https://doi.org/10.1137/22M1518189

```bibtex
@article{zou2024neuraluq,
  title={NeuralUQ: A Comprehensive Library for Uncertainty Quantification in Neural Differential Equations and Operators},
  author={Zou, Zongren and Meng, Xuhui and Psaros, Apostolos F and Karniadakis, George E},
  journal={SIAM Review},
  volume={66},
  number={1},
  pages={161--190},
  year={2024},
  publisher={SIAM}
}
```

`geo_stego_py` was created with [`cookiecutter`](https://cookiecutter.readthedocs.io/en/latest/) and the `py-pkgs-cookiecutter` [template](https://github.com/py-pkgs/py-pkgs-cookiecutter).
