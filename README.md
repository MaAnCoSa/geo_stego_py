# geo_stego_py

Bayesian physics-informed neural networks (B-PINNs) for a two-strain dengue model with
secondary hosts. From time series of the model's 12 states, the package infers the
transmission rates beta_H(t) and beta_M(t) with Hamiltonian Monte Carlo (HMC), and
quantifies their uncertainty. Optionally, it also infers theta, alpha_c and alpha_h,
which are otherwise fixed constants of the ODE (see
[Inferring theta and the alphas](#inferring-theta-and-the-alphas)).

The repository includes an example dataset, `data/solution.csv`: a synthetic solution of
the model, used in the thesis this package was written for. The default settings were
tuned for that dataset. You can run the package on any dataset that follows the same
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

1. Clone the repository. The example dataset, `data/solution.csv` (65 MB), comes with it.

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

Run from the repository root (the default data path, `data/solution.csv`, is relative to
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
| `--data` | `data/solution.csv` | The dataset (see [Using your own data](#using-your-own-data)) |
| `--out-dir` | `results/run_<timestamp>` | Where the outputs go; created if missing |
| `--overwrite` | off | Allow writing into a folder that already holds results |
| `--device` | `cpu` | `cpu` or `gpu`; see [Running on a GPU](#running-on-a-gpu) |
| `--infer` | none | ODE constants to infer as well as the betas: any of `theta`, `alpha_c`, `alpha_h` |
| `--n-train-points` | 10000 | Training points, taken from the first 80% of the time range |
| `--num-samples` | 200 | HMC samples kept |
| `--num-burnin` | 300 | HMC burn-in steps, which are discarded |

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
result = run_experiment("data/solution.csv", "results/my_run", config)
print(result["acceptance_rate"])
print(result["functions_summary"])
```

`run_experiment` also takes the ODE constants, the initial values and the reference
values, which you need for your own data (see below). From Python, the device comes from
the `NEURALUQ_DEVICE` environment variable (see [Running on a GPU](#running-on-a-gpu)).

### Inferring theta and the alphas

By default, only beta_H(t) and beta_M(t) are inferred, and every other parameter of the
ODE is fixed at its value in `ODE_CONSTANTS`. With `--infer`, any of `theta`, `alpha_c`
and `alpha_h` is inferred too, the same way as the betas: as a small neural network of
time, with its own starting value and a reference line in the plots.

```bash
$ geo-stego-py --infer theta alpha_c alpha_h --out-dir results/five_functions
```

From Python, set `inferred_constants` in `ExperimentConfig`:

```python
config = dataclasses.replace(ExperimentConfig(), inferred_constants=("theta", "alpha_c", "alpha_h"))
```

| Function | Starting value (`INITIAL_VALUES`) | Reference (`REFERENCE_VALUES`) | Output |
|---|---|---|---|
| beta_H | 0.95 | 0.0403569 | positive |
| beta_M | 0.01503 | 0.0189560 | positive |
| theta | 0.05 | 0.112116 | between 0 and 1 |
| alpha_c | 1.1655 | 0.83432462 | positive |
| alpha_h | 1.1655 | 0.76889649 | positive |

The references are the example dataset's values. The alphas start at a literature value
(1.1655) rather than at their reference, so the run has to find the reference on its
own.

Things to expect:

- **Run time.** Each extra function adds about 3% to the sampling time, so all three add
  about 9%. The functions' networks are small; nearly all the time goes into the state
  network.
- **Short runs.** With the inferred constants starting far from their true values, short
  runs often accept no proposals at all (acceptance rate 0), because the step size has no
  time to adapt. The smoke-run command above gives 0 with `--infer theta alpha_c alpha_h`.
  Use a few hundred burn-in steps or more before judging the results.
- **What can be recovered.** In an earlier run on the example dataset that inferred all
  three (and also p), alpha_c was recovered (0.836 against 0.834), but alpha_h (0.572
  against 0.769) and theta (0.085 against 0.112) were not. Both act mainly through the
  equation for Y_m1_h (f10), whose terms are very small. The tighter likelihood sigma for
  f10 (`pde_sigma_f10`) was tuned for this case.

### Using your own data

Your dataset must follow the same model: the 12 states of the two-strain dengue model with
secondary hosts, the ODE in `geo_stego_py.ode`, and the transmission rates beta_H(t) and
beta_M(t) as the unknowns.

**File format.** A CSV file with a `time_grid` column and one column per state, named
exactly `M_s`, `M_I1`, `M_I2`, `S`, `I_1`, `I_2`, `R_s`, `S_m1`, `Y_m1_c`, `Y_m1_h`,
`R_s_m1` and `z`. The rows must be sorted by time. The first 80% of the rows are used for
training and the rest is held out to test the forecast; this split is fixed in
`geo_stego_py.data.train_split_index`. The total host population is taken from the first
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
config = dataclasses.replace(ExperimentConfig(), scale=..., input_scale=...)
# To also infer theta, alpha_c or alpha_h, add inferred_constants=(...) to the config,
# and an entry for each one to initial_values and reference_values.

run_experiment("data/my_data.csv", "results/my_data_run", config,
               constants=constants, initial_values=initial_values,
               reference_values=reference_values)
```

- `constants` are the fixed parameters of the ODE. Those you don't infer must be right
  for your data; for those you do infer, the value in `constants` is ignored. The defaults (`ODE_CONSTANTS`) were regressed from the example
  dataset.
- `initial_values` are the starting values of the inferred functions. Each network's
  output is anchored at its initial value, so choose values of the right order of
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
| `input_scale` | 0.01 | Time is multiplied by it before entering the networks. Choose it so that the scaled times are of order 1. The example's times run from 27 to 53. |
| `n_train_points` | 10000 | Points taken from the training range. The log-likelihood sums over every point, so more points make the posterior sharper and need a smaller HMC step. |
| `layers_u` | (1, 20, 20, 12) | The state network. The first and last sizes must stay 1 and 12. |
| `layers_functions` | (1, 20, 1) | The network of each inferred function (the betas, and theta or the alphas if inferred). The first and last sizes must stay 1. |
| `prior_sigma_u`, `prior_sigma_functions` | 0.5, 1.0 | Prior std of the network weights. |
| `noise` | 0.1 | Data likelihood: each state's sigma is `noise` times its std in the training data. Raise it for noisy data. |
| `pde_sigma`, `pde_sigma_f10` | 0.02, 0.0005 | ODE likelihood sigmas: one for every equation, and a tighter one for f10 (Y_m1_h). Smaller values enforce the ODE more strictly. |
| `num_samples` | 200 | HMC samples kept. More samples give better statistics, but cost time and memory. |
| `num_burnin` | 300 | HMC steps discarded at the start. The step size adapts during the first 80% of them. |
| `init_time_step` | 1e-4 | Starting HMC step size. If the acceptance rate is near 0, lower it, or use fewer training points. |
| `leapfrog_step` | 50 | Leapfrog steps per HMC step. More steps explore further per sample, but cost time. |
| `seed` | 666 | Random seed. Runs with the same seed can still differ slightly. |
| `inferred_constants` | () | ODE constants to infer as well as the betas; see [Inferring theta and the alphas](#inferring-theta-and-the-alphas). |
| `function_stride` | 100 | The inferred functions are evaluated on every 100th time point. |
| `state_chunk_size`, `residual_chunk_size` | 20000, 2000 | Points predicted at once. Lower them to save memory; the results don't change. |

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
| `functions_summary.csv` | Mean, range and std of each inferred function over the training and held-out ranges, with its initial and reference values |
| `beta_H.png`, `beta_M.png`, and `theta.png`, `alpha_c.png`, `alpha_h.png` when inferred | Each inferred function with a ±2 std band and its reference value |
| `comparison_grid.png` | All 12 states, data against prediction |
| `infected_sum.png` | I_1 + I_2 + Y_m1_c |
| `M_s_test.png` | Susceptible mosquitoes M_s |
| `mse_by_sample.csv`, `.png` | Data MSE (training and held-out) and ODE residual MSE for each HMC sample |
| `predictions.npz` | Every prediction, so you can redraw plots without sampling again |
| `run.log` | The progress log (command-line runs only; see below) |

### Progress log

A command-line run logs each step to stderr and to `run.log` in the output folder. Every
line shows the time and the process's current and peak memory:

```text
2026-12-05 05:35:42 | mem  1.15 GB (peak  1.17) | START predicting the states
2026-12-05 05:35:43 | mem  1.19 GB (peak  1.19) | states chunk 1/14: points 0-20000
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

Memory is dominated by the state predictions, which take
`num_samples × rows in the dataset × 12 × 4` bytes. While they are joined from their
chunks, two copies exist at once, so the peak is about twice that, plus about 2.5 GB.
For the example dataset this is about 2.5 GB + 27 MB per sample. HMC sampling itself
needs much less. Run time is dominated by HMC sampling, which grows with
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

## Layout

| Module | Contents |
|---|---|
| `config` | State names, `ODEConstants`, `ExperimentConfig`, which constants can be inferred, and the defaults for the example dataset |
| `data` | Loading a dataset, the 80% train split, thinning and scaling |
| `ode` | The 13 ODE residuals |
| `model` | Processes, likelihoods and the HMC sampler |
| `predict` | Chunked predictions and summaries |
| `plotting` | Figures |
| `pipeline`, `cli` | The full experiment and its command line |
| `neuraluq` | The vendored NeuraLUQ (see [Differences from NeuralUQ](#differences-from-neuraluq)) |

`results/` holds the outputs of every run, including the earlier experiments. It isn't
tracked by git.

## Differences from NeuralUQ

`src/geo_stego_py/neuraluq/` is a simplified copy of
[NeuralUQ](https://github.com/Crunch-UQ4MI/neuraluq) 0.1.0b0. It uses relative imports
throughout, so it can't be confused with a pip-installed NeuralUQ.

Changes made in this project (code changes are marked `geo_stego_py change` in comments):

| Date | File | Change |
|---|---|---|
| 2026-12-05 | `setup.py` | Removed: the copy is installed as part of `geo_stego_py` |
| 2026-12-05 | `config.py` | `set_device` accepts `"gpu"`, which leaves `CUDA_VISIBLE_DEVICES` as it is. The device is read from the `NEURALUQ_DEVICE` environment variable, with `"cpu"` as the default. Before this change, the copy always ran on the CPU. |

Simplifications the copy already had (the code is commented out, not deleted):

- **Inference:** only HMC. Deep ensembles (`DEns`, `SEns`), variational inference (`VI`)
  and the `LD`, `MALA` and `NUTS` samplers are disabled, as is the `Optimizer` class.
- **Variables and surrogates:** only Bayesian FNNs (`variables.fnn.Samplable`) and FNN
  surrogates. `Trainable`, `Variational`, `MCD`, `pfnn`, `const` and `pconst` variables
  and the `Generator` and `DeepONet` surrogates are disabled.
- **Other modules:** `calibrations` and `metrics` are not imported, the `MSE` and
  `MSE_operator` losses are disabled, and so is the older `Process`/`DeterministicProcess`
  implementation in `process.py`.

Record any further change to the copy in the first table, and mark it in the code.

## Tests

```bash
$ pytest -m "not slow"     # unit tests, a few seconds
$ pytest                   # also a short end-to-end HMC run (~1 min)
$ GEO_STEGO_RESULTS=results/my_run pytest tests/test_pipeline.py   # compare a full run to the baseline
```

The baseline test only applies to the example dataset with the default settings. It
checks that code changes don't change the results.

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
