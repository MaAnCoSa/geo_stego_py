# geo_stego_py

Bayesian physics-informed neural networks (B-PINNs) for a two-strain dengue model with
secondary hosts. From synthetic ODE data, the package infers the transmission rates
beta_H(t) and beta_M(t) with Hamiltonian Monte Carlo, and quantifies their uncertainty.

It ships a simplified, vendored copy of [NeuralUQ](https://github.com/Crunch-UQ4MI/neuraluq)
as `geo_stego_py.neuraluq`.

## Requirements

- Python 3.12
- Linux or macOS. TensorFlow runs in TF1 compatibility mode, on the CPU by default, so no
  GPU or CUDA is needed. CUDA warnings at start-up are harmless. An NVIDIA GPU can be used
  instead: see [Running on a GPU](#running-on-a-gpu).
- About 8 GB of free RAM for a full run (it peaks at about 7.6 GB).

The Python dependencies (NumPy, pandas, Matplotlib, TensorFlow 2.20–2.21, TensorFlow
Probability 0.25 and tf_keras) are declared in `pyproject.toml` and installed
automatically by either method below.

## Installation

1. Clone the repository. The training data, `data/solution.csv` (65 MB), comes with it.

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

`python -m geo_stego_py --out-dir results/my_run` does the same. A full run takes 11–18
minutes. Before a full run, a quick smoke run (under a minute) is a good check:

```bash
$ geo-stego-py --n-train-points 2000 --num-samples 10 --num-burnin 20 --out-dir results/smoke
```

| Option | Default | Meaning |
|---|---|---|
| `--data` | `data/solution.csv` | The synthetic ODE solution |
| `--out-dir` | `results/run_<timestamp>` | Where the outputs go; created if missing |
| `--overwrite` | off | Allow writing into a folder that already holds results |
| `--device` | `cpu` | `cpu` or `gpu`; see [Running on a GPU](#running-on-a-gpu) |
| `--n-train-points` | 10000 | Training points, taken from the first 80% of the time range |
| `--num-samples` | 200 | HMC samples kept |
| `--num-burnin` | 300 | HMC burn-in steps, which are discarded |

To keep earlier results from being lost, a run stops with an error if `--out-dir`
already holds results, unless you pass `--overwrite`.

### From Python

`ExperimentConfig` holds every setting: network layers, prior sigmas, likelihood sigmas,
HMC parameters and chunk sizes. Change any of them with `dataclasses.replace`:

```python
import dataclasses

from geo_stego_py.config import ExperimentConfig
from geo_stego_py.pipeline import run_experiment

config = dataclasses.replace(ExperimentConfig(), num_samples=100)
result = run_experiment("data/solution.csv", "results/my_run", config)
print(result["acceptance_rate"])
print(result["functions_summary"])
```

The fixed ODE constants are in `geo_stego_py.config.ODE_CONSTANTS`. From Python the
device comes from the `NEURALUQ_DEVICE` environment variable (see below).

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
another, and with the default settings each one is small (a 20-unit network on 10,000
points), so the GPU stays mostly idle. It pays off with more training points, bigger
networks, and in the prediction step. Time a short run on both devices before choosing.

### Outputs

Each run writes these files to its output folder:

| File | Contents |
|---|---|
| `functions_summary.csv` | Mean, range and std of beta_H(t) and beta_M(t) over the training and held-out ranges, with their initial and reference values |
| `beta_H.png`, `beta_M.png` | Each inferred function with a ±2 std band and its reference value |
| `comparison_grid.png` | All 12 states, data against prediction |
| `infected_sum.png` | I_1 + I_2 + Y_m1_c |
| `M_s_test.png` | Susceptible mosquitoes M_s |
| `mse_by_sample.csv`, `.png` | Data MSE (training and held-out) and ODE residual MSE for each HMC sample |
| `predictions.npz` | Every prediction, so you can redraw plots without sampling again |

## Layout

| Module | Contents |
|---|---|
| `config` | State names, the fixed ODE constants, initial and reference values, `ExperimentConfig` |
| `data` | Loading `solution.csv`, the 80% train split, thinning and scaling |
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

## Contributing

Interested in contributing? Check out the contributing guidelines. Please note that this project is released with a Code of Conduct. By contributing to this project, you agree to abide by its terms.

## License

`geo_stego_py` was created by Manuel Cota. It is licensed under the terms of the MIT license.

## Credits

`geo_stego_py` was created with [`cookiecutter`](https://cookiecutter.readthedocs.io/en/latest/) and the `py-pkgs-cookiecutter` [template](https://github.com/py-pkgs/py-pkgs-cookiecutter).
