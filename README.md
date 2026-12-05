# geo_stego_py

Bayesian physics-informed neural networks (B-PINNs) for a two-strain dengue model with
secondary hosts. From synthetic ODE data, the package infers the transmission rates
beta_H(t) and beta_M(t) with Hamiltonian Monte Carlo, and quantifies their uncertainty.

It ships a simplified, vendored copy of [NeuralUQ](https://github.com/Crunch-UQ4MI/neuraluq)
as `geo_stego_py.neuraluq`. The NeuralUQ package from pip is never used.

## Installation

```bash
$ poetry install          # or: pip install -e .
```

Needs Python 3.12, TensorFlow 2.20–2.21, TensorFlow Probability 0.25 and tf_keras.
TensorFlow runs on the CPU in TF1 compatibility mode.

## Usage

From the repository root:

```bash
$ geo-stego-py --out-dir results/my_run          # or: python -m geo_stego_py ...
```

Options: `--data` (default `data/solution.csv`), `--out-dir` (default
`results/run_<timestamp>`), `--n-train-points`, `--num-samples`, `--num-burnin` and
`--overwrite`. A full run takes about 11 minutes and peaks at about 7.6 GB of RAM. A
quick smoke run:

```bash
$ geo-stego-py --n-train-points 2000 --num-samples 10 --num-burnin 20 --out-dir results/smoke
```

From Python:

```python
from geo_stego_py.config import ExperimentConfig
from geo_stego_py.pipeline import run_experiment

result = run_experiment("data/solution.csv", "results/my_run", ExperimentConfig())
print(result["acceptance_rate"], result["functions_summary"])
```

Each run writes `functions_summary.csv`, `predictions.npz`, `beta_H.png`, `beta_M.png`,
`comparison_grid.png`, `infected_sum.png`, `M_s_test.png` and `mse_by_sample.{csv,png}`.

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
| `neuraluq` | The vendored NeuraLUQ, left unchanged |

`results/` holds the outputs of every run, including the earlier experiments. It isn't
tracked by git.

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
