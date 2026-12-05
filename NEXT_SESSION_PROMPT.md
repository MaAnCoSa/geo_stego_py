# Context for continuing work on geo_stego_py (B-PINN thesis code)

## Status 2026-12-05: restructure DONE (branch `restructure`, history rewritten)

- Package modules: `config` (constants, `ExperimentConfig`), `data`, `ode` (`ode_residuals`, `sird`),
  `model` (`build_processes`, `build_model`, `build_and_sample`), `predict`, `plotting`, `pipeline`
  (`run_experiment`), `cli` (`geo-stego-py` / `python -m geo_stego_py`). Vendored NeuraLUQ is
  `geo_stego_py.neuraluq`. Changes to it are listed in the README's "Differences from NeuralUQ" section:
  `setup.py` removed, and `config.py` takes the device from NEURALUQ_DEVICE (default cpu; `--device gpu` in the CLI),
  added with the user's OK for later runs on a GPU cluster. Old script: `results/betas_2026-11-27/geo_stego_py.py`.
- Run: `source /home/manuel/Documents/tesis/neuraluq/.venv/bin/activate` (package installed editable there,
  plus pytest and git-filter-repo), then `geo-stego-py --out-dir results/<name>` from the repo root (any cwd works with --data).
- Tests: `pytest -m "not slow"` (33 tests, ~20 s), `pytest` adds a 40 s HMC smoke run,
  `GEO_STEGO_RESULTS=results/<run> pytest tests/test_pipeline.py` checks a full run against the baseline.
- Outputs live in `results/` (git-ignored): betas_2026-11-27 (baseline), refactor_2026-12-05 (first run of the
  new code), and the old runs buggy_sird_2026-10-31, constants_2026-11-04, functions_2026-11-04, six_functions_2026-11-27.
- Regression: refactor run gave beta_H 0.040191, beta_M 0.019036 (train means), MSE train 7.6e-4, held-out 0.151,
  ODE 1.29e-6; acceptance 0.465, sampling 14.6 min (baseline 0.39, 10.0 min). The old and new code give a
  bit-identical log-posterior at the same states, so that difference is run-to-run variation.
- Pre-rewrite backup of the whole repo: `/home/manuel/Documents/tesis/geo_stego_py_pre-rewrite_2026-12-05.bundle`.
- Cluster: the user runs on a Slurm cluster (Python 3.12 there via module/uv). A first job was OOM-killed
  (job 2253186); `logs.py` was added so each step logs its duration and memory to stderr and `run.log`.
  Likely cause: the job's --mem below the ~8 GB peak. README has an sbatch example with --mem=16G.
- Not done: `predictions` still holds the full `u_pred` (memory idea below); `docs/example.ipynb` is still the template stub.

The rest of this file is the brief that the restructure followed.

State as of 2026-12-05. The last full run was on 2026-11-27. Read `src/geo_stego_py/geo_stego_py.py` before acting, because it may have been edited since.

## Goal of the next session: restructure the project, with no model changes

The next session reorganizes the code and outputs into a clean package that follows Test Driven Development (TDD).
- Keep the layout from the "Python Packages" book (Beuzen and Timbers, py-pkgs.org): `src/` layout, poetry `pyproject.toml`, `tests/`, `docs/` built with Sphinx and autoapi, plus README, CHANGELOG, CONTRIBUTING, CONDUCT and LICENSE. The project was created from the `py-pkgs-cookiecutter` template.
- Keep the vendored NeuraLUQ in the package, exactly as it is. It's a simplified, lighter copy of the NeuralUQ library. Installing or using `geo_stego_py` must never need the real NeuralUQ from pip.
- Behaviour must not change. The refactored code has to reproduce the current results; see "Regression baseline" below.
- Ask the user before any change to the model, the priors, the likelihood sigmas or the HMC settings.

## Current layout and what is wrong with it

The repo root is `/home/manuel/Documents/tesis/geo_stego_py/`. It's a git repo with 3 commits; the latest is `e28f9ea Improved memory usage.`

```
pyproject.toml          poetry, python ^3.12, and NO dependencies declared
README.md               cookiecutter stub; Usage is "TODO"
CHANGELOG.md CONDUCT.md CONTRIBUTING.md LICENSE .readthedocs.yml
data/solution.csv       65 MB of synthetic ODE output. Also COVID19_Italy_train.mat and
                        frecuency_per_week_{DF,DHF}.dat, which are leftovers and unused.
docs/                   Sphinx with autoapi on ../src, plus example.ipynb (template stub)
tests/test_geo_stego_py.py   only `from geo_stego_py import geo_stego_py`, with no real tests
src/geo_stego_py/
  __init__.py           reads __version__ from installed package metadata
  geo_stego_py.py       697 lines: the whole pipeline as one script under `if __name__ == "__main__"`
  neuraluq/             the vendored library (see below)
  requirements.txt      pip freeze; it includes NeuralUQ==0.1.0b0, which must be removed
  *.png *.csv predictions.npz run_*.log   outputs of the latest run, written into the package dir
  previous_run_*/       4 folders of old outputs, 56–72 MB each
  .venv/                a second 2.5 GB venv (TF 2.21, no neuraluq); it's git-ignored and appears unused
```

Problems to fix:
1. **The vendored NeuraLUQ is only used by accident.** The script does `import neuraluq as neuq`, which is a top-level import. That only resolves to `src/geo_stego_py/neuraluq/` because the script is run from its own directory. From anywhere else, including pytest and an installed package, it resolves to the real NeuralUQ that is pip-installed in `/home/manuel/Documents/tesis/neuraluq/.venv` (this was verified). Fix:
   - change the import to `from geo_stego_py import neuraluq as neuq`, or a relative import;
   - remove NeuralUQ from the requirements;
   - add a test that asserts `neuq.__file__` is inside the `geo_stego_py` package.

   The vendored copy already uses relative imports internally. Its own `neuraluq/setup.py` is a leftover and should probably go, which would be the only change to that folder; ask first.
2. **No dependencies are declared** in `pyproject.toml`. The runtime needs are numpy, pandas, scipy, matplotlib, tensorflow (2.20/2.21), tensorflow-probability 0.25 and tf_keras. `scipy` is only imported as `sio` and is unused. pytest isn't installed in either venv, and poetry isn't on PATH.
3. **Outputs live inside the package** and are committed to git, which is why `.git` is 227 MB: the `.npz` files, PNGs and old runs. They should move to a `results/` (or similar) folder outside `src/`, be git-ignored or stored elsewhere, and have the git history decided with the user. **Don't delete the old runs**: they're the thesis record. Move them and ask about rewriting history.
4. **Data path and cwd coupling**: `load_data()` reads the relative path `../../data/solution.csv`, and every output is written to the cwd. Pass the paths in as arguments instead.
5. **Everything is in one script**:
   - Constants are module globals, and `sird()` reads them as globals.
   - The model builder is named `Samplable`, which is confusing because it clashes with `neuq_vars.fnn.Samplable`.
   - The postprocessing and plotting are a long `__main__` block.
   - About 250 lines are dead commented-out code: the COVID SIRD leftovers and the `Trainable` / DEns version.
6. `M_s_test.png` uses the opposite colours to the other figures (prediction blue, test orange). It's minor, but can be fixed during the cleanup.

A possible target split, which the user hasn't approved yet:
- `config` / `constants`: the fixed ODE constants, start values and references, perhaps as a dataclass
- `data.py`: loading, the train/held-out split and scaling
- `ode.py`: the `sird` residual, with constants passed in rather than read as globals
- `model.py`: the processes, likelihoods and HMC builder
- `predict.py`: `predict_in_chunks` and the summaries
- `plotting.py`
- a CLI or `scripts/run_experiment.py` entry point
- `neuraluq/` unchanged

### Candidate tests (TDD: write the test first, then move the code)

Fast unit tests (seconds):
- **Vendored import:** `neuq.__file__` is inside the package.
- **ODE residual on the true data:** with the regressed constants and the reference betas, the residual of `sird` on `solution.csv` (derivatives taken by finite differences, or through a tiny network) should be about 0. Integrating the ODE with these constants reproduces every state to about 1e-8.
- **`predict_in_chunks`:** gives results identical to a single `model.predict` call. This was verified bit-identical at full size: points are independent and `tf.gradients` is per point.
- **Data:** the train/held-out split sits at 80% (t ≈ 47.8), the training stride gives about 10,000 points, and scaling uses 1e5.
- **Output transforms:** at zero weights the anchored output equals the start value. `beta * softplus(0)/ln2 = beta`.
- **Shapes:** `sird` returns 13 residual columns, and the prediction arrays are (samples, points, outputs).

Slow tests, marked `@pytest.mark.slow`: a smoke run with n_train_points=2000, num_samples=10 and num_burnin=20 that produces every output file.

TF1 compat mode builds a global graph. Tests that build models may need a fresh graph or session each, for example `tf.reset_default_graph()` in a fixture.

### Regression baseline (2026-11-27 full run; outputs are in `src/geo_stego_py/`)

| | Training-range mean | Reference |
|---|---|---|
| beta_H | 0.040255 ± 0.000276 | 0.040357 |
| beta_M | 0.018978 ± 0.000080 | 0.018956 |

Other numbers from that run:
- Acceptance rate 0.39. Sampling took 10.0 min; the whole run took 11 min 17 s.
- Data MSE (states normalized by their std): about 7.7e-4 on the training range and about 0.15 on the held-out range.
- ODE residual MSE: about 1.3e-6.

Results differ slightly between runs even with seed=666, so compare against these values with tolerances, not exact equality. A refactor that gives nearly the same betas and MSEs is behaving the same.

## Environment and how to run

- Before any python3 call: `source /home/manuel/Documents/tesis/neuraluq/.venv/bin/activate`. That venv has Python 3.12.3 and TF 2.21 (CPU-only, TF1 compat mode; CUDA warnings are harmless). It **also has the real NeuralUQ installed**, which is why problem 1 can go unnoticed.
- The current script must be run from `src/geo_stego_py/`, because of the relative data path and the top-level `import neuraluq`.
- Run full jobs in the background with `(time timeout 1200 python3 -u geo_stego_py.py) > LOG 2>&1`. A full run takes about 11–12 min; the user caps runs at 20 min.
- Smoke-test on a scratchpad copy:
  - use sed to make the data path absolute;
  - set n_train_points=2000, num_samples=10, num_burnin=20;
  - run with `PYTHONPATH=<src/geo_stego_py dir>`.
- **Memory:** the machine has 16 GB of RAM and no swap. Evaluating 200 samples × 280k points in one `model.predict` call peaked at 13 GB and got the run killed silently, with no traceback. `predict_in_chunks` (20k points per chunk for states, 2k for the ODE residual) brings the peak to 7.6 GB. Keep the chunking. A further saving would be computing statistics chunk by chunk without holding the 2.7 GB `u_pred`.
- One sampling run on 2026-11-27 timed out at more than 20 min for no clear reason, while a later identical run took 11 min. The cause was not found.

## Current model (unchanged since the 2026-11-27 run)

- **States:** 12 states, M_s, M_I1, M_I2, S, I_1, I_2, R_s, S_m1, Y_m1_c, Y_m1_h, R_s_m1, z. The data runs from t = 27 to 53 in 280,000 rows of noiseless synthetic data. It was generated by `compute_ode_rhs` in `/home/manuel/Documents/tesis/Two-Strains-Dengue-HMS-Model/python_code/src/StochasticSearchPy/stochastic_search.py`, which `sird()` mirrors.
- **State network:** `process_u` is an FNN with layers [1,20,20,12] and prior sigma 0.5. Its output is softplus scaled by each channel's training std, and the data likelihood uses a matching per-channel sigma (noise=0.1). States are divided by scale=1e5.
- **Inferred functions:** only **beta_H(t) and beta_M(t)**, each an FNN [1,20,1] with prior sigma 1 and input scaling a=0.01. The output is anchored as `beta0 * softplus(x)/ln 2`, with start values beta_H=0.95 and beta_M=0.01503.
- **Fixed constants,** regressed from the data:
  - Lambda_M=53157.259, Lambda_S=9.1999013, Lambda_S_m1=1.0130136, mu_M=0.38584903, mu_H=0.000273
  - alpha_c=0.83432462, alpha_h=0.76889649, ODE sigma=0.841938, p=0.025965745, theta=0.112116
  - b=21.875, which can't be identified
- **References:** beta_H=0.0403569 and beta_M=0.0189560. Only beta·b/N_H is identifiable.
- **PDE likelihood sigma:** 0.02 for every equation, except 0.0005 on f10. The f10 value was tuned when theta was inferred, with the answer in view.
- **HMC:** num_samples=200, num_burnin=300, init_time_step=1e-4, leapfrog_step=50, seed=666. Training uses the first 80% of the time range with n_train_points=10000.
- **Vendored NeuraLUQ details:** `variables.const` is disabled. HMC uses one shared step size with SimpleStepSizeAdaptation. `tfp.mcmc.sample_chain` discards burn-in, so the MSE-by-sample plot shows only the 200 kept samples.
- **Outputs:**
  - `functions_summary.csv`
  - `predictions.npz`
  - `beta_H.png`, `beta_M.png`
  - `comparison_grid.png`
  - `infected_sum.png` (I_1+I_2+Y_m1_c)
  - `M_s_test.png`
  - `mse_by_sample.png` and `.csv` (data MSE on train and held-out, ODE residual MSE, per HMC sample)

## Experiment history (for the thesis)

- `previous_run_2026-10-31/`: old buggy runs, from before three fixes to `sird()`:
  - N_H was not divided by scale;
  - f2 and f3 used the states instead of their derivatives;
  - f13 summed derivatives.
- `previous_run_constants_2026-11-04/`: betas and theta as scalar constants.
- `previous_run_functions_2026-11-04/`: beta_H(t), beta_M(t) and theta(t) as functions.
- `previous_run_six_functions_2026-11-27/`: the six functions (adds alpha_c, alpha_h and p, starting from literature values 1.1655, 1.1655, 0.025). Results:
  - beta_H 0.0398, beta_M 0.01897, alpha_c 0.836 (ref 0.834) and p 0.0289 (ref 0.0260);
  - alpha_h 0.572 (ref 0.769) and theta 0.085 (ref 0.112), so these two were not recovered;
  - acceptance 0.585.

  The user then went back to inferring only the betas, to cut runtime.

## Thesis caveats

- The fixed constants and the references come from the same data, so this is a recovery test.
- The f10 sigma was tuned with the answer in view.
- The betas depend on b.
- The networks are anchored rather than using plain softplus.
- The uncertainty bands are not calibrated: they are too narrow and miss the held-out range.
- The forecast is poor past t ≈ 47.8: predictions level off instead of decaying, so the held-out MSE is about 200× the training MSE.

## How the user works

- Time-box runs, smoke-test first, respect the 20-minute cap, and report concrete numbers and plots.
- Ask before changes to the model.
- The ODE constants must not be tuned. Prior and likelihood-noise sigmas may be tuned. When "sigma" comes up, say which one you mean.
- Back up outputs before a run would overwrite results from a different model version.
- Don't modify the vendored NeuraLUQ without asking. Record every approved change in the README's "Differences from NeuralUQ" table.
