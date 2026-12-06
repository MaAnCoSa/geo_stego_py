# Changelog

<!--next-version-placeholder-->

## Unreleased

- Split the single script into the modules `config`, `data`, `ode`, `model`, `predict`,
  `plotting`, `pipeline` and `cli`, with a `geo-stego-py` command. The model is unchanged.
- The vendored NeuraLUQ is imported as `geo_stego_py.neuraluq`, so the NeuralUQ from pip is
  never picked up by accident. Removed its leftover `setup.py`.
- GPU support: `--device gpu` on the command line, or `NEURALUQ_DEVICE=gpu`. The CPU stays the
  default. This changes the vendored NeuraLUQ's `config.py`; the README's "Differences from
  NeuralUQ" section lists every change to the copy.
- theta, alpha_c and alpha_h can be inferred as functions of time, like the betas:
  `--infer theta alpha_c alpha_h`, or `ExperimentConfig.inferred_constants`. By default
  only the betas are inferred, so default runs are unchanged.
- Progress logging: each step of a run is logged with its duration and the process's
  memory, to stderr and to `run.log` in the output folder, together with the machine,
  device and Slurm settings. Stdout is line-buffered, so the output survives a killed job.
- Declared the dependencies in `pyproject.toml`; removed `requirements.txt`.
- Data and output paths are arguments; outputs go to `results/`, which git ignores.
- Tests for the data split, the ODE residual, the output transforms, chunked prediction,
  the summaries, and an end-to-end run.
- `M_s_test.png` uses the same colours as the other figures (data C0, prediction C1).
- Moved the unused data files to `data/unused/`.

## v0.1.0 (09/10/2025)

- First release of `geo_stego_py`!