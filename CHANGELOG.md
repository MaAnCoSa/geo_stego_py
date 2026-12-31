# Changelog

<!--next-version-placeholder-->

## Unreleased

- `scripts/report_figures.py RUN_DIR [OUT_DIR]`: joins the chains of a `geo-stego-chains` run and writes the
  three figures of section 7 of the report (`ajuste_fd_fhd.pdf`, `tasas_transmision.pdf`,
  `r_cero.pdf`). It also prints the fit metrics on the 26 weekly counts: relative L2 error,
  coverage of the epistemic and predictive bands, and the peak, plus the same metrics for the
  constant-parameter solution in `synthetic_cols.csv`. Figure names and labels are in Spanish,
  like the report.
- `scripts/chains.sbatch` prints its job messages in English.
- `scripts/chains.sbatch` takes the `--pde-sigma` pairs from `PDE_SIGMA` (default
  `f12=2e-5`, unchanged) and gives them to the PINN as well as to the chain; before, an ODE
  sigma passed as an argument reached only the chain.
- Inferred constants (scalars) are plotted as the histogram of their samples (`theta.png`,
  `alpha_c.png`, `alpha_h.png`; `plotting.plot_constant`) instead of a flat band over time.
  HMC runs and `geo-stego-chains` also write `densities.png` (`plotting.plot_densities`):
  the histogram of each diagnosed quantity, one per chain on common bins, to see whether the
  chains sample the same distribution.
- `scripts/chains.sbatch` runs eight chains instead of three (seeds 1234, 2027, 31415,
  4242, 777, 9001, 2718, 1618), so that the ESS over the chains is larger.
- `--leapfrog-steps` sets `ExperimentConfig.leapfrog_step` (default 50, unchanged) from the
  command line, for longer HMC trajectories.
- `--init-weights WEIGHTS_NPZ` (`ExperimentConfig.init_weights`): starts the HMC chain at the
  weights of a deterministic PINN run instead of at all-zero weights. `--method pinn` runs
  now write those weights to `weights.npz`. The vendored NeuraLUQ is unchanged: the model's
  initial HMC state is replaced after it is built (`model.initial_state_from` checks the
  shapes). By default HMC still starts at zero.
- `scripts/chains.sbatch` runs the current setup by itself (scalar constants, weekly z and
  Y_m1_h, `windowed` adaptation, burn-in 10,000, 4,000 samples), and each task first trains
  the PINN with its seed and starts its chain there (`PINN_START=0` to skip it).

- `--hmc-adaptation windowed` (`ExperimentConfig.hmc_adaptation`): HMC with a diagonal mass
  matrix and a dual-averaging step size, adapted in Stan-like windows over the whole
  burn-in (`neuraluq.inferences.WindowedHMC`, added to the vendored NeuraLUQ; built from
  TensorFlow Probability's `windowed_adaptive_hmc` kernel). It needs at least 100 burn-in
  steps. The default stays `simple`, so default runs are unchanged.
- Inferred constants (`--infer theta alpha_c alpha_h`) are now scalars, the same at every
  time: one unconstrained number each, with a N(0, `prior_sigma_constants`²) prior (default
  1.0) and the same output transforms and starting values as before (`model.Constant`,
  `ScalarSamplable`, `ScalarTrainable`; the vendored NeuraLUQ is unchanged). Before, each
  was a [1, 20, 1] network of time. `--constant-networks` (`ExperimentConfig.constant_networks`)
  restores the networks, to reproduce earlier runs.
- Convergence diagnostics (module `diagnostics`): every HMC run writes `chain_samples.csv`
  (whether each sample was accepted, and scalar summaries of each sample: the average over
  time of each function and of R_0c, R_0h and R_0, of theta / (alpha_h + mu_H), and the
  MSEs), `diagnostics.csv` (rank-normalized and classic split-R-hat, bulk ESS, ESS and MCSE
  of the mean) and `traces.png`. `geo-stego-chains DIR...` (module `chains`) computes them
  over several chains. `scripts/chains.sbatch` and `scripts/submit_chains.sh` run three
  chains as a Slurm job array and combine them. `build_and_sample` now returns whether each
  sample was accepted instead of the acceptance rate.
- `--split-seed` (`ExperimentConfig.split_seed`): the seed of the random split alone, so
  chains with different `--seed` share the training points. By default it is `--seed`, so
  default runs are unchanged.
- `R_0c.png`, `R_0h.png` and `R_0_contributions.png`: the two parts of R_0 over time, and
  the share of R_0² = R_0c² + R_0h² due to each; `run.log` gives their averages.

- `--method pinn` (`ExperimentConfig.method`): the deterministic PINN, a baseline without
  uncertainty. The same networks are trained with Adam (`--num-iterations`,
  `--learning-rate`) to the minimum of the negative log-posterior that HMC samples (the MAP
  estimate), and the trained weights go through the usual post-processing as one sample.
  This re-enables `Trainable`, `MSE`, `Optimizer`, `DEns` and `batch_samples` in the
  vendored NeuraLUQ (see "Differences from NeuralUQ" in the README). The default stays
  `hmc`, so default runs are unchanged.
- `--weekly-states` (`ExperimentConfig.weekly_states`): the named states of weekly real data,
  such as `z` and `Y_m1_h` in `combined_cols.csv`, get a data likelihood on their observed
  weekly points (t = w + 0.5) in the training range only, instead of on every training
  point. By default no state is weekly, so default runs are unchanged. The best run so far
  (job 2281742, 4,000 samples) does not use it.
- The post-processing streams over the HMC samples: the states and the ODE residual are
  predicted `sample_chunk_size` (200) samples at a time, keeping only the states' running
  mean and std and each sample's MSE. Peak memory no longer grows with `--num-samples`
  (10,000 samples would have needed about 400 GB). The prediction graphs are built once
  with placeholders (`predict.Predictor`), because every `model.predict` call adds to
  NeuraLUQ's TF1 graph. The steps "predicting the states" and "predicting the ODE
  residual" are now one step, "predicting the states and the ODE residual".
- The training points are now drawn from a random 80% of the rows over the whole time range
  (`--train-sampling random`, the default, seeded by `--seed`), instead of the first 80%,
  after which the predictions drifted. `--train-sampling first` gives the old split. The
  "end of training data" line is only drawn for the old split.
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
- `M_s_test.png` is replaced by `y_m1_h.png`, which shows Y_m1_h, the hemorrhagic fever
  cases, like `z.png` (M_s is still in `comparison_grid.png`).
- Moved the unused data files to `data/unused/`.
- `geo-stego-py` exits with status 0 after a successful run; it used to exit with 1, so
  Slurm marked successful jobs as failed. Added a `--seed` option.
- The state network's output transform is shifted so that each state starts at its
  training mean: `std * softplus(x + softplus^-1(mean / std))` instead of
  `std * softplus(x)`. Before, a state with a large mean/std (M_s in `synthetic_cols.csv`,
  about 38) could only be reached by saturating the tanh layers, which left every state
  constant in time. This changes the model, so runs differ from earlier ones.
- The networks' input is `(t - 40) / 13` (new `input_shift`, and `input_scale` 1/13),
  which maps weeks 27 to 53 to -1 to 1, instead of `t * 0.01` (0.27 to 0.53). Together
  with the shifted output, this makes the fit on `synthetic_cols.csv` work.
- `data/combined_cols.csv`: `synthetic_cols.csv` with `z` and `Y_m1_h` replaced by the
  registered DF and DHF cases (weekly counts / 7, interpolated between mid-weeks).
- `state_noise` (`--state-noise STATE=NOISE ...`) sets the data likelihood noise of single
  states; use `z=0.3 Y_m1_h=0.3` for the real columns of `combined_cols.csv`, which the
  default 0.1 overfitted.
- `equation_sigma` (`--pde-sigma EQUATION=SIGMA ...`) sets the ODE likelihood sigma of single
  equations f1 to f13. Defaults are unchanged.
- Every run computes the basic reproduction number R_0(t) and its classic and hemorrhagic
  parts (new module `r_zero`), from the inferred functions of each HMC sample: new figure
  `R_0.png`, new rows in `functions_summary.csv` and new arrays in `predictions.npz`.
  `R_0.png` marks the time average of the mean R_0.
- `infected_sum.png` is renamed `z.png` and shows `z`, the reported classic fever cases, instead of
  I_1 + I_2 + Y_m1_c; `predictions.npz` no longer has the `infected_*` arrays (`z_*` holds
  the same information).
- New example dataset, `data/synthetic_cols.csv`, now the default `--data`: the stochastic
  search of Two-Strains-Dengue-HMS-Model refitted to the registered 2010 DF/DHF cases,
  after removing a 9x duplication of the cases. `ODE_CONSTANTS` and `REFERENCE_VALUES` are
  its parameters. `data/solution.csv` and its constants (in the `ODEConstants` docstring)
  are kept for earlier runs. `data/unused/real_cols.csv` holds the weekly registered cases
  and the matching weekly values of the new synthetic data.

## v0.1.0 (09/10/2025)

- First release of `geo_stego_py`!