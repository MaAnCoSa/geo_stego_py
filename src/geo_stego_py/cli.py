"""Command-line entry point: `geo-stego-py` or `python -m geo_stego_py`."""

import argparse
import dataclasses
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import (
    HMC_ADAPTATIONS,
    INFERABLE_CONSTANTS,
    METHODS,
    STATE_NAMES,
    TRAIN_SAMPLINGS,
    ExperimentConfig,
    output_files,
)
from .logs import environment_summary, logger, memory_usage_gb, setup_logging

def parse_args(argv=None):
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(
        prog="geo-stego-py",
        description="Infer beta_H(t) and beta_M(t) of the dengue ODE with a B-PINN (HMC) or a "
                    "deterministic PINN.",
    )
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_cols.csv"),
                        help="the synthetic ODE solution (default: %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="where to write the outputs (default: results/run_<timestamp>)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow writing into a folder that already has results")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                        help="where TensorFlow runs (default: %(default)s)")
    parser.add_argument("--infer", nargs="+", choices=INFERABLE_CONSTANTS, default=[],
                        metavar="NAME",
                        help="ODE constants to infer, besides beta_H(t) and beta_M(t): any of "
                             f"{', '.join(INFERABLE_CONSTANTS)}, each as one scalar "
                             "(default: none; they stay fixed)")
    parser.add_argument("--constant-networks", action="store_true",
                        help="infer the --infer constants as networks of time, like the betas, "
                             "as runs before 2026-12-29 did, instead of as scalars")
    parser.add_argument("--n-train-points", type=int, default=defaults.n_train_points)
    parser.add_argument("--train-sampling", choices=TRAIN_SAMPLINGS,
                        default=defaults.train_sampling,
                        help="random: training points from a random 80%% of the rows over the "
                             "whole time range; first: from the first 80%% of the time range "
                             "(default: %(default)s)")
    parser.add_argument("--method", choices=METHODS, default=defaults.method,
                        help="hmc: the B-PINN, sampled with HMC; pinn: the deterministic PINN, "
                             "trained with Adam to the same posterior's minimum "
                             "(default: %(default)s)")
    parser.add_argument("--num-iterations", type=int, default=defaults.num_iterations,
                        help="Adam iterations of the deterministic PINN (default: %(default)s)")
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate,
                        help="Adam learning rate of the deterministic PINN (default: %(default)s)")
    parser.add_argument("--hmc-adaptation", choices=HMC_ADAPTATIONS,
                        default=defaults.hmc_adaptation,
                        help="simple: one step size, adapted by 1%% per step; windowed: a "
                             "diagonal mass matrix and a dual-averaging step size, adapted in "
                             "windows over the whole burn-in (needs --num-burnin of at least "
                             "100) (default: %(default)s)")
    parser.add_argument("--num-samples", type=int, default=defaults.num_samples)
    parser.add_argument("--num-burnin", type=int, default=defaults.num_burnin)
    parser.add_argument("--leapfrog-steps", type=int, default=defaults.leapfrog_step,
                        help="leapfrog steps per HMC step: the trajectory is this many step "
                             "sizes long, and each HMC step costs that many gradients "
                             "(default: %(default)s)")
    parser.add_argument("--seed", type=int, default=defaults.seed,
                        help="random seed of the HMC chain, or of the PINN's starting weights, "
                             "and of the random split unless --split-seed is given "
                             "(default: %(default)s)")
    parser.add_argument("--init-weights", default=defaults.init_weights, metavar="WEIGHTS_NPZ",
                        help="start the HMC chain at the weights.npz of a --method pinn run with "
                             "the same networks, instead of at all-zero weights")
    parser.add_argument("--split-seed", type=int, default=defaults.split_seed,
                        help="random seed of the random split only, so that chains with "
                             "different --seed sample the same posterior (default: --seed)")
    parser.add_argument("--state-noise", nargs="+", type=state_noise_pair, default=[],
                        metavar="STATE=NOISE",
                        help="data likelihood noise for single states, replacing the default "
                             f"{defaults.noise}: e.g. z=0.3 Y_m1_h=0.3 for columns of real data")
    parser.add_argument("--weekly-states", nargs="+", choices=STATE_NAMES, default=[],
                        metavar="STATE",
                        help="states of weekly real data, e.g. z Y_m1_h: their data likelihood "
                             "uses only the observed weekly points (t = week + 0.5), not every "
                             "training point (default: none)")
    parser.add_argument("--pde-sigma", nargs="+", type=state_noise_pair, default=[],
                        metavar="EQUATION=SIGMA",
                        help="ODE likelihood sigma for single equations f1 to f13, replacing "
                             f"the default {defaults.pde_sigma} (f10: {defaults.pde_sigma_f10}): "
                             "e.g. f12=2e-4")
    return parser, parser.parse_args(argv)


def state_noise_pair(text):
    """Parses NAME=VALUE, e.g. "z=0.3" or "f12=2e-4"."""
    name, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    return name, float(value)


def build_config(args):
    """The ExperimentConfig given by the command-line arguments."""
    return dataclasses.replace(
        ExperimentConfig(),
        n_train_points=args.n_train_points,
        train_sampling=args.train_sampling,
        method=args.method,
        num_iterations=args.num_iterations,
        learning_rate=args.learning_rate,
        hmc_adaptation=args.hmc_adaptation,
        num_samples=args.num_samples,
        num_burnin=args.num_burnin,
        leapfrog_step=args.leapfrog_steps,
        seed=args.seed,
        split_seed=args.split_seed,
        init_weights=args.init_weights,
        state_noise=tuple(args.state_noise),
        weekly_states=tuple(args.weekly_states),
        equation_sigma=tuple(args.pde_sigma),
        inferred_constants=tuple(args.infer),
        constant_networks=args.constant_networks,
    )


def select_device(device):
    """Makes NeuraLUQ run on `device` ("cpu" or "gpu").

    NeuraLUQ fixes the device when it's imported, so this has to run before that.
    """
    neuq_config = sys.modules.get("geo_stego_py.neuraluq.config")
    if neuq_config is not None and neuq_config.device_name != device:
        raise RuntimeError(
            f"NeuraLUQ was already imported for {neuq_config.device_name!r}; set "
            f"NEURALUQ_DEVICE={device} before importing geo_stego_py.neuraluq"
        )
    os.environ["NEURALUQ_DEVICE"] = device


def report_gpus():
    """Prints the GPUs TensorFlow can see, and warns when it can see none."""
    from .neuraluq.config import tf

    gpus = tf.config.experimental.list_physical_devices("GPU")
    if gpus:
        logger.info("GPUs: " + ", ".join(gpu.name for gpu in gpus))
    else:
        logger.warning("WARNING: --device gpu, but TensorFlow sees no GPU; it will run on the "
                       "CPU. Check the CUDA install and CUDA_VISIBLE_DEVICES.")


def main(argv=None):
    """Runs the experiment and returns the exit status: 0 on success.

    The console script passes the return value to sys.exit, so anything other than 0
    or None marks the job as failed (e.g. in Slurm).
    """
    parser, args = parse_args(argv)
    out_dir = args.out_dir or Path("results") / datetime.now().strftime("run_%Y-%m-%d_%H%M")
    config = build_config(args)
    existing = [name for name in output_files(config.function_names(), config.method) if (out_dir / name).exists()]
    if existing and not args.overwrite:
        parser.error(f"{out_dir} already has results ({', '.join(existing)}); "
                     "back them up or pass --overwrite")
    # Batch systems write stdout to a file, which Python buffers in large blocks: anything
    # still in the buffer is lost if the job is killed. Write each line as it comes.
    sys.stdout.reconfigure(line_buffering=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "run.log")
    start = time.perf_counter()
    logger.info("geo-stego-py " + " ".join(sys.argv[1:] if argv is None else argv))

    select_device(args.device)
    from .pipeline import run_experiment  # imports TensorFlow and NeuraLUQ

    for line in environment_summary(args.device):
        logger.info(line)
    if args.device == "gpu":
        report_gpus()

    try:
        run_experiment(args.data, out_dir, config)
    except Exception:
        logger.exception("Run failed")
        raise
    logger.info(
        f"Run finished in {(time.perf_counter() - start) / 60:.1f} min; "
        f"peak memory {memory_usage_gb()[1]:.2f} GB; outputs in {out_dir}"
    )
    return 0
