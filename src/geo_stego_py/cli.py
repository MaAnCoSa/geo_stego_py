"""Command-line entry point: `geo-stego-py` or `python -m geo_stego_py`."""

import argparse
import dataclasses
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import ExperimentConfig
from .logs import environment_summary, logger, memory_usage_gb, setup_logging

# Every output file of a run; kept in sync with pipeline.OUTPUT_FILES by the tests. It is
# repeated here because importing the pipeline imports NeuraLUQ, which fixes the device.
OUTPUT_FILES = (
    "predictions.npz",
    "functions_summary.csv",
    "beta_H.png",
    "beta_M.png",
    "comparison_grid.png",
    "infected_sum.png",
    "M_s_test.png",
    "mse_by_sample.csv",
    "mse_by_sample.png",
)


def parse_args(argv=None):
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(
        prog="geo-stego-py",
        description="Infer beta_H(t) and beta_M(t) of the dengue ODE with a B-PINN (HMC).",
    )
    parser.add_argument("--data", type=Path, default=Path("data/solution.csv"),
                        help="the synthetic ODE solution (default: %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="where to write the outputs (default: results/run_<timestamp>)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow writing into a folder that already has results")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                        help="where TensorFlow runs (default: %(default)s)")
    parser.add_argument("--n-train-points", type=int, default=defaults.n_train_points)
    parser.add_argument("--num-samples", type=int, default=defaults.num_samples)
    parser.add_argument("--num-burnin", type=int, default=defaults.num_burnin)
    return parser, parser.parse_args(argv)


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
    parser, args = parse_args(argv)
    out_dir = args.out_dir or Path("results") / datetime.now().strftime("run_%Y-%m-%d_%H%M")
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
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

    config = dataclasses.replace(
        ExperimentConfig(),
        n_train_points=args.n_train_points,
        num_samples=args.num_samples,
        num_burnin=args.num_burnin,
    )
    try:
        result = run_experiment(args.data, out_dir, config)
    except Exception:
        logger.exception("Run failed")
        raise
    logger.info(
        f"Run finished in {(time.perf_counter() - start) / 60:.1f} min; "
        f"peak memory {memory_usage_gb()[1]:.2f} GB; outputs in {out_dir}"
    )
    return result
