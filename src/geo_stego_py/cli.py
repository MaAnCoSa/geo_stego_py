"""Command-line entry point: `geo-stego-py` or `python -m geo_stego_py`."""

import argparse
import dataclasses
from datetime import datetime
from pathlib import Path

from .config import ExperimentConfig
from .pipeline import OUTPUT_FILES, run_experiment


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
    parser.add_argument("--n-train-points", type=int, default=defaults.n_train_points)
    parser.add_argument("--num-samples", type=int, default=defaults.num_samples)
    parser.add_argument("--num-burnin", type=int, default=defaults.num_burnin)
    return parser, parser.parse_args(argv)


def main(argv=None):
    parser, args = parse_args(argv)
    out_dir = args.out_dir or Path("results") / datetime.now().strftime("run_%Y-%m-%d_%H%M")
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not args.overwrite:
        parser.error(f"{out_dir} already has results ({', '.join(existing)}); "
                     "back them up or pass --overwrite")
    config = dataclasses.replace(
        ExperimentConfig(),
        n_train_points=args.n_train_points,
        num_samples=args.num_samples,
        num_burnin=args.num_burnin,
    )
    result = run_experiment(args.data, out_dir, config)
    print(f"Outputs written to {out_dir}")
    return result
