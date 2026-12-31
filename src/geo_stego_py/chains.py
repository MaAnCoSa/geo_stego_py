"""Convergence diagnostics over several chains: `geo-stego-chains DIR DIR ...` or
`python -m geo_stego_py.chains DIR DIR ...`.

Each DIR is the output folder of one HMC run (one chain) with its chain_samples.csv. The
chains must sample the same posterior: the same data and settings, the same --split-seed,
and different --seed. Writes diagnostics.csv, traces.png, densities.png and chains.csv to
--out-dir (default: the folder that holds the chains' folders).
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from . import diagnostics, plotting
from .logs import logger, setup_logging

OUTPUT_FILES = ("diagnostics.csv", "traces.png", "densities.png", "chains.csv", "chains.log")


def combine(chain_dirs, out_dir):
    """Writes the diagnostics of the chains in `chain_dirs` to `out_dir` and returns them."""
    chain_dirs = [Path(d) for d in chain_dirs]
    tables = [pd.read_csv(d / "chain_samples.csv") for d in chain_dirs]
    columns = {tuple(table.columns) for table in tables}
    if len(columns) != 1:
        raise ValueError("the chains have different columns: they infer different functions")
    summary = diagnostics.summarize(tables)
    out_dir = Path(out_dir)
    summary.to_csv(out_dir / "diagnostics.csv", index=False)
    plotting.plot_traces(out_dir / "traces.png", tables, summary)
    plotting.plot_densities(out_dir / "densities.png", tables, summary)
    chains = pd.DataFrame({
        "chain": range(1, len(tables) + 1),
        "folder": [str(d) for d in chain_dirs],
        "samples": [len(table) for table in tables],
        "acceptance_rate": diagnostics.acceptance_rates(tables),
    })
    chains.to_csv(out_dir / "chains.csv", index=False)
    for row in chains.itertuples():
        logger.info(f"chain {row.chain}: {row.folder}, {row.samples} samples, "
                    f"acceptance rate {row.acceptance_rate:.3f}")
    diagnostics.log_r_hat(summary, f"{len(tables)} chains, each split in halves")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="geo-stego-chains",
        description="R-hat, ESS and MCSE over several HMC chains of geo-stego-py.",
    )
    parser.add_argument("chain_dirs", nargs="+", type=Path,
                        help="output folders of the runs, one per chain")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="where to write the diagnostics (default: the folder that holds "
                             "the chains' folders)")
    args = parser.parse_args(argv)
    if len(args.chain_dirs) < 2:
        parser.error("give at least two chains; one run's own diagnostics.csv already "
                     "compares the halves of its chain")
    missing = [str(d) for d in args.chain_dirs if not (d / "chain_samples.csv").is_file()]
    if missing:
        parser.error(f"no chain_samples.csv in {', '.join(missing)}")
    out_dir = args.out_dir or Path(os.path.commonpath([d.resolve() for d in args.chain_dirs]))
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "chains.log")
    logger.info("geo-stego-chains " + " ".join(sys.argv[1:] if argv is None else argv))
    summary = combine(args.chain_dirs, out_dir)
    print(summary.to_string(index=False))
    logger.info(f"Diagnostics in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
