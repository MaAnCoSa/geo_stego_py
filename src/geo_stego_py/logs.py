"""Progress logs, so a batch job's output shows how far a run got and how much memory it used.

Every line carries the process's current and peak memory. When a job is killed for lack of
memory, the last lines show which step was running and how close it was to the limit.
"""

import logging
import os
import platform
import resource
import sys
import time
from contextlib import contextmanager

logger = logging.getLogger("geo_stego_py")

SLURM_VARIABLES = (
    "SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK",
    "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_JOB_GPUS",
)


def memory_usage_gb():
    """Current and peak resident memory of this process, in GB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 1024 ** 3 if sys.platform == "darwin" else 1024 ** 2  # bytes on macOS, KB on Linux
    try:
        with open("/proc/self/statm") as f:
            current = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3
    except OSError:  # no /proc outside Linux
        current = peak
    return current, peak


class _MemoryFilter(logging.Filter):
    """Adds the `memory` field used by the log format."""

    def filter(self, record):
        current, peak = memory_usage_gb()
        record.memory = f"mem {current:5.2f} GB (peak {peak:5.2f})"
        return True


def setup_logging(log_file=None):
    """Sends the package's logs to stderr and, optionally, to `log_file`.

    Each line is written as soon as it is logged, so it survives the process being killed.
    Returns the handlers that were added.
    """
    formatter = logging.Formatter("%(asctime)s | %(memory)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file))
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.addFilter(_MemoryFilter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return handlers


@contextmanager
def stage(name):
    """Logs the start and the end (or the failure) of one step of a run, with its duration."""
    logger.info(f"START {name}")
    start = time.perf_counter()
    try:
        yield
    except BaseException:
        logger.info(f"FAILED {name} after {time.perf_counter() - start:.1f} s")
        raise
    logger.info(f"DONE  {name} in {time.perf_counter() - start:.1f} s")


def _memory_limit_gb():
    """The cgroup memory limit of this job (what Slurm enforces), or None if unknown."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                value = f.read().strip()
        except OSError:
            continue
        if value.isdigit() and int(value) < 2 ** 60:
            return int(value) / 1024 ** 3
    return None


def environment_summary(device):
    """Lines describing the machine, the software and the Slurm job."""
    import numpy as np
    import tensorflow as tf

    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS
        cpus = os.cpu_count()
    limit = _memory_limit_gb()
    lines = [
        f"host: {platform.node()}, Python {platform.python_version()}, "
        f"TensorFlow {tf.__version__}, NumPy {np.__version__}",
        f"device: {device}, usable CPUs: {cpus}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        "memory limit (cgroup): " + (f"{limit:.1f} GB" if limit is not None else "none found"),
    ]
    slurm = [f"{name}={os.environ[name]}" for name in SLURM_VARIABLES if name in os.environ]
    if slurm:
        lines.append("slurm: " + ", ".join(slurm))
    return lines
