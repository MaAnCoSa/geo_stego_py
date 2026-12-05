"""Device selection: CPU by default, GPU on request (NEURALUQ_DEVICE or --device)."""

import os
import subprocess
import sys

import pytest

from geo_stego_py.cli import parse_args, select_device
from geo_stego_py.neuraluq import config as neuq_config

REPORT = (
    "import os; from geo_stego_py.neuraluq import config as c; "
    "print(c.device_name, os.environ.get('CUDA_VISIBLE_DEVICES'))"
)


def _report_in_fresh_process(code=REPORT, **env):
    """The device is set when NeuraLUQ is imported, so check it in a new interpreter."""
    clean = {k: v for k, v in os.environ.items()
             if k not in ("NEURALUQ_DEVICE", "CUDA_VISIBLE_DEVICES")}
    out = subprocess.run([sys.executable, "-c", code], env={**clean, **env},
                         capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[-1]


def test_cpu_is_the_default():
    assert _report_in_fresh_process() == "cpu -1"


def test_gpu_leaves_the_gpus_visible():
    assert _report_in_fresh_process(NEURALUQ_DEVICE="gpu") == "gpu None"


def test_gpu_keeps_the_gpus_a_scheduler_assigned():
    assert _report_in_fresh_process(NEURALUQ_DEVICE="GPU", CUDA_VISIBLE_DEVICES="1,3") == "gpu 1,3"


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError):
        neuq_config.set_device("tpu")


def test_set_device_cpu_hides_the_gpus(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    neuq_config.set_device("cpu")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"


def test_cli_defaults_to_cpu():
    _, args = parse_args([])
    assert args.device == "cpu"


def test_cli_selects_the_device_before_importing_neuraluq():
    code = "from geo_stego_py.cli import select_device; select_device('gpu'); " + REPORT
    assert _report_in_fresh_process(code) == "gpu None"


def test_cli_refuses_to_switch_device_after_import(monkeypatch):
    monkeypatch.delenv("NEURALUQ_DEVICE", raising=False)
    select_device("cpu")  # matches the device NeuraLUQ was imported with
    with pytest.raises(RuntimeError):
        select_device("gpu")
