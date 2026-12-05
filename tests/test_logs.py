import logging

import pytest

from geo_stego_py.logs import (
    environment_summary,
    logger,
    memory_usage_gb,
    setup_logging,
    stage,
)


def test_memory_usage_is_positive():
    current, peak = memory_usage_gb()
    assert 0 < current <= peak


def test_stage_logs_its_start_and_end(caplog):
    caplog.set_level(logging.INFO, logger="geo_stego_py")
    with stage("doing something"):
        pass
    messages = [r.getMessage() for r in caplog.records]
    assert messages[0] == "START doing something"
    assert messages[1].startswith("DONE  doing something in ")


def test_stage_logs_a_failure(caplog):
    caplog.set_level(logging.INFO, logger="geo_stego_py")
    with pytest.raises(ZeroDivisionError):
        with stage("dividing"):
            1 / 0
    assert caplog.records[-1].getMessage().startswith("FAILED dividing after ")


def test_setup_logging_writes_memory_to_a_file(tmp_path):
    log_file = tmp_path / "run.log"
    handlers = setup_logging(log_file)
    try:
        logger.info("hello")
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
    line = log_file.read_text().strip()
    assert line.endswith("hello")
    assert "GB (peak" in line


def test_environment_summary_mentions_the_device_and_slurm(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "2253186")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "4096")
    text = "\n".join(environment_summary("cpu"))
    assert "device: cpu" in text
    assert "SLURM_JOB_ID=2253186" in text
    assert "SLURM_MEM_PER_NODE=4096" in text
    assert "TensorFlow" in text
