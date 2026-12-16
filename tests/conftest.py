"""Shared fixtures for the geo_stego_py tests."""

from pathlib import Path

import pytest

from geo_stego_py.data import load_data
from geo_stego_py.neuraluq.config import tf

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "synthetic_cols.csv"


@pytest.fixture(scope="session")
def data_path():
    return DATA_PATH


@pytest.fixture(scope="session")
def dataset():
    """The synthetic ODE solution the constants belong to (280,000 rows)."""
    return load_data(DATA_PATH)


@pytest.fixture
def fresh_graph():
    """TF1 compat mode builds one global graph; give each model-building test its own."""
    tf.reset_default_graph()
    yield
    tf.reset_default_graph()
