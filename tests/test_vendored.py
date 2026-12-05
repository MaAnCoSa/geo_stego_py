"""The package must use its own simplified NeuraLUQ, never the NeuralUQ from pip."""

from pathlib import Path

import geo_stego_py
from geo_stego_py import neuraluq as neuq
from geo_stego_py import model

PACKAGE_DIR = Path(geo_stego_py.__file__).resolve().parent


def test_vendored_neuraluq_is_inside_the_package():
    assert Path(neuq.__file__).resolve().is_relative_to(PACKAGE_DIR)


def test_modules_use_the_vendored_neuraluq():
    assert model.neuq is neuq
    assert Path(model.neuq_vars.__file__).resolve().is_relative_to(PACKAGE_DIR)
