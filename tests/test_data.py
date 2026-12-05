import numpy as np
import pytest

from geo_stego_py.config import HOST_STATE_NAMES, STATE_NAMES
from geo_stego_py.data import make_training_set, train_split_index


def test_load_data_shapes(dataset):
    assert dataset.t.shape == (280_000, 1)
    assert dataset.u.shape == (280_000, len(STATE_NAMES))
    assert dataset.t[0, 0] == pytest.approx(27.0)
    assert dataset.t[-1, 0] == pytest.approx(53.0)


def test_columns_follow_state_names(dataset):
    assert np.array_equal(dataset.state("z"), dataset.u[:, [11]])
    assert np.array_equal(dataset.state("M_s"), dataset.u[:, [0]])


def test_total_host_population_is_first_row_sum(dataset):
    first_row = dataset.u[0, [STATE_NAMES.index(name) for name in HOST_STATE_NAMES]]
    assert dataset.n == pytest.approx(first_row.sum())


def test_train_split_is_at_80_percent():
    assert train_split_index(280_000) == 224_000
    assert train_split_index(10) == 8


def test_training_set(dataset):
    training = make_training_set(dataset, n_train_points=10_000, scale=1e5)
    assert training.train_idx == 224_000
    assert training.t_train[-1, 0] == pytest.approx(47.8, abs=1e-2)
    assert len(training.t_train) == 10_182  # ceil(224_000 / 22)
    assert training.u_train.shape == (len(training.t_train), 12)
    np.testing.assert_array_equal(training.u_train, dataset.u[:224_000:22] / 1e5)
    np.testing.assert_array_equal(training.t_f_train, training.t_train)
    assert not np.any(training.f_train)
    assert training.N.dtype == np.float32
    assert training.N == pytest.approx(dataset.n / 1e5)
