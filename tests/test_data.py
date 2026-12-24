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


def test_training_set_first(dataset):
    training = make_training_set(dataset, n_train_points=10_000, scale=1e5, sampling="first")
    assert training.in_train.sum() == 224_000 and training.in_train[:224_000].all()
    assert training.t_train[-1, 0] == pytest.approx(47.8, abs=1e-2)
    assert len(training.t_train) == 10_182  # ceil(224_000 / 22)
    assert training.u_train.shape == (len(training.t_train), 12)
    np.testing.assert_array_equal(training.u_train, dataset.u[:224_000:22] / 1e5)
    np.testing.assert_array_equal(training.t_f_train, training.t_train)
    assert not np.any(training.f_train)
    assert training.N.dtype == np.float32
    assert training.N == pytest.approx(dataset.n / 1e5)


def test_training_set_random(dataset):
    training = make_training_set(dataset, n_train_points=10_000, scale=1e5, seed=666)
    assert training.in_train.sum() == 224_000
    assert len(training.t_train) == 10_000
    # sorted by time, spread over the whole range, and all inside the training range
    assert np.all(np.diff(training.t_train[:, 0]) > 0)
    assert training.t_train[0, 0] < 28 and training.t_train[-1, 0] > 52
    rows = np.searchsorted(dataset.t[:, 0], training.t_train[:, 0])
    assert training.in_train[rows].all()
    np.testing.assert_array_equal(training.u_train, dataset.u[rows] / 1e5)
    np.testing.assert_array_equal(training.t_f_train, training.t_train)
    # the held-out rows are spread over the whole range as well
    assert dataset.t[~training.in_train, 0].min() < 28
    assert dataset.t[~training.in_train, 0].max() > 52
    again = make_training_set(dataset, n_train_points=10_000, scale=1e5, seed=666)
    np.testing.assert_array_equal(again.t_train, training.t_train)


def test_training_set_rejects_unknown_sampling(dataset):
    with pytest.raises(ValueError):
        make_training_set(dataset, n_train_points=100, scale=1e5, sampling="last")


def test_weekly_points_are_the_week_middles_in_the_training_range(dataset):
    training = make_training_set(
        dataset, n_train_points=10_000, scale=1e5, seed=666, weekly_states=("z", "Y_m1_h")
    )
    assert training.weekly_states == ("z", "Y_m1_h")
    t_weekly = training.t_weekly[:, 0]
    assert set(t_weekly) <= set(np.arange(27, 53) + 0.5)
    rows = np.abs(dataset.t[:, 0][None, :] - t_weekly[:, None]).argmin(axis=1)
    assert training.in_train[rows].all()
    # about 80% of the 26 weeks
    assert 15 <= len(t_weekly) <= 25
    assert training.u_weekly.shape == (len(t_weekly), 2)
    np.testing.assert_allclose(
        training.u_weekly, dataset.u[rows][:, [11, 9]] / 1e5, rtol=1e-3, atol=1e-12
    )


def test_weekly_points_of_combined_data_are_the_real_counts(data_path):
    from geo_stego_py.data import load_data, weekly_points

    combined = load_data(data_path.parent / "combined_cols.csv")
    real = np.loadtxt(data_path.parent / "unused" / "real_cols.csv", delimiter=",",
                      skiprows=1, usecols=(0, 1, 2), max_rows=26)
    t_weekly, u_weekly = weekly_points(
        combined, ("z", "Y_m1_h"), np.ones(len(combined.t), dtype=bool)
    )
    np.testing.assert_array_equal(t_weekly[:, 0], real[:, 0] + 0.5)
    # the time grid has no row exactly at the week middles, so the peaks are cut by < 0.01
    np.testing.assert_allclose(u_weekly * 7, real[:, 1:], atol=0.01)


def test_no_weekly_states_gives_no_weekly_points(dataset):
    training = make_training_set(dataset, n_train_points=100, scale=1e5)
    assert training.weekly_states == ()
    assert training.u_weekly.shape == (len(training.t_weekly), 0)
