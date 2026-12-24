"""Loading the synthetic ODE solution and building the training set."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import HOST_STATE_NAMES, STATE_NAMES


@dataclass
class Dataset:
    """The ODE solution: total host population `n`, times `t` (N, 1) and states `u` (N, 12)."""

    n: float
    t: np.ndarray
    u: np.ndarray

    def state(self, name):
        """One state as an (N, 1) column."""
        i = STATE_NAMES.index(name)
        return self.u[:, i:i + 1]


@dataclass
class TrainingSet:
    """Scaled training data. The ODE residual is evaluated at the same points as the data."""

    t_train: np.ndarray
    u_train: np.ndarray
    t_f_train: np.ndarray
    f_train: np.ndarray
    N: np.float32  # total host population, scaled
    in_train: np.ndarray  # (N,) bool: the dataset rows of the training range; the rest is held out
    # The observed weekly points of `weekly_states` in the training range (see
    # weekly_points): times (W, 1) and scaled values (W, len(weekly_states)).
    weekly_states: tuple = ()
    t_weekly: np.ndarray = None
    u_weekly: np.ndarray = None


def load_data(path):
    """Reads a solution CSV such as synthetic_cols.csv (time_grid plus the 12 states)."""
    data = pd.read_csv(path)
    n = data[list(HOST_STATE_NAMES)].iloc[0].sum()
    t = data["time_grid"].to_numpy().reshape([-1, 1])
    u = data[list(STATE_NAMES)].to_numpy()
    return Dataset(n=n, t=t, u=u)


def train_split_index(num_points):
    """The training range has 80% of the rows; the rest is held out."""
    return int(num_points - (num_points / 5))


def make_training_set(dataset, n_train_points, scale, sampling="random", seed=0, weekly_states=()):
    """Picks the training range, thins it to about `n_train_points` points and divides by `scale`.

    sampling="random": the training range is a random 80% of the rows, spread over the whole
    time range, and `n_train_points` of them (sorted by time) are the training points.
    sampling="first": the training range is the first 80% of the rows, thinned with a fixed
    stride (the split of runs before 2026-12-20); the held-out rows are then a forecast.

    `weekly_states` also gets their observed weekly points that fall in the training range.
    """
    num_rows = len(dataset.t)
    train_idx = train_split_index(num_rows)
    in_train = np.zeros(num_rows, dtype=bool)
    if sampling == "random":
        pool = np.random.default_rng(seed).permutation(num_rows)[:train_idx]
        in_train[pool] = True
        rows = np.sort(pool[:n_train_points])
    elif sampling == "first":
        in_train[:train_idx] = True
        rows = np.arange(0, train_idx, max(1, train_idx // n_train_points))
    else:
        raise ValueError(f"sampling must be 'random' or 'first', got {sampling!r}")

    t_train = dataset.t[rows]
    u_train = dataset.u[rows] / scale
    t_f_train, f_train = t_train.copy(), np.zeros_like(t_train)
    N = (dataset.n / scale).astype(np.float32)
    t_weekly, u_weekly = weekly_points(dataset, weekly_states, in_train)
    return TrainingSet(
        t_train, u_train, t_f_train, f_train, N, in_train,
        tuple(weekly_states), t_weekly, u_weekly / scale,
    )


def weekly_points(dataset, names, in_train):
    """The observed points of weekly real-data columns, such as z and Y_m1_h in
    combined_cols.csv, at the middle of each week (t = w + 0.5) inside the training range.

    Those columns are weekly counts interpolated linearly between the week middles, so only
    these points are observations; the rows between them add no information. Returns the
    times (W, 1) and the values (W, len(names)) of the weeks whose nearest row is in
    `in_train`.
    """
    t = dataset.t[:, 0]
    t_week = np.arange(np.floor(t[0]), np.ceil(t[-1])) + 0.5
    t_week = t_week[(t_week >= t[0]) & (t_week <= t[-1])]
    nearest = np.clip(np.searchsorted(t, t_week), 1, len(t) - 1)
    nearest -= (t_week - t[nearest - 1]) < (t[nearest] - t_week)
    t_week = t_week[in_train[nearest]]
    values = np.zeros([len(t_week), len(names)])
    for j, name in enumerate(names):
        values[:, j] = np.interp(t_week, t, dataset.state(name)[:, 0])
    return t_week.reshape([-1, 1]), values
