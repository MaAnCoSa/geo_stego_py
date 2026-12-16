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
    train_idx: int  # rows before this index are the training range


def load_data(path):
    """Reads a solution CSV such as synthetic_cols.csv (time_grid plus the 12 states)."""
    data = pd.read_csv(path)
    n = data[list(HOST_STATE_NAMES)].iloc[0].sum()
    t = data["time_grid"].to_numpy().reshape([-1, 1])
    u = data[list(STATE_NAMES)].to_numpy()
    return Dataset(n=n, t=t, u=u)


def train_split_index(num_points):
    """Training uses the first 80% of the time range; the rest is held out."""
    return int(num_points - (num_points / 5))


def make_training_set(dataset, n_train_points, scale):
    """Thins the training range to about `n_train_points` points and divides by `scale`."""
    train_idx = train_split_index(len(dataset.t))
    train_stride = max(1, train_idx // n_train_points)

    t_train = dataset.t[:train_idx:train_stride]
    u_train = dataset.u[:train_idx:train_stride] / scale
    t_f_train, f_train = t_train.copy(), np.zeros_like(t_train)
    N = (dataset.n / scale).astype(np.float32)
    return TrainingSet(t_train, u_train, t_f_train, f_train, N, train_idx)
