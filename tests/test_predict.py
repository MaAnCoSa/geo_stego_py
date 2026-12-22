import numpy as np
import pandas as pd
import pytest

from geo_stego_py import neuraluq as neuq
from geo_stego_py.config import INITIAL_VALUES, ExperimentConfig
from geo_stego_py.model import build_processes
from geo_stego_py.neuraluq.config import tf
from geo_stego_py.ode import sird
from geo_stego_py.predict import (
    Predictor,
    StateMoments,
    functions_summary,
    mse_by_sample,
    predict_in_chunks,
    sample_chunks,
)


@pytest.fixture
def model_and_samples(fresh_graph):
    """A model with fake posterior samples drawn from the priors (no HMC)."""
    rng = np.random.default_rng(1)
    u_train = rng.uniform(0.1, 1, size=(30, 12))
    processes, _ = build_processes(u_train, ExperimentConfig(), INITIAL_VALUES)
    model = neuq.models.Model(processes=processes, likelihoods=[])
    draws = [tensor for p in processes for tensor in p.prior.sample([4])]
    samples = model.sess.run(draws)
    return model, samples, processes


def test_predict_in_chunks_matches_one_call(model_and_samples):
    model, samples, processes = model_and_samples
    t = np.linspace(27, 53, 53, dtype=np.float32).reshape([-1, 1])
    whole = model.predict(t, samples, processes)
    chunked = predict_in_chunks(Predictor(model, samples, processes, 4), t, samples, chunk_size=10)
    assert [c.shape for c in chunked] == [(4, 53, 12), (4, 53, 1), (4, 53, 1)]
    for w, c in zip(whole, chunked):
        np.testing.assert_allclose(c, w, rtol=1e-5, atol=0)  # float32: batch size changes the summation order


def test_predict_in_chunks_logs_each_chunk(model_and_samples, caplog):
    caplog.set_level("DEBUG", logger="geo_stego_py")
    model, samples, processes = model_and_samples
    t = np.linspace(27, 53, 25, dtype=np.float32).reshape([-1, 1])
    predict_in_chunks(Predictor(model, samples, processes, 4), t, samples, chunk_size=10,
                      label="states")
    messages = [r.getMessage() for r in caplog.records]
    assert [m.split(":")[0] for m in messages] == ["states chunk 1/3", "states chunk 2/3", "states chunk 3/3"]


def test_predict_in_chunks_with_ode_residual(model_and_samples):
    model, samples, processes = model_and_samples
    t = np.linspace(27, 53, 21, dtype=np.float32).reshape([-1, 1])
    pde = lambda *args: sird(*args, N=np.float32(2.8), scale=1e5)
    whole = model.predict(t, samples, processes, pde_fn=pde)[0]
    predictor = Predictor(model, samples, processes, 4, pde_fn=pde)
    chunked = predict_in_chunks(predictor, t, samples, chunk_size=4)[0]
    assert chunked.shape == (4, 21, 13)
    np.testing.assert_allclose(chunked, whole, rtol=1e-5, atol=1e-6)


def test_state_moments_match_numpy_over_all_samples():
    rng = np.random.default_rng(3)
    u_pred = rng.normal(5, 2, size=(7, 4, 12)).astype(np.float32)
    moments = StateMoments()
    for first in range(0, 7, 3):  # blocks of 3, 3 and 1 samples
        moments.add(u_pred[first:first + 3])
    mu, std = moments.statistics(scale=10.0)
    assert set(mu) == set(std) and len(mu) == 12
    assert mu["M_s"].shape == (4, 1)
    np.testing.assert_allclose(mu["z"][:, 0], np.mean(u_pred[..., 11], axis=0) * 10, rtol=1e-6)
    np.testing.assert_allclose(std["S"][:, 0], np.std(u_pred[..., 3], axis=0) * 10, rtol=1e-5)


def test_sample_chunks():
    samples = [np.arange(5), np.arange(10).reshape(5, 2)]
    chunks = list(sample_chunks(samples, 2))
    assert [first for first, _ in chunks] == [0, 2, 4]
    np.testing.assert_array_equal(chunks[1][1][1], [[4, 5], [6, 7]])
    assert len(chunks[2][1][0]) == 1


def test_functions_summary():
    t = np.linspace(0, 1, 11).reshape([-1, 1])
    mu = {"beta_H": np.arange(11.0).reshape([-1, 1]), "beta_M": np.ones([11, 1])}
    std = {"beta_H": np.zeros([11, 1]), "beta_M": np.ones([11, 1])}
    table = functions_summary(t, mu, std, in_train=t[:, 0] <= 0.5,
                              initial={"beta_H": 1, "beta_M": 2},
                              reference={"beta_H": 3, "beta_M": 4})
    assert list(table["range"]) == ["train", "heldout", "train", "heldout"]
    row = table.iloc[0]
    assert row["mean_of_mean"] == pytest.approx(2.5)
    assert row["max_of_mean"] == 5 and row["min_of_mean"] == 0
    assert row["initial"] == 1 and row["reference"] == 3


def test_mse_by_sample_is_zero_for_a_perfect_prediction():
    rng = np.random.default_rng(2)
    u_test = rng.uniform(1, 10, size=(20, 12))
    u_pred = np.stack([u_test / 100, u_test / 100 + 1])
    in_train = np.arange(20) < 15
    f_pred = np.zeros((2, 5, 13))
    table = mse_by_sample(u_pred, u_test, in_train, scale=100, f_pred=f_pred)
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["sample", "mse_train", "mse_heldout", "mse_pde"]
    assert table["mse_train"][0] == 0 and table["mse_heldout"][0] == 0
    assert table["mse_train"][1] > 0


def test_mse_by_sample_numbers_a_block_from_first_sample():
    u_test = np.random.default_rng(4).uniform(1, 2, size=(6, 12))
    table = mse_by_sample(np.ones((3, 6, 12)), u_test, np.arange(6) < 4, scale=1,
                          f_pred=np.zeros((3, 2, 13)), first_sample=201)
    assert list(table["sample"]) == [201, 202, 203]


def test_predictor_builds_its_graph_once(model_and_samples):
    model, samples, processes = model_and_samples
    predictor = Predictor(model, samples, processes, 3)
    t = np.linspace(27, 53, 9, dtype=np.float32).reshape([-1, 1])
    num_ops = len(model.sess.graph.get_operations())
    whole = model.predict(t, samples, processes)
    for first, block in sample_chunks(samples, 3):  # blocks of 3 and 1 (padded) samples
        for out, expected in zip(predictor(t, block), whole):
            np.testing.assert_allclose(out, expected[first:first + 3], rtol=1e-5)
    graph_ops_after = len(model.sess.graph.get_operations())
    # model.predict above added operations; repeated predictor calls must not
    predictor(t, [s[:3] for s in samples])
    assert len(model.sess.graph.get_operations()) == graph_ops_after > num_ops
