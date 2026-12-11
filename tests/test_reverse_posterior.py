import numpy as np
import pytest

from melody_diffusion.processes import ProcessConfig, build_process


@pytest.mark.parametrize("mechanism", ["uniform", "local"])
def test_nonuniform_prediction_mixed_after_normalization(mechanism):
    cfg = ProcessConfig(mechanism, 3, 0.21, 0.55, epsilon=0.1 if mechanism == "local" else 0)
    process = build_process(cfg, 3)
    weights = np.array([0.12, 0.55, 0.33])
    for t in range(1, 4):
        for xt in range(3):
            kernel = process.Qbar[t - 1] * process.Q[t, :, xt][None, :]
            per_x0 = kernel / kernel.sum(axis=1, keepdims=True)
            actual = process.reverse_probs(xt, weights, t)
            expected = weights @ per_x0
            np.testing.assert_allclose(actual, expected, atol=1e-14)
            assert actual.sum() == pytest.approx(1)
            assert np.all(actual >= 0)
            if t == 1:
                np.testing.assert_allclose(actual, weights)


def test_impossible_candidates_are_masked_before_mixture():
    process = build_process(ProcessConfig("local", 2, 0.5, 0.5), 5)
    result = process.reverse_probs(0, [0.2, 0.3, 0.5, 0, 0], 1)
    np.testing.assert_allclose(result, [0.4, 0.6, 0, 0, 0])
    with pytest.raises(ValueError, match="feasible"):
        process.reverse_probs(0, [0, 0, 0, 1, 0], 1)


def test_reverse_batch_matches_scalar_loop_and_handles_empty():
    process = build_process(ProcessConfig("uniform", 4, 0.1, 0.5), 3)
    current = np.array([[0, 2, 1], [1, 0, 2]])
    weights = np.random.default_rng(123).random(current.shape + (3,))
    time = np.array([1, 3])
    result = process.reverse_probs(current, weights, time)
    for i, j in np.ndindex(current.shape):
        expected = process.reverse_probs(current[i, j], weights[i, j], time[i])
        np.testing.assert_allclose(result[i, j], expected)
    assert process.reverse_probs(np.empty(0, dtype=int), np.empty((0, 3)), 1).shape == (0, 3)


@pytest.mark.parametrize(
    "xt,p,t", [(0, [0.1, np.nan, 0.9], 1), (0, [-0.1, 0.2, 0.9], 1),
               (0, [0.3, 0.2, 0.5], 0), (3, [0.3, 0.2, 0.5], 1),
               (0, [0.4, 0.6], 1)],
)
def test_bad_posterior_inputs_raise(xt, p, t):
    process = build_process(ProcessConfig("uniform", 2, 0.1, 0.2), 3)
    with pytest.raises(ValueError):
        process.reverse_probs(xt, p, t)
