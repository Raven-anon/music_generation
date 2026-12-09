from dataclasses import replace

import numpy as np
import pytest

from melody_diffusion.processes import ProcessConfig, build_process, corrupt_tokens
from melody_diffusion.processes.forward import choose_timepoints, compare_tokens, match_timepoints, summarize
from melody_diffusion.processes.validate import check_toy


@pytest.mark.parametrize("mechanism", ["uniform", "local"])
def test_doubly_stochastic_and_cumulative(mechanism):
    config = ProcessConfig(mechanism, 9, 0.05, 0.20, epsilon=0.1 if mechanism == "local" else 0)
    process = build_process(config, 5)
    np.testing.assert_array_equal(process.Q[0], np.eye(5))
    np.testing.assert_array_equal(process.Qbar[0], np.eye(5))
    assert process.Q.min() >= 0 and process.Qbar.min() >= 0
    for matrix in (process.Q, process.Qbar):
        np.testing.assert_allclose(matrix.sum(axis=-1), 1, atol=1e-12)
        np.testing.assert_allclose(matrix.sum(axis=-2), 1, atol=1e-12)
    np.testing.assert_allclose(process.Qbar[2], process.Q[1] @ process.Q[2])


def test_hand_computed_uniform_two_steps():
    uniform = build_process(ProcessConfig("uniform", 2, 0.2, 0.4), 2)
    np.testing.assert_allclose(uniform.Q[1], [[0.9, 0.1], [0.1, 0.9]])
    np.testing.assert_allclose(uniform.Qbar[2], [[0.74, 0.26], [0.26, 0.74]])


def test_local_reflecting_boundary_and_singleton():
    local = ProcessConfig("local", 1, 1, 1)
    np.testing.assert_array_equal(build_process(local, 3).Q[1], [
        [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
    ])
    np.testing.assert_array_equal(build_process(local, 1).Q[1], [[1]])
    mixed = build_process(replace(local, epsilon=0.1), 3)
    np.testing.assert_allclose(mixed.Q[1, 0], [0.45 + 1/30, 0.45 + 1/30, 1/30])


def test_shared_schedule_mixes_candidate_vocabulary():
    config = ProcessConfig("local", 100, 0.05, 0.20, epsilon=0.10)
    assert build_process(config, 37).terminal_tv.max() > 0.01
    assert build_process(replace(config, T=350), 37).terminal_tv.max() <= 0.01
    assert build_process(ProcessConfig("uniform", 350, 0.05, 0.20), 37).terminal_tv.max() <= 0.01


@pytest.mark.parametrize("mechanism", ["uniform", "local"])
def test_direct_and_stepwise_sampling_distributions(mechanism):
    assert all(check_toy(mechanism)["checks"].values())


def test_batch_time_mask_and_rng():
    process = build_process(ProcessConfig("uniform", 2, 0.3, 0.7), 5)
    tokens = np.array([[2, 1, 0, 4, 1, 3], [0, 4, 1, 2, 3, 0]])
    mask = tokens >= 2
    first = corrupt_tokens(process, tokens, [0, 2], np.random.default_rng(2), onset_mask=mask)
    second = corrupt_tokens(process, tokens, [0, 2], np.random.default_rng(2))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[0], tokens[0])
    np.testing.assert_array_equal(first[~mask], tokens[~mask])
    np.testing.assert_array_equal(first >= 2, mask)
    np.testing.assert_array_equal(corrupt_tokens(process, [0, 0], 2, np.random.default_rng(3)), [0, 0])
    with pytest.raises(TypeError, match="explicit"):
        process.corrupt(tokens, 1, None)
    with pytest.raises(ValueError, match="onset_mask"):
        corrupt_tokens(process, tokens, 1, np.random.default_rng(0), onset_mask=~mask)


def test_forward_direction_turns_and_rests():
    reference = [2, 1, 5, 5, 4, 0, 6, 3]
    noisy = [2, 1, 5, 5, 6, 0, 2, 4]
    result = compare_tokens(reference, noisy)
    assert result == {
        "onsets": 6, "changed_onsets": 3, "abs_shift_sum": 7,
        "intervals": 4, "direction_errors": 2, "turn_slots": 2,
        "turn_differences": 1, "lost_turns": 1, "gained_turns": 0,
    }
    with pytest.raises(ValueError, match="holds"):
        compare_tokens(reference, [2, 0, *noisy[2:]])


def test_forward_summary_null_and_timepoint_matching():
    counts = compare_tokens([0, 2, 1], [0, 3, 1])
    rows = summarize([dict(mechanism="local", t=9, clip_id="x", group_id="g",
                           synthetic="true", split="test", **counts)])
    by_metric = {row["metric_name"]: row for row in rows}
    assert by_metric["direction_damage"]["value"] is None
    assert by_metric["direction_damage"]["missing_reason"] == "no_intervals"
    assert by_metric["turn_change"]["value"] is None
    profile = {"uniform": np.column_stack([np.arange(11)/10, np.arange(11)]),
               "local": np.column_stack([np.arange(11)/10, np.arange(11)])}
    levels = choose_timepoints(profile)
    assert levels == [0, 2, 4, 6, 8, 10]
    _, matches = match_timepoints(profile, levels)
    assert all(row["source_t"] == row["reverse_t"] for row in matches)


def test_torch_cpu_corruption_and_posterior():
    torch = pytest.importorskip("torch")
    process = build_process(ProcessConfig("local", 4, 0.05, 0.2, epsilon=0.1), 3)
    tokens = torch.tensor([[2, 1, 4, 0], [2, 3, 1, 4]])
    generator = torch.Generator(device=tokens.device).manual_seed(101)
    noisy = corrupt_tokens(process, tokens, torch.tensor([0, 4]), generator)
    assert noisy.device == tokens.device
    assert torch.equal(noisy[0], tokens[0])
    assert torch.equal(noisy[tokens < 2], tokens[tokens < 2])
    p = torch.softmax(torch.rand((2, 4, 3), generator=generator), dim=-1).requires_grad_()
    xt = torch.clamp(noisy - 2, min=0)
    result = process.reverse_probs(xt, p, torch.tensor([1, 3]))
    expected = process.reverse_probs(xt.numpy(), p.detach().numpy(), [1, 3])
    torch.testing.assert_close(result, torch.from_numpy(expected).float())
    result[..., 0].sum().backward()
    assert torch.isfinite(p.grad).all()
