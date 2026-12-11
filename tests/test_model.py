import copy
import json
from pathlib import Path

import pytest
import torch

from melody_diffusion.models import Denoiser, build_denoiser
from melody_diffusion.models.process_adapter import MockDiscreteProcess, corrupt_onsets
from melody_diffusion.train import (
    make_generator,
    onset_cross_entropy,
    set_seed,
    train_run,
)


MODEL_CFG = {
    "schema_version": "1.0",
    "architecture": "transformer_encoder",
    "num_pitch_classes": 37,
    "seq_len": 64,
    "d_model": 64,
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.0,
    "max_timesteps": 200,
}


def _sample_batch(batch_size: int = 2, seq_len: int = 64, K: int = 37):
    tokens = torch.zeros((batch_size, seq_len), dtype=torch.long)
    for b in range(batch_size):
        for pos in range(0, seq_len, 4):
            if pos == 16:
                tokens[b, pos : pos + 4] = 0  # REST
            else:
                tokens[b, pos] = 2 + ((pos + b * 3) % K)
                tokens[b, pos + 1 : pos + 4] = 1  # HOLD
    mask = tokens >= 2
    return tokens, mask


def test_denoiser_output_shape_and_config_roundtrip():
    model = build_denoiser(MODEL_CFG)
    tokens, mask = _sample_batch(batch_size=3)
    t = torch.tensor([1, 50, 100], dtype=torch.long)
    logits = model(tokens, t, mask)
    assert logits.shape == (3, 64, 37)
    assert torch.isfinite(logits).all()

    # Scalar timestep support
    logits_scalar = model(tokens[:1], torch.tensor(10), mask[:1])
    assert logits_scalar.shape == (1, 64, 37)

    # Round-trip config export
    rebuilt = build_denoiser(model.export_config())
    assert rebuilt.export_config() == model.export_config()


def test_denoiser_is_bidirectional_non_causal():
    set_seed(7, deterministic=True)
    model = build_denoiser(MODEL_CFG).eval()
    tokens_a, mask = _sample_batch(batch_size=1)
    tokens_b = tokens_a.clone()
    # Change a late onset pitch; non-causal attention must affect early position 0
    tokens_b[0, 60] = 2 + ((int(tokens_b[0, 60].item()) - 2 + 11) % 37)
    t = torch.tensor([25], dtype=torch.long)
    with torch.no_grad():
        logits_a = model(tokens_a, t, mask)
        logits_b = model(tokens_b, t, mask)
    assert not torch.allclose(logits_a[0, 0], logits_b[0, 0], atol=1e-6)


def test_onset_loss_ignores_non_onset_logits():
    tokens, mask = _sample_batch(batch_size=2)
    logits = torch.randn((2, 64, 37), requires_grad=True)
    loss_a = onset_cross_entropy(logits, tokens, mask)
    loss_a.backward()
    grad = logits.grad
    assert grad is not None
    # Non-onset positions must have strictly zero gradient
    assert torch.all(grad[~mask] == 0)
    assert torch.any(grad[mask] != 0)

    # Perturbing non-onset logits must not change loss value
    logits_perturbed = logits.detach().clone()
    logits_perturbed[~mask] += 1000.0
    loss_b = onset_cross_entropy(logits_perturbed, tokens, mask)
    assert torch.isclose(loss_a.detach(), loss_b, atol=1e-7)


@pytest.mark.parametrize("kind", ["uniform", "local"])
def test_corrupt_onsets_preserves_rest_and_hold(kind):
    proc = MockDiscreteProcess(kind=kind, K=37, T=100)
    tokens, mask = _sample_batch(batch_size=4)
    gen = make_generator(42, torch.device("cpu"))
    timesteps = torch.tensor([0, 1, 50, 100], dtype=torch.long)
    noisy = corrupt_onsets(proc, tokens, mask, timesteps, gen)

    assert torch.equal(noisy >= 2, mask)
    assert torch.equal(noisy[~mask], tokens[~mask])
    assert torch.equal(noisy[0], tokens[0])  # t=0 must be unchanged
    assert int(noisy[mask].min()) >= 2 and int(noisy[mask].max()) <= 38


def test_smoke_train_reproducibility_and_skip_and_no_overwrite(tmp_path: Path):
    train_cfg = {
        "schema_version": "1.0",
        "model_config": "configs/model.yaml",
        "dataset_path": str(tmp_path / "missing.jsonl"),
        "split_path": str(tmp_path / "missing_split.json"),
        "vocabulary_path": str(tmp_path / "missing_vocab.json"),
        "process_configs": {},
        "runs_dir": str(tmp_path / "runs"),
        "learning_rate": 3e-3,
        "weight_decay": 0.0,
        "batch_size": 8,
        "max_epochs": 10,
        "early_stopping_patience": 10,
        "grad_clip_norm": 1.0,
        "val_every_epochs": 1,
        "deterministic": True,
        "smoke": {
            "max_train_samples": 8,
            "max_val_samples": 4,
            "batch_size": 4,
            "max_epochs": 6,
            "early_stopping_patience": 6,
        },
    }

    meta1 = train_run(
        train_cfg=copy.deepcopy(train_cfg),
        model_cfg=copy.deepcopy(MODEL_CFG),
        process_name="uniform",
        seed=17,
        device_arg="cpu",
        smoke=True,
        run_id="run_a",
        allow_mock_process=True,
        synthetic_smoke=True,
    )
    meta2 = train_run(
        train_cfg=copy.deepcopy(train_cfg),
        model_cfg=copy.deepcopy(MODEL_CFG),
        process_name="uniform",
        seed=17,
        device_arg="cpu",
        smoke=True,
        run_id="run_b",
        allow_mock_process=True,
        synthetic_smoke=True,
    )

    assert meta1["status"] == "completed"
    assert meta1["synthetic_data"] is True
    assert meta1["process_source"] == "mock_placeholder_not_frozen"
    assert meta1["best_val_loss"] == meta2["best_val_loss"]

    ckpt_a = torch.load(tmp_path / "runs" / "run_a" / "best.pt", map_location="cpu", weights_only=False)
    ckpt_b = torch.load(tmp_path / "runs" / "run_b" / "best.pt", map_location="cpu", weights_only=False)
    for k in ckpt_a["model_state_dict"]:
        assert torch.equal(ckpt_a["model_state_dict"][k], ckpt_b["model_state_dict"][k])

    # Re-running completed run_id skips cleanly without overwriting
    meta_skip = train_run(
        train_cfg=copy.deepcopy(train_cfg),
        model_cfg=copy.deepcopy(MODEL_CFG),
        process_name="uniform",
        seed=17,
        device_arg="cpu",
        smoke=True,
        run_id="run_a",
        allow_mock_process=True,
        synthetic_smoke=True,
    )
    assert meta_skip["best_checkpoint_sha256"] == meta1["best_checkpoint_sha256"]

    # Incomplete run dir without --resume must raise FileExistsError
    incomplete = tmp_path / "runs" / "incomplete_run"
    incomplete.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        train_run(
            train_cfg=copy.deepcopy(train_cfg),
            model_cfg=copy.deepcopy(MODEL_CFG),
            process_name="local",
            seed=17,
            device_arg="cpu",
            smoke=True,
            run_id="incomplete_run",
            allow_mock_process=True,
            synthetic_smoke=True,
        )
