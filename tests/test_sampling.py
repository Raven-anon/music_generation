import copy
import json
from pathlib import Path

import pytest
import torch

from melody_diffusion.models import build_denoiser
from melody_diffusion.models.process_adapter import MockDiscreteProcess
from melody_diffusion.sample import (
    load_checkpoint,
    run_manifest_sampling,
    sample_generate,
    sample_reverse,
)
from melody_diffusion.train import make_generator, set_seed, train_run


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


def _make_rhythm_tokens(pitch_offset: int = 0) -> torch.Tensor:
    toks = [0] * 64
    for pos in range(0, 64, 4):
        if pos in (12, 44):
            toks[pos : pos + 4] = [0, 0, 0, 0]  # REST
        else:
            toks[pos] = 2 + ((pos + pitch_offset) % 37)
            toks[pos + 1 : pos + 4] = [1, 1, 1]  # HOLD
    return torch.tensor(toks, dtype=torch.long)


def test_sample_reverse_t0_is_identity():
    model = build_denoiser(MODEL_CFG).eval()
    proc = MockDiscreteProcess(kind="uniform", K=37, T=20)
    tokens = _make_rhythm_tokens()
    gen = make_generator(123, torch.device("cpu"))
    out = sample_reverse(model, proc, tokens, t_start=0, generator=gen)
    assert torch.equal(out, tokens)


@pytest.mark.parametrize("kind", ["uniform", "local"])
def test_sample_reverse_preserves_rhythm_and_is_reproducible(kind):
    set_seed(5, deterministic=True)
    model = build_denoiser(MODEL_CFG).eval()
    proc = MockDiscreteProcess(kind=kind, K=37, T=15)
    tokens = _make_rhythm_tokens()
    mask = tokens >= 2

    out1 = sample_reverse(model, proc, tokens, t_start=10, generator=make_generator(99, torch.device("cpu")))
    out2 = sample_reverse(model, proc, tokens, t_start=10, generator=make_generator(99, torch.device("cpu")))

    assert torch.equal(out1, out2)
    assert torch.equal(out1 >= 2, mask)
    assert torch.equal(out1[~mask], tokens[~mask])
    assert int(out1[mask].min()) >= 2 and int(out1[mask].max()) <= 38


@pytest.mark.parametrize("kind", ["uniform", "local"])
def test_sample_generate_strips_original_pitches(kind):
    set_seed(11, deterministic=True)
    model = build_denoiser(MODEL_CFG).eval()
    proc = MockDiscreteProcess(kind=kind, K=37, T=12)

    # Same rhythm template, completely different original onset pitches
    tmpl_a = _make_rhythm_tokens(pitch_offset=0)
    tmpl_b = _make_rhythm_tokens(pitch_offset=19)
    assert torch.equal(tmpl_a >= 2, tmpl_b >= 2)
    assert not torch.equal(tmpl_a[tmpl_a >= 2], tmpl_b[tmpl_b >= 2])

    gen_a = sample_generate(model, proc, tmpl_a, generator=make_generator(201, torch.device("cpu")))
    gen_b = sample_generate(model, proc, tmpl_b, generator=make_generator(201, torch.device("cpu")))

    # Identical output proves zero leakage of template original pitches
    assert torch.equal(gen_a, gen_b)
    mask = tmpl_a >= 2
    assert torch.equal(gen_a >= 2, mask)
    assert torch.equal(gen_a[~mask], tmpl_a[~mask])


def test_checkpoint_reload_and_manifest_cli(tmp_path: Path):
    train_cfg = {
        "schema_version": "1.0",
        "model_config": "configs/model.yaml",
        "dataset_path": str(tmp_path / "missing.jsonl"),
        "split_path": str(tmp_path / "missing_split.json"),
        "vocabulary_path": str(tmp_path / "missing_vocab.json"),
        "process_configs": {},
        "runs_dir": str(tmp_path / "runs"),
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "batch_size": 4,
        "max_epochs": 4,
        "early_stopping_patience": 4,
        "grad_clip_norm": 1.0,
        "val_every_epochs": 1,
        "deterministic": True,
        "smoke": {
            "max_train_samples": 8,
            "max_val_samples": 4,
            "batch_size": 4,
            "max_epochs": 3,
            "early_stopping_patience": 3,
        },
    }

    train_run(
        train_cfg=copy.deepcopy(train_cfg),
        model_cfg=copy.deepcopy(MODEL_CFG),
        process_name="local",
        seed=17,
        device_arg="cpu",
        smoke=True,
        run_id="local_seed17_smoke",
        allow_mock_process=True,
        synthetic_smoke=True,
    )

    ckpt_path = tmp_path / "runs" / "local_seed17_smoke" / "best.pt"
    reloaded, ckpt_meta = load_checkpoint(ckpt_path, torch.device("cpu"))
    assert reloaded.num_pitch_classes == 37
    assert ckpt_meta["process_name"] == "local"

    toks = _make_rhythm_tokens().tolist()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sample_id": "rec_001",
                        "task": "reconstruction",
                        "clip_id": "clip_001",
                        "group_id": "grp_001",
                        "source_noise": "local",
                        "source_t": 5,
                        "reverse_t": 5,
                        "noise_seed": 101,
                        "sample_seed": 201,
                        "tokens": toks,
                    }
                ),
                json.dumps(
                    {
                        "sample_id": "gen_001",
                        "task": "generation",
                        "clip_id": "clip_001",
                        "group_id": "grp_001",
                        "source_noise": "prior",
                        "reverse_t": 5,
                        "sample_seed": 202,
                        "tokens": toks,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_path = tmp_path / "preds.jsonl"
    records = run_manifest_sampling(
        checkpoint_path=ckpt_path,
        manifest_path=manifest,
        out_path=out_path,
        device_arg="cpu",
        allow_mock_process=True,
    )
    assert len(records) == 2
    assert all(r["status"] == "ok" for r in records)
    required_keys = {
        "sample_id",
        "run_id",
        "task",
        "clip_id",
        "group_id",
        "source_noise",
        "model_process",
        "source_t",
        "reverse_t",
        "noise_seed",
        "sample_seed",
        "tokens",
        "input_sha256",
        "checkpoint_sha256",
        "status",
    }
    for rec in records:
        assert required_keys.issubset(rec.keys())
        assert len(rec["tokens"]) == 64
        assert [x >= 2 for x in rec["tokens"]] == [x >= 2 for x in toks]
        assert [x for x in rec["tokens"] if x < 2] == [x for x in toks if x < 2]


def test_sample_reverse_annealed_options_and_batched_reproducibility():
    set_seed(17, deterministic=True)
    model = build_denoiser(MODEL_CFG).eval()
    proc = MockDiscreteProcess(kind="uniform", K=37, T=20)
    batch = torch.stack([_make_rhythm_tokens(0), _make_rhythm_tokens(5)], dim=0)
    mask = batch >= 2

    out_a = sample_reverse(
        model, proc, batch, t_start=6,
        generator=make_generator(77, torch.device("cpu")),
        temp_min=0.25, temp_max=0.80, argmax_final_step=True,
    )
    out_b = sample_reverse(
        model, proc, batch, t_start=6,
        generator=make_generator(77, torch.device("cpu")),
        temp_min=0.25, temp_max=0.80, argmax_final_step=True,
    )
    assert torch.equal(out_a, out_b)
    assert torch.equal(out_a >= 2, mask)
    assert torch.equal(out_a[~mask], batch[~mask])
