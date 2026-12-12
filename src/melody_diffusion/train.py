"""Reproducible training CLI for Agent C discrete pitch diffusion models."""

from __future__ import annotations

from argparse import ArgumentParser
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

from melody_diffusion.data import load_split
from melody_diffusion.models.denoiser import Denoiser, build_denoiser
from melody_diffusion.models.process_adapter import corrupt_onsets, load_process


DEFAULT_VAL_TIMESTEPS = [1, 2, 4, 10, 25, 50, 150, 350]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def git_commit_hash(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return dev


def set_seed(seed: int, deterministic: bool = True) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return {
        "seed": int(seed),
        "deterministic": bool(deterministic),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def build_timestep_probs(
    T: int,
    mode: str = "inverse_linear",
    offset: float = 5.0,
    device: torch.device | None = None,
) -> Tensor:
    """Construct discrete sampling probabilities over t in {1, ..., T}."""
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}")
    if mode == "uniform":
        weights = torch.ones(T, dtype=torch.float64)
    elif mode == "inverse_linear":
        if offset <= -1.0:
            raise ValueError(f"t_sampling_offset must be > -1, got {offset}")
        t_vals = torch.arange(1, T + 1, dtype=torch.float64)
        weights = 1.0 / (t_vals + float(offset))
    else:
        raise ValueError(f"Unsupported timestep_sampling mode: {mode!r}")
    probs = (weights / weights.sum()).to(dtype=torch.float32)
    if device is not None:
        probs = probs.to(device=device)
    return probs


def sample_timesteps(
    batch_size: int,
    probs: Tensor,
    generator: torch.Generator,
    device: torch.device,
) -> Tensor:
    """Sample integer timesteps in [1, len(probs)] from discrete distribution `probs`."""
    idx = torch.multinomial(probs, num_samples=batch_size, replacement=True, generator=generator)
    return (idx + 1).to(device=device, dtype=torch.long)


def onset_cross_entropy(logits: Tensor, tokens_0: Tensor, onset_mask: Tensor) -> Tensor:
    """Cross-entropy loss averaged strictly over onset positions (`onset_mask == True`).

    Non-onset positions (REST=0, HOLD=1) contribute zero loss and zero gradient.
    """
    mask = onset_mask.bool()
    if not mask.any():
        raise ValueError("Batch contains zero onset positions; cannot compute onset loss")
    selected_logits = logits[mask]  # [N_onsets, K]
    target_pitch_ids = (tokens_0[mask] - 2).long()  # [N_onsets] in 0..K-1
    if int(target_pitch_ids.min()) < 0 or int(target_pitch_ids.max()) >= logits.shape[-1]:
        raise ValueError("Target pitch IDs out of range [0, K-1] on onset positions")
    return F.cross_entropy(selected_logits, target_pitch_ids, reduction="mean")


class ClipTensorDataset(Dataset):
    """Tensor-backed dataset built from Agent A's `load_split` clip dictionaries."""

    def __init__(self, clips: list[dict[str, Any]], seq_len: int, K: int) -> None:
        self.tokens: list[Tensor] = []
        self.onset_masks: list[Tensor] = []
        self.clip_ids: list[str] = []
        skipped_no_onset = 0

        for row in clips:
            toks = row["tokens"]
            mask = row["onset_mask"]
            if len(toks) != seq_len or len(mask) != seq_len:
                raise ValueError(f"Clip {row.get('clip_id')} length != {seq_len}")
            tok_t = torch.tensor(toks, dtype=torch.long)
            mask_t = torch.tensor(mask, dtype=torch.bool)
            if not torch.equal(mask_t, tok_t >= 2):
                raise ValueError(f"Clip {row.get('clip_id')} onset_mask inconsistent with tokens")
            if not mask_t.any():
                skipped_no_onset += 1
                continue
            if int(tok_t.min()) < 0 or int(tok_t.max()) >= K + 2:
                raise ValueError(f"Clip {row.get('clip_id')} token out of vocabulary range")
            self.tokens.append(tok_t)
            self.onset_masks.append(mask_t)
            self.clip_ids.append(str(row.get("clip_id", "")))

        if not self.tokens:
            raise ValueError("No valid clips with onsets available")
        self.skipped_no_onset = skipped_no_onset

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        return self.tokens[idx], self.onset_masks[idx]


def build_synthetic_clips(
    num_clips: int,
    seq_len: int,
    K: int,
    seed: int,
    prefix: str,
) -> list[dict[str, Any]]:
    """Generate explicitly marked `synthetic=true` toy clips for pre-G1 smoke tests."""
    rng = random.Random(seed)
    clips: list[dict[str, Any]] = []
    for i in range(num_clips):
        tokens = [0] * seq_len
        pos = 0
        base_pitch = rng.randint(8, max(8, K - 10))
        while pos < seq_len:
            dur = rng.choice([2, 4, 4, 8])
            dur = min(dur, seq_len - pos)
            if rng.random() < 0.15 and any(t >= 2 for t in tokens):
                tokens[pos : pos + dur] = [0] * dur
            else:
                step = rng.choice([-2, -1, 0, 1, 2, 3, -3])
                base_pitch = max(0, min(K - 1, base_pitch + step))
                tokens[pos] = 2 + base_pitch
                if dur > 1:
                    tokens[pos + 1 : pos + dur] = [1] * (dur - 1)
            pos += dur
        if not any(t >= 2 for t in tokens):
            tokens[0] = 2 + (K // 2)
        clips.append(
            {
                "schema_version": "1.0",
                "synthetic": True,
                "clip_id": f"synthetic_{prefix}_{i:03d}",
                "piece_id": f"synthetic_{prefix}_{i:03d}",
                "group_id": f"synthetic_group_{prefix}_{i:03d}",
                "source_id": "synthetic_smoke",
                "source_relpath": "synthetic",
                "start_bar": 1,
                "bars": 4,
                "meter": "4/4",
                "steps_per_quarter": 4,
                "tempo_bpm": 100.0,
                "tokens": tokens,
                "onset_mask": [t >= 2 for t in tokens],
                "quantization_max_error_beats": 0.0,
                "flags": ["synthetic_smoke_only"],
            }
        )
    return clips


def validate_data_provenance(
    dataset_path: Path,
    split_path: Path,
    vocabulary_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Verify vocabulary and split checksums at startup before loading clips."""
    for label, p in (
        ("dataset", dataset_path),
        ("split", split_path),
        ("vocabulary", vocabulary_path),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {label} file: {p}")

    vocab_bytes = vocabulary_path.read_bytes()
    split_bytes = split_path.read_bytes()
    vocab = json.loads(vocab_bytes)
    split_meta = json.loads(split_bytes)

    if vocab.get("REST") != 0 or vocab.get("HOLD") != 1 or vocab.get("onset_start") != 2:
        raise ValueError("Vocabulary must satisfy REST=0, HOLD=1, onset_start=2")

    vocab_sha = sha256_bytes(vocab_bytes)
    if "vocabulary_sha256" in split_meta and split_meta["vocabulary_sha256"] != vocab_sha:
        raise ValueError("Vocabulary SHA-256 does not match split_v1.json")

    dataset_sha = sha256_file(dataset_path)
    if split_meta.get("dataset_sha256") != dataset_sha:
        raise ValueError("Dataset SHA-256 does not match split_v1.json")

    hashes = {
        "dataset_sha256": dataset_sha,
        "vocabulary_sha256": vocab_sha,
        "split_sha256": sha256_bytes(split_bytes),
    }
    return vocab, split_meta, hashes


@torch.no_grad()
def evaluate_epoch(
    model: Denoiser,
    loader: DataLoader,
    process: Any,
    T: int,
    device: torch.device,
    val_seed: int,
    val_timesteps: list[int] | None = None,
    t_sampling_mode: str = "inverse_linear",
    t_sampling_offset: float = 3.0,
) -> dict[str, float]:
    """Evaluate deterministically across a stratified timestep grid weighted to match training."""
    model.eval()
    grid = sorted({t for t in (val_timesteps or DEFAULT_VAL_TIMESTEPS) if 1 <= t <= T})
    if not grid:
        grid = [1] if T == 1 else sorted({1, max(1, T // 2), T})

    weighted_loss = 0.0
    total_weight = 0.0
    weighted_correct = 0.0
    light_loss = 0.0
    light_correct = 0
    light_onsets = 0

    for t_val in grid:
        gen = make_generator(val_seed + t_val * 1009, device)
        t_weight = (1.0 / (t_val + float(t_sampling_offset))) if t_sampling_mode == "inverse_linear" else 1.0
        t_loss_sum = 0.0
        t_correct = 0
        t_onsets = 0
        for tokens_0, onset_mask in loader:
            tokens_0 = tokens_0.to(device)
            onset_mask = onset_mask.to(device)
            batch_size = tokens_0.shape[0]
            timesteps = torch.full((batch_size,), t_val, dtype=torch.long, device=device)
            tokens_t = corrupt_onsets(process, tokens_0, onset_mask, timesteps, gen)

            logits = model(tokens_t, timesteps, onset_mask)
            loss = onset_cross_entropy(logits, tokens_0, onset_mask)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite validation loss encountered")

            n_onsets = int(onset_mask.sum().item())
            preds = logits[onset_mask].argmax(dim=-1)
            targets = (tokens_0[onset_mask] - 2).long()
            correct = int((preds == targets).sum().item())

            loss_sum = float(loss.item()) * n_onsets
            t_loss_sum += loss_sum
            t_correct += correct
            t_onsets += n_onsets
            if t_val <= 10:
                light_loss += loss_sum
                light_correct += correct
                light_onsets += n_onsets

        t_mean_loss = t_loss_sum / max(1, t_onsets)
        t_mean_acc = t_correct / max(1, t_onsets)
        weighted_loss += t_weight * t_mean_loss
        weighted_correct += t_weight * t_mean_acc
        total_weight += t_weight

    val_loss = weighted_loss / max(1e-12, total_weight)
    val_acc = weighted_correct / max(1e-12, total_weight)
    return {
        "val_loss": val_loss,
        "val_onset_acc": val_acc,
        "val_light_loss": (light_loss / light_onsets) if light_onsets else val_loss,
        "val_light_acc": (light_correct / light_onsets) if light_onsets else val_acc,
    }


@torch.no_grad()
def compute_t0_copy_accuracy(
    model: Denoiser,
    dataset: ClipTensorDataset,
    device: torch.device,
    batch_size: int = 32,
) -> float:
    """Measure clean-input (t=0) onset copy accuracy without hardcoding."""
    was_training = model.training
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    try:
        for tokens_0, onset_mask in loader:
            tokens_0 = tokens_0.to(device)
            onset_mask = onset_mask.to(device)
            timesteps = torch.zeros(tokens_0.shape[0], dtype=torch.long, device=device)
            logits = model(tokens_0, timesteps, onset_mask)
            preds = logits[onset_mask].argmax(dim=-1)
            targets = (tokens_0[onset_mask] - 2).long()
            correct += int((preds == targets).sum().item())
            total += int(targets.numel())
    finally:
        if was_training:
            model.train()
    return correct / max(1, total)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


class ModelEMA:
    """Exponential moving average shadow copy of the Denoiser weights."""

    def __init__(self, model: Denoiser, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: Denoiser, step: int) -> None:
        eff_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for p_s, p in zip(self.shadow.parameters(), model.parameters()):
            p_s.lerp_(p.detach(), 1.0 - eff_decay)
        for b_s, b in zip(self.shadow.buffers(), model.buffers()):
            b_s.copy_(b)


def save_checkpoint(
    path: Path,
    model: Denoiser,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    bad_epochs: int,
    extra: dict[str, Any],
    ema: ModelEMA | None = None,
) -> None:
    payload = {
        "schema_version": "1.0",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "ema_state_dict": ema.shadow.state_dict() if ema is not None else None,
        "model_config": model.export_config(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_loss": float(best_val_loss),
        "bad_epochs": int(bad_epochs),
        **extra,
    }
    torch.save(payload, path)


def _make_scheduler(
    optimizer: torch.optim.Optimizer,
    max_epochs: int,
    warmup_epochs: int,
    lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, min(warmup_epochs, max(0, max_epochs - 1)))
    min_ratio = min_lr / max(lr, 1e-12)

    def lr_lambda(epoch_idx: int) -> float:
        # epoch_idx starts at 0 before first scheduler.step()
        step_ep = epoch_idx + 1
        if warmup > 0 and step_ep <= warmup:
            return 0.1 + 0.9 * (step_ep / warmup)
        denom = max(1, max_epochs - warmup)
        progress = min(1.0, max(0.0, (step_ep - warmup) / denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_run(
    train_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    process_name: str,
    seed: int,
    device_arg: str = "auto",
    smoke: bool = False,
    run_id: str | None = None,
    resume: bool = False,
    allow_mock_process: bool = False,
    synthetic_smoke: bool = False,
    dataset_override: Path | None = None,
    split_override: Path | None = None,
    vocab_override: Path | None = None,
    process_config_override: Path | None = None,
    runs_dir_override: Path | None = None,
    train_config_path: Path | None = None,
    model_config_path: Path | None = None,
) -> dict[str, Any]:
    if process_name not in ("uniform", "local"):
        raise ValueError(f"process must be 'uniform' or 'local', got {process_name!r}")

    device = resolve_device(device_arg)
    det_info = set_seed(seed, deterministic=bool(train_cfg.get("deterministic", True)))

    runs_root = Path(runs_dir_override or train_cfg.get("runs_dir", "runs"))
    resolved_run_id = run_id or (f"{process_name}_seed{seed}_smoke" if smoke else f"{process_name}_seed{seed}")
    run_dir = runs_root / resolved_run_id

    meta_path = run_dir / "metadata.json"
    metrics_path = run_dir / "metrics.csv"
    last_ckpt_path = run_dir / "last.pt"
    best_ckpt_path = run_dir / "best.pt"
    resolved_cfg_path = run_dir / "config_resolved.yaml"

    if run_dir.exists():
        if meta_path.exists():
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if prev_meta.get("status") == "completed" and not resume:
                print(f"[skip] Run '{resolved_run_id}' already completed at {run_dir}.")
                return prev_meta
        if not resume:
            raise FileExistsError(
                f"Run directory already exists: {run_dir}. "
                "Refusing to overwrite; pass --resume to continue or specify a new --run-id."
            )
    else:
        if resume:
            raise FileNotFoundError(f"--resume requested but run directory does not exist: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)

    # 1. Load data (real or explicitly marked synthetic for pre-G1 smoke tests)
    dataset_path = Path(dataset_override or train_cfg["dataset_path"])
    split_path = Path(split_override or train_cfg["split_path"])
    vocab_path = Path(vocab_override or train_cfg["vocabulary_path"])

    use_synthetic = False
    data_status = "unknown"
    if synthetic_smoke:
        if not smoke:
            raise ValueError("--synthetic-smoke may only be used together with --smoke")
        use_synthetic = True
    elif not dataset_path.exists() and smoke:
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Generate Agent A data first, "
            "or pass --synthetic-smoke for a synthetic=true toy smoke test."
        )

    if use_synthetic:
        K = int(model_cfg["num_pitch_classes"])
        seq_len = int(model_cfg.get("seq_len", 64))
        vocab = {
            "schema_version": "1.0",
            "pitch_min": 48,
            "pitch_max": 48 + K - 1,
            "K": K,
            "REST": 0,
            "HOLD": 1,
            "onset_start": 2,
            "synthetic": True,
        }
        data_hashes = {
            "dataset_sha256": None,
            "vocabulary_sha256": None,
            "split_sha256": None,
        }
        data_status = "synthetic_smoke_only"
        smoke_cfg = train_cfg.get("smoke", {})
        train_clips = build_synthetic_clips(
            int(smoke_cfg.get("max_train_samples", 16)), seq_len, K, seed=seed + 11, prefix="train"
        )
        val_clips = build_synthetic_clips(
            int(smoke_cfg.get("max_val_samples", 8)), seq_len, K, seed=seed + 23, prefix="val"
        )
    else:
        vocab, split_meta, data_hashes = validate_data_provenance(
            dataset_path, split_path, vocab_path
        )
        data_status = str(split_meta.get("status", "unknown"))
        K = int(vocab["K"])
        if int(model_cfg["num_pitch_classes"]) != K:
            raise ValueError(
                f"model.yaml num_pitch_classes ({model_cfg['num_pitch_classes']}) != vocabulary K ({K})"
            )
        seq_len = int(model_cfg.get("seq_len", 64))
        train_clips = load_split(dataset_path, split_path, "train")
        val_clips = load_split(dataset_path, split_path, "validation")
        if smoke:
            smoke_cfg = train_cfg.get("smoke", {})
            train_clips = train_clips[: int(smoke_cfg.get("max_train_samples", 16))]
            val_clips = val_clips[: int(smoke_cfg.get("max_val_samples", 8))]

    train_ds = ClipTensorDataset(train_clips, seq_len=seq_len, K=K)
    val_ds = ClipTensorDataset(val_clips, seq_len=seq_len, K=K)

    # 2. Load forward/reverse process (Agent B official or explicit pre-G2 mock)
    proc_cfg_path = process_config_override
    if proc_cfg_path is None:
        proc_map = train_cfg.get("process_configs", {})
        if process_name in proc_map:
            proc_cfg_path = Path(proc_map[process_name])
    loaded_proc = load_process(
        process_name=process_name,
        K=K,
        process_config_path=proc_cfg_path,
        allow_mock=allow_mock_process,
    )
    if loaded_proc.T > int(model_cfg.get("max_timesteps", 1000)):
        raise ValueError(
            f"Process T={loaded_proc.T} exceeds model max_timesteps={model_cfg.get('max_timesteps')}"
        )

    # 3. Hyperparameters (apply smoke overrides if --smoke)
    if smoke:
        smoke_cfg = train_cfg.get("smoke", {})
        batch_size = min(int(smoke_cfg.get("batch_size", 8)), len(train_ds))
        max_epochs = int(smoke_cfg.get("max_epochs", 30))
        patience = int(smoke_cfg.get("early_stopping_patience", max_epochs))
        warmup_epochs = int(smoke_cfg.get("warmup_epochs", min(3, max(1, max_epochs // 4))))
    else:
        batch_size = min(int(train_cfg.get("batch_size", 32)), len(train_ds))
        max_epochs = int(train_cfg.get("max_epochs", 350))
        patience = int(train_cfg.get("early_stopping_patience", 60))
        warmup_epochs = int(train_cfg.get("warmup_epochs", 15))

    lr = float(train_cfg.get("learning_rate", 5e-4))
    min_lr = float(train_cfg.get("min_learning_rate", 1e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.02))
    ema_decay = float(train_cfg.get("ema_decay", 0.99))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    val_every = int(train_cfg.get("val_every_epochs", 1))
    t_sampling_mode = str(train_cfg.get("timestep_sampling", "inverse_linear"))
    t_sampling_offset = float(train_cfg.get("t_sampling_offset", 3.0))
    val_timesteps = [int(x) for x in train_cfg.get("val_timesteps", DEFAULT_VAL_TIMESTEPS)]

    t_probs = build_timestep_probs(
        loaded_proc.T, mode=t_sampling_mode, offset=t_sampling_offset, device=device
    )

    # 4. Build model, EMA, optimizer, and LR scheduler
    model = build_denoiser(model_cfg).to(device)
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = _make_scheduler(optimizer, max_epochs=max_epochs, warmup_epochs=warmup_epochs, lr=lr, min_lr=min_lr)

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ema is not None and ckpt.get("ema_state_dict") is not None:
            ema.shadow.load_state_dict(ckpt["ema_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_loss = float(ckpt["best_val_loss"])
        bad_epochs = int(ckpt["bad_epochs"])
        best_epoch = int(ckpt.get("best_epoch", 0))

    resolved_cfg = {
        "schema_version": "1.0",
        "run_id": resolved_run_id,
        "process_name": process_name,
        "process_source": loaded_proc.source,
        "process_config_path": loaded_proc.config_path,
        "process_T": loaded_proc.T,
        "smoke": bool(smoke),
        "synthetic_data": bool(use_synthetic),
        "data_status": data_status,
        "seed": int(seed),
        "device": str(device),
        "model": model.export_config(),
        "train": {
            "optimizer": "adamw",
            "learning_rate": lr,
            "min_learning_rate": min_lr,
            "warmup_epochs": warmup_epochs,
            "weight_decay": weight_decay,
            "ema_decay": ema_decay,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "grad_clip_norm": grad_clip,
            "val_every_epochs": val_every,
            "timestep_sampling": t_sampling_mode,
            "t_sampling_offset": t_sampling_offset,
            "val_timesteps": val_timesteps,
            "deterministic": bool(train_cfg.get("deterministic", True)),
        },
        "data": {
            "dataset_path": None if use_synthetic else str(dataset_path),
            "split_path": None if use_synthetic else str(split_path),
            "vocabulary_path": None if use_synthetic else str(vocab_path),
            "num_train_clips": len(train_ds),
            "num_val_clips": len(val_ds),
        },
    }
    resolved_cfg_path.write_text(
        yaml.safe_dump(resolved_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    ckpt_extra = {
        "run_id": resolved_run_id,
        "vocabulary": vocab,
        "process_name": process_name,
        "process_source": loaded_proc.source,
        "process_config_path": loaded_proc.config_path,
        "process_config_sha256": loaded_proc.config_sha256,
        "T": loaded_proc.T,
        "seed": int(seed),
        "smoke": bool(smoke),
        "synthetic_data": bool(use_synthetic),
        "data_status": data_status,
        **data_hashes,
    }

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    metric_fields = [
        "epoch",
        "global_step",
        "train_loss",
        "val_loss",
        "val_onset_acc",
        "val_light_loss",
        "val_light_acc",
        "lr",
        "elapsed_sec",
        "is_best",
    ]
    if not metrics_path.exists() or not resume:
        with metrics_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metric_fields, lineterminator="\n")
            writer.writeheader()

    t0 = time.perf_counter()
    stop_reason = "max_epochs"
    last_epoch = start_epoch - 1

    for epoch in range(start_epoch, max_epochs + 1):
        last_epoch = epoch
        model.train()
        shuffle_gen = torch.Generator()
        shuffle_gen.manual_seed(seed + epoch * 9973)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            generator=shuffle_gen,
        )
        noise_gen = make_generator(seed + epoch * 100003, device)

        epoch_loss_sum = 0.0
        epoch_onsets = 0

        for tokens_0, onset_mask in train_loader:
            tokens_0 = tokens_0.to(device)
            onset_mask = onset_mask.to(device)
            bsz = tokens_0.shape[0]

            timesteps = sample_timesteps(bsz, t_probs, noise_gen, device)
            tokens_t = corrupt_onsets(
                loaded_proc.process, tokens_0, onset_mask, timesteps, noise_gen
            )

            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens_t, timesteps, onset_mask)
            loss = onset_cross_entropy(logits, tokens_0, onset_mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch={epoch}, step={global_step}")

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm at epoch={epoch}, step={global_step}")
            optimizer.step()
            global_step += 1
            if ema is not None:
                ema.update(model, global_step)
            n_onsets = int(onset_mask.sum().item())
            epoch_loss_sum += float(loss.item()) * n_onsets
            epoch_onsets += n_onsets

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = epoch_loss_sum / max(1, epoch_onsets)
        is_best = False
        val_metrics: dict[str, float] | None = None

        eval_model = ema.shadow if ema is not None else model
        if epoch % val_every == 0 or epoch == max_epochs:
            val_metrics = evaluate_epoch(
                model=eval_model,
                loader=val_loader,
                process=loaded_proc.process,
                T=loaded_proc.T,
                device=device,
                val_seed=seed + 500009,
                val_timesteps=val_timesteps,
                t_sampling_mode=t_sampling_mode,
                t_sampling_offset=t_sampling_offset,
            )
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                best_epoch = epoch
                bad_epochs = 0
                is_best = True
                save_checkpoint(
                    best_ckpt_path,
                    model=eval_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    bad_epochs=bad_epochs,
                    extra={**ckpt_extra, "best_epoch": best_epoch, "is_ema": ema is not None},
                )
            else:
                bad_epochs += 1

        save_checkpoint(
            last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            best_val_loss=best_val_loss,
            bad_epochs=bad_epochs,
            extra={**ckpt_extra, "best_epoch": best_epoch},
            ema=ema,
        )

        elapsed = round(time.perf_counter() - t0, 4)
        with metrics_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metric_fields, lineterminator="\n")
            writer.writerow(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "train_loss": f"{train_loss:.6f}",
                    "val_loss": "" if val_metrics is None else f"{val_metrics['val_loss']:.6f}",
                    "val_onset_acc": "" if val_metrics is None else f"{val_metrics['val_onset_acc']:.6f}",
                    "val_light_loss": "" if val_metrics is None else f"{val_metrics['val_light_loss']:.6f}",
                    "val_light_acc": "" if val_metrics is None else f"{val_metrics['val_light_acc']:.6f}",
                    "lr": f"{current_lr:.8g}",
                    "elapsed_sec": f"{elapsed:.4f}",
                    "is_best": int(is_best),
                }
            )

        if bad_epochs >= patience:
            stop_reason = f"early_stopping(patience={patience})"
            break

    total_time = round(time.perf_counter() - t0, 4)

    # Evaluate t=0 clean-input copy accuracy on the saved best checkpoint
    best_model = model
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        best_model = build_denoiser(best_ckpt["model_config"]).to(device)
        best_model.load_state_dict(best_ckpt["model_state_dict"])
    train_t0_copy_acc = compute_t0_copy_accuracy(best_model, train_ds, device=device, batch_size=batch_size)
    val_t0_copy_acc = compute_t0_copy_accuracy(best_model, val_ds, device=device, batch_size=batch_size)

    repo_root = Path.cwd()
    metadata = {
        "schema_version": "1.0",
        "run_id": resolved_run_id,
        "status": "completed",
        "stop_reason": stop_reason,
        "smoke": bool(smoke),
        "synthetic_data": bool(use_synthetic),
        "data_status": data_status,
        "process_name": process_name,
        "process_source": loaded_proc.source,
        "process_config_path": loaded_proc.config_path,
        "process_config_sha256": loaded_proc.config_sha256,
        "process_T": loaded_proc.T,
        "K": K,
        "seq_len": seq_len,
        "num_train_clips": len(train_ds),
        "num_val_clips": len(val_ds),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "total_epochs": last_epoch,
        "best_epoch": best_epoch,
        "global_steps": global_step,
        "best_val_loss": None if not np.isfinite(best_val_loss) else round(best_val_loss, 6),
        "train_t0_copy_acc": round(train_t0_copy_acc, 6),
        "val_t0_copy_acc": round(val_t0_copy_acc, 6),
        "timestep_sampling": t_sampling_mode,
        "t_sampling_offset": t_sampling_offset,
        "ema_decay": ema_decay,
        "total_time_sec": total_time,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "git_commit": git_commit_hash(repo_root),
        **det_info,
        **data_hashes,
        "model_config_sha256": sha256_file(model_config_path) if model_config_path and model_config_path.exists() else None,
        "train_config_sha256": sha256_file(train_config_path) if train_config_path and train_config_path.exists() else None,
        "best_checkpoint_sha256": sha256_file(best_ckpt_path) if best_ckpt_path.exists() else None,
        "last_checkpoint_sha256": sha256_file(last_ckpt_path) if last_ckpt_path.exists() else None,
    }
    write_json(meta_path, metadata)
    return metadata


def main() -> None:
    parser = ArgumentParser(description="Train a discrete pitch diffusion denoiser.")
    parser.add_argument("--config", type=Path, required=True, help="Path to configs/train.yaml")
    parser.add_argument("--process", choices=["uniform", "local"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--smoke", action="store_true", help="Run small-sample diagnostic smoke test")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt in existing run dir")
    parser.add_argument(
        "--allow-mock-process",
        action="store_true",
        help="Allow pre-G2 mock process fallback when Agent B's process module/config is unavailable",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Use synthetic=true toy data for --smoke when real dataset is not yet present",
    )
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--vocab", type=Path, default=None)
    parser.add_argument("--process-config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None, help="Override runs_dir")
    args = parser.parse_args()

    train_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg_path = Path(train_cfg["model_config"])
    model_cfg = yaml.safe_load(model_cfg_path.read_text(encoding="utf-8"))

    meta = train_run(
        train_cfg=train_cfg,
        model_cfg=model_cfg,
        process_name=args.process,
        seed=args.seed,
        device_arg=args.device,
        smoke=args.smoke,
        run_id=args.run_id,
        resume=args.resume,
        allow_mock_process=args.allow_mock_process,
        synthetic_smoke=args.synthetic_smoke,
        dataset_override=args.dataset,
        split_override=args.split,
        vocab_override=args.vocab,
        process_config_override=args.process_config,
        runs_dir_override=args.out_dir,
        train_config_path=args.config,
        model_config_path=model_cfg_path,
    )
    print(json.dumps(meta, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
