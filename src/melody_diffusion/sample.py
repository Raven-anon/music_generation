"""Reverse diffusion sampling (reconstruction & rhythm-conditioned generation) for Agent C."""

from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from melody_diffusion.models.denoiser import Denoiser, build_denoiser
from melody_diffusion.models.process_adapter import (
    compute_reverse_probs,
    get_terminal_prior,
    load_process,
)
from melody_diffusion.train import make_generator, resolve_device, sha256_file


def _verify_rhythm_preserved(reference: Tensor, output: Tensor) -> None:
    ref_mask = reference >= 2
    out_mask = output >= 2
    if not torch.equal(ref_mask, out_mask):
        raise RuntimeError("Rhythm violation: onset_mask changed during sampling")
    if not torch.equal(reference[~ref_mask], output[~ref_mask]):
        raise RuntimeError("Rhythm violation: REST/HOLD tokens changed during sampling")


@torch.no_grad()
def sample_reverse(
    model: Denoiser,
    process: Any,
    tokens_t: Tensor,
    t_start: int,
    generator: torch.Generator,
    *,
    temp_min: float = 0.25,
    temp_max: float = 0.80,
    argmax_final_step: bool = True,
) -> Tensor:
    """Iteratively sample tokens_0 from tokens_t starting at step `t_start`.

    Args:
        model: Trained Denoiser outputting [B, L, K] logits.
        process: Forward/reverse process providing `reverse_probs(xt, p_x0, t)`.
        tokens_t: Long tensor of shape [L] or [B, L] with REST=0, HOLD=1, onsets=2..K+1.
        t_start: Starting diffusion timestep (>= 0). When t_start == 0, returns input unchanged.
        generator: Explicit torch.Generator on the same device as `tokens_t`.
        temp_min: Softmax temperature at t=1.
        temp_max: Softmax temperature at t=T.
        argmax_final_step: Whether to take deterministic MAP argmax at the final step t=1.

    Returns:
        tokens_0 tensor with the same shape and dtype as `tokens_t`.
    """
    if t_start < 0:
        raise ValueError(f"t_start must be >= 0, got {t_start}")
    if temp_min <= 0 or temp_max <= 0:
        raise ValueError("Temperatures must be positive")

    squeeze = tokens_t.ndim == 1
    if squeeze:
        curr = tokens_t.unsqueeze(0).clone().long()
    elif tokens_t.ndim == 2:
        curr = tokens_t.clone().long()
    else:
        raise ValueError(f"tokens_t must be 1D [L] or 2D [B, L], got {tuple(tokens_t.shape)}")

    if t_start == 0:
        return curr.squeeze(0) if squeeze else curr

    reference = curr.clone()
    onset_mask = curr >= 2
    device = curr.device
    batch_size = curr.shape[0]
    t_total = max(int(process.Q.shape[0] - 1) if hasattr(process, "Q") else int(t_start), int(t_start), 1)

    was_training = model.training
    model.eval()
    try:
        for t in range(int(t_start), 0, -1):
            if not onset_mask.any():
                break
            tau = float(temp_min) + (float(temp_max) - float(temp_min)) * ((t - 1) / max(1, t_total - 1))
            t_tensor = torch.full((batch_size,), t, dtype=torch.long, device=device)
            logits = model(curr, t_tensor, onset_mask)  # [B, L, K]
            p_x0_all = torch.softmax(logits / tau, dim=-1)

            xt_pitch = curr[onset_mask] - 2
            p_x0_onsets = p_x0_all[onset_mask]
            probs_prev = compute_reverse_probs(process, xt_pitch, p_x0_onsets, t)
            if argmax_final_step and t == 1:
                sampled_pitch = probs_prev.argmax(dim=-1)
            else:
                sampled_pitch = torch.multinomial(
                    probs_prev, num_samples=1, generator=generator
                ).squeeze(-1)
            curr[onset_mask] = sampled_pitch + 2
    finally:
        if was_training:
            model.train()

    _verify_rhythm_preserved(reference, curr)
    return curr.squeeze(0) if squeeze else curr


@torch.no_grad()
def sample_generate(
    model: Denoiser,
    process: Any,
    template_tokens: Tensor,
    generator: torch.Generator,
    t_start: int | None = None,
) -> Tensor:
    """Rhythm-conditioned generation from the terminal pitch prior.

    Extracts ONLY onset_mask and REST/HOLD from `template_tokens`, completely strips
    all original onset pitches, initializes onset positions from the process terminal
    prior, and runs `sample_reverse` from `t_start` (default `T`) down to 0.
    """
    squeeze = template_tokens.ndim == 1
    tmpl = template_tokens.unsqueeze(0).long() if squeeze else template_tokens.long()
    device = tmpl.device
    K = model.num_pitch_classes

    # Strip all original pitch values: keep ONLY REST (0), HOLD (1), and onset positions
    onset_mask = tmpl >= 2
    rhythm_only = torch.where(onset_mask, torch.zeros_like(tmpl), tmpl)

    prior = get_terminal_prior(process, K=K, device=device)
    tokens_T = rhythm_only.clone()
    for b in range(tmpl.shape[0]):
        mask_b = onset_mask[b]
        n_onsets = int(mask_b.sum().item())
        if n_onsets == 0:
            continue
        sampled_pitch = torch.multinomial(prior, num_samples=n_onsets, replacement=True, generator=generator)
        tokens_T[b, mask_b] = sampled_pitch + 2

    T = int(t_start) if t_start is not None else int(process.Q.shape[0] - 1)
    out = sample_reverse(model, process, tokens_T, t_start=T, generator=generator)
    return out.squeeze(0) if squeeze else out


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[Denoiser, dict[str, Any]]:
    """Load a saved Denoiser checkpoint in a standalone process."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_denoiser(ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _input_sha256(tokens: list[int]) -> str:
    payload = json.dumps(tokens, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def run_manifest_sampling(
    checkpoint_path: Path,
    manifest_path: Path,
    out_path: Path,
    device_arg: str = "auto",
    process_config_override: Path | None = None,
    allow_mock_process: bool = False,
) -> list[dict[str, Any]]:
    """Run batch reconstruction or generation from a JSONL manifest."""
    device = resolve_device(device_arg)
    ckpt_sha = sha256_file(checkpoint_path)
    model, ckpt = load_checkpoint(checkpoint_path, device)

    process_name = str(ckpt["process_name"])
    K = int(model.num_pitch_classes)
    proc_cfg_path = process_config_override
    if proc_cfg_path is None and ckpt.get("process_config_path"):
        proc_cfg_path = Path(ckpt["process_config_path"])

    use_mock = allow_mock_process or (ckpt.get("process_source") == "mock_placeholder_not_frozen")
    loaded_proc = load_process(
        process_name=process_name,
        K=K,
        process_config_path=proc_cfg_path,
        allow_mock=use_mock,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    lines = [line for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    for idx, line in enumerate(lines):
        row = json.loads(line)
        task = str(row.get("task", "reconstruction"))
        sample_seed = int(row.get("sample_seed", row.get("seed", 0)))
        tokens_in = row["tokens"]
        input_hash = row.get("input_sha256") or _input_sha256(tokens_in)
        reverse_t = row.get("reverse_t", row.get("t_start"))
        if reverse_t is None:
            reverse_t = loaded_proc.T if task == "generation" else 0
        reverse_t = int(reverse_t)

        base_record: dict[str, Any] = {
            "sample_id": row.get("sample_id", f"sample_{idx:05d}"),
            "run_id": ckpt.get("run_id", checkpoint_path.parent.name),
            "task": task,
            "clip_id": row.get("clip_id", ""),
            "group_id": row.get("group_id", ""),
            "source_noise": row.get("source_noise", process_name if task == "reconstruction" else "prior"),
            "model_process": process_name,
            "source_t": row.get("source_t", reverse_t),
            "reverse_t": reverse_t,
            "noise_seed": row.get("noise_seed", None),
            "sample_seed": sample_seed,
            "input_sha256": input_hash,
            "checkpoint_sha256": ckpt_sha,
        }

        try:
            gen = make_generator(sample_seed, device)
            tok_tensor = torch.tensor(tokens_in, dtype=torch.long, device=device)
            if task == "reconstruction":
                out_tensor = sample_reverse(
                    model, loaded_proc.process, tok_tensor, t_start=reverse_t, generator=gen
                )
            elif task == "generation":
                out_tensor = sample_generate(
                    model, loaded_proc.process, tok_tensor, generator=gen, t_start=reverse_t
                )
            else:
                raise ValueError(f"Unsupported task: {task!r}")

            base_record["tokens"] = [int(x) for x in out_tensor.detach().cpu().tolist()]
            base_record["status"] = "ok"
        except Exception as exc:
            base_record["tokens"] = None
            base_record["status"] = f"failed:{type(exc).__name__}:{exc}"

        records.append(base_record)

    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")

    return records


def main() -> None:
    parser = ArgumentParser(description="Run reverse sampling from a trained checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--process-config", type=Path, default=None)
    parser.add_argument("--allow-mock-process", action="store_true")
    args = parser.parse_args()

    records = run_manifest_sampling(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        out_path=args.out,
        device_arg=args.device,
        process_config_override=args.process_config,
        allow_mock_process=args.allow_mock_process,
    )
    ok_count = sum(1 for r in records if r["status"] == "ok")
    print(json.dumps({"total": len(records), "ok": ok_count, "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
