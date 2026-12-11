"""Process loader and clearly marked pre-G2 mock fallback for Agent C testing.

Official experiments MUST use Agent B's `melody_diffusion.processes.build_process`
with frozen `configs/process_uniform.yaml` and `configs/process_local.yaml`.
The `MockDiscreteProcess` in this file exists solely for unit tests and pre-G2
pipeline smoke verification; it is never used silently in formal training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor


@dataclass
class LoadedProcess:
    process: Any
    source: str  # "melody_diffusion.processes" or "mock_placeholder_not_frozen"
    config_path: str | None
    config_sha256: str | None
    T: int
    K: int


class MockDiscreteProcess:
    """Minimal discrete pitch Markov chain matching Section 2.3 / B1-B5 interface.

    Row = previous state, Column = next state.
    - uniform: R[a, b] = 1/K
    - local:   R = (1 - eps) * L + eps * U, with reflecting-stay boundaries on L
    - Q[0] = I, Qbar[0] = I, Qbar[t] = Qbar[t-1] @ Q[t].
    """

    def __init__(
        self,
        kind: str,
        K: int,
        T: int = 100,
        beta_start: float = 0.05,
        beta_end: float = 0.20,
        epsilon: float = 0.10,
    ) -> None:
        if kind not in ("uniform", "local"):
            raise ValueError(f"Unknown mock process kind: {kind}")
        if K <= 1:
            raise ValueError("K must be >= 2")
        if T <= 0:
            raise ValueError("T must be >= 1")

        self.kind = kind
        self.K = int(K)
        self.T = int(T)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.epsilon = float(epsilon)
        self.is_mock = True

        U = torch.full((K, K), 1.0 / K, dtype=torch.float64)
        if kind == "uniform":
            R = U
        else:
            L = torch.zeros((K, K), dtype=torch.float64)
            for i in range(K):
                if i > 0:
                    L[i, i - 1] += 0.5
                else:
                    L[i, i] += 0.5
                if i < K - 1:
                    L[i, i + 1] += 0.5
                else:
                    L[i, i] += 0.5
            R = (1.0 - self.epsilon) * L + self.epsilon * U

        eye = torch.eye(K, dtype=torch.float64)
        betas = torch.linspace(self.beta_start, self.beta_end, self.T, dtype=torch.float64)

        Q = torch.zeros((T + 1, K, K), dtype=torch.float64)
        Qbar = torch.zeros((T + 1, K, K), dtype=torch.float64)
        Q[0] = eye
        Qbar[0] = eye
        for t in range(1, T + 1):
            bt = betas[t - 1]
            Q[t] = (1.0 - bt) * eye + bt * R
            Qbar[t] = Qbar[t - 1] @ Q[t]

        self.Q = Q.to(torch.float32)
        self.Qbar = Qbar.to(torch.float32)
        self.terminal_prior = torch.full((K,), 1.0 / K, dtype=torch.float32)

    def corrupt(self, pitch_ids: Tensor, t: Tensor | int, generator: torch.Generator) -> Tensor:
        """Sample noisy pitch_ids x_t ~ Qbar[t][x_0, :]."""
        pitch_t = torch.as_tensor(pitch_ids, dtype=torch.long)
        device = pitch_t.device
        qbar = self.Qbar.to(device=device)

        if isinstance(t, int):
            if t == 0:
                return pitch_t.clone()
            probs = qbar[t][pitch_t]  # [..., K]
        else:
            t_tensor = torch.as_tensor(t, dtype=torch.long, device=device)
            while t_tensor.ndim < pitch_t.ndim:
                t_tensor = t_tensor.unsqueeze(-1)
            t_expanded = t_tensor.expand_as(pitch_t)
            probs = qbar[t_expanded, pitch_t]  # [..., K]

        flat_probs = probs.reshape(-1, self.K)
        sampled = torch.multinomial(flat_probs, num_samples=1, generator=generator).squeeze(-1)
        return sampled.reshape_as(pitch_t)

    def reverse_probs(self, xt: Tensor, p_x0: Tensor, t: int) -> Tensor:
        """Compute p(x_{t-1} = c | x_t = b) = sum_a p_x0[a] * posterior(c | b, a, t).

        Per Section 4 B5: normalize posterior(c | b, a, t) over c for each a BEFORE
        mixing with p_x0[a]. For t == 1, Qbar[0] = I so posterior collapses to delta(c=a)
        and reverse_probs equals p_x0.
        """
        if t < 1 or t > self.T:
            raise ValueError(f"t must be in [1, {self.T}], got {t}")

        xt_t = torch.as_tensor(xt, dtype=torch.long)
        p_x0_t = torch.as_tensor(p_x0, dtype=torch.float64, device=xt_t.device)
        if t == 1:
            return p_x0_t.to(dtype=p_x0.dtype if isinstance(p_x0, Tensor) else torch.float32)

        q_t = self.Q[t].to(device=xt_t.device, dtype=torch.float64)  # [K, K]
        qbar_prev = self.Qbar[t - 1].to(device=xt_t.device, dtype=torch.float64)  # [K, K]
        qbar_t = self.Qbar[t].to(device=xt_t.device, dtype=torch.float64)  # [K, K]

        # Shapes: xt_t [*shape], p_x0_t [*shape, K]
        # q_t[:, b] -> [*shape, K] (indexed over c)
        q_col = q_t[:, xt_t].movedim(0, -1)  # [*shape, K]
        # denom[a] = Qbar_t[a, b] -> [*shape, K] (indexed over a)
        denom = qbar_t[:, xt_t].movedim(0, -1)  # [*shape, K]

        # num[..., a, c] = Qbar_{t-1}[a, c] * Q_t[c, b]
        # Using explicit broadcasting: qbar_prev [K(a), K(c)] * q_col [..., 1, K(c)]
        num = qbar_prev * q_col.unsqueeze(-2)  # [*shape, K(a), K(c)]
        row_sums = num.sum(dim=-1, keepdim=True)
        # Guard against zero-probability denominator cleanly without NaN
        safe_denom = torch.where(denom.unsqueeze(-1) > 0, denom.unsqueeze(-1), row_sums)
        safe_denom = torch.where(safe_denom > 0, safe_denom, torch.ones_like(safe_denom))
        posterior = num / safe_denom  # [*shape, K(a), K(c)]
        # Re-normalize over c to eliminate floating-point drift
        post_sum = posterior.sum(dim=-1, keepdim=True)
        zero_mask = post_sum <= 0
        if zero_mask.any():
            uniform = torch.full_like(posterior, 1.0 / self.K)
            posterior = torch.where(zero_mask, uniform, posterior / torch.where(zero_mask, torch.ones_like(post_sum), post_sum))
        else:
            posterior = posterior / post_sum

        mixed = torch.einsum("...a,...ac->...c", p_x0_t, posterior)
        mixed = torch.clamp(mixed, min=0.0)
        mixed = mixed / mixed.sum(dim=-1, keepdim=True)
        return mixed.to(dtype=p_x0.dtype if isinstance(p_x0, Tensor) else torch.float32)


def _sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_process(
    process_name: str,
    K: int,
    process_config_path: Path | None = None,
    allow_mock: bool = False,
) -> LoadedProcess:
    """Load Agent B's process via `melody_diffusion.processes.build_process`.

    Falls back to `MockDiscreteProcess` ONLY when `allow_mock=True` and Agent B's
    module or config is not yet present.
    """
    import yaml

    try:
        from melody_diffusion.processes import build_process  # type: ignore[import-not-found]
    except ImportError:
        build_process = None

    if build_process is not None and process_config_path is not None and process_config_path.exists():
        cfg = yaml.safe_load(process_config_path.read_text(encoding="utf-8"))
        proc = build_process(cfg, K)
        q = proc.Q
        T = int(q.shape[0] - 1)
        return LoadedProcess(
            process=proc,
            source="melody_diffusion.processes",
            config_path=str(process_config_path),
            config_sha256=_sha256_file(process_config_path),
            T=T,
            K=int(K),
        )

    if not allow_mock:
        missing = []
        if build_process is None:
            missing.append("melody_diffusion.processes.build_process")
        if process_config_path is None or not process_config_path.exists():
            missing.append(f"process config ({process_config_path})")
        raise RuntimeError(
            "Agent B process module/config not available: "
            + ", ".join(missing)
            + ". Wait for G2 freeze or pass --allow-mock-process for pre-G2 smoke/dev runs."
        )

    proc = MockDiscreteProcess(kind=process_name, K=K)
    return LoadedProcess(
        process=proc,
        source="mock_placeholder_not_frozen",
        config_path=None,
        config_sha256=None,
        T=proc.T,
        K=proc.K,
    )


def get_terminal_prior(process: Any, K: int, device: torch.device) -> Tensor:
    """Extract terminal prior distribution over K pitch classes from a Process."""
    if hasattr(process, "terminal_prior") and process.terminal_prior is not None:
        raw_prior = process.terminal_prior
        if isinstance(raw_prior, np.ndarray):
            raw_prior = np.array(raw_prior, dtype=np.float32, copy=True)
        prior = torch.as_tensor(raw_prior, dtype=torch.float32, device=device)
    else:
        prior = torch.full((K,), 1.0 / K, dtype=torch.float32, device=device)
    prior = torch.clamp(prior, min=0.0)
    return prior / prior.sum()


def corrupt_onsets(
    process: Any,
    tokens_0: Tensor,
    onset_mask: Tensor,
    timesteps: Tensor,
    generator: torch.Generator,
) -> Tensor:
    """Corrupt ONLY onset positions in `tokens_0` using `process.corrupt`.

    Non-onset positions (REST=0, HOLD=1) are preserved identically.
    Uses Agent B's vectorized `corrupt_tokens` when available, with a per-sample
    fallback for mock or NumPy-only processes.
    """
    if not getattr(process, "is_mock", False):
        try:
            from melody_diffusion.processes import Process as BProcess, corrupt_tokens

            if isinstance(process, BProcess):
                return corrupt_tokens(
                    process, tokens_0, timesteps, generator, onset_mask=onset_mask
                )
        except ImportError:
            pass

    tokens_t = tokens_0.clone()
    batch_size = tokens_0.shape[0]
    device = tokens_0.device

    for b in range(batch_size):
        t_val = int(timesteps[b].item())
        if t_val == 0:
            continue
        mask_b = onset_mask[b]
        if not mask_b.any():
            continue
        pitch_0 = tokens_0[b, mask_b] - 2  # 0..K-1
        try:
            noisy = process.corrupt(pitch_0, t_val, generator)
        except TypeError:
            # Fallback if Agent B expects numpy array + numpy Generator
            np_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
            np_rng = np.random.default_rng(np_seed)
            noisy = process.corrupt(pitch_0.detach().cpu().numpy(), t_val, np_rng)
        noisy_t = torch.as_tensor(noisy, dtype=torch.long, device=device)
        tokens_t[b, mask_b] = noisy_t + 2

    return tokens_t


def compute_reverse_probs(
    process: Any,
    xt_pitch: Tensor,
    p_x0: Tensor,
    t: int,
) -> Tensor:
    """Call `process.reverse_probs(xt, p_x0, t)` safely across torch/numpy backends."""
    device = xt_pitch.device
    try:
        probs = process.reverse_probs(xt_pitch, p_x0, t)
    except TypeError:
        probs = process.reverse_probs(
            xt_pitch.detach().cpu().numpy(),
            p_x0.detach().cpu().numpy(),
            t,
        )
    probs_t = torch.as_tensor(probs, dtype=torch.float32, device=device)
    if not torch.isfinite(probs_t).all():
        raise ValueError(f"Non-finite reverse probabilities at t={t}")
    probs_t = torch.clamp(probs_t, min=0.0)
    row_sums = probs_t.sum(dim=-1, keepdim=True)
    if (row_sums <= 0).any():
        raise ValueError(f"Zero-sum reverse probability row at t={t}")
    return probs_t / row_sums
