from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class ProcessConfig:
    mechanism: str
    T: int
    beta_start: float
    beta_end: float
    epsilon: float = 0.0
    terminal_tv_max: float = 0.01
    schema_version: str = "1.0"

    def __post_init__(self):
        if self.schema_version != "1.0":
            raise ValueError("unsupported process schema")
        if self.mechanism not in {"uniform", "local"}:
            raise ValueError("mechanism must be uniform or local")
        if type(self.T) is not int or self.T < 1:
            raise ValueError("T must be a positive integer")
        if not 0.0 <= self.beta_start <= self.beta_end <= 1.0:
            raise ValueError("require 0 <= beta_start <= beta_end <= 1")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if self.mechanism == "uniform" and self.epsilon != 0:
            raise ValueError("epsilon applies to the local mechanism")
        if not 0 < self.terminal_tv_max <= 0.01:
            raise ValueError("terminal_tv_max must be in (0, 0.01]")


def _torch_for(value):
    torch = sys.modules.get("torch")
    return torch if torch is not None and isinstance(value, torch.Tensor) else None


def _numpy_indices(value, low, high, label):
    value = np.asarray(value)
    if value.dtype.kind not in "iu" or np.any((value < low) | (value > high)):
        raise ValueError(f"{label} must contain integer IDs in [{low}, {high}]")
    return value.astype(np.intp, copy=False)


def _torch_indices(torch, value, low, high, label, device):
    value = torch.as_tensor(value, device=device)
    if value.dtype not in {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}:
        raise ValueError(f"{label} must contain integer IDs in [{low}, {high}]")
    value = value.to(torch.long)
    if torch.any((value < low) | (value > high)):
        raise ValueError(f"{label} must contain integer IDs in [{low}, {high}]")
    return value


def _time_shape(time, shape):
    # A [B] vector represents one time per sequence in a [B, ...] batch.
    if len(shape) > 1 and time.ndim == 1 and time.shape[0] == shape[0]:
        return time.reshape((shape[0],) + (1,) * (len(shape) - 1))
    return time


class Process:
    """CPU float64 Q/Qbar, with NumPy and same-device PyTorch sampling APIs.

    Integers are pitch IDs in [0, K); token IDs are handled by corrupt_tokens.
    A scalar t broadcasts everywhere. A [B] timestep vector for [B, L] IDs
    broadcasts per sequence. To broadcast per position, pass [1, L].
    """

    def __init__(self, config, beta, q, qbar):
        self.config = config
        self.beta = beta
        self.Q = q
        self.Qbar = qbar
        self.T = config.T
        self.K = q.shape[1]
        self.terminal_prior = np.full(self.K, 1.0 / self.K)
        self.terminal_tv = 0.5 * np.abs(qbar[-1] - self.terminal_prior).sum(axis=-1)
        for array in (self.beta, self.Q, self.Qbar, self.terminal_prior, self.terminal_tv):
            array.setflags(write=False)
        self._torch_cache = {}

    def torch_matrices(self, device, dtype):
        """Return read-only-by-convention cached Q/Qbar tensors for this device."""
        import torch

        key = (torch.device(device), dtype)
        if key not in self._torch_cache:
            self._torch_cache[key] = tuple(
                torch.tensor(array, device=key[0], dtype=dtype)
                for array in (self.Q, self.Qbar)
            )
        return self._torch_cache[key]

    def corrupt(self, pitch_ids, t, generator):
        """Sample directly from Qbar[t]; unchanged coordinates at t=0."""
        return self._sample(pitch_ids, t, generator, cumulative=True)

    def step(self, pitch_ids, t, generator):
        """Sample one transition from Q[t]."""
        return self._sample(pitch_ids, t, generator, cumulative=False)

    def _sample(self, pitch_ids, t, generator, *, cumulative):
        torch = _torch_for(pitch_ids)
        if torch is None:
            if not isinstance(generator, np.random.Generator):
                raise TypeError("NumPy sampling requires an explicit numpy.random.Generator")
            ids = _numpy_indices(pitch_ids, 0, self.K - 1, "pitch_ids")
            time = _numpy_indices(t, 0, self.T, "t")
            time = np.broadcast_to(_time_shape(time, ids.shape), ids.shape)
            matrix = self.Qbar if cumulative else self.Q
            cdf = matrix[time, ids].cumsum(axis=-1)
            cdf[..., -1] = 1.0
            return (generator.random(ids.shape)[..., None] >= cdf).sum(axis=-1)

        device = pitch_ids.device
        if not isinstance(generator, torch.Generator) or generator.device != device:
            raise TypeError("PyTorch sampling requires an explicit generator on pitch_ids.device")
        ids = _torch_indices(torch, pitch_ids, 0, self.K - 1, "pitch_ids", device)
        time = _torch_indices(torch, t, 0, self.T, "t", device)
        time = torch.broadcast_to(_time_shape(time, ids.shape), ids.shape)
        dtype = torch.float32 if device.type == "mps" else torch.float64
        q, qbar = self.torch_matrices(device, dtype)
        cdf = (qbar if cumulative else q)[time, ids].cumsum(dim=-1)
        cdf[..., -1] = 1.0
        draws = torch.rand(ids.shape, device=device, generator=generator, dtype=dtype)
        return (draws[..., None] >= cdf).sum(dim=-1)

    def trajectory(self, pitch_ids, t, generator):
        """Return states from time 0 through scalar t, including the input."""
        if type(t) is not int or not 0 <= t <= self.T:
            raise ValueError("trajectory t must be an integer in [0, T]")
        torch = _torch_for(pitch_ids)
        if torch is None:
            initial = _numpy_indices(pitch_ids, 0, self.K - 1, "pitch_ids").copy()
            stack = np.stack
        else:
            initial = _torch_indices(torch, pitch_ids, 0, self.K - 1, "pitch_ids", pitch_ids.device).clone()
            stack = torch.stack
        states = [initial]
        for time in range(1, t + 1):
            states.append(self.step(states[-1], time, generator))
        return stack(states)

    def reverse_probs(self, xt, p_x0, t):
        """Mix the per-x0 normalized posterior over previous pitch IDs.

        For kernels with zero support, discard impossible x0 candidates and
        renormalize remaining weights. Raise if there is no feasible mass.
        """
        torch = _torch_for(p_x0)
        if torch is not None:
            return self._reverse_torch(torch, xt, p_x0, t)
        if _torch_for(xt) is not None:
            raise TypeError("xt and p_x0 must use the same array backend")
        current = _numpy_indices(xt, 0, self.K - 1, "xt")
        time = _numpy_indices(t, 1, self.T, "t")
        time = np.broadcast_to(_time_shape(time, current.shape), current.shape)
        weights = np.asarray(p_x0, dtype=np.float64)
        if weights.shape != current.shape + (self.K,):
            raise ValueError("p_x0 must have shape xt.shape + (K,)")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("p_x0 must be finite and nonnegative")

        forward = self.Q[time, :, current]
        denominator = self.Qbar[time, :, current]
        supported = denominator > 0
        weights = np.where(supported, weights, 0.0)
        mass = weights.sum(axis=-1, keepdims=True)
        if np.any(mass <= 0) or not np.all(np.isfinite(mass)):
            raise ValueError("p_x0 must assign finite positive total mass to feasible x0")
        scaled = np.divide(weights / mass, denominator, out=np.zeros_like(weights), where=supported)
        result = np.einsum("...a,...ac->...c", scaled, self.Qbar[time - 1]) * forward
        return result / result.sum(axis=-1, keepdims=True)

    def _reverse_torch(self, torch, xt, p_x0, t):
        device = p_x0.device
        current = _torch_indices(torch, xt, 0, self.K - 1, "xt", device)
        time = _torch_indices(torch, t, 1, self.T, "t", device)
        time = torch.broadcast_to(_time_shape(time, current.shape), current.shape)
        if p_x0.shape != current.shape + (self.K,):
            raise ValueError("p_x0 must have shape xt.shape + (K,)")
        if not p_x0.is_floating_point() or not torch.isfinite(p_x0).all() or torch.any(p_x0 < 0):
            raise ValueError("p_x0 must be finite and nonnegative")

        dtype = torch.float64 if p_x0.dtype == torch.float64 else torch.float32
        q, qbar = self.torch_matrices(device, dtype)
        denominator = qbar[time, :, current]
        supported = denominator > 0
        weights = torch.where(supported, p_x0.to(dtype), 0.0)
        mass = weights.sum(dim=-1, keepdim=True)
        if torch.any(mass <= 0) or not torch.isfinite(mass).all():
            raise ValueError("p_x0 must assign finite positive total mass to feasible x0")
        scaled = (weights / mass) / torch.where(supported, denominator, 1.0)
        result = torch.einsum("...a,...ac->...c", scaled, qbar[time - 1]) * q[time, :, current]
        return result / result.sum(dim=-1, keepdim=True)


def build_process(config: ProcessConfig | Mapping, K: int) -> Process:
    if not isinstance(config, ProcessConfig):
        config = ProcessConfig(**config)
    if type(K) is not int or K < 1:
        raise ValueError("K must be a positive integer")

    identity = np.eye(K, dtype=np.float64)
    uniform = np.full((K, K), 1.0 / K)
    kernel = uniform
    if config.mechanism == "local":
        local = (np.eye(K, k=-1) + np.eye(K, k=1)) / 2
        local[0, 0] += 0.5
        local[-1, -1] += 0.5
        kernel = (1 - config.epsilon) * local + config.epsilon * uniform

    beta = np.r_[0.0, np.linspace(config.beta_start, config.beta_end, config.T)]
    q = (1 - beta[:, None, None]) * identity + beta[:, None, None] * kernel
    qbar = np.empty_like(q)
    qbar[0] = identity
    for time in range(1, config.T + 1):
        qbar[time] = qbar[time - 1] @ q[time]
    return Process(config, beta, q, qbar)


def corrupt_tokens(process: Process, tokens, t, generator, *, onset_mask=None):
    """Corrupt pitch tokens and retain REST=0, HOLD=1 and onset locations."""
    torch = _torch_for(tokens)
    if torch is None:
        tokens = _numpy_indices(tokens, 0, process.K + 1, "tokens")
        times = _numpy_indices(t, 0, process.T, "t")
        times = np.broadcast_to(_time_shape(times, tokens.shape), tokens.shape)
        mask = tokens >= 2
        if onset_mask is not None and (
            np.asarray(onset_mask).dtype.kind != "b" or not np.array_equal(mask, onset_mask)
        ):
            raise ValueError("onset_mask must be boolean and equal to tokens >= 2")
        noisy = tokens.copy()
    else:
        tokens = _torch_indices(torch, tokens, 0, process.K + 1, "tokens", tokens.device)
        times = _torch_indices(torch, t, 0, process.T, "t", tokens.device)
        times = torch.broadcast_to(_time_shape(times, tokens.shape), tokens.shape)
        mask = tokens >= 2
        if onset_mask is not None:
            given = torch.as_tensor(onset_mask, device=tokens.device)
            if given.dtype != torch.bool or not torch.equal(mask, given):
                raise ValueError("onset_mask must be boolean and equal to tokens >= 2")
        noisy = tokens.clone()
    noisy[mask] = process.corrupt(tokens[mask] - 2, times[mask], generator) + 2
    return noisy
