"""Bidirectional Transformer encoder denoiser for discrete pitch diffusion."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


class Denoiser(nn.Module):
    """Non-causal Transformer encoder predicting clean onset pitch logits.

    Inputs:
        tokens_t: Long tensor of shape [B, L] with values in [0, K + 1], where
            0 = REST, 1 = HOLD, and 2..K+1 = pitch onset tokens (2 + pitch_id).
        timestep: Long tensor of shape [B] (or scalar) with values in [0, max_timesteps].
        onset_mask: Bool tensor of shape [B, L] where True marks onset positions.

    Output:
        logits: Float tensor of shape [B, L, K] over pitch classes 0..K-1.
    """

    def __init__(
        self,
        num_pitch_classes: int = 37,
        seq_len: int = 64,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_timesteps: int = 1000,
    ) -> None:
        super().__init__()
        if num_pitch_classes <= 0:
            raise ValueError("num_pitch_classes must be positive")
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")

        self.num_pitch_classes = int(num_pitch_classes)
        self.vocab_size = self.num_pitch_classes + 2  # REST=0, HOLD=1, onsets=2..K+1
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.max_timesteps = int(max_timesteps)

        self.token_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb = nn.Embedding(self.seq_len, self.d_model)
        self.time_emb = nn.Embedding(self.max_timesteps + 1, self.d_model)
        self.onset_emb = nn.Embedding(2, self.d_model)
        self.emb_dropout = nn.Dropout(self.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.num_pitch_classes)

        self.register_buffer(
            "positions",
            torch.arange(self.seq_len, dtype=torch.long),
            persistent=False,
        )

    def forward(self, tokens_t: Tensor, timestep: Tensor, onset_mask: Tensor) -> Tensor:
        if tokens_t.ndim != 2:
            raise ValueError(f"tokens_t must have shape [B, L], got {tuple(tokens_t.shape)}")
        batch_size, length = tokens_t.shape
        if length != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {length}")
        if onset_mask.shape != tokens_t.shape:
            raise ValueError(
                f"onset_mask shape {tuple(onset_mask.shape)} != tokens_t shape {tuple(tokens_t.shape)}"
            )

        if timestep.ndim == 0:
            timestep = timestep.expand(batch_size)
        elif timestep.ndim != 1 or timestep.shape[0] != batch_size:
            raise ValueError(
                f"timestep must have shape [B] ({batch_size},), got {tuple(timestep.shape)}"
            )

        tokens_long = tokens_t.long()
        t_long = timestep.long()
        mask_bool = onset_mask.bool()

        if int(tokens_long.min()) < 0 or int(tokens_long.max()) >= self.vocab_size:
            raise ValueError(
                f"tokens_t values out of range [0, {self.vocab_size - 1}]"
            )
        if int(t_long.min()) < 0 or int(t_long.max()) > self.max_timesteps:
            raise ValueError(
                f"timestep values out of range [0, {self.max_timesteps}]"
            )

        pos = self.positions.unsqueeze(0)  # [1, L]
        h = (
            self.token_emb(tokens_long)
            + self.pos_emb(pos)
            + self.time_emb(t_long).unsqueeze(1)
            + self.onset_emb(mask_bool.long())
        )
        h = self.emb_dropout(h)
        h = self.encoder(h)  # Non-causal bidirectional self-attention
        h = self.out_norm(h)
        return self.head(h)  # [B, L, K]

    def export_config(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "architecture": "transformer_encoder",
            "num_pitch_classes": self.num_pitch_classes,
            "seq_len": self.seq_len,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout,
            "max_timesteps": self.max_timesteps,
        }


def build_denoiser(config: dict[str, Any]) -> Denoiser:
    """Instantiate a Denoiser from a validated model configuration dictionary."""
    arch = config.get("architecture", "transformer_encoder")
    if arch != "transformer_encoder":
        raise ValueError(f"Unsupported architecture: {arch}")
    return Denoiser(
        num_pitch_classes=int(config["num_pitch_classes"]),
        seq_len=int(config.get("seq_len", 64)),
        d_model=int(config.get("d_model", 128)),
        nhead=int(config.get("nhead", 4)),
        num_layers=int(config.get("num_layers", 2)),
        dim_feedforward=int(config.get("dim_feedforward", 512)),
        dropout=float(config.get("dropout", 0.1)),
        max_timesteps=int(config.get("max_timesteps", 1000)),
    )
