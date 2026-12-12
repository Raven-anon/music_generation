"""Bidirectional Transformer encoder denoiser for discrete pitch diffusion."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Smooth log-time and inverse-time sinusoidal embedding followed by a 2-layer SiLU MLP."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        num_freqs = max(1, (self.d_model - 2) // 2)
        freqs = torch.exp(
            -math.log(100.0) * torch.arange(num_freqs, dtype=torch.float32) / max(num_freqs - 1, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 4),
            nn.SiLU(),
            nn.Linear(self.d_model * 4, self.d_model),
        )

    def forward(self, t: Tensor) -> Tensor:
        tf = t.float()
        u = torch.log1p(tf)
        args = u.unsqueeze(-1) * self.freqs.unsqueeze(0)
        inv_t = (1.0 / (1.0 + tf)).unsqueeze(-1)
        u_norm = (u / math.log(1001.0)).unsqueeze(-1)
        emb = torch.cat([torch.sin(args), torch.cos(args), inv_t, u_norm], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        elif emb.shape[-1] > self.d_model:
            emb = emb[..., : self.d_model]
        return self.mlp(emb)


class SinusoidalPitchEmbedding(nn.Module):
    """Continuous ordinal sinusoidal embedding for onset pitch IDs (masked on REST/HOLD)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(200.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(self.d_model, self.d_model)

    def forward(self, pitch_ids: Tensor, onset_mask: Tensor) -> Tensor:
        args = pitch_ids.float().unsqueeze(-1) * self.freqs.unsqueeze(0).unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return self.proj(emb) * onset_mask.unsqueeze(-1).to(dtype=emb.dtype)


class BidirectionalTransformerBlock(nn.Module):
    """Non-causal Transformer block with diagonal masking, relative pos/pitch biases, and AdaLN."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        seq_len: int,
        mask_self_attn: bool = True,
        use_rel_pos_bias: bool = True,
        use_rel_pitch_bias: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.mask_self_attn = bool(mask_self_attn)
        self.use_rel_pos_bias = bool(use_rel_pos_bias)
        self.use_rel_pitch_bias = bool(use_rel_pitch_bias)

        self.norm1 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.qkv = nn.Linear(self.d_model, self.d_model * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.resid_drop1 = nn.Dropout(dropout)

        if self.mask_self_attn:
            diag = torch.eye(seq_len, dtype=torch.bool)
            self.register_buffer("diag_mask", diag, persistent=False)

        if self.use_rel_pos_bias:
            self.rel_pos_bias = nn.Parameter(torch.zeros(self.nhead, 2 * seq_len - 1))
            pos = torch.arange(seq_len, dtype=torch.long)
            rel_idx = (pos[:, None] - pos[None, :]) + (seq_len - 1)
            self.register_buffer("rel_pos_index", rel_idx, persistent=False)

        if self.use_rel_pitch_bias:
            # Ordinal semitone difference clamped to [-16, 16] -> 33 buckets
            self.rel_pitch_bias = nn.Parameter(torch.zeros(self.nhead, 33))

        self.norm2 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, self.d_model),
            nn.Dropout(dropout),
        )

        # AdaLN modulation: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
        self.ada_act = nn.SiLU()
        self.ada_proj = nn.Linear(self.d_model, 6 * self.d_model)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        with torch.no_grad():
            self.ada_proj.bias[2 * self.d_model : 3 * self.d_model].fill_(1.0)
            self.ada_proj.bias[5 * self.d_model : 6 * self.d_model].fill_(1.0)

    def _attention(self, x: Tensor, pitch_ids: Tensor, onset_mask: Tensor) -> Tensor:
        bsz, length, _ = x.shape
        qkv = self.qkv(x).view(bsz, length, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, L, H, D]
        q = q.transpose(1, 2)  # [B, H, L, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.use_rel_pos_bias:
            bias = self.rel_pos_bias[:, self.rel_pos_index]  # [H, L, L]
            scores = scores + bias.unsqueeze(0)

        if self.use_rel_pitch_bias:
            diff = (pitch_ids[:, :, None] - pitch_ids[:, None, :]).clamp(-16, 16) + 16  # [B, L, L]
            pitch_bias = self.rel_pitch_bias[:, diff].permute(1, 0, 2, 3)  # [B, H, L, L]
            both_onsets = (onset_mask[:, :, None] & onset_mask[:, None, :]).unsqueeze(1)
            scores = scores + torch.where(both_onsets, pitch_bias, torch.zeros_like(pitch_bias))

        if self.mask_self_attn:
            scores = scores.masked_fill(self.diag_mask.unsqueeze(0).unsqueeze(0), -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, length, self.d_model)
        return self.resid_drop1(self.proj(out))

    def forward(
        self, x: Tensor, time_feat: Tensor, pitch_ids: Tensor, onset_mask: Tensor
    ) -> Tensor:
        mods = self.ada_proj(self.ada_act(time_feat)).unsqueeze(1)  # [B, 1, 6*D]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods.chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        x = x + gate_msa * self._attention(h1, pitch_ids, onset_mask)

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.mlp(h2)
        return x


class InputLikelihoodBias(nn.Module):
    """Timestep-conditioned pitch-distance bias matching forward corruption likelihood."""

    def __init__(self, d_model: int, num_pitch_classes: int) -> None:
        super().__init__()
        self.num_pitch_classes = int(num_pitch_classes)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, self.num_pitch_classes),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.zero_scale = nn.Parameter(torch.tensor(0.5))
        idx = torch.arange(self.num_pitch_classes, dtype=torch.long)
        self.register_buffer("abs_diff_table", (idx[:, None] - idx[None, :]).abs(), persistent=False)

    def forward(
        self, time_feat: Tensor, pitch_ids: Tensor, onset_mask: Tensor, timestep: Tensor
    ) -> Tensor:
        bsz = time_feat.shape[0]
        dist_logits = self.mlp(time_feat)  # [B, K]
        asymp = F.softplus(self.zero_scale) * torch.log1p(1.0 / (timestep.float() + 0.05))  # [B]
        dist_logits = dist_logits + F.pad(asymp.unsqueeze(-1), (0, self.num_pitch_classes - 1))
        diff_idx = self.abs_diff_table[pitch_ids]  # [B, L, K]
        batch_idx = torch.arange(bsz, device=time_feat.device)[:, None, None]
        lik = dist_logits[batch_idx, diff_idx]  # [B, L, K]
        return lik * onset_mask.unsqueeze(-1).to(dtype=lik.dtype)


class ContextReadoutBlock(nn.Module):
    """Cross-attention block reading purely from neighbor context j != i without self-token input."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        seq_len: int,
        use_rel_pos_bias: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.use_rel_pos_bias = bool(use_rel_pos_bias)

        self.norm_q = nn.LayerNorm(self.d_model)
        self.norm_kv = nn.LayerNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.kv_proj = nn.Linear(self.d_model, self.d_model * 2)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.resid_drop1 = nn.Dropout(dropout)

        self.register_buffer("diag_mask", torch.eye(seq_len, dtype=torch.bool), persistent=False)
        if self.use_rel_pos_bias:
            self.rel_pos_bias = nn.Parameter(torch.zeros(self.nhead, 2 * seq_len - 1))
            pos = torch.arange(seq_len, dtype=torch.long)
            self.register_buffer(
                "rel_pos_index", (pos[:, None] - pos[None, :]) + (seq_len - 1), persistent=False
            )

        self.norm2 = nn.LayerNorm(self.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, self.d_model),
            nn.Dropout(dropout),
        )
        self.norm_out = nn.LayerNorm(self.d_model)

    def forward(self, q_in: Tensor, h_enc: Tensor) -> Tensor:
        bsz, length, _ = q_in.shape
        q = self.q_proj(self.norm_q(q_in)).view(bsz, length, self.nhead, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(h_enc)).view(bsz, length, 2, self.nhead, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.use_rel_pos_bias:
            scores = scores + self.rel_pos_bias[:, self.rel_pos_index].unsqueeze(0)
        scores = scores.masked_fill(self.diag_mask.unsqueeze(0).unsqueeze(0), -1e9)

        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, length, self.d_model)
        h_ctx = q_in + self.resid_drop1(self.proj(out))
        h_ctx = h_ctx + self.mlp(self.norm2(h_ctx))
        return self.norm_out(h_ctx)


class RelativePitchPointerHead(nn.Module):
    """Transposition-equivariant pointer head predicting onset pitch via neighbor intervals."""

    def __init__(
        self,
        d_model: int,
        num_pitch_classes: int,
        seq_len: int,
        nhead: int = 4,
        max_offset: int = 12,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = int(d_model)
        self.num_pitch_classes = int(num_pitch_classes)
        self.seq_len = int(seq_len)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.max_offset = int(max_offset)
        self.num_offsets = 2 * self.max_offset + 1

        self.qk = nn.Linear(self.d_model, self.d_model * 2)
        self.rel_pos_bias = nn.Parameter(torch.zeros(self.nhead, 2 * self.seq_len - 1))
        pos = torch.arange(self.seq_len, dtype=torch.long)
        self.register_buffer("rel_pos_index", (pos[:, None] - pos[None, :]) + (self.seq_len - 1), persistent=False)
        self.rel_pitch_bias = nn.Parameter(torch.zeros(self.nhead, 33))
        self.register_buffer("diag_mask", torch.eye(self.seq_len, dtype=torch.bool), persistent=False)

        self.offset_proj = nn.Linear(self.d_model * 2, self.nhead * self.num_offsets)

        p_grid = torch.arange(self.num_pitch_classes, dtype=torch.long).unsqueeze(1)  # [K, 1]
        d_grid = torch.arange(-self.max_offset, self.max_offset + 1, dtype=torch.long).unsqueeze(0)  # [1, 2M+1]
        q_idx = p_grid - d_grid
        valid = (q_idx >= 0) & (q_idx < self.num_pitch_classes)
        self.register_buffer("shift_idx", q_idx.clamp(0, self.num_pitch_classes - 1), persistent=False)
        self.register_buffer("shift_valid", valid.to(dtype=torch.float32), persistent=False)

    def forward(
        self,
        h: Tensor,
        time_feat: Tensor,
        pitch_ids: Tensor,
        onset_mask: Tensor,
    ) -> Tensor:
        bsz, length, _ = h.shape
        qk = self.qk(h).view(bsz, length, 2, self.nhead, self.head_dim)
        q, k = qk.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, D_h]
        k = k.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + self.rel_pos_bias[:, self.rel_pos_index].unsqueeze(0)

        diff = (pitch_ids[:, :, None] - pitch_ids[:, None, :]).clamp(-16, 16) + 16
        pitch_bias = self.rel_pitch_bias[:, diff].permute(1, 0, 2, 3)
        both_onsets = (onset_mask[:, :, None] & onset_mask[:, None, :]).unsqueeze(1)
        scores = scores + torch.where(both_onsets, pitch_bias, torch.zeros_like(pitch_bias))

        valid_keys = onset_mask[:, None, None, :] & (~self.diag_mask.unsqueeze(0).unsqueeze(0))
        has_valid = valid_keys.any(dim=-1, keepdim=True)
        safe_scores = scores.masked_fill(~valid_keys, -1e9)
        attn = F.softmax(safe_scores, dim=-1) * has_valid.to(dtype=scores.dtype)  # [B, H, L, L]

        one_hot = F.one_hot(pitch_ids, num_classes=self.num_pitch_classes).to(dtype=attn.dtype)
        one_hot = one_hot * onset_mask.unsqueeze(-1).to(dtype=attn.dtype)
        p_nb = torch.matmul(attn, one_hot.unsqueeze(1))  # [B, H, L, K]

        p_nb_shifted = p_nb[:, :, :, self.shift_idx] * self.shift_valid.to(dtype=p_nb.dtype)  # [B, H, L, K, O]
        time_exp = time_feat.unsqueeze(1).expand(-1, length, -1)
        k_rel = self.offset_proj(torch.cat([h, time_exp], dim=-1))
        k_rel = k_rel.view(bsz, length, self.nhead, self.num_offsets).permute(0, 2, 1, 3)  # [B, H, L, O]

        logits_rel = torch.matmul(p_nb_shifted, k_rel.unsqueeze(-1)).squeeze(-1).sum(dim=1)  # [B, L, K]
        return logits_rel * onset_mask.unsqueeze(-1).to(dtype=logits_rel.dtype)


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
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        max_timesteps: int = 1000,
        time_embedding: str = "sinusoidal",
        use_sinusoidal_pitch: bool = True,
        mask_self_attn: bool = True,
        use_rel_pos_bias: bool = True,
        use_rel_pitch_bias: bool = True,
        use_copy_gate: bool = False,
        use_rel_pitch_head: bool = True,
        use_context_readout: bool = True,
        use_input_lik_bias: bool = True,
    ) -> None:
        super().__init__()
        if num_pitch_classes <= 0:
            raise ValueError("num_pitch_classes must be positive")
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if time_embedding not in ("sinusoidal", "embedding"):
            raise ValueError(f"Unsupported time_embedding: {time_embedding}")

        self.num_pitch_classes = int(num_pitch_classes)
        self.vocab_size = self.num_pitch_classes + 2  # REST=0, HOLD=1, onsets=2..K+1
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.max_timesteps = int(max_timesteps)
        self.time_embedding = str(time_embedding)
        self.use_sinusoidal_pitch = bool(use_sinusoidal_pitch)
        self.mask_self_attn = bool(mask_self_attn)
        self.use_rel_pos_bias = bool(use_rel_pos_bias)
        self.use_rel_pitch_bias = bool(use_rel_pitch_bias)
        self.use_copy_gate = bool(use_copy_gate)
        self.use_rel_pitch_head = bool(use_rel_pitch_head)
        self.use_context_readout = bool(use_context_readout)
        self.use_input_lik_bias = bool(use_input_lik_bias)

        self.token_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb = nn.Embedding(self.seq_len, self.d_model)
        self.onset_emb = nn.Embedding(2, self.d_model)
        if self.use_sinusoidal_pitch:
            self.pitch_emb: nn.Module | None = SinusoidalPitchEmbedding(self.d_model)
        else:
            self.pitch_emb = None
        if self.time_embedding == "sinusoidal":
            self.time_emb: nn.Module = SinusoidalTimeEmbedding(self.d_model)
        else:
            self.time_emb = nn.Embedding(self.max_timesteps + 1, self.d_model)
        self.emb_dropout = nn.Dropout(self.dropout)

        self.blocks = nn.ModuleList(
            [
                BidirectionalTransformerBlock(
                    d_model=self.d_model,
                    nhead=self.nhead,
                    dim_feedforward=self.dim_feedforward,
                    dropout=self.dropout,
                    seq_len=self.seq_len,
                    mask_self_attn=self.mask_self_attn,
                    use_rel_pos_bias=self.use_rel_pos_bias,
                    use_rel_pitch_bias=self.use_rel_pitch_bias,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.num_pitch_classes)

        if self.use_copy_gate:
            self.copy_gate = nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model // 2),
                nn.SiLU(),
                nn.Linear(self.d_model // 2, 1),
            )
        else:
            self.copy_gate = None

        if self.use_rel_pitch_head:
            self.rel_pitch_head: nn.Module | None = RelativePitchPointerHead(
                d_model=self.d_model,
                num_pitch_classes=self.num_pitch_classes,
                seq_len=self.seq_len,
                nhead=self.nhead,
                max_offset=12,
            )
        else:
            self.rel_pitch_head = None

        if self.use_context_readout:
            self.context_readout: nn.Module | None = ContextReadoutBlock(
                d_model=self.d_model,
                nhead=self.nhead,
                dim_feedforward=self.dim_feedforward,
                dropout=self.dropout,
                seq_len=self.seq_len,
                use_rel_pos_bias=self.use_rel_pos_bias,
            )
        else:
            self.context_readout = None

        if self.use_input_lik_bias:
            self.input_lik_bias: nn.Module | None = InputLikelihoodBias(
                d_model=self.d_model,
                num_pitch_classes=self.num_pitch_classes,
            )
        else:
            self.input_lik_bias = None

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

        pitch_ids = (tokens_long - 2).clamp(0, self.num_pitch_classes - 1)
        pos = self.positions.unsqueeze(0)  # [1, L]
        time_feat = self.time_emb(t_long)  # [B, D]
        h = (
            self.token_emb(tokens_long)
            + self.pos_emb(pos)
            + time_feat.unsqueeze(1)
            + self.onset_emb(mask_bool.long())
        )
        if self.pitch_emb is not None:
            h = h + self.pitch_emb(pitch_ids, mask_bool)
        h = self.emb_dropout(h)

        for block in self.blocks:
            h = block(h, time_feat, pitch_ids, mask_bool)

        h_enc = self.out_norm(h)
        if self.context_readout is not None:
            q_in = self.pos_emb(pos) + self.onset_emb(mask_bool.long()) + time_feat.unsqueeze(1)
            h_ctx = self.context_readout(q_in, h_enc)
        else:
            h_ctx = h_enc

        logits = self.head(h_ctx)  # [B, L, K]

        if self.rel_pitch_head is not None:
            logits = logits + self.rel_pitch_head(h_ctx, time_feat, pitch_ids, mask_bool)

        if self.input_lik_bias is not None:
            logits = logits + self.input_lik_bias(time_feat, pitch_ids, mask_bool, t_long)

        if self.copy_gate is not None:
            time_exp = time_feat.unsqueeze(1).expand(-1, length, -1)
            gate = self.copy_gate(torch.cat([h_ctx, time_exp], dim=-1))  # [B, L, 1]
            one_hot = F.one_hot(pitch_ids, num_classes=self.num_pitch_classes).to(dtype=logits.dtype)
            logits = logits + (gate * mask_bool.unsqueeze(-1).to(dtype=logits.dtype)) * one_hot

        return logits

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
            "time_embedding": self.time_embedding,
            "use_sinusoidal_pitch": self.use_sinusoidal_pitch,
            "mask_self_attn": self.mask_self_attn,
            "use_rel_pos_bias": self.use_rel_pos_bias,
            "use_rel_pitch_bias": self.use_rel_pitch_bias,
            "use_copy_gate": self.use_copy_gate,
            "use_rel_pitch_head": self.use_rel_pitch_head,
            "use_context_readout": self.use_context_readout,
            "use_input_lik_bias": self.use_input_lik_bias,
        }


def build_denoiser(config: dict[str, Any]) -> Denoiser:
    """Instantiate a Denoiser from a validated model configuration dictionary."""
    arch = config.get("architecture", "transformer_encoder")
    if arch != "transformer_encoder":
        raise ValueError(f"Unsupported architecture: {arch}")
    return Denoiser(
        num_pitch_classes=int(config["num_pitch_classes"]),
        seq_len=int(config.get("seq_len", 64)),
        d_model=int(config.get("d_model", 96)),
        nhead=int(config.get("nhead", 4)),
        num_layers=int(config.get("num_layers", 2)),
        dim_feedforward=int(config.get("dim_feedforward", 256)),
        dropout=float(config.get("dropout", 0.15)),
        max_timesteps=int(config.get("max_timesteps", 1000)),
        time_embedding=str(config.get("time_embedding", "sinusoidal")),
        use_sinusoidal_pitch=bool(config.get("use_sinusoidal_pitch", True)),
        mask_self_attn=bool(config.get("mask_self_attn", True)),
        use_rel_pos_bias=bool(config.get("use_rel_pos_bias", True)),
        use_rel_pitch_bias=bool(config.get("use_rel_pitch_bias", True)),
        use_copy_gate=bool(config.get("use_copy_gate", False)),
        use_rel_pitch_head=bool(config.get("use_rel_pitch_head", True)),
        use_context_readout=bool(config.get("use_context_readout", True)),
        use_input_lik_bias=bool(config.get("use_input_lik_bias", True)),
    )
