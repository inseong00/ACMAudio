from typing import Optional

import torch
import torch.nn as nn

from acmaudio.model.low_level import MLP


class SeqQFormer(nn.Module):
    """Adaptive Token Resampler: variable-length PE-AV ref-audio/text sequence
    -> a fixed number of tokens.

    BLIP-2 style (self-attn -> cross-attn -> FFN), pre-norm, supports a key
    padding mask.
    """

    def __init__(self,
                 seq_dim: int,
                 hidden_dim: int,
                 num_queries: int = 16,
                 num_layers: int = 2,
                 num_heads: int = 14):
        super().__init__()

        self.queries = nn.Parameter(
            torch.randn(1, num_queries, hidden_dim) * 0.02
        )

        self.kv_proj = nn.Sequential(
            nn.Linear(seq_dim, hidden_dim),
            nn.SiLU(),
        )
        self.norm_kv = nn.LayerNorm(hidden_dim)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'norm_self': nn.LayerNorm(hidden_dim),
                'self_attn': nn.MultiheadAttention(
                    hidden_dim, num_heads, batch_first=True),
                'norm_cross': nn.LayerNorm(hidden_dim),
                'cross_attn': nn.MultiheadAttention(
                    hidden_dim, num_heads, batch_first=True),
                'norm_mlp': nn.LayerNorm(hidden_dim),
                'mlp': MLP(hidden_dim, hidden_dim * 4),
            }) for _ in range(num_layers)
        ])

        self.norm_out = nn.LayerNorm(hidden_dim)

    def forward(self,
                ref_seq: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None
                ) -> torch.Tensor:
        """
        ref_seq: (B, T, seq_dim) — variable length
        key_padding_mask: (B, T), True = pad, False = valid
        return: (B, num_queries, hidden_dim)
        """
        B = ref_seq.shape[0]

        kv = self.kv_proj(ref_seq)
        kv = self.norm_kv(kv)

        q = self.queries.expand(B, -1, -1).contiguous()

        for layer in self.layers:
            q_norm = layer['norm_self'](q)
            self_out, _ = layer['self_attn'](
                q_norm, q_norm, q_norm,
                need_weights=False,
            )
            q = q + self_out

            q_norm = layer['norm_cross'](q)
            cross_out, _ = layer['cross_attn'](
                q_norm, kv, kv,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            q = q + cross_out

            q = q + layer['mlp'](layer['norm_mlp'](q))

        return self.norm_out(q)
