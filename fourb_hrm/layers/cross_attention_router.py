"""
Hierarchical Cross-Attention Router
=====================================

Bidirectional latent communication between 4B-HRM layers.
Implements downward injection (concept/milestone vectors → operative)
and upward compression (operative uncertainty → problem tokens).

Communication happens via continuous latent vectors, not text.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCrossAttention(nn.Module):
    """Gated cross-attention for injecting upper-layer latent context."""

    def __init__(self, d_query: int, d_context: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_query // num_heads

        self.W_Q = nn.Linear(d_query, d_query, bias=False)
        self.W_K = nn.Linear(d_context, d_query, bias=False)
        self.W_V = nn.Linear(d_context, d_query, bias=False)
        self.W_O = nn.Linear(d_query, d_query, bias=False)
        self.gate = nn.Sequential(nn.Linear(d_query * 2, d_query), nn.Sigmoid())
        # Zero-initialization: starts the gate completely closed (~0.0) to prevent untrained noise pollution
        nn.init.zeros_(self.gate[0].weight)
        nn.init.constant_(self.gate[0].bias, -10.0)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_query)

    def forward(self, query: torch.Tensor, context: torch.Tensor,
                context_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = query.shape
        H, D = self.num_heads, self.d_head

        Q = self.W_Q(query).view(B, N, H, D).transpose(1, 2)
        K = self.W_K(context).view(B, -1, H, D).transpose(1, 2)
        V = self.W_V(context).view(B, -1, H, D).transpose(1, 2)

        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(D)
        if context_mask is not None:
            mask = context_mask.unsqueeze(1).unsqueeze(2)
            attn_logits = attn_logits.masked_fill(~mask, float("-inf"))

        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, -1)
        attn_output = self.W_O(attn_output)

        gate_value = self.gate(torch.cat([query, attn_output], dim=-1))
        output = self.layer_norm(query + gate_value * attn_output)
        return output, attn_weights


class UpwardCompressor(nn.Module):
    """Compresses operative state into a Problem Token for upward knowledge requests."""

    def __init__(self, d_operative: int, d_problem: int, context_window: int = 32):
        super().__init__()
        self.context_window = context_window
        self.compress = nn.Sequential(
            nn.Linear(d_operative, d_problem), nn.GELU(), nn.LayerNorm(d_problem),
        )
        self.summary_query = nn.Parameter(torch.randn(1, 1, d_operative))
        self.summary_attn = nn.MultiheadAttention(d_operative, num_heads=4, batch_first=True)

    def forward(self, operative_states: torch.Tensor) -> torch.Tensor:
        B = operative_states.shape[0]
        recent = operative_states[:, -self.context_window:]
        query = self.summary_query.expand(B, -1, -1)
        summary, _ = self.summary_attn(query, recent, recent)
        return self.compress(summary)


class HierarchicalCrossAttentionRouter(nn.Module):
    """
    Full bidirectional routing for 4B-HRM.

    Handles downward flow (Concept Vectors → Operative) and upward flow
    (Operative uncertainty → Problem Token → Upper layers).
    """

    def __init__(self, d_operative: int = 512, d_tactical: int = 1024,
                 d_strategic: int = 256, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.strategic_cross_attn = GatedCrossAttention(d_operative, d_strategic, num_heads, dropout)
        self.tactical_cross_attn = GatedCrossAttention(d_operative, d_tactical, num_heads, dropout)
        self.upward_compressor = UpwardCompressor(d_operative, d_strategic, 32)
        self.fusion = nn.Sequential(
            nn.Linear(d_operative, d_operative), nn.GELU(), nn.LayerNorm(d_operative),
        )

    def inject_downward(self, operative_states: torch.Tensor, tactical_context: torch.Tensor,
                        strategic_context: torch.Tensor, tactical_mask=None, strategic_mask=None):
        h_strat, attn_strat = self.strategic_cross_attn(operative_states, strategic_context, strategic_mask)
        h_tac, attn_tac = self.tactical_cross_attn(h_strat, tactical_context, tactical_mask)
        enriched = self.fusion(h_tac)
        return enriched, {"strategic_attention": attn_strat, "tactical_attention": attn_tac}

    def compress_upward(self, operative_states: torch.Tensor) -> torch.Tensor:
        """Compress operative state into a Problem Token when entropy exceeds threshold τ."""
        return self.upward_compressor(operative_states)
