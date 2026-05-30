"""
Operative Brain — The Execution Engine (Edge)
===============================================

Ultra-fast, sub-quadratic model optimized for low-latency generation.
Operates in Token/Action Space, processing raw sensor data and text.
Steered by Tactical Milestone Vectors via cross-attention injection.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from fourb_hrm.layers.cross_attention_router import HierarchicalCrossAttentionRouter
from fourb_hrm.layers.entropy_monitor import EntropyMonitor, EntropyState


class OperativeBrain(nn.Module):
    """
    Operative Brain — fast edge execution model.

    Parameters
    ----------
    vocab_size : int
        Output vocabulary size.
    d_model : int
        Hidden dimensionality.
    d_tactical : int
        Tactical milestone vector dimensionality.
    d_strategic : int
        Strategic concept vector dimensionality.
    num_layers : int
        Number of transformer layers.
    num_heads : int
        Attention heads per layer.
    entropy_threshold : float
        Threshold τ for KNOWLEDGE_REQ trigger.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 512,
        d_tactical: int = 1024,
        d_strategic: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        entropy_threshold: float = 0.7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        # Token embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(8192, d_model)

        # Main transformer layers
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads,
            dim_feedforward=d_model * 4, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=num_layers)

        # Cross-attention router for upper-layer injection
        self.router = HierarchicalCrossAttentionRouter(
            d_operative=d_model,
            d_tactical=d_tactical,
            d_strategic=d_strategic,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Output head
        self.output_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Entropy monitor for KNOWLEDGE_REQ
        self.entropy_monitor = EntropyMonitor(
            vocab_size=vocab_size,
            tau=entropy_threshold,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        tactical_context: Optional[torch.Tensor] = None,
        strategic_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EntropyState, dict]:
        """
        Forward pass with optional upper-layer context injection.

        Parameters
        ----------
        input_ids : torch.Tensor
            Shape (batch, seq_len).
        tactical_context : torch.Tensor, optional
            Shape (batch, num_milestones, d_tactical).
        strategic_context : torch.Tensor, optional
            Shape (batch, num_concepts, d_strategic).

        Returns
        -------
        Tuple[torch.Tensor, EntropyState, dict]
            - logits: (batch, seq_len, vocab_size)
            - entropy_state: entropy analysis with KNOWLEDGE_REQ mask
            - attention_info: cross-attention weights for interpretability
        """
        B, N = input_ids.shape
        positions = torch.arange(N, device=input_ids.device)

        # Embed tokens
        h = self.embedding(input_ids) + self.pos_embedding(positions)

        # Self-attention layers with causal masking to prevent future token leaks
        causal_mask = nn.Transformer.generate_square_subsequent_mask(N).to(h.device)
        h = self.layers(h, mask=causal_mask, is_causal=True)

        # Inject upper-layer context if available
        attention_info = {}
        if tactical_context is not None and strategic_context is not None:
            h, attention_info = self.router.inject_downward(
                h, tactical_context, strategic_context,
            )

        # Output logits
        h = self.output_norm(h)
        logits = self.lm_head(h)

        # Monitor entropy
        entropy_state = self.entropy_monitor(logits)

        return logits, entropy_state, attention_info

    def get_problem_token(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Compress current state into a Problem Token for upward request.

        Parameters
        ----------
        hidden_states : torch.Tensor
            Shape (batch, seq_len, d_model).

        Returns
        -------
        torch.Tensor
            Problem token, shape (batch, 1, d_strategic).
        """
        return self.router.compress_upward(hidden_states)
