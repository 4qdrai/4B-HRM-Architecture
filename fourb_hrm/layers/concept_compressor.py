"""
Concept Compressor — Strategic Brain Core Component
====================================================

Implements the temporal compression mechanism that converts raw token-level
representations into high-level "Concept Tokens". This is the mathematical
foundation of the Hierarchical Representation Model (HRM).

The compressor pools N raw tokens into M concept tokens (where M << N),
achieving an abstraction compression ratio of c = N/M. This reduces
the attention complexity from O(N²) to O((N/c)²), enabling effectively
infinite context without degradation.

Mathematical Formulation
------------------------
Given input sequence X ∈ ℝ^{N × d}, the compressor produces:

    C = SoftPool(X · W_compress) ∈ ℝ^{M × d_concept}

where SoftPool is a learned soft-attention pooling over contiguous windows
of size c, and W_compress ∈ ℝ^{d × d_concept} is a learned projection.

The soft-attention weights within each window are computed as:

    α_i = softmax(X_window · w_gate) ∈ ℝ^{c}
    C_j = Σ_i α_i · (X_{j·c + i} · W_compress)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftAttentionPool(nn.Module):
    """
    Learned soft-attention pooling over contiguous windows.

    Instead of naive average/max pooling, this module learns attention weights
    within each compression window, preserving the most salient information
    while achieving the desired compression ratio.

    Parameters
    ----------
    d_input : int
        Dimensionality of input representations.
    window_size : int
        Number of tokens to compress into a single concept token.
    """

    def __init__(self, d_input: int, window_size: int):
        super().__init__()
        self.window_size = window_size
        self.gate = nn.Linear(d_input, 1, bias=False)
        self.layer_norm = nn.LayerNorm(d_input)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, seq_len, d_input).
        attention_mask : torch.Tensor, optional
            Boolean mask of shape (batch, seq_len) where True is valid and False is padding.

        Returns
        -------
        torch.Tensor
            Shape (batch, seq_len // window_size, d_input).
        """
        B, N, D = x.shape
        c = self.window_size

        # Prepare attention mask
        if attention_mask is None:
            attention_mask = torch.ones((B, N), dtype=torch.bool, device=x.device)

        # Pad if sequence length is not divisible by window size
        remainder = N % c
        if remainder != 0:
            pad_len = c - remainder
            x = F.pad(x, (0, 0, 0, pad_len))
            attention_mask = F.pad(attention_mask, (0, pad_len), value=False)
            N = x.shape[1]

        # Reshape into windows: (B, M, c, D)
        M = N // c
        x_windows = x.view(B, M, c, D)
        mask_windows = attention_mask.view(B, M, c)

        # Compute attention weights within each window
        gate_logits = self.gate(x_windows).squeeze(-1)  # (B, M, c)

        # Avoid NaN in softmax if an entire window is masked out (e.g. trailing padding windows)
        window_all_masked = ~mask_windows.any(dim=-1, keepdim=True)  # (B, M, 1)
        safe_mask = mask_windows | window_all_masked  # (B, M, c)

        # Mask gate logits: set invalid positions to -inf
        gate_logits = gate_logits.masked_fill(~safe_mask, float('-inf'))
        attn_weights = F.softmax(gate_logits, dim=-1)    # (B, M, c)

        # Zero out weights for windows that were originally fully masked
        attn_weights = attn_weights.masked_fill(window_all_masked, 0.0)

        # Weighted sum within each window
        pooled = torch.einsum("bmc,bmcd->bmd", attn_weights, x_windows)
        return self.layer_norm(pooled)


class ConceptCompressor(nn.Module):
    """
    Compresses raw token-level representations into high-level Concept Tokens.

    This is the core upward-abstraction mechanism of the 4B-HRM architecture.
    It transforms a sequence of N tokens into M = N/c concept tokens, where
    each concept token captures the semantic essence of c raw tokens.

    Parameters
    ----------
    d_model : int
        Dimensionality of input token representations.
    d_concept : int
        Dimensionality of output concept representations.
    compression_ratio : int
        Number of raw tokens compressed into each concept token (c).
    num_refine_layers : int
        Number of self-attention layers applied after compression for
        inter-concept refinement.
    num_heads : int
        Number of attention heads in refinement layers.
    dropout : float
        Dropout probability.

    Example
    -------
    >>> compressor = ConceptCompressor(
    ...     d_model=512, d_concept=256, compression_ratio=100
    ... )
    >>> raw_tokens = torch.randn(2, 10000, 512)  # 10K tokens
    >>> concepts = compressor(raw_tokens)
    >>> concepts.shape
    torch.Size([2, 100, 256])  # 100 concept tokens
    """

    def __init__(
        self,
        d_model: int,
        d_concept: int,
        compression_ratio: int = 100,
        num_refine_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_concept = d_concept
        self.compression_ratio = compression_ratio

        # Stage 1: Project to concept space
        self.input_projection = nn.Sequential(
            nn.Linear(d_model, d_concept),
            nn.GELU(),
            nn.LayerNorm(d_concept),
        )

        # Stage 2: Soft-attention pooling
        self.pool = SoftAttentionPool(d_concept, compression_ratio)

        # Stage 3: Inter-concept refinement via self-attention
        refine_layer = nn.TransformerEncoderLayer(
            d_model=d_concept,
            nhead=num_heads,
            dim_feedforward=d_concept * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.refine_layers = nn.TransformerEncoder(
            refine_layer, num_layers=num_refine_layers
        )

        # Learnable positional encoding for concept tokens
        self.max_concepts = 2048
        self.concept_pos_embedding = nn.Embedding(self.max_concepts, d_concept)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with scaled initialization for stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=1 / math.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compress raw token representations into concept tokens.

        Parameters
        ----------
        x : torch.Tensor
            Raw token representations, shape (batch, seq_len, d_model).
        attention_mask : torch.Tensor, optional
            Not currently used; reserved for future masked compression.

        Returns
        -------
        torch.Tensor
            Concept tokens, shape (batch, num_concepts, d_concept).
        """
        # Project to concept dimensionality
        h = self.input_projection(x)  # (B, N, d_concept)

        # Soft-attention pooling: compress c tokens → 1 concept with padding masking
        concepts = self.pool(h, attention_mask=attention_mask)  # (B, M, d_concept)

        # Add positional encoding to concept tokens
        M = concepts.shape[1]
        positions = torch.arange(M, device=concepts.device)
        concepts = concepts + self.concept_pos_embedding(positions)

        # Refine inter-concept relationships via self-attention
        concepts = self.refine_layers(concepts)  # (B, M, d_concept)

        return concepts

    def compute_compression_stats(self, seq_len: int) -> dict:
        """
        Compute theoretical compression statistics.

        Parameters
        ----------
        seq_len : int
            Input sequence length.

        Returns
        -------
        dict
            Dictionary with compression metrics including FLOP savings.
        """
        c = self.compression_ratio
        M = math.ceil(seq_len / c)
        original_attention = seq_len ** 2
        compressed_attention = M ** 2

        return {
            "input_tokens": seq_len,
            "concept_tokens": M,
            "compression_ratio": c,
            "attention_ops_original": original_attention,
            "attention_ops_compressed": compressed_attention,
            "attention_reduction_factor": original_attention / max(compressed_attention, 1),
            "memory_savings_percent": (1 - compressed_attention / original_attention) * 100,
        }
