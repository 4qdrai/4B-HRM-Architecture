"""
Strategic Brain — The Concept Engine (Cloud)
=============================================

Operates purely in Concept Space. Does not predict words or syntax.
Compresses raw environmental tokens into abstract Concept Vectors
for long-term inverse thinking, risk simulation, and scenario generation.

Architecture: Deep, temporally compressed continuous-state model with
concept-level self-attention over compressed representations.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from fourb_hrm.layers.concept_compressor import ConceptCompressor


class StrategicBrain(nn.Module):
    """
    Strategic Brain — operates in Concept Space.

    Parameters
    ----------
    d_model : int
        Input token dimensionality.
    d_concept : int
        Concept vector dimensionality.
    compression_ratio : int
        Tokens per concept token.
    num_layers : int
        Number of deep reasoning layers.
    num_heads : int
        Attention heads per layer.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        d_model: int = 4096,
        d_concept: int = 256,
        compression_ratio: int = 100,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_concept = d_concept
        self.compression_ratio = compression_ratio

        # Concept compression from raw tokens
        self.compressor = ConceptCompressor(
            d_model=d_model,
            d_concept=d_concept,
            compression_ratio=compression_ratio,
            num_refine_layers=2,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Deep reasoning over concept tokens
        reasoning_layer = nn.TransformerEncoderLayer(
            d_model=d_concept,
            nhead=num_heads,
            dim_feedforward=d_concept * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.reasoning_layers = nn.TransformerEncoder(
            reasoning_layer, num_layers=num_layers
        )

        # Concept trajectory predictor (predicts next concept, not next word)
        self.trajectory_head = nn.Sequential(
            nn.Linear(d_concept, d_concept * 2),
            nn.GELU(),
            nn.Linear(d_concept * 2, d_concept),
            nn.LayerNorm(d_concept),
        )

    def forward(
        self,
        raw_tokens: Optional[torch.Tensor] = None,
        concept_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process input and produce concept vectors + trajectory prediction.

        Parameters
        ----------
        raw_tokens : torch.Tensor, optional
            Shape (batch, seq_len, d_model). Raw token representations.
        concept_tokens : torch.Tensor, optional
            Shape (batch, num_concepts, d_concept). Pre-compressed concepts.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            - concept_vectors: (batch, num_concepts, d_concept)
            - trajectory: (batch, num_concepts, d_concept) — predicted next concepts
        """
        if concept_tokens is None:
            assert raw_tokens is not None, "Provide either raw_tokens or concept_tokens"
            concept_tokens = self.compressor(raw_tokens)

        # Deep reasoning
        reasoned = self.reasoning_layers(concept_tokens)

        # Predict concept trajectory
        trajectory = self.trajectory_head(reasoned)

        return reasoned, trajectory

    def process_knowledge_request(
        self, problem_token: torch.Tensor, current_concepts: torch.Tensor,
    ) -> torch.Tensor:
        """
        Handle a KNOWLEDGE_REQ from the Operative Brain.

        Integrates the problem token with current concept state to produce
        corrective concept vectors.

        Parameters
        ----------
        problem_token : torch.Tensor
            Shape (batch, 1, d_concept) — compressed operative uncertainty.
        current_concepts : torch.Tensor
            Shape (batch, num_concepts, d_concept) — current concept state.

        Returns
        -------
        torch.Tensor
            Corrective concept vectors, shape (batch, num_concepts+1, d_concept).
        """
        # Prepend problem token to concept sequence
        augmented = torch.cat([problem_token, current_concepts], dim=1)

        # Re-reason with the problem context
        corrective = self.reasoning_layers(augmented)
        trajectory = self.trajectory_head(corrective)

        return trajectory
