"""
Tactical Brain — The Problem Space Bridge (Cloud/Edge)
======================================================

Translates abstract Concept Vectors from the Strategic Brain into
concrete Milestone Vectors for the Operative Brain. Operates in
Problem Space — formalizing constraints and sub-task planning.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class TacticalBrain(nn.Module):
    """
    Tactical Brain — translates concepts into actionable milestones.

    Parameters
    ----------
    d_concept : int
        Strategic concept vector dimensionality.
    d_tactical : int
        Tactical milestone vector dimensionality.
    num_milestones : int
        Number of milestone vectors to produce per concept.
    num_layers : int
        Number of transformer layers.
    num_heads : int
        Attention heads per layer.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        d_concept: int = 256,
        d_tactical: int = 1024,
        d_operative: int = 512,
        num_milestones: int = 4,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_milestones = num_milestones

        # Project draft embeddings from operative dimension to tactical space
        self.draft_projection = nn.Linear(d_operative, d_tactical)

        # Expand concept vectors to tactical space
        self.concept_to_tactical = nn.Sequential(
            nn.Linear(d_concept, d_tactical),
            nn.GELU(),
            nn.LayerNorm(d_tactical),
        )

        # Dynamic milestone queries: project each concept to milestones_per_concept queries
        self.milestones_per_concept = num_milestones
        self.query_generator = nn.Linear(d_concept, self.milestones_per_concept * d_tactical)

        # Cross-attention: milestone queries attend to concept vectors
        self.cross_attn = nn.MultiheadAttention(
            d_tactical, num_heads=num_heads, dropout=dropout, batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(d_tactical)

        # Self-attention for milestone refinement
        refine_layer = nn.TransformerEncoderLayer(
            d_model=d_tactical, nhead=num_heads,
            dim_feedforward=d_tactical * 4, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.refine = nn.TransformerEncoder(refine_layer, num_layers=num_layers)

        # Verification head: can this milestone be executed?
        self.feasibility_head = nn.Sequential(
            nn.Linear(d_tactical, d_tactical // 2),
            nn.GELU(),
            nn.Linear(d_tactical // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, concept_vectors: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Translate concept vectors into tactical milestone vectors dynamically.

        Parameters
        ----------
        concept_vectors : torch.Tensor
            Shape (batch, num_concepts, d_concept).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            - milestones: (batch, num_concepts * milestones_per_concept, d_tactical)
            - feasibility: (batch, num_concepts * milestones_per_concept, 1) — execution feasibility scores
        """
        B, num_concepts, _ = concept_vectors.shape

        # Project concepts to tactical space
        tactical_ctx = self.concept_to_tactical(concept_vectors)

        # Generate dynamic queries from concept vectors
        # Shape: (B, num_concepts, milestones_per_concept * d_tactical)
        queries = self.query_generator(concept_vectors)
        # Reshape to (B, num_concepts * milestones_per_concept, d_tactical)
        queries = queries.view(B, num_concepts * self.milestones_per_concept, -1)

        # Cross-attend: milestones attend to concepts
        milestones, _ = self.cross_attn(queries, tactical_ctx, tactical_ctx)
        milestones = self.cross_norm(milestones + queries)

        # Refine milestones
        milestones = self.refine(milestones)

        # Feasibility check
        feasibility = self.feasibility_head(milestones)

        return milestones, feasibility

    def verify_draft(
        self, draft_embeddings: torch.Tensor, milestones: torch.Tensor,
    ) -> torch.Tensor:
        """
        Verify a drafted token sequence against current milestones.

        Parameters
        ----------
        draft_embeddings : torch.Tensor
            Shape (batch, K, d_operative) or (batch, K, d_tactical) — embedded draft tokens.
        milestones : torch.Tensor
            Shape (batch, num_milestones, d_tactical).

        Returns
        -------
        torch.Tensor
            Acceptance scores per drafted token, shape (batch, K).
        """
        # Project draft to tactical space if shape differs
        if draft_embeddings.shape[-1] != milestones.shape[-1]:
            draft_embeddings = self.draft_projection(draft_embeddings)

        # Cross-attend draft to milestones
        verified, attn = self.cross_attn(draft_embeddings, milestones, milestones)

        # Compute per-token alignment scores
        alignment = torch.cosine_similarity(
            draft_embeddings, verified, dim=-1
        )
        return alignment
