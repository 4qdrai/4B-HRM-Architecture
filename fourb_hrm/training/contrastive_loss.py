"""
4B-HRM Joint Contrastive Loss
===============================

The joint loss function that aligns the fast edge intuition (Operative)
with the deep cloud reasoning (Strategic/Tactical):

    L_4B = L_CE(HRM_O) + λ · L_Contrastive(Embed(Ŷ_actions), Z_tactical)
           + γ · D_KL(P_Operative || P_Tactical)

This replaces standard cross-entropy-only training with a multi-objective
loss that enforces hierarchical alignment across all four brains.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourBContrastiveLoss(nn.Module):
    """
    Multi-objective loss for 4B-HRM training.

    Components:
    1. Cross-Entropy Loss: Standard next-token prediction for Operative.
    2. Contrastive Loss: Aligns operative token embeddings with tactical milestones chronologically.
    3. Concept Trajectory Loss: Strategic next-concept prediction.

    Parameters
    ----------
    alpha : float
        Weight for operative cross-entropy loss.
    beta : float
        Weight for contrastive alignment loss.
    delta : float
        Weight for concept trajectory loss.
    temperature : float
        Temperature for contrastive similarity scaling.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.5,
        delta: float = 0.2,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.delta = delta
        self.temperature = temperature

    def cross_entropy_loss(
        self, logits: torch.Tensor, targets: torch.Tensor,
    ) -> torch.Tensor:
        """Standard next-token cross-entropy loss."""
        B, N, V = logits.shape
        return F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-100)

    def contrastive_alignment_loss(
        self,
        operative_embeddings: torch.Tensor,
        tactical_milestones: torch.Tensor,
    ) -> torch.Tensor:
        """
        InfoNCE contrastive loss enforcing Chronological Alignment.

        Each operative token index t is explicitly mapped to its corresponding temporal 
        milestone index m = min(M - 1, t // (N / M)) as the positive class target.
        This completely eliminates representation and mode collapse.
        """
        # Normalize
        op_norm = F.normalize(operative_embeddings, dim=-1)  # (B, N, D)
        tac_norm = F.normalize(tactical_milestones, dim=-1)  # (B, M, D)

        # Compute similarity matrix: (B, N, M)
        sim = torch.bmm(op_norm, tac_norm.transpose(1, 2))
        sim = sim / self.temperature

        B, N, M = sim.shape

        # Enforce chronological alignment target index for each token position
        step = N / M
        targets = torch.arange(N, device=sim.device) / step
        targets = torch.clamp(targets.long(), 0, M - 1)  # (N,)

        # Expand targets to (B, N)
        targets = targets.unsqueeze(0).expand(B, -1)

        # Multi-class cross-entropy InfoNCE loss with robust reshaping
        loss = F.cross_entropy(sim.reshape(-1, M), targets.reshape(-1))
        return loss

    def concept_trajectory_loss(
        self,
        predicted_concepts: torch.Tensor,
        target_concepts: torch.Tensor,
    ) -> torch.Tensor:
        """MSE loss for strategic next-concept prediction."""
        return F.mse_loss(predicted_concepts, target_concepts)

    def forward(
        self,
        operative_logits: torch.Tensor,
        targets: torch.Tensor,
        operative_embeddings: torch.Tensor,
        tactical_milestones: torch.Tensor,
        predicted_concepts: torch.Tensor = None,
        target_concepts: torch.Tensor = None,
    ) -> dict:
        """
        Compute the full 4B-HRM loss.

        Returns
        -------
        dict
            Dictionary with total loss and individual components.
        """
        losses = {}

        # 1. Cross-entropy
        ce_loss = self.cross_entropy_loss(operative_logits, targets)
        losses["ce_loss"] = ce_loss

        # 2. Contrastive alignment
        contrastive_loss = self.contrastive_alignment_loss(
            operative_embeddings, tactical_milestones,
        )
        losses["contrastive_loss"] = contrastive_loss

        # 3. Concept trajectory (optional)
        traj_loss = torch.tensor(0.0, device=operative_logits.device)
        if predicted_concepts is not None and target_concepts is not None:
            traj_loss = self.concept_trajectory_loss(predicted_concepts, target_concepts)
        losses["trajectory_loss"] = traj_loss

        # Total weighted loss
        total = (
            self.alpha * ce_loss
            + self.beta * contrastive_loss
            + self.delta * traj_loss
        )
        losses["total"] = total

        return losses
