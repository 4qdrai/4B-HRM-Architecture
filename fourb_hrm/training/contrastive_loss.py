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
    2. Contrastive Loss: Aligns operative token embeddings with tactical milestones.
    3. KL Divergence: Ensures operative distribution doesn't drift from tactical.
    4. Concept Trajectory Loss: Strategic next-concept prediction.

    Parameters
    ----------
    alpha : float
        Weight for operative cross-entropy loss.
    beta : float
        Weight for contrastive alignment loss.
    gamma : float
        Weight for KL divergence loss.
    delta : float
        Weight for concept trajectory loss.
    temperature : float
        Temperature for contrastive similarity scaling.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.3,
        delta: float = 0.2,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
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
        InfoNCE-style contrastive loss aligning operative actions to milestones.

        For each operative embedding, its corresponding milestone is the positive
        and all other milestones are negatives.
        """
        # Normalize
        op_norm = F.normalize(operative_embeddings, dim=-1)  # (B, N, D)
        tac_norm = F.normalize(tactical_milestones, dim=-1)  # (B, M, D)

        # Compute similarity matrix
        sim = torch.bmm(op_norm, tac_norm.transpose(1, 2))  # (B, N, M)
        sim = sim / self.temperature

        # For each operative token, find nearest milestone (positive)
        # Use max similarity as positive, rest as negatives
        B, N, M = sim.shape

        # Log-sum-exp over negatives
        positive_sim = sim.max(dim=-1).values  # (B, N)
        logsumexp = torch.logsumexp(sim, dim=-1)  # (B, N)

        loss = -(positive_sim - logsumexp).mean()
        return loss

    def kl_divergence_loss(
        self,
        operative_logits: torch.Tensor,
        tactical_logits: torch.Tensor,
    ) -> torch.Tensor:
        """KL divergence between operative and tactical output distributions."""
        op_log_probs = F.log_softmax(operative_logits, dim=-1)
        tac_probs = F.softmax(tactical_logits, dim=-1)
        return F.kl_div(op_log_probs, tac_probs, reduction="batchmean")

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
        tactical_logits: torch.Tensor = None,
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

        # 3. KL divergence (optional)
        kl_loss = torch.tensor(0.0, device=operative_logits.device)
        if tactical_logits is not None:
            kl_loss = self.kl_divergence_loss(operative_logits, tactical_logits)
        losses["kl_loss"] = kl_loss

        # 4. Concept trajectory (optional)
        traj_loss = torch.tensor(0.0, device=operative_logits.device)
        if predicted_concepts is not None and target_concepts is not None:
            traj_loss = self.concept_trajectory_loss(predicted_concepts, target_concepts)
        losses["trajectory_loss"] = traj_loss

        # Total weighted loss
        total = (
            self.alpha * ce_loss
            + self.beta * contrastive_loss
            + self.gamma * kl_loss
            + self.delta * traj_loss
        )
        losses["total"] = total

        return losses
