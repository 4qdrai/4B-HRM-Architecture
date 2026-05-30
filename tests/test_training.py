"""
Test suite for 4B-HRM training components.
"""

import pytest
import torch

from fourb_hrm.training.contrastive_loss import FourBContrastiveLoss


class TestFourBContrastiveLoss:
    def test_cross_entropy_only(self):
        loss_fn = FourBContrastiveLoss(alpha=1.0, beta=0.0, delta=0.0)
        logits = torch.randn(2, 10, 100)
        targets = torch.randint(0, 100, (2, 10))
        embeddings = torch.randn(2, 10, 64)
        milestones = torch.randn(2, 4, 64)

        losses = loss_fn(logits, targets, embeddings, milestones)
        assert "total" in losses
        assert "ce_loss" in losses
        assert losses["total"] > 0

    def test_full_loss(self):
        loss_fn = FourBContrastiveLoss()
        logits = torch.randn(2, 10, 100)
        targets = torch.randint(0, 100, (2, 10))
        embeddings = torch.randn(2, 10, 64)
        milestones = torch.randn(2, 4, 64)
        pred_concepts = torch.randn(2, 5, 32)
        target_concepts = torch.randn(2, 5, 32)

        losses = loss_fn(
            logits, targets, embeddings, milestones,
            predicted_concepts=pred_concepts,
            target_concepts=target_concepts,
        )
        assert losses["total"] > 0
        assert losses["contrastive_loss"] > 0
        assert losses["trajectory_loss"] >= 0

    def test_gradient_flow(self):
        loss_fn = FourBContrastiveLoss()
        logits = torch.randn(2, 10, 100, requires_grad=True)
        targets = torch.randint(0, 100, (2, 10))
        embeddings = torch.randn(2, 10, 64, requires_grad=True)
        milestones = torch.randn(2, 4, 64, requires_grad=True)

        losses = loss_fn(logits, targets, embeddings, milestones)
        losses["total"].backward()
        assert logits.grad is not None
        assert embeddings.grad is not None

    def test_loss_decreases_with_alignment(self):
        """Contrastive loss should be lower when embeddings align with milestones."""
        loss_fn = FourBContrastiveLoss(alpha=0.0, beta=1.0, delta=0.0)

        # Random (misaligned)
        embed_rand = torch.randn(2, 10, 64)
        milestones = torch.randn(2, 4, 64)
        logits = torch.randn(2, 10, 100)
        targets = torch.randint(0, 100, (2, 10))

        loss_random = loss_fn(logits, targets, embed_rand, milestones)

        # Aligned (each token t has the exact representation of its chronological target milestone)
        embed_aligned = torch.zeros_like(embed_rand)
        B, N, D = embed_rand.shape
        M = milestones.shape[1]
        step = N / M
        for t in range(N):
            m = min(M - 1, int(t / step))
            embed_aligned[:, t, :] = milestones[:, m, :]

        loss_aligned = loss_fn(logits, targets, embed_aligned, milestones)

        assert loss_aligned["contrastive_loss"] < loss_random["contrastive_loss"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
