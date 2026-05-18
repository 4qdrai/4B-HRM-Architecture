"""
Entropy Monitor — Bidirectional Knowledge Request Trigger
==========================================================

Monitors the Operative Brain's predictive entropy in real-time.
When entropy exceeds threshold τ, it triggers a <KNOWLEDGE_REQ> signal,
halting fast token generation and requesting corrective Concept Vectors
from the upper layers.

This is the key structural breakthrough of 4B-HRM: the Operative model
doesn't blindly draft tokens — it knows when it's uncertain and actively
requests help.

Mathematical Formulation
------------------------
For the operative model's output distribution p(y|x) over vocabulary V:

    H(p) = -Σ_v p(v|x) · log p(v|x)

Normalized entropy:  Ĥ = H(p) / log|V|

Knowledge request trigger:  KNOWLEDGE_REQ ⟺ Ĥ > τ
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class EntropyState:
    """State container for entropy monitoring results."""
    entropy: torch.Tensor          # Raw entropy values per token
    normalized_entropy: torch.Tensor  # Normalized to [0, 1]
    knowledge_req_mask: torch.Tensor  # Boolean mask: True where KNOWLEDGE_REQ triggered
    mean_entropy: float            # Scalar mean entropy across batch
    trigger_rate: float            # Fraction of tokens triggering KNOWLEDGE_REQ


class EntropyMonitor(nn.Module):
    """
    Real-time entropy monitor for the Operative Brain.

    Continuously tracks the predictive entropy of the operative model's
    output distribution and triggers <KNOWLEDGE_REQ> when uncertainty
    exceeds a configurable threshold τ.

    Parameters
    ----------
    vocab_size : int
        Size of the operative model's output vocabulary.
    tau : float
        Normalized entropy threshold for triggering KNOWLEDGE_REQ.
        Default 0.7 means the model triggers when >70% of maximum entropy.
    smoothing_window : int
        Number of recent tokens to smooth entropy over (reduces noise).
    adaptive : bool
        If True, τ adapts based on running statistics.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        tau: float = 0.7,
        smoothing_window: int = 4,
        adaptive: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.tau = tau
        self.smoothing_window = smoothing_window
        self.adaptive = adaptive
        self.log_vocab_size = torch.tensor(vocab_size).float().log()

        # Adaptive threshold tracking
        self.register_buffer("running_mean", torch.tensor(0.5))
        self.register_buffer("running_var", torch.tensor(0.1))
        self.register_buffer("num_updates", torch.tensor(0))
        self.momentum = 0.01

    def compute_entropy(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Compute per-token entropy from logits.

        Parameters
        ----------
        logits : torch.Tensor
            Shape (batch, seq_len, vocab_size).

        Returns
        -------
        torch.Tensor
            Entropy values, shape (batch, seq_len).
        """
        probs = torch.softmax(logits, dim=-1)
        log_probs = torch.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        return entropy

    def normalize_entropy(self, entropy: torch.Tensor) -> torch.Tensor:
        """Normalize entropy to [0, 1] range using log(|V|)."""
        return entropy / self.log_vocab_size.to(entropy.device)

    def smooth_entropy(self, entropy: torch.Tensor) -> torch.Tensor:
        """Apply causal moving average smoothing."""
        if self.smoothing_window <= 1 or entropy.shape[-1] <= 1:
            return entropy

        # Causal convolution for smoothing
        kernel = torch.ones(self.smoothing_window, device=entropy.device)
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, -1)

        # Pad and convolve
        padded = torch.nn.functional.pad(
            entropy.unsqueeze(1),
            (self.smoothing_window - 1, 0),
            mode="replicate",
        )
        smoothed = torch.nn.functional.conv1d(padded, kernel).squeeze(1)
        return smoothed

    def _update_adaptive_threshold(self, norm_entropy: torch.Tensor):
        """Update running statistics for adaptive threshold."""
        if not self.adaptive or not self.training:
            return

        batch_mean = norm_entropy.mean().detach()
        batch_var = norm_entropy.var().detach()

        self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
        self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var
        self.num_updates += 1

    def get_effective_tau(self) -> float:
        """Get the current effective threshold (static or adaptive)."""
        if self.adaptive and self.num_updates > 100:
            # Set τ at mean + 1.5 standard deviations
            adaptive_tau = (self.running_mean + 1.5 * self.running_var.sqrt()).item()
            return min(max(adaptive_tau, 0.3), 0.95)  # Clamp to reasonable range
        return self.tau

    def forward(
        self,
        logits: torch.Tensor,
        return_mask_only: bool = False,
    ) -> EntropyState:
        """
        Monitor entropy and determine KNOWLEDGE_REQ triggers.

        Parameters
        ----------
        logits : torch.Tensor
            Operative model output logits, shape (batch, seq_len, vocab_size).
        return_mask_only : bool
            If True, only compute the trigger mask (faster for inference).

        Returns
        -------
        EntropyState
            Complete entropy analysis with trigger mask.
        """
        # Compute raw and normalized entropy
        entropy = self.compute_entropy(logits)
        norm_entropy = self.normalize_entropy(entropy)

        # Smooth to reduce noisy triggers
        smoothed = self.smooth_entropy(norm_entropy)

        # Update adaptive threshold during training
        self._update_adaptive_threshold(smoothed)

        # Determine KNOWLEDGE_REQ triggers
        effective_tau = self.get_effective_tau()
        knowledge_req_mask = smoothed > effective_tau

        mean_ent = smoothed.mean().item()
        trigger_rate = knowledge_req_mask.float().mean().item()

        return EntropyState(
            entropy=entropy,
            normalized_entropy=smoothed,
            knowledge_req_mask=knowledge_req_mask,
            mean_entropy=mean_ent,
            trigger_rate=trigger_rate,
        )

    def should_request_knowledge(self, logits: torch.Tensor) -> bool:
        """
        Quick check: should the current token trigger a KNOWLEDGE_REQ?

        Parameters
        ----------
        logits : torch.Tensor
            Single-step logits, shape (batch, 1, vocab_size).

        Returns
        -------
        bool
            True if any sample in the batch triggers KNOWLEDGE_REQ.
        """
        state = self.forward(logits)
        return state.knowledge_req_mask.any().item()
