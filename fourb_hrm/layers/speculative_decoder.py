"""
Bidirectional Speculative Decoder
==================================

Implements the speculative decoding loop where the fast Operative Brain
drafts K tokens, the Tactical Brain verifies them in parallel, and the
Strategic Brain intervenes when needed.

Unlike standard speculative decoding where the target model blindly
evaluates drafts, 4B-HRM enables bidirectional flow via entropy-gated
knowledge requests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, List

import torch
import torch.nn as nn


@dataclass
class DecodingStep:
    """Record of a single speculative decoding step."""
    drafted_tokens: torch.Tensor
    accepted_tokens: torch.Tensor
    acceptance_rate: float
    knowledge_req_triggered: bool
    operative_entropy: float
    step_flops: int


@dataclass
class DecodingResult:
    """Complete result of a speculative decoding run."""
    output_tokens: torch.Tensor
    total_steps: int
    total_tokens: int
    mean_acceptance_rate: float
    knowledge_req_count: int
    strategic_interventions: int
    total_flops: int
    steps: List[DecodingStep] = field(default_factory=list)


class BidirectionalSpeculativeDecoder(nn.Module):
    """
    Orchestrates the 4B-HRM speculative decoding loop.

    The loop proceeds as:
    1. Operative Brain drafts K tokens autoregressively (fast, edge)
    2. Entropy Monitor checks each drafted token's uncertainty
    3. If entropy > τ: emit KNOWLEDGE_REQ, get corrective vectors from upper layers
    4. Tactical Brain verifies the K-token draft in parallel (single forward pass)
    5. Accept/reject tokens based on speculative verification
    6. Strategic Brain updates concept vectors every S steps

    Parameters
    ----------
    draft_length : int
        Number of tokens (K) the Operative Brain drafts per step.
    entropy_threshold : float
        Threshold τ for triggering KNOWLEDGE_REQ.
    strategic_interval : int
        How often (in steps) the Strategic Brain recalculates concept vectors.
    operative_params : int
        Number of parameters in the Operative model (for FLOP tracking).
    tactical_params : int
        Number of parameters in the Tactical model (for FLOP tracking).
    strategic_params : int
        Number of parameters in the Strategic model (for FLOP tracking).
    """

    def __init__(
        self,
        draft_length: int = 8,
        entropy_threshold: float = 0.7,
        strategic_interval: int = 10,
        operative_params: int = 1_000_000_000,
        tactical_params: int = 7_000_000_000,
        strategic_params: int = 70_000_000_000,
    ):
        super().__init__()
        self.K = draft_length
        self.tau = entropy_threshold
        self.strategic_interval = strategic_interval
        self.operative_params = operative_params
        self.tactical_params = tactical_params
        self.strategic_params = strategic_params

    def estimate_step_flops(
        self,
        num_drafted: int,
        num_accepted: int,
        knowledge_req: bool,
        strategic_update: bool,
    ) -> int:
        """
        Estimate FLOPs for a single speculative step.

        FLOPs per forward pass ≈ 2 × N_params (inference, no backward).
        """
        # Operative: K autoregressive forward passes
        op_flops = num_drafted * 2 * self.operative_params

        # Tactical: parallel verification pass over num_drafted tokens
        tac_flops = num_drafted * 2 * self.tactical_params

        # Strategic: only if scheduled or KNOWLEDGE_REQ
        strat_flops = 0
        if strategic_update or knowledge_req:
            strat_flops = 2 * self.strategic_params

        return op_flops + tac_flops + strat_flops

    def simulate_decoding(
        self,
        total_tokens: int,
        acceptance_rate: float = 0.8,
        knowledge_req_rate: float = 0.1,
    ) -> DecodingResult:
        """
        Simulate the full speculative decoding loop for profiling.

        This is a mathematical simulation — no actual model inference.
        Used to prove the compute savings of 4B-HRM vs monolithic.

        Parameters
        ----------
        total_tokens : int
            Total number of tokens to generate.
        acceptance_rate : float
            Expected fraction of drafted tokens accepted by Tactical.
        knowledge_req_rate : float
            Expected fraction of steps triggering KNOWLEDGE_REQ.

        Returns
        -------
        DecodingResult
            Complete profiling result with FLOP breakdown.
        """
        tokens_generated = 0
        step_count = 0
        total_flops = 0
        knowledge_req_count = 0
        strategic_count = 0
        all_steps = []
        acceptance_sum = 0.0

        while tokens_generated < total_tokens:
            step_count += 1

            # Simulate drafting K tokens
            num_drafted = min(self.K, total_tokens - tokens_generated)

            # Simulate acceptance (on average, acceptance_rate fraction accepted)
            num_accepted = max(1, int(num_drafted * acceptance_rate))
            num_accepted = min(num_accepted, total_tokens - tokens_generated)

            # Check for KNOWLEDGE_REQ
            knowledge_req = (step_count % max(1, int(1 / knowledge_req_rate))) == 0

            # Check for strategic update
            strategic_update = (step_count % self.strategic_interval) == 0

            if knowledge_req:
                knowledge_req_count += 1
                # Knowledge request also triggers strategic update
                strategic_update = True

            if strategic_update:
                strategic_count += 1

            # Estimate FLOPs
            step_flops = self.estimate_step_flops(
                num_drafted, num_accepted, knowledge_req, strategic_update
            )

            step_record = DecodingStep(
                drafted_tokens=torch.zeros(num_drafted),  # Placeholder
                accepted_tokens=torch.zeros(num_accepted),
                acceptance_rate=num_accepted / max(num_drafted, 1),
                knowledge_req_triggered=knowledge_req,
                operative_entropy=0.5,  # Placeholder
                step_flops=step_flops,
            )
            all_steps.append(step_record)

            tokens_generated += num_accepted
            total_flops += step_flops
            acceptance_sum += step_record.acceptance_rate

        mean_acceptance = acceptance_sum / max(step_count, 1)

        return DecodingResult(
            output_tokens=torch.zeros(tokens_generated),
            total_steps=step_count,
            total_tokens=tokens_generated,
            mean_acceptance_rate=mean_acceptance,
            knowledge_req_count=knowledge_req_count,
            strategic_interventions=strategic_count,
            total_flops=total_flops,
            steps=all_steps,
        )
