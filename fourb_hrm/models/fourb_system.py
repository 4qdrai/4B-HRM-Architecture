"""
FourB-HRM System — Full Architecture Orchestrator
===================================================

Integrates all four brains into a single coherent system:
  Strategic Brain → Concept Vectors
  Tactical Brain  → Milestone Vectors
  Operative Brain → Token Output
  Fallback Layer  → Constitutional Bounds

Manages the bidirectional information flow and speculative decoding loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
import torch.nn as nn

from fourb_hrm.models.strategic_brain import StrategicBrain
from fourb_hrm.models.tactical_brain import TacticalBrain
from fourb_hrm.models.operative_brain import OperativeBrain


@dataclass
class FourBOutput:
    """Complete output from a 4B-HRM forward pass."""
    logits: torch.Tensor
    concept_vectors: torch.Tensor
    milestone_vectors: torch.Tensor
    trajectory_prediction: torch.Tensor
    feasibility_scores: torch.Tensor
    entropy_state: Any
    knowledge_req_triggered: bool
    attention_info: Dict[str, torch.Tensor]


class FallbackLayer(nn.Module):
    """
    Deterministic constitutional bounds layer.

    Applies hard constraints on the operative output to ensure safety.
    Operates as a rule-based filter, not a neural network.
    """

    def __init__(self, vocab_size: int = 32000, blocked_token_ids: Optional[list] = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.blocked_ids = blocked_token_ids or []
        mask = torch.ones(vocab_size, dtype=torch.bool)
        for tid in self.blocked_ids:
            if 0 <= tid < vocab_size:
                mask[tid] = False
        self.register_buffer("safety_mask", mask)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply constitutional bounds to output logits."""
        if len(self.blocked_ids) > 0:
            logits[:, :, ~self.safety_mask] = float("-inf")
        return logits


class FourBHRMSystem(nn.Module):
    """
    Complete 4B-HRM Architecture.

    Orchestrates the four brains and manages bidirectional information flow.

    Parameters
    ----------
    vocab_size : int
        Output vocabulary size.
    d_operative : int
        Operative model hidden dimension.
    d_tactical : int
        Tactical milestone vector dimension.
    d_strategic : int
        Strategic concept vector dimension.
    d_input : int
        Raw input token dimension (for strategic brain).
    compression_ratio : int
        Tokens per concept token in strategic compression.
    entropy_threshold : float
        Threshold τ for KNOWLEDGE_REQ.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        d_operative: int = 512,
        d_tactical: int = 1024,
        d_strategic: int = 256,
        d_input: int = 4096,
        compression_ratio: int = 100,
        entropy_threshold: float = 0.7,
    ):
        super().__init__()

        self.strategic = StrategicBrain(
            d_model=d_input,
            d_concept=d_strategic,
            compression_ratio=compression_ratio,
        )

        self.tactical = TacticalBrain(
            d_concept=d_strategic,
            d_tactical=d_tactical,
            d_operative=d_operative,
        )

        self.operative = OperativeBrain(
            vocab_size=vocab_size,
            d_model=d_operative,
            d_tactical=d_tactical,
            d_strategic=d_strategic,
            entropy_threshold=entropy_threshold,
        )

        self.fallback = FallbackLayer(vocab_size=vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        raw_context: Optional[torch.Tensor] = None,
    ) -> FourBOutput:
        """
        Full 4B-HRM forward pass.

        Parameters
        ----------
        input_ids : torch.Tensor
            Shape (batch, seq_len) — token ids for operative.
        raw_context : torch.Tensor, optional
            Shape (batch, context_len, d_input) — raw context for strategic.

        Returns
        -------
        FourBOutput
            Complete output from all four layers.
        """
        # Strategic Brain: produce concept vectors
        if raw_context is not None:
            concept_vectors, trajectory = self.strategic(raw_tokens=raw_context)
        else:
            # Use operative embedding as raw context (bootstrap mode)
            with torch.no_grad():
                embedded = self.operative.embedding(input_ids)
            # Project to strategic input dimension
            B, N, D = embedded.shape
            d_input = self.strategic.compressor.d_model
            if D != d_input:
                proj = nn.Linear(D, d_input, device=embedded.device)
                embedded = proj(embedded)
            concept_vectors, trajectory = self.strategic(raw_tokens=embedded)

        # Tactical Brain: translate concepts to milestones
        milestones, feasibility = self.tactical(concept_vectors)

        # Operative Brain: generate tokens with upper-layer steering
        logits, entropy_state, attention_info = self.operative(
            input_ids,
            tactical_context=milestones,
            strategic_context=concept_vectors,
        )

        # Fallback Layer: apply constitutional bounds
        logits = self.fallback(logits)

        # Check for KNOWLEDGE_REQ
        knowledge_req = entropy_state.knowledge_req_mask.any().item()

        return FourBOutput(
            logits=logits,
            concept_vectors=concept_vectors,
            milestone_vectors=milestones,
            trajectory_prediction=trajectory,
            feasibility_scores=feasibility,
            entropy_state=entropy_state,
            knowledge_req_triggered=knowledge_req,
            attention_info=attention_info,
        )

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        draft_length: int = 8,
        raw_context: Optional[torch.Tensor] = None,
        alignment_threshold: float = 0.5,
    ) -> torch.Tensor:
        """
        Autoregressive speculative decoding loop with bidirectional latent feedback.

        1. Generates/refines concept vectors from raw_context (or bootstraps from input_ids).
        2. Operative Brain drafts K tokens autoregressively.
        3. Real-Time Entropy Gating: If any draft token's entropy exceeds tau, it emits 
           a KNOWLEDGE_REQ, generating a Problem Token to trigger a Cloud Strategic 
           re-reasoning step that updates the milestones dynamically.
        4. Tactical Brain verifies the drafted tokens in a single parallel verification pass.
        5. Accepts the validated prefix and rolls back rejected draft tokens.
        """
        device = input_ids.device
        B = input_ids.shape[0]

        # Initial Strategic & Tactical states
        if raw_context is not None:
            concepts, _ = self.strategic(raw_tokens=raw_context)
        else:
            with torch.no_grad():
                embedded = self.operative.embedding(input_ids)
            B_emb, N_emb, D_emb = embedded.shape
            d_input = self.strategic.compressor.d_model
            if D_emb != d_input:
                proj = nn.Linear(D_emb, d_input, device=embedded.device)
                embedded = proj(embedded)
            concepts, _ = self.strategic(raw_tokens=embedded)

        milestones, _ = self.tactical(concepts)

        # Generation loop
        generated = input_ids.clone()
        tokens_produced = 0

        while tokens_produced < max_new_tokens:
            # 1. Autoregressively draft K tokens
            K = min(draft_length, max_new_tokens - tokens_produced)
            draft_ids = []
            draft_embeddings = []

            current_seq = generated.clone()

            for k in range(K):
                logits, entropy_state, _ = self.operative(
                    current_seq,
                    tactical_context=milestones,
                    strategic_context=concepts,
                )

                # Predict next token
                last_logits = logits[:, -1, :]
                next_token = torch.argmax(last_logits, dim=-1, keepdim=True)

                # Check if entropy triggers KNOWLEDGE_REQ
                if entropy_state.knowledge_req_mask[:, -1].any():
                    # Active Bidirectional Feedback Loop: KNOWLEDGE_REQ Triggered!
                    with torch.no_grad():
                        embedded_seq = self.operative.embedding(current_seq)
                    
                    # Generate problem token
                    problem_token = self.operative.get_problem_token(embedded_seq)
                    
                    # Cloud Strategic intervention
                    corrected_trajectory = self.strategic.process_knowledge_request(problem_token, concepts)
                    concepts = corrected_trajectory  # Update concepts dynamically
                    milestones, _ = self.tactical(concepts)  # Update milestones dynamically

                    # Re-run operative forward with corrected context
                    logits, entropy_state, _ = self.operative(
                        current_seq,
                        tactical_context=milestones,
                        strategic_context=concepts,
                    )
                    last_logits = logits[:, -1, :]
                    next_token = torch.argmax(last_logits, dim=-1, keepdim=True)

                draft_ids.append(next_token)
                next_embed = self.operative.embedding(next_token)
                draft_embeddings.append(next_embed)

                current_seq = torch.cat([current_seq, next_token], dim=-1)

            draft_ids = torch.cat(draft_ids, dim=-1)  # (B, K)
            draft_embeddings = torch.cat(draft_embeddings, dim=1)  # (B, K, d_operative)

            # 2. Parallel Verification by Tactical Brain
            alignment_scores = self.tactical.verify_draft(draft_embeddings, milestones)  # (B, K)

            # Accept longest valid prefix
            accepted_len = 0
            for k in range(K):
                if alignment_scores[0, k] >= alignment_threshold:
                    accepted_len += 1
                else:
                    break

            # Fallback: ensure progress of at least 1 token
            accepted_len = max(1, accepted_len)

            # Append accepted tokens and rollback the rest
            accepted_tokens = draft_ids[:, :accepted_len]
            generated = torch.cat([generated, accepted_tokens], dim=-1)
            tokens_produced += accepted_len

            # Periodically refresh concepts every 16 tokens
            if tokens_produced % 16 == 0:
                with torch.no_grad():
                    embedded_full = self.operative.embedding(generated)
                B_full, N_full, D_full = embedded_full.shape
                d_input = self.strategic.compressor.d_model
                if D_full != d_input:
                    proj_full = nn.Linear(D_full, d_input, device=device)
                    embedded_full = proj_full(embedded_full)
                concepts, _ = self.strategic(raw_tokens=embedded_full)
                milestones, _ = self.tactical(concepts)

        return generated

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters per brain."""
        def count(model):
            return sum(p.numel() for p in model.parameters())

        return {
            "strategic": count(self.strategic),
            "tactical": count(self.tactical),
            "operative": count(self.operative),
            "fallback": count(self.fallback),
            "total": count(self),
        }
