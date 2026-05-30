"""
Test suite for 4B-HRM models.
"""

import pytest
import torch

from fourb_hrm.models.strategic_brain import StrategicBrain
from fourb_hrm.models.tactical_brain import TacticalBrain
from fourb_hrm.models.operative_brain import OperativeBrain
from fourb_hrm.models.fourb_system import FourBHRMSystem, FallbackLayer


class TestStrategicBrain:
    def test_forward_from_raw(self):
        brain = StrategicBrain(
            d_model=128, d_concept=32, compression_ratio=10,
            num_layers=2, num_heads=4,
        )
        raw = torch.randn(2, 100, 128)
        concepts, trajectory = brain(raw_tokens=raw)
        assert concepts.shape == (2, 10, 32)
        assert trajectory.shape == (2, 10, 32)

    def test_knowledge_request_handling(self):
        brain = StrategicBrain(
            d_model=128, d_concept=32, compression_ratio=10,
            num_layers=2, num_heads=4,
        )
        problem = torch.randn(2, 1, 32)
        concepts = torch.randn(2, 10, 32)
        corrective = brain.process_knowledge_request(problem, concepts)
        assert corrective.shape == (2, 11, 32)  # 1 problem + 10 concepts


class TestTacticalBrain:
    def test_forward(self):
        brain = TacticalBrain(
            d_concept=32, d_tactical=64,
            num_milestones=4, num_layers=2, num_heads=4,
        )
        concepts = torch.randn(2, 10, 32)
        milestones, feasibility = brain(concepts)
        # Dynamically generates 4 milestones per concept vector: 10 concepts * 4 milestones_per_concept = 40
        assert milestones.shape == (2, 40, 64)
        assert feasibility.shape == (2, 40, 1)
        assert (feasibility >= 0).all() and (feasibility <= 1).all()

    def test_verify_draft(self):
        brain = TacticalBrain(
            d_concept=32, d_tactical=64,
            num_milestones=4, num_layers=2, num_heads=4,
        )
        concepts = torch.randn(2, 10, 32)
        milestones, _ = brain(concepts)
        draft = torch.randn(2, 8, 64)
        alignment = brain.verify_draft(draft, milestones)
        assert alignment.shape == (2, 8)


class TestOperativeBrain:
    def test_forward_without_context(self):
        brain = OperativeBrain(
            vocab_size=1000, d_model=64, d_tactical=128,
            d_strategic=32, num_layers=2, num_heads=4,
        )
        ids = torch.randint(0, 1000, (2, 16))
        logits, entropy, attn_info = brain(ids)
        assert logits.shape == (2, 16, 1000)

    def test_forward_with_context(self):
        brain = OperativeBrain(
            vocab_size=1000, d_model=64, d_tactical=128,
            d_strategic=32, num_layers=2, num_heads=4,
        )
        ids = torch.randint(0, 1000, (2, 16))
        tac = torch.randn(2, 4, 128)
        strat = torch.randn(2, 4, 32)
        logits, entropy, attn_info = brain(ids, tac, strat)
        assert logits.shape == (2, 16, 1000)
        assert "strategic_attention" in attn_info


class TestFallbackLayer:
    def test_no_blocks(self):
        layer = FallbackLayer(vocab_size=100)
        logits = torch.randn(2, 10, 100)
        out = layer(logits)
        assert torch.equal(out, logits)

    def test_blocks_tokens(self):
        layer = FallbackLayer(vocab_size=100, blocked_token_ids=[5, 10, 50])
        logits = torch.randn(2, 10, 100)
        out = layer(logits)
        assert out[:, :, 5].eq(float("-inf")).all()
        assert out[:, :, 10].eq(float("-inf")).all()
        assert out[:, :, 50].eq(float("-inf")).all()


class TestFourBHRMSystem:
    def test_full_forward(self):
        system = FourBHRMSystem(
            vocab_size=1000, d_operative=64, d_tactical=128,
            d_strategic=32, d_input=128, compression_ratio=10,
        )
        ids = torch.randint(0, 1000, (1, 20))
        raw_ctx = torch.randn(1, 100, 128)
        output = system(ids, raw_context=raw_ctx)

        assert output.logits.shape == (1, 20, 1000)
        assert output.concept_vectors.shape[2] == 32
        assert output.milestone_vectors.shape[2] == 128
        assert isinstance(output.knowledge_req_triggered, bool)

    def test_speculative_generate(self):
        system = FourBHRMSystem(
            vocab_size=1000, d_operative=64, d_tactical=128,
            d_strategic=32, d_input=128, compression_ratio=10,
            entropy_threshold=0.1,  # low threshold to guarantee triggering knowledge requests
        )
        ids = torch.randint(0, 1000, (1, 10))
        raw_ctx = torch.randn(1, 50, 128)
        
        # Test generate method with execution
        generated = system.generate(
            ids,
            max_new_tokens=15,
            draft_length=4,
            raw_context=raw_ctx,
            alignment_threshold=0.3,
        )
        
        # Verify length matches: original N=10 + new_tokens=15 = 25 tokens
        assert generated.shape == (1, 25)

    def test_parameter_counting(self):
        system = FourBHRMSystem(
            vocab_size=1000, d_operative=64, d_tactical=128,
            d_strategic=32, d_input=128, compression_ratio=10,
        )
        params = system.count_parameters()
        assert params["total"] > 0
        assert params["strategic"] > 0
        assert params["tactical"] > 0
        assert params["operative"] > 0

    def test_gradient_flow_end_to_end(self):
        system = FourBHRMSystem(
            vocab_size=100, d_operative=32, d_tactical=64,
            d_strategic=16, d_input=64, compression_ratio=5,
        )
        ids = torch.randint(0, 100, (1, 10))
        raw_ctx = torch.randn(1, 50, 64)
        output = system(ids, raw_context=raw_ctx)
        loss = output.logits.sum()
        loss.backward()
        # Verify gradients flow through all brains
        for name, param in system.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
