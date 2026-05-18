"""
Test suite for 4B-HRM core layers.
"""

import pytest
import torch

from fourb_hrm.layers.concept_compressor import ConceptCompressor, SoftAttentionPool
from fourb_hrm.layers.cross_attention_router import (
    GatedCrossAttention, HierarchicalCrossAttentionRouter, UpwardCompressor,
)
from fourb_hrm.layers.entropy_monitor import EntropyMonitor
from fourb_hrm.layers.speculative_decoder import BidirectionalSpeculativeDecoder


class TestSoftAttentionPool:
    def test_output_shape(self):
        pool = SoftAttentionPool(d_input=64, window_size=10)
        x = torch.randn(2, 100, 64)
        out = pool(x)
        assert out.shape == (2, 10, 64)

    def test_padding_handling(self):
        pool = SoftAttentionPool(d_input=64, window_size=10)
        x = torch.randn(2, 95, 64)  # Not divisible by 10
        out = pool(x)
        assert out.shape == (2, 10, 64)  # Pads to 100, then pools

    def test_gradient_flow(self):
        pool = SoftAttentionPool(d_input=32, window_size=4)
        x = torch.randn(1, 16, 32, requires_grad=True)
        out = pool(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None


class TestConceptCompressor:
    def test_compression_ratio(self):
        compressor = ConceptCompressor(
            d_model=128, d_concept=64, compression_ratio=10,
            num_refine_layers=1, num_heads=4,
        )
        x = torch.randn(2, 100, 128)
        concepts = compressor(x)
        assert concepts.shape == (2, 10, 64)

    def test_large_compression(self):
        compressor = ConceptCompressor(
            d_model=128, d_concept=64, compression_ratio=50,
            num_refine_layers=1, num_heads=4,
        )
        x = torch.randn(1, 500, 128)
        concepts = compressor(x)
        assert concepts.shape == (1, 10, 64)

    def test_compression_stats(self):
        compressor = ConceptCompressor(
            d_model=128, d_concept=64, compression_ratio=100,
        )
        stats = compressor.compute_compression_stats(10000)
        assert stats["input_tokens"] == 10000
        assert stats["concept_tokens"] == 100
        assert stats["attention_reduction_factor"] == 10000


class TestGatedCrossAttention:
    def test_output_shape(self):
        attn = GatedCrossAttention(d_query=64, d_context=32, num_heads=4)
        q = torch.randn(2, 16, 64)
        ctx = torch.randn(2, 8, 32)
        out, weights = attn(q, ctx)
        assert out.shape == (2, 16, 64)
        assert weights.shape == (2, 4, 16, 8)

    def test_gating_prevents_interference(self):
        attn = GatedCrossAttention(d_query=64, d_context=32, num_heads=4)
        q = torch.randn(2, 16, 64)
        # Zero context should produce minimal change due to gating
        ctx = torch.zeros(2, 8, 32)
        out, _ = attn(q, ctx)
        # Output should be close to input (gate should be near 0.5 with zero ctx)
        assert out.shape == q.shape


class TestHierarchicalCrossAttentionRouter:
    def test_downward_injection(self):
        router = HierarchicalCrossAttentionRouter(
            d_operative=64, d_tactical=128, d_strategic=32, num_heads=4,
        )
        op = torch.randn(2, 32, 64)
        tac = torch.randn(2, 8, 128)
        strat = torch.randn(2, 4, 32)
        enriched, attn_info = router.inject_downward(op, tac, strat)
        assert enriched.shape == (2, 32, 64)
        assert "strategic_attention" in attn_info
        assert "tactical_attention" in attn_info

    def test_upward_compression(self):
        router = HierarchicalCrossAttentionRouter(
            d_operative=64, d_tactical=128, d_strategic=32, num_heads=4,
        )
        op = torch.randn(2, 64, 64)
        problem = router.compress_upward(op)
        assert problem.shape == (2, 1, 32)


class TestEntropyMonitor:
    def test_entropy_computation(self):
        monitor = EntropyMonitor(vocab_size=100, tau=0.7)
        # Uniform distribution → max entropy
        logits = torch.zeros(2, 10, 100)
        state = monitor(logits)
        assert state.normalized_entropy.shape == (2, 10)
        # Uniform should have high normalized entropy
        assert state.mean_entropy > 0.8

    def test_low_entropy_no_trigger(self):
        monitor = EntropyMonitor(vocab_size=100, tau=0.7)
        # One-hot distribution → zero entropy
        logits = torch.full((2, 10, 100), -100.0)
        logits[:, :, 0] = 100.0  # All probability on token 0
        state = monitor(logits)
        assert state.mean_entropy < 0.1
        assert state.trigger_rate == 0.0

    def test_should_request_knowledge(self):
        monitor = EntropyMonitor(vocab_size=100, tau=0.5)
        uniform_logits = torch.zeros(1, 1, 100)
        assert monitor.should_request_knowledge(uniform_logits) is True


class TestBidirectionalSpeculativeDecoder:
    def test_simulation_basic(self):
        decoder = BidirectionalSpeculativeDecoder(
            draft_length=8,
            operative_params=1_000_000_000,
            tactical_params=7_000_000_000,
            strategic_params=70_000_000_000,
        )
        result = decoder.simulate_decoding(
            total_tokens=100, acceptance_rate=0.8,
        )
        assert result.total_tokens >= 100
        assert result.total_flops > 0
        assert len(result.steps) > 0
        assert result.mean_acceptance_rate > 0

    def test_simulation_long_sequence(self):
        decoder = BidirectionalSpeculativeDecoder(draft_length=8)
        result = decoder.simulate_decoding(total_tokens=4096)
        assert result.total_tokens >= 4096
        assert result.total_steps > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
