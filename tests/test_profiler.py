"""
Test suite for 4B-HRM profilers.
"""

import pytest

from fourb_hrm.profiler.flop_profiler import FLOPProfiler
from fourb_hrm.profiler.memory_profiler import KVCacheProfiler
from fourb_hrm.profiler.latency_simulator import LatencySimulator


class TestFLOPProfiler:
    def test_monolithic_profile(self):
        profiler = FLOPProfiler()
        result = profiler.profile_monolithic(70_000_000_000, 4096)
        expected = 4096 * 2 * 70_000_000_000
        assert result.total_flops == expected

    def test_fourb_profile(self):
        profiler = FLOPProfiler()
        result = profiler.profile_fourb(4096, draft_length=8, acceptance_rate=0.8)
        # 4B should use fewer FLOPs than monolithic
        mono = profiler.profile_monolithic(70_000_000_000, 4096)
        assert result.total_flops < mono.total_flops

    def test_flop_reduction_claim(self):
        """Verify the physics-compliant compute reduction claim."""
        profiler = FLOPProfiler()
        result = profiler.compare(
            sequence_length=4096,
            monolithic_params=70_000_000_000,
            draft_length=8,
            acceptance_rate=0.8,
            strategic_intervention_rate=0.1,
        )
        # Should achieve >5x reduction with corrected speculative FLOP math
        assert result.flop_reduction_factor > 5.0, (
            f"Expected >5x reduction, got {result.flop_reduction_factor:.1f}x"
        )
        assert result.compute_savings_percent > 80.0

    def test_sweep(self):
        profiler = FLOPProfiler()
        results = profiler.sweep_sequence_lengths([1024, 4096, 16384])
        assert len(results) == 3
        # Reduction should generally increase with sequence length
        for r in results:
            assert r.flop_reduction_factor > 1.0


class TestKVCacheProfiler:
    def test_monolithic_profile(self):
        profiler = KVCacheProfiler()
        result = profiler.profile("test", 1000, 4096, 32, 32)
        assert result.kv_cache_bytes > 0
        assert result.attention_matrix_ops > 0

    def test_50x_memory_reduction_claim(self):
        """Verify the 50x+ KV-cache reduction claim for 100K tokens."""
        profiler = KVCacheProfiler()
        comparison = profiler.compare_monolithic_vs_fourb(100_000)
        assert comparison["kv_cache_reduction_factor"] > 50.0, (
            f"Expected >50x reduction, got {comparison['kv_cache_reduction_factor']:.1f}x"
        )

    def test_scaling(self):
        profiler = KVCacheProfiler()
        small = profiler.compare_monolithic_vs_fourb(1000)
        large = profiler.compare_monolithic_vs_fourb(100_000)
        # Advantage should grow with context length
        assert large["kv_cache_reduction_factor"] > small["kv_cache_reduction_factor"]


class TestLatencySimulator:
    def test_monolithic_latency(self):
        sim = LatencySimulator()
        result = sim.simulate_monolithic(70_000_000_000, 100)
        assert result.total_latency_ms > 0
        assert result.tokens_per_second > 0

    def test_fourb_faster_than_monolithic(self):
        """4B-HRM with capable edge hardware should outperform cloud monolithic."""
        # Modern edge GPU (e.g., Jetson Orin / Apple M-series)
        sim = LatencySimulator(
            edge_tflops=100.0,   # Modern edge accelerator
            edge_memory_bw=200.0,  # Capable edge memory
        )
        comparison = sim.compare(100_000)
        assert comparison["latency_speedup"] > 1.0

    def test_ttft_improvement(self):
        """4B-HRM should have much faster time-to-first-token (edge inference)."""
        sim = LatencySimulator()
        comparison = sim.compare(4096)
        assert comparison["ttft_improvement"] > 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
