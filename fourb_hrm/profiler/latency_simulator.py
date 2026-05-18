"""
Latency Simulator
==================

End-to-end latency simulation comparing monolithic sequential inference
vs 4B-HRM's pipelined hierarchical execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class LatencyResult:
    """Latency simulation result."""
    name: str
    total_tokens: int
    total_latency_ms: float
    tokens_per_second: float
    time_to_first_token_ms: float


class LatencySimulator:
    """
    Simulates end-to-end inference latency.

    Models hardware-specific characteristics:
    - Memory bandwidth (GB/s)
    - Compute throughput (TFLOPS)
    - Network latency (for cloud-edge communication)

    Parameters
    ----------
    edge_tflops : float
        Edge device compute (e.g., 20 TFLOPS for mobile GPU).
    cloud_tflops : float
        Cloud compute (e.g., 1000 TFLOPS for H100).
    edge_memory_bw : float
        Edge memory bandwidth in GB/s.
    cloud_memory_bw : float
        Cloud memory bandwidth in GB/s.
    network_latency_ms : float
        Round-trip network latency in milliseconds.
    """

    def __init__(
        self,
        edge_tflops: float = 20.0,
        cloud_tflops: float = 1000.0,
        edge_memory_bw: float = 50.0,
        cloud_memory_bw: float = 3350.0,
        network_latency_ms: float = 20.0,
    ):
        self.edge_tflops = edge_tflops
        self.cloud_tflops = cloud_tflops
        self.edge_memory_bw = edge_memory_bw
        self.cloud_memory_bw = cloud_memory_bw
        self.network_latency_ms = network_latency_ms

    def _compute_token_latency_ms(
        self, model_params: int, tflops: float, memory_bw: float,
    ) -> float:
        """
        Compute per-token latency considering both compute and memory bounds.

        For autoregressive inference, the bottleneck is typically memory bandwidth
        (reading all model weights per token).
        """
        # Compute bound: 2 × params / tflops
        compute_time_s = (2 * model_params) / (tflops * 1e12)

        # Memory bound: params × bytes_per_param / bandwidth
        memory_time_s = (model_params * 2) / (memory_bw * 1e9)

        # Take the max (bottleneck)
        latency_s = max(compute_time_s, memory_time_s)
        return latency_s * 1000  # Convert to ms

    def simulate_monolithic(
        self, model_params: int, total_tokens: int,
    ) -> LatencyResult:
        """Simulate monolithic inference latency."""
        # Assume cloud deployment for 70B
        token_latency = self._compute_token_latency_ms(
            model_params, self.cloud_tflops, self.cloud_memory_bw,
        )
        total_latency = total_tokens * token_latency
        tps = total_tokens / (total_latency / 1000) if total_latency > 0 else 0

        return LatencyResult(
            name=f"Monolithic-{model_params/1e9:.0f}B",
            total_tokens=total_tokens,
            total_latency_ms=total_latency,
            tokens_per_second=tps,
            time_to_first_token_ms=token_latency,
        )

    def simulate_fourb(
        self,
        total_tokens: int,
        operative_params: int = 1_000_000_000,
        tactical_params: int = 7_000_000_000,
        strategic_params: int = 70_000_000_000,
        draft_length: int = 8,
        acceptance_rate: float = 0.8,
        strategic_interval: int = 10,
    ) -> LatencyResult:
        """
        Simulate 4B-HRM inference latency.

        Key insight: Operative runs on edge (fast, local), while Tactical
        verification happens in parallel (doesn't add latency). Strategic
        intervenes asynchronously.
        """
        # Operative token latency (edge)
        op_token_lat = self._compute_token_latency_ms(
            operative_params, self.edge_tflops, self.edge_memory_bw,
        )

        # Tactical verification latency (cloud, but parallel with next draft)
        tac_lat = self._compute_token_latency_ms(
            tactical_params, self.cloud_tflops, self.cloud_memory_bw,
        )

        # Strategic intervention latency (cloud + network RTT)
        strat_lat = self._compute_token_latency_ms(
            strategic_params, self.cloud_tflops, self.cloud_memory_bw,
        )

        # Per-step latency
        tokens_per_step = max(1, int(draft_length * acceptance_rate))
        num_steps = total_tokens // tokens_per_step + 1

        # Operative drafting time (sequential within step)
        draft_latency = draft_length * op_token_lat

        # Tactical runs in parallel → overlapped with next draft
        # Only adds latency if slower than next draft
        tac_overhead = max(0, tac_lat - draft_latency)

        # Strategic interventions
        num_strategic = num_steps // strategic_interval
        strategic_total = num_strategic * (strat_lat + self.network_latency_ms)

        total_latency = num_steps * (draft_latency + tac_overhead) + strategic_total
        tps = total_tokens / (total_latency / 1000) if total_latency > 0 else 0

        return LatencyResult(
            name="4B-HRM",
            total_tokens=total_tokens,
            total_latency_ms=total_latency,
            tokens_per_second=tps,
            time_to_first_token_ms=op_token_lat,
        )

    def compare(
        self, total_tokens: int, monolithic_params: int = 70_000_000_000,
    ) -> dict:
        """Full comparison with speedup calculation."""
        mono = self.simulate_monolithic(monolithic_params, total_tokens)
        fourb = self.simulate_fourb(total_tokens)

        speedup = mono.total_latency_ms / max(fourb.total_latency_ms, 0.001)
        ttft_improvement = mono.time_to_first_token_ms / max(fourb.time_to_first_token_ms, 0.001)

        return {
            "monolithic": mono,
            "fourb": fourb,
            "latency_speedup": speedup,
            "ttft_improvement": ttft_improvement,
            "throughput_improvement": fourb.tokens_per_second / max(mono.tokens_per_second, 0.001),
        }

    def format_report(self, comparison: dict) -> str:
        """Format comparison as a human-readable report."""
        mono = comparison["monolithic"]
        fourb = comparison["fourb"]
        lines = [
            "=" * 70,
            "  4B-HRM LATENCY SIMULATOR",
            "=" * 70,
            "",
            f"  Total Tokens: {mono.total_tokens:,}",
            "",
            f"  MONOLITHIC ({mono.name})",
            f"    Total Latency:       {mono.total_latency_ms/1000:.2f}s",
            f"    Throughput:           {mono.tokens_per_second:.1f} tok/s",
            f"    Time-to-First-Token:  {mono.time_to_first_token_ms:.2f}ms",
            "",
            f"  4B-HRM",
            f"    Total Latency:       {fourb.total_latency_ms/1000:.2f}s",
            f"    Throughput:           {fourb.tokens_per_second:.1f} tok/s",
            f"    Time-to-First-Token:  {fourb.time_to_first_token_ms:.2f}ms",
            "",
            "  RESULTS",
            f"    Latency Speedup:      {comparison['latency_speedup']:.1f}x",
            f"    TTFT Improvement:     {comparison['ttft_improvement']:.1f}x",
            f"    Throughput Gain:      {comparison['throughput_improvement']:.1f}x",
            "",
            "=" * 70,
        ]
        return "\n".join(lines)
