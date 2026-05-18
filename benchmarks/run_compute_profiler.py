#!/usr/bin/env python3
"""
4B-HRM Compute Profiler Benchmark
====================================

Runs the full algorithmic complexity analysis comparing monolithic
transformers against the 4B-HRM architecture. Generates publication-
quality results tables.

Usage:
    python benchmarks/run_compute_profiler.py
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fourb_hrm.profiler.flop_profiler import FLOPProfiler
from fourb_hrm.profiler.memory_profiler import KVCacheProfiler
from fourb_hrm.profiler.latency_simulator import LatencySimulator


def print_header(title: str):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}\n")


def run_flop_analysis():
    """Run FLOP comparison across multiple sequence lengths."""
    print_header("FLOP ANALYSIS: Monolithic vs 4B-HRM")

    profiler = FLOPProfiler(
        operative_params=1_000_000_000,   # 1B
        tactical_params=7_000_000_000,    # 7B
        strategic_params=70_000_000_000,  # 70B
    )

    # Standard claim: 4096 tokens
    print("--- Primary Claim (N=4096 tokens) ---\n")
    result = profiler.compare(
        sequence_length=4096,
        monolithic_params=70_000_000_000,
        draft_length=8,
        acceptance_rate=0.8,
        strategic_intervention_rate=0.1,
    )
    print(profiler.format_report(result))

    # Sweep across multiple sequence lengths
    print("\n--- Scaling Analysis ---\n")
    lengths = [1024, 4096, 16384, 65536, 100000]
    print(f"{'Seq Len':>10} | {'Mono FLOPs':>14} | {'4B FLOPs':>14} | {'Reduction':>10} | {'Savings':>8}")
    print("-" * 70)

    for n in lengths:
        r = profiler.compare(n)
        print(
            f"{n:>10,} | {r.monolithic.total_flops:>14.3e} | "
            f"{r.fourb.total_flops:>14.3e} | {r.flop_reduction_factor:>9.1f}x | "
            f"{r.compute_savings_percent:>7.1f}%"
        )

    # Sensitivity analysis: acceptance rate
    print("\n--- Acceptance Rate Sensitivity ---\n")
    print(f"{'Accept Rate':>12} | {'4B FLOPs':>14} | {'Reduction':>10} | {'Savings':>8}")
    print("-" * 55)

    for rate in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        r = profiler.compare(4096, acceptance_rate=rate)
        print(
            f"{rate:>11.0%} | {r.fourb.total_flops:>14.3e} | "
            f"{r.flop_reduction_factor:>9.1f}x | {r.compute_savings_percent:>7.1f}%"
        )


def run_memory_analysis():
    """Run KV-cache memory comparison."""
    print_header("KV-CACHE MEMORY ANALYSIS")

    profiler = KVCacheProfiler(bytes_per_param=2)

    # Long-horizon task: 100K tokens
    print("--- Long-Horizon Task (N=100,000 tokens) ---\n")
    comparison = profiler.compare_monolithic_vs_fourb(
        total_tokens=100_000,
        compression_ratio=100,
        operative_chunk=128,
    )
    print(profiler.format_report(comparison))

    # Sweep
    print("\n--- Context Length Scaling ---\n")
    print(f"{'Context':>10} | {'Mono KV (GB)':>13} | {'4B KV (MB)':>11} | {'Reduction':>10}")
    print("-" * 55)

    for n in [1024, 10_000, 100_000, 1_000_000]:
        c = profiler.compare_monolithic_vs_fourb(n)
        mono_gb = c["monolithic"].kv_cache_bytes / 1e9
        fourb_mb = c["fourb_total_kv_bytes"] / 1e6
        print(f"{n:>10,} | {mono_gb:>12.3f} | {fourb_mb:>10.2f} | {c['kv_cache_reduction_factor']:>9.1f}x")


def run_latency_analysis():
    """Run latency comparison."""
    print_header("LATENCY ANALYSIS")

    sim = LatencySimulator(
        edge_tflops=20.0,
        cloud_tflops=1000.0,
        edge_memory_bw=50.0,
        cloud_memory_bw=3350.0,
        network_latency_ms=20.0,
    )

    # Standard comparison
    print("--- Standard Comparison (N=4096 tokens) ---\n")
    comparison = sim.compare(4096)
    print(sim.format_report(comparison))

    # Long-horizon
    print("--- Long-Horizon (N=100,000 tokens) ---\n")
    comparison = sim.compare(100_000)
    print(sim.format_report(comparison))


def run_training_cost_analysis():
    """Estimate training compute requirements."""
    print_header("TRAINING COST ANALYSIS")

    # We train 8B active parameters (1B Operative + 7B Tactical) on 200B tokens
    active_params = 8_000_000_000
    training_tokens = 200_000_000_000

    # C ≈ 6 × N_params × D_tokens
    total_flops = 6 * active_params * training_tokens

    # H100 performance: 1979 TFLOPS (bf16)
    h100_tflops = 1979
    h100_flops_per_hour = h100_tflops * 1e12 * 3600

    # At 50% MFU
    mfu = 0.5
    effective_flops_per_hour = h100_flops_per_hour * mfu
    gpu_hours = total_flops / effective_flops_per_hour

    # Cost at ~€5/GPU-hour
    cost_per_gpu_hour = 5.0
    total_cost = gpu_hours * cost_per_gpu_hour

    print(f"  Active Parameters:      {active_params/1e9:.0f}B")
    print(f"  Training Tokens:        {training_tokens/1e9:.0f}B")
    print(f"  Total Training FLOPs:   {total_flops:.3e}")
    print(f"  H100 TFLOPS (bf16):     {h100_tflops}")
    print(f"  MFU:                    {mfu:.0%}")
    print(f"  Required GPU-Hours:     {gpu_hours:,.0f}")
    print(f"  Estimated Cost:         €{total_cost:,.0f}")
    print(f"  SPRIND Stage 1 Budget:  €3,000,000")
    print(f"  Compute % of Budget:    {total_cost/3_000_000*100:.1f}%")
    print()
    print(f"  → Training compute is <{total_cost/3_000_000*100:.0f}% of Stage 1 budget")
    print(f"  → Majority of funding for talent, data, and infrastructure")


def main():
    print("\n" + "=" * 70)
    print("  4B-HRM ARCHITECTURE — ALGORITHMIC COMPLEXITY EVIDENCE SUITE")
    print("=" * 70)

    run_flop_analysis()
    run_memory_analysis()
    run_latency_analysis()
    run_training_cost_analysis()

    print("\n" + "=" * 70)
    print("  ALL BENCHMARKS COMPLETE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
