#!/usr/bin/env python3
"""
4B-HRM Quick Start Example
============================

Demonstrates the core 4B-HRM architecture in a minimal working example:
1. Instantiate all four brains
2. Run a forward pass through the full hierarchy
3. Observe entropy monitoring and KNOWLEDGE_REQ triggers
4. Run the compute profiler to verify efficiency claims

No GPU required — runs on CPU for demonstration purposes.
"""

import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fourb_hrm.models.fourb_system import FourBHRMSystem
from fourb_hrm.profiler.flop_profiler import FLOPProfiler
from fourb_hrm.profiler.memory_profiler import KVCacheProfiler


def main():
    print("=" * 60)
    print("  4B-HRM Architecture — Quick Start Demo")
    print("=" * 60)

    # ─── 1. Instantiate the full 4B-HRM system ───
    print("\n[1] Creating 4B-HRM system (scaled-down for demo)...")
    system = FourBHRMSystem(
        vocab_size=1000,
        d_operative=64,
        d_tactical=128,
        d_strategic=32,
        d_input=128,
        compression_ratio=10,
        entropy_threshold=0.7,
    )

    params = system.count_parameters()
    print(f"    Strategic Brain:  {params['strategic']:>10,} params")
    print(f"    Tactical Brain:   {params['tactical']:>10,} params")
    print(f"    Operative Brain:  {params['operative']:>10,} params")
    print(f"    Fallback Layer:   {params['fallback']:>10,} params")
    print(f"    Total System:     {params['total']:>10,} params")

    # ─── 2. Forward pass ───
    print("\n[2] Running forward pass...")
    input_ids = torch.randint(0, 1000, (1, 20))
    raw_context = torch.randn(1, 100, 128)

    output = system(input_ids, raw_context=raw_context)

    print(f"    Output logits shape:     {output.logits.shape}")
    print(f"    Concept vectors shape:   {output.concept_vectors.shape}")
    print(f"    Milestone vectors shape: {output.milestone_vectors.shape}")
    print(f"    Trajectory pred shape:   {output.trajectory_prediction.shape}")
    print(f"    Mean entropy:            {output.entropy_state.mean_entropy:.4f}")
    print(f"    KNOWLEDGE_REQ triggered: {output.knowledge_req_triggered}")
    print(f"    Entropy trigger rate:    {output.entropy_state.trigger_rate:.1%}")

    # ─── 3. Compute profiler ───
    print("\n[3] Running FLOP profiler (4096 tokens)...")
    profiler = FLOPProfiler()
    result = profiler.compare(4096)
    print(f"    Monolithic 70B FLOPs:  {result.monolithic.total_flops:.3e}")
    print(f"    4B-HRM FLOPs:          {result.fourb.total_flops:.3e}")
    print(f"    Compute reduction:     {result.flop_reduction_factor:.1f}x")
    print(f"    Savings:               {result.compute_savings_percent:.1f}%")

    # ─── 4. Memory profiler ───
    print("\n[4] Running KV-cache profiler (100K tokens)...")
    mem_profiler = KVCacheProfiler()
    comparison = mem_profiler.compare_monolithic_vs_fourb(100_000)
    print(f"    Monolithic KV-cache:   {comparison['monolithic'].kv_cache_bytes/1e9:.2f} GB")
    print(f"    4B-HRM KV-cache:       {comparison['fourb_total_kv_bytes']/1e6:.2f} MB")
    print(f"    Memory reduction:      {comparison['kv_cache_reduction_factor']:.1f}x")

    print("\n" + "=" * 60)
    print("  ✅ All demonstrations complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
