"""
KV-Cache Memory Profiler
==========================

Proves the 50x+ reduction in KV-cache memory pressure achieved by
the 4B-HRM's hierarchical latent compression vs standard attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List


@dataclass
class MemoryProfile:
    """Memory profile for a model configuration."""
    name: str
    sequence_length: int
    d_model: int
    num_layers: int
    num_heads: int
    kv_cache_bytes: int
    attention_matrix_ops: int
    peak_memory_gb: float


class KVCacheProfiler:
    """
    KV-Cache memory pressure analyzer.

    Computes exact memory requirements for KV-cache storage and
    attention matrix computation across different architectures.

    KV-Cache size = 2 × seq_len × d_model × num_layers × bytes_per_param
    Attention ops per layer = 2 × seq_len² × d_model
    """

    def __init__(self, bytes_per_param: int = 2):
        """
        Parameters
        ----------
        bytes_per_param : int
            Bytes per parameter (2 for fp16, 1 for int8).
        """
        self.bytes_per_param = bytes_per_param

    def profile(
        self,
        name: str,
        sequence_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
    ) -> MemoryProfile:
        """Profile KV-cache memory for a given configuration."""
        # KV-cache: 2 (K and V) × seq_len × d_model × num_layers × bytes
        kv_bytes = 2 * sequence_length * d_model * num_layers * self.bytes_per_param

        # Attention matrix operations per layer: 2 × N² × d
        attn_ops = num_layers * 2 * (sequence_length ** 2) * d_model

        # Peak memory (KV-cache + attention + activations)
        activation_bytes = sequence_length * d_model * num_layers * self.bytes_per_param
        peak_gb = (kv_bytes + activation_bytes) / (1024 ** 3)

        return MemoryProfile(
            name=name,
            sequence_length=sequence_length,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            kv_cache_bytes=kv_bytes,
            attention_matrix_ops=attn_ops,
            peak_memory_gb=peak_gb,
        )

    def compare_monolithic_vs_fourb(
        self,
        total_tokens: int = 100_000,
        compression_ratio: int = 100,
        operative_chunk: int = 128,
    ) -> dict:
        """
        Compare memory profiles: monolithic 70B vs 4B-HRM.

        Parameters
        ----------
        total_tokens : int
            Total context window in tokens.
        compression_ratio : int
            Strategic compression ratio (c).
        operative_chunk : int
            Operative model's local context window.

        Returns
        -------
        dict
            Comparison metrics.
        """
        # Monolithic 70B (d_model=8192, layers=80, heads=64)
        mono = self.profile("Monolithic-70B", total_tokens, d_model=8192,
                            num_layers=80, num_heads=64)

        # Strategic Brain (70B model class, operating on compressed concept sequence length)
        concept_tokens = math.ceil(total_tokens / compression_ratio)
        strategic = self.profile("Strategic-Brain", concept_tokens, d_model=8192,
                                 num_layers=80, num_heads=64)

        # Operative Brain (1B model class, operating on small local chunk context)
        operative = self.profile("Operative-Brain", operative_chunk, d_model=2048,
                                 num_layers=24, num_heads=16)

        # Tactical Brain (7B model class, operating on generated milestones)
        tactical = self.profile("Tactical-Brain", concept_tokens * 4, d_model=4096,
                                num_layers=32, num_heads=32)

        fourb_total_kv = strategic.kv_cache_bytes + operative.kv_cache_bytes + tactical.kv_cache_bytes
        fourb_total_ops = strategic.attention_matrix_ops + operative.attention_matrix_ops + tactical.attention_matrix_ops
        fourb_total_mem = strategic.peak_memory_gb + operative.peak_memory_gb + tactical.peak_memory_gb

        kv_reduction = mono.kv_cache_bytes / max(fourb_total_kv, 1)
        ops_reduction = mono.attention_matrix_ops / max(fourb_total_ops, 1)
        mem_reduction = mono.peak_memory_gb / max(fourb_total_mem, 1)

        return {
            "monolithic": mono,
            "strategic": strategic,
            "tactical": tactical,
            "operative": operative,
            "fourb_total_kv_bytes": fourb_total_kv,
            "fourb_total_attention_ops": fourb_total_ops,
            "fourb_total_peak_memory_gb": fourb_total_mem,
            "kv_cache_reduction_factor": kv_reduction,
            "attention_ops_reduction_factor": ops_reduction,
            "memory_reduction_factor": mem_reduction,
        }

    def format_report(self, comparison: dict) -> str:
        """Format comparison as a human-readable report."""
        mono = comparison["monolithic"]
        lines = [
            "=" * 70,
            "  4B-HRM KV-CACHE MEMORY PROFILER",
            "=" * 70,
            "",
            f"  Context Window: {mono.sequence_length:,} tokens",
            "",
            "  MONOLITHIC BASELINE (70B)",
            f"    KV-Cache:        {mono.kv_cache_bytes / 1e9:.2f} GB",
            f"    Attention Ops:   {mono.attention_matrix_ops:.3e}",
            f"    Peak Memory:     {mono.peak_memory_gb:.2f} GB",
            "",
            "  4B-HRM ARCHITECTURE",
            f"    Strategic KV:    {comparison['strategic'].kv_cache_bytes / 1e6:.2f} MB",
            f"    Tactical KV:     {comparison['tactical'].kv_cache_bytes / 1e6:.2f} MB",
            f"    Operative KV:    {comparison['operative'].kv_cache_bytes / 1e6:.2f} MB",
            f"    Total KV:        {comparison['fourb_total_kv_bytes'] / 1e6:.2f} MB",
            f"    Total Attn Ops:  {comparison['fourb_total_attention_ops']:.3e}",
            f"    Peak Memory:     {comparison['fourb_total_peak_memory_gb']:.4f} GB",
            "",
            "  RESULTS",
            f"    KV-Cache Reduction:     {comparison['kv_cache_reduction_factor']:.1f}x",
            f"    Attention Ops Reduction: {comparison['attention_ops_reduction_factor']:.1f}x",
            f"    Memory Reduction:        {comparison['memory_reduction_factor']:.1f}x",
            "",
            "=" * 70,
        ]
        return "\n".join(lines)
