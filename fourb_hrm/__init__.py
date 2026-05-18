"""
4B-HRM: Four-Brain Hierarchical Representation Model Architecture
=================================================================

A hierarchical multi-brain architecture that physically decouples AI cognition
into heterogeneous latent topologies operating at different abstraction levels:

    Strategic Brain  → Concept Space  (cloud, deep reasoning)
    Tactical Brain   → Problem Space  (cloud/edge, planning)
    Operative Brain  → Token Space    (edge, fast execution)
    Fallback Layer   → Rule Space     (local, constitutional bounds)

The key innovation is **Bidirectional Speculative Decoding with Entropy-Gated
Knowledge Requests**: the Operative model monitors its own predictive entropy
and, when uncertainty exceeds a threshold, emits a <KNOWLEDGE_REQ> token that
pulls corrective Concept Vectors downward from upper layers.

Reference: https://github.com/4qdrai/4B-HRM-Architecture
"""

__version__ = "0.1.0"
__author__ = "4B-HRM Research Team"

from fourb_hrm.models.fourb_system import FourBHRMSystem  # noqa: F401
