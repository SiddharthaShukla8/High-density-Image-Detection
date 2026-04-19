"""
core — Score Suppression & Overlap Computation
===============================================
Contains the fundamental NMS variants (Gaussian, Linear, Hard)
and vectorised IoU routines used across all pipeline stages.
"""

from ObjectVision.core.suppression import adaptive_suppression, suppression_numpy_adapter
from ObjectVision.core.overlap import pairwise_overlap_score

__all__ = [
    "adaptive_suppression",
    "suppression_numpy_adapter",
    "pairwise_overlap_score",
]
