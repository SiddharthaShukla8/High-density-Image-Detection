"""
primitives — Classical Computer-Vision Baselines
=================================================
Non-deep-learning detection methods for benchmarking:
  BlobContourLocator — adaptive threshold + morphology + watershed
  RegionGraphLocator — Felzenszwalb graph segmentation
  ShelfLayoutLocator — domain-specific retail priors
"""

from ObjectVision.primitives.contour_detector import BlobContourLocator
from ObjectVision.primitives.region_partitioner import RegionGraphLocator, ShelfLayoutLocator

__all__ = ["BlobContourLocator", "RegionGraphLocator", "ShelfLayoutLocator"]
