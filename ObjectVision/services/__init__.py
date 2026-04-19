"""
services — Edge-Cloud Cooperative Inference
============================================
Implements a two-tier deployment model:

  LightweightEdgeProcessor  — ONNX Runtime inference on constrained hardware
  CloudRefinementLayer      — Full-precision server-side re-detection
"""

from ObjectVision.services.edge_processor import LightweightEdgeProcessor
from ObjectVision.services.cloud_refiner import CloudRefinementLayer

__all__ = ["LightweightEdgeProcessor", "CloudRefinementLayer"]
