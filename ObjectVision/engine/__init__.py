"""
engine — Region Proposal Inference Engine
==========================================
Provides the CrowdPerceptionModel class, which wraps pretrained
Faster R-CNN variants and replaces their built-in hard NMS with
the adaptive Soft-NMS, enabling accurate dense-scene detection.
"""

from ObjectVision.engine.perceiver import CrowdPerceptionModel, render_prediction_overlay

__all__ = ["CrowdPerceptionModel", "render_prediction_overlay"]
