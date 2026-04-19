"""
analytics — Detection Quality Measurement
==========================================
Provides all evaluation metrics:
  - IoU computation (per-pair and matrix)
  - Hungarian-matching for precision/recall
  - Average Precision & mAP
  - Object-count MAE
  - FPS throughput benchmark
  - Full composite evaluation report
"""

from ObjectVision.analytics.quality_metrics import (
    box_overlap_ratio,
    pairwise_overlap_matrix,
    optimal_box_assignment,
    average_precision_at_iou,
    mean_average_precision,
    count_mean_absolute_error,
    frames_per_second,
    composite_evaluation,
)

__all__ = [
    "box_overlap_ratio",
    "pairwise_overlap_matrix",
    "optimal_box_assignment",
    "average_precision_at_iou",
    "mean_average_precision",
    "count_mean_absolute_error",
    "frames_per_second",
    "composite_evaluation",
]
