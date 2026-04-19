"""
overlap.py — Vectorised Intersection-over-Union Utilities
==========================================================
Provides efficient IoU computations between bounding boxes using
PyTorch tensor operations. All boxes are expected in [x1, y1, x2, y2].
"""

import torch


def pairwise_overlap_score(
    reference_box: torch.Tensor,
    candidate_boxes: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the IoU between one anchor box and a collection of candidate boxes.

    Clamps negative intersection widths/heights to zero before computing area,
    so partially off-screen or invalid boxes are handled gracefully.

    Parameters
    ----------
    reference_box : Tensor, shape (4,)
        Anchor box in [x1, y1, x2, y2] pixel format.
    candidate_boxes : Tensor, shape (K, 4)
        K candidate boxes in [x1, y1, x2, y2] format.

    Returns
    -------
    Tensor, shape (K,)
        IoU values in the range [0.0, 1.0] for each candidate.
    """
    # Intersection corners
    inter_x1 = torch.max(reference_box[0], candidate_boxes[:, 0])
    inter_y1 = torch.max(reference_box[1], candidate_boxes[:, 1])
    inter_x2 = torch.min(reference_box[2], candidate_boxes[:, 2])
    inter_y2 = torch.min(reference_box[3], candidate_boxes[:, 3])

    # Intersection area (clamp negatives to zero)
    intersection_area = (
        torch.clamp(inter_x2 - inter_x1, min=0.0)
        * torch.clamp(inter_y2 - inter_y1, min=0.0)
    )

    # Individual areas
    anchor_area = (reference_box[2] - reference_box[0]) * (
        reference_box[3] - reference_box[1]
    )
    candidate_areas = (candidate_boxes[:, 2] - candidate_boxes[:, 0]) * (
        candidate_boxes[:, 3] - candidate_boxes[:, 1]
    )

    # Union area (add small epsilon to prevent division by zero)
    union_area = anchor_area + candidate_areas - intersection_area
    iou_values = intersection_area / torch.clamp(union_area, min=1e-6)

    return iou_values
