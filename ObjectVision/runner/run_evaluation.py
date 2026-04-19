"""
run_evaluation.py — Benchmark Trained Model with All NMS Variants
==================================================================
Loads the fine-tuned Faster R-CNN checkpoint and evaluates it on
the first 100 synthetic test images using three suppression strategies:
  hard          — standard NMS (baseline)
  soft_linear   — linear decay Soft-NMS
  soft_gaussian — Gaussian decay Soft-NMS (proposed method)

Prints a results table: Precision, Recall, F1, Count MAE, Detections.

Usage
-----
  python -m ObjectVision.runner.run_evaluation
"""

import json
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

from ObjectVision.core.suppression import adaptive_suppression


# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
_PKG_ROOT = Path(__file__).resolve().parent.parent.parent
_SYNTHETIC_DATA_ROOT = _PKG_ROOT / "data" / "synthetic"
_CHECKPOINT_PATH = _PKG_ROOT / "ObjectVision" / "models_store" / "fasterrcnn_trained.pth"


# ===========================================================================
# Model builder (mirrors run_training.py build_detection_model)
# ===========================================================================


def _rebuild_model(num_classes: int = 2) -> torch.nn.Module:
    """Re-instantiate the detection model without pretrained COCO weights."""
    base = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    feat_dim = base.roi_heads.box_predictor.cls_score.in_features
    base.roi_heads.box_predictor = FastRCNNPredictor(feat_dim, num_classes)
    return base


# ===========================================================================
# Greedy prediction–GT matching
# ===========================================================================


def _greedy_match(
    pred_boxes: list,
    gt_boxes: list,
    iou_floor: float = 0.5,
):
    """
    Greedily assign predictions to ground truths by best IoU.

    Returns (true_positives, false_positives, false_negatives).
    """
    matched_gt_indices: set = set()
    true_pos = 0
    false_pos = 0

    for p_box in pred_boxes:
        best_iou_val = 0.0
        best_gt_idx = -1
        for gt_idx, g_box in enumerate(gt_boxes):
            if gt_idx in matched_gt_indices:
                continue
            iou = _single_box_iou(p_box, g_box)
            if iou > best_iou_val:
                best_iou_val = iou
                best_gt_idx = gt_idx

        if best_iou_val >= iou_floor:
            true_pos += 1
            matched_gt_indices.add(best_gt_idx)
        else:
            false_pos += 1

    false_neg = len(gt_boxes) - len(matched_gt_indices)
    return true_pos, false_pos, false_neg


def _single_box_iou(box_a, box_b) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


# ===========================================================================
# Evaluation pipeline
# ===========================================================================


def run_evaluation_pipeline() -> None:
    """
    Evaluate the fine-tuned model on synthetic test images.

    Applies three suppression strategies to the same set of raw
    region proposals and prints a comparative results table.
    """
    print("=" * 60)
    print("  EVALUATION — Faster R-CNN + Adaptive Suppression")
    print("=" * 60)

    # Load COCO annotations
    annotation_file = _SYNTHETIC_DATA_ROOT / "annotations.json"
    with open(annotation_file) as fp:
        coco_data = json.load(fp)

    # Build lookup structures
    image_id_to_filename = {
        img["id"]: img["file_name"] for img in coco_data["images"]
    }
    gt_annotations_by_id: dict = {}
    for ann in coco_data["annotations"]:
        gt_annotations_by_id.setdefault(ann["image_id"], []).append(ann)

    # Use first 100 images as test set
    test_image_list = [
        (img["file_name"], img["id"])
        for img in coco_data["images"]
    ][:100]

    # Load model
    detection_model = _rebuild_model()
    detection_model.load_state_dict(
        torch.load(_CHECKPOINT_PATH, map_location="cpu")
    )
    detection_model.eval()
    print(f"[evaluation] Loaded checkpoint from {_CHECKPOINT_PATH}\n")

    # Suppression strategy configuration
    strategy_names = ["hard", "soft_linear", "soft_gaussian"]
    internal_strategy_keys = {
        "hard": "hard",
        "soft_linear": "linear",
        "soft_gaussian": "gaussian",
    }

    # Per-strategy accumulators
    accumulators = {
        name: {"tp": 0, "fp": 0, "fn": 0, "count_errors": []}
        for name in strategy_names
    }

    for image_filename, image_id in test_image_list:
        image_path = _SYNTHETIC_DATA_ROOT / "images" / image_filename
        if not image_path.exists():
            continue

        # Load and convert image
        pil_img = Image.open(image_path).convert("RGB")
        img_tensor = TF.to_tensor(pil_img)

        # Build ground-truth box list (COCO → xyxy)
        raw_gt = gt_annotations_by_id.get(image_id, [])
        gt_box_list = [
            [
                ann["bbox"][0],
                ann["bbox"][1],
                ann["bbox"][0] + ann["bbox"][2],
                ann["bbox"][1] + ann["bbox"][3],
            ]
            for ann in raw_gt
        ]

        # Run model with permissive NMS settings
        with torch.no_grad():
            detection_model.roi_heads.score_thresh = 0.01
            detection_model.roi_heads.nms_thresh = 0.99
            detection_model.roi_heads.detections_per_img = 500
            raw_output = detection_model([img_tensor])[0]

        proposal_boxes = raw_output["boxes"]
        proposal_scores = raw_output["scores"]

        # Evaluate each suppression strategy
        for strategy_name in strategy_names:
            internal_key = internal_strategy_keys[strategy_name]
            retained_indices, _ = adaptive_suppression(
                proposal_boxes,
                proposal_scores,
                gaussian_sigma=0.5,
                min_confidence=0.3,
                overlap_cutoff=0.5,
                strategy=internal_key,
            )
            surviving_boxes = proposal_boxes[retained_indices].tolist()
            tp, fp, fn = _greedy_match(surviving_boxes, gt_box_list)

            accumulators[strategy_name]["tp"] += tp
            accumulators[strategy_name]["fp"] += fp
            accumulators[strategy_name]["fn"] += fn
            accumulators[strategy_name]["count_errors"].append(
                abs(len(surviving_boxes) - len(gt_box_list))
            )

    # Print results table
    col_header = (
        f"\n{'Strategy':<18} {'Precision':>10} {'Recall':>10} "
        f"{'F1':>10} {'Count MAE':>12} {'Detections':>12}"
    )
    print(col_header)
    print("─" * 74)

    for strategy_name in strategy_names:
        acc = accumulators[strategy_name]
        tp_total = acc["tp"]
        fp_total = acc["fp"]
        fn_total = acc["fn"]

        precision = tp_total / (tp_total + fp_total + 1e-6)
        recall = tp_total / (tp_total + fn_total + 1e-6)
        f1_score = (
            2.0 * precision * recall / (precision + recall + 1e-6)
        )
        count_mae = float(np.mean(acc["count_errors"]))
        total_detections = tp_total + fp_total

        print(
            f"{strategy_name:<18} {precision:>10.3f} {recall:>10.3f} "
            f"{f1_score:>10.3f} {count_mae:>12.2f} {total_detections:>12}"
        )

    print("\nEvaluation complete.")


# ===========================================================================
# CLI
# ===========================================================================


if __name__ == "__main__":
    run_evaluation_pipeline()
