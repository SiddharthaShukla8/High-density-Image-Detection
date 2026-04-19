"""
quality_metrics.py — Detection Evaluation Suite
================================================
Implements the complete metric pipeline for object detection benchmarking:

  box_overlap_ratio       — IoU between two single bounding boxes
  pairwise_overlap_matrix — All-pairs IoU matrix (M × N)
  optimal_box_assignment  — Hungarian matching → TP / FP / FN
  average_precision_at_iou— AP via 11-point PASCAL VOC interpolation
  mean_average_precision  — mAP@0.5 and mAP@0.5:0.95 (COCO style)
  count_mean_absolute_error—MAE of object counts across images
  frames_per_second       — Throughput benchmark for any detector
  composite_evaluation    — Single-call full evaluation report

CLI
---
  python -m ObjectVision.analytics.quality_metrics           # run tests
  python -m ObjectVision.analytics.quality_metrics --verbose # detailed
"""

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment


# ===========================================================================
# 1 — Per-pair IoU
# ===========================================================================


def box_overlap_ratio(
    box_alpha: Sequence[float],
    box_beta: Sequence[float],
) -> float:
    """
    Compute the Intersection-over-Union ratio between two axis-aligned boxes.

    Parameters
    ----------
    box_alpha, box_beta : sequence of 4 floats [x1, y1, x2, y2]
        Bounding boxes in pixel coordinates.

    Returns
    -------
    float
        IoU in [0.0, 1.0].  Returns 0.0 for zero-area or non-overlapping boxes.

    Examples
    --------
    >>> box_overlap_ratio([0, 0, 10, 10], [0, 0, 10, 10])
    1.0
    >>> box_overlap_ratio([0, 0, 10, 10], [20, 20, 30, 30])
    0.0
    >>> round(box_overlap_ratio([0, 0, 10, 10], [5, 5, 15, 15]), 6)
    0.142857
    """
    # Intersection
    ix1 = max(box_alpha[0], box_beta[0])
    iy1 = max(box_alpha[1], box_beta[1])
    ix2 = min(box_alpha[2], box_beta[2])
    iy2 = min(box_alpha[3], box_beta[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    # Individual areas (clamped to non-negative)
    area_alpha = max(0.0, box_alpha[2] - box_alpha[0]) * max(0.0, box_alpha[3] - box_alpha[1])
    area_beta = max(0.0, box_beta[2] - box_beta[0]) * max(0.0, box_beta[3] - box_beta[1])
    union = area_alpha + area_beta - intersection

    return float(intersection / union) if union > 0.0 else 0.0


# ===========================================================================
# 2 — Pairwise IoU matrix
# ===========================================================================


def pairwise_overlap_matrix(
    boxes_group_a: np.ndarray,
    boxes_group_b: np.ndarray,
) -> np.ndarray:
    """
    Compute a full pairwise IoU matrix between two sets of boxes.

    Parameters
    ----------
    boxes_group_a : np.ndarray, shape (M, 4)
    boxes_group_b : np.ndarray, shape (N, 4)

    Returns
    -------
    np.ndarray, shape (M, N)
        Entry [i, j] is IoU(boxes_group_a[i], boxes_group_b[j]).
    """
    num_a = len(boxes_group_a)
    num_b = len(boxes_group_b)
    overlap_grid = np.zeros((num_a, num_b), dtype=np.float64)

    for row_idx in range(num_a):
        for col_idx in range(num_b):
            overlap_grid[row_idx, col_idx] = box_overlap_ratio(
                boxes_group_a[row_idx], boxes_group_b[col_idx]
            )

    return overlap_grid


# ===========================================================================
# 3 — Optimal box assignment (Hungarian)
# ===========================================================================


def optimal_box_assignment(
    predicted_boxes: Union[List, np.ndarray],
    ground_truth_boxes: Union[List, np.ndarray],
    min_iou_for_match: float = 0.5,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """
    Find the cost-optimal one-to-one matching between predictions and GT.

    Uses the Hungarian algorithm to maximise total matched IoU.
    Matches below ``min_iou_for_match`` are not recorded as true positives.

    Parameters
    ----------
    predicted_boxes : array-like, shape (P, 4)
    ground_truth_boxes : array-like, shape (G, 4)
    min_iou_for_match : float
        Minimum IoU for a prediction–GT pair to count as a true positive.

    Returns
    -------
    matched_pairs : list of (pred_idx, gt_idx, iou)
        All pairs meeting the IoU threshold.
    unmatched_predictions : list of int
        False-positive prediction indices.
    unmatched_ground_truths : list of int
        False-negative ground-truth indices.
    """
    pred_array = (
        np.asarray(predicted_boxes, dtype=np.float64).reshape(-1, 4)
        if len(predicted_boxes)
        else np.empty((0, 4))
    )
    gt_array = (
        np.asarray(ground_truth_boxes, dtype=np.float64).reshape(-1, 4)
        if len(ground_truth_boxes)
        else np.empty((0, 4))
    )

    num_preds = len(pred_array)
    num_gts = len(gt_array)

    if num_preds == 0 and num_gts == 0:
        return [], [], []
    if num_preds == 0:
        return [], [], list(range(num_gts))
    if num_gts == 0:
        return [], list(range(num_preds)), []

    iou_grid = pairwise_overlap_matrix(pred_array, gt_array)
    row_assigns, col_assigns = linear_sum_assignment(-iou_grid)

    matched_pairs: list = []
    seen_preds: set = set()
    seen_gts: set = set()

    for row, col in zip(row_assigns, col_assigns):
        overlap = iou_grid[row, col]
        if overlap >= min_iou_for_match:
            matched_pairs.append((int(row), int(col), float(overlap)))
            seen_preds.add(row)
            seen_gts.add(col)

    unmatched_predictions = [i for i in range(num_preds) if i not in seen_preds]
    unmatched_ground_truths = [j for j in range(num_gts) if j not in seen_gts]

    return matched_pairs, unmatched_predictions, unmatched_ground_truths


# ===========================================================================
# 4 — Average Precision
# ===========================================================================


def average_precision_at_iou(
    predicted_boxes: Union[List, np.ndarray],
    predicted_scores: Union[List, np.ndarray],
    ground_truth_boxes: Union[List, np.ndarray],
    iou_threshold: float = 0.5,
) -> float:
    """
    Compute Average Precision using 11-point PASCAL VOC interpolation.

    Sorts predictions by descending confidence, greedily matches to GT
    boxes via IoU, and computes the area under the precision–recall curve
    at 11 equally-spaced recall points.

    Parameters
    ----------
    predicted_boxes : array-like, shape (P, 4)
    predicted_scores : array-like, shape (P,)
    ground_truth_boxes : array-like, shape (G, 4)
    iou_threshold : float
        Match threshold for a true positive.

    Returns
    -------
    float
        AP in [0.0, 1.0].
    """
    pred_boxes = (
        np.asarray(predicted_boxes, dtype=np.float64).reshape(-1, 4)
        if len(predicted_boxes) else np.empty((0, 4))
    )
    pred_scores = (
        np.asarray(predicted_scores, dtype=np.float64).ravel()
        if len(predicted_scores) else np.empty(0)
    )
    gt_boxes = (
        np.asarray(ground_truth_boxes, dtype=np.float64).reshape(-1, 4)
        if len(ground_truth_boxes) else np.empty((0, 4))
    )

    num_gt = len(gt_boxes)
    num_pred = len(pred_boxes)

    if num_gt == 0:
        return 1.0 if num_pred == 0 else 0.0
    if num_pred == 0:
        return 0.0

    # Sort by confidence descending
    rank_order = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[rank_order]

    iou_grid = pairwise_overlap_matrix(pred_boxes, gt_boxes)

    gt_consumed = np.zeros(num_gt, dtype=bool)
    true_positive_flags = np.zeros(num_pred, dtype=np.float64)
    false_positive_flags = np.zeros(num_pred, dtype=np.float64)

    for pred_idx in range(num_pred):
        overlaps = iou_grid[pred_idx]
        best_gt_idx = int(np.argmax(overlaps))
        best_iou = overlaps[best_gt_idx]

        if best_iou >= iou_threshold and not gt_consumed[best_gt_idx]:
            true_positive_flags[pred_idx] = 1.0
            gt_consumed[best_gt_idx] = True
        else:
            false_positive_flags[pred_idx] = 1.0

    cumulative_tp = np.cumsum(true_positive_flags)
    cumulative_fp = np.cumsum(false_positive_flags)

    recall_curve = cumulative_tp / num_gt
    precision_curve = cumulative_tp / (cumulative_tp + cumulative_fp)

    # 11-point interpolation
    ap = 0.0
    for recall_level in np.linspace(0.0, 1.0, 11):
        precision_at_level = precision_curve[recall_curve >= recall_level]
        ap += precision_at_level.max() if len(precision_at_level) > 0 else 0.0

    return float(ap / 11.0)


# ===========================================================================
# 5 — Mean Average Precision
# ===========================================================================


def mean_average_precision(
    all_predictions: List[Dict[str, Any]],
    all_ground_truths: List[Dict[str, Any]],
    iou_thresholds: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Compute mAP over a list of images at one or more IoU thresholds.

    Also always computes mAP@0.5:0.95 (COCO protocol).

    Parameters
    ----------
    all_predictions : list of dict
        Each dict: {\"boxes\": [[x1,y1,x2,y2], …], \"scores\": [s1, …]}
    all_ground_truths : list of dict
        Each dict: {\"boxes\": [[x1,y1,x2,y2], …]}
    iou_thresholds : list of float, optional
        Evaluation thresholds.  Defaults to [0.5].

    Returns
    -------
    dict
        Keys: 'mAP@0.5', 'mAP@0.5:0.95', 'AP@<t>' for each threshold.
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5]

    coco_threshold_range = np.arange(0.5, 1.0, 0.05)

    assert len(all_predictions) == len(all_ground_truths), (
        f"Prediction/GT count mismatch: "
        f"{len(all_predictions)} vs {len(all_ground_truths)}"
    )

    metric_results: Dict[str, float] = {}

    def _compute_ap_over_images(threshold: float) -> float:
        per_image_aps = [
            average_precision_at_iou(
                pred.get("boxes", []),
                pred.get("scores", []),
                gt.get("boxes", []),
                iou_threshold=threshold,
            )
            for pred, gt in zip(all_predictions, all_ground_truths)
        ]
        return float(np.mean(per_image_aps)) if per_image_aps else 0.0

    # Compute AP at each requested threshold
    for thresh in iou_thresholds:
        key = f"AP@{thresh:.2f}"
        metric_results[key] = _compute_ap_over_images(thresh)

    # mAP@0.5
    if any(abs(t - 0.5) < 1e-6 for t in iou_thresholds):
        metric_results["mAP@0.5"] = metric_results.get("AP@0.50", 0.0)
    else:
        metric_results["mAP@0.5"] = _compute_ap_over_images(0.5)

    # mAP@0.5:0.95 (COCO)
    coco_ap_values = []
    for thresh in coco_threshold_range:
        coco_key = f"AP@{thresh:.2f}"
        if coco_key not in metric_results:
            metric_results[coco_key] = _compute_ap_over_images(thresh)
        coco_ap_values.append(metric_results[coco_key])

    metric_results["mAP@0.5:0.95"] = float(np.mean(coco_ap_values))

    return metric_results


# ===========================================================================
# 6 — Count MAE
# ===========================================================================


def count_mean_absolute_error(
    predicted_counts: Union[List[int], np.ndarray],
    actual_counts: Union[List[int], np.ndarray],
) -> float:
    """
    Mean Absolute Error between predicted and actual object counts.

    Parameters
    ----------
    predicted_counts, actual_counts : array-like of int
        Per-image counts.

    Returns
    -------
    float
        Average absolute count error across all images.

    Examples
    --------
    >>> count_mean_absolute_error([5, 10, 3], [5, 10, 3])
    0.0
    >>> count_mean_absolute_error([5, 10, 3], [4, 11, 2])
    1.0
    """
    pred_arr = np.asarray(predicted_counts, dtype=np.float64)
    true_arr = np.asarray(actual_counts, dtype=np.float64)
    assert len(pred_arr) == len(true_arr), (
        f"Length mismatch: {len(pred_arr)} predictions vs {len(true_arr)} ground truths"
    )
    return float(np.mean(np.abs(pred_arr - true_arr)))


# ===========================================================================
# 7 — Throughput benchmark
# ===========================================================================


def frames_per_second(
    detector_object: Any,
    sample_frames: List[Any],
    device_label: str = "cpu",
    warmup_iterations: int = 3,
    timed_iterations: int = 10,
    inference_method: Optional[str] = "infer",
) -> float:
    """
    Measure inference speed in frames per second.

    Parameters
    ----------
    detector_object : any object
        Must have a method named ``inference_method``, or be directly callable.
    sample_frames : list
        Input frames to run through the detector.
    device_label : str
        Device label for display purposes.
    warmup_iterations : int
        Number of un-timed runs to warm up caches and JIT.
    timed_iterations : int
        Number of runs included in the timing average.
    inference_method : str, optional
        Name of the method to call on ``detector_object``.

    Returns
    -------
    float
        Average FPS across all timed frames.
    """
    run_fn = getattr(detector_object, inference_method, None)
    if run_fn is None:
        run_fn = detector_object  # assume callable

    if not sample_frames:
        return 0.0

    # Warmup
    for _ in range(warmup_iterations):
        for frame in sample_frames[:1]:
            run_fn(frame)

    # Timed loop
    total_frame_count = 0
    start_clock = time.perf_counter()
    for _ in range(timed_iterations):
        for frame in sample_frames:
            run_fn(frame)
            total_frame_count += 1
    stop_clock = time.perf_counter()

    elapsed = stop_clock - start_clock
    return round(total_frame_count / elapsed, 2) if elapsed > 0 else 0.0


# ===========================================================================
# 8 — Composite evaluation
# ===========================================================================


def composite_evaluation(
    all_predictions: List[Dict[str, Any]],
    all_ground_truths: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Run the full evaluation suite and return a comprehensive results dict.

    Aggregates per-image precision, recall, F1, mean IoU, and count errors,
    alongside dataset-level mAP and MAE statistics.

    Parameters
    ----------
    all_predictions : list of dict
        Each: {\"boxes\": [...], \"scores\": [...]}
    all_ground_truths : list of dict
        Each: {\"boxes\": [...]}

    Returns
    -------
    dict with keys:
        mAP@0.5, mAP@0.5:0.95,
        count_mae, count_error_std,
        avg_precision, avg_recall, avg_f1, avg_iou,
        total_images, total_gt_objects, total_pred_objects,
        per_image (list)
    """
    assert len(all_predictions) == len(all_ground_truths)
    total_images = len(all_predictions)

    # Dataset-level mAP
    map_report = mean_average_precision(
        all_predictions, all_ground_truths, iou_thresholds=[0.5]
    )

    # Per-image breakdown
    image_records = []
    predicted_counts_list: List[int] = []
    actual_counts_list: List[int] = []
    total_gt_objects = 0
    total_pred_objects = 0

    for img_idx, (pred_entry, gt_entry) in enumerate(
        zip(all_predictions, all_ground_truths)
    ):
        pred_boxes = pred_entry.get("boxes", [])
        gt_boxes = gt_entry.get("boxes", [])

        num_pred = len(pred_boxes)
        num_gt = len(gt_boxes)
        predicted_counts_list.append(num_pred)
        actual_counts_list.append(num_gt)
        total_gt_objects += num_gt
        total_pred_objects += num_pred

        matched, unmatched_pred, unmatched_gt = optimal_box_assignment(
            pred_boxes, gt_boxes, min_iou_for_match=0.5
        )
        true_pos = len(matched)
        false_pos = len(unmatched_pred)
        false_neg = len(unmatched_gt)

        if (true_pos + false_pos) > 0:
            precision = true_pos / (true_pos + false_pos)
        else:
            precision = 1.0 if num_gt == 0 else 0.0

        if (true_pos + false_neg) > 0:
            recall = true_pos / (true_pos + false_neg)
        else:
            recall = 1.0 if num_gt == 0 else 0.0

        f1_score = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        mean_iou = (
            float(np.mean([pair[2] for pair in matched])) if matched else 0.0
        )

        image_records.append({
            "index": img_idx,
            "num_gt": num_gt,
            "num_pred": num_pred,
            "count_error": abs(num_pred - num_gt),
            "tp": true_pos,
            "fp": false_pos,
            "fn": false_neg,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1_score, 4),
            "mean_iou": round(mean_iou, 4),
        })

    # Aggregate
    mae_value = count_mean_absolute_error(predicted_counts_list, actual_counts_list)
    count_error_array = np.abs(
        np.array(predicted_counts_list) - np.array(actual_counts_list)
    )

    avg_precision = float(np.mean([r["precision"] for r in image_records]))
    avg_recall = float(np.mean([r["recall"] for r in image_records]))
    avg_f1 = float(np.mean([r["f1"] for r in image_records]))
    avg_iou = float(np.mean([r["mean_iou"] for r in image_records]))

    return {
        "mAP@0.5": round(map_report["mAP@0.5"], 4),
        "mAP@0.5:0.95": round(map_report["mAP@0.5:0.95"], 4),
        "count_mae": round(mae_value, 4),
        "count_error_std": round(float(np.std(count_error_array)), 4),
        "avg_precision": round(avg_precision, 4),
        "avg_recall": round(avg_recall, 4),
        "avg_f1": round(avg_f1, 4),
        "avg_iou": round(avg_iou, 4),
        "total_images": total_images,
        "total_gt_objects": total_gt_objects,
        "total_pred_objects": total_pred_objects,
        "per_image": image_records,
    }


# ===========================================================================
# Self-test suite
# ===========================================================================


def _run_verification_suite(verbose: bool = False) -> bool:
    """Run embedded correctness tests for all metric functions."""
    divider = "=" * 60
    print(f"{divider}")
    print("  Quality Metrics — Verification Suite")
    print(divider)

    passed_count = 0
    failed_count = 0

    def _assert_close(label: str, computed: float, expected: float, tol: float = 0.01):
        nonlocal passed_count, failed_count
        within_range = abs(computed - expected) < tol
        status = "✓" if within_range else "✗"
        if verbose or not within_range:
            print(f"  {status} {label}: {computed:.4f} (wanted {expected:.4f})")
        if within_range:
            passed_count += 1
        else:
            failed_count += 1

    # 1. box_overlap_ratio
    print("\n[1] box_overlap_ratio")
    _assert_close("identical boxes", box_overlap_ratio([0,0,10,10], [0,0,10,10]), 1.0)
    _assert_close("no overlap", box_overlap_ratio([0,0,10,10], [20,20,30,30]), 0.0)
    _assert_close(
        "half-overlap",
        box_overlap_ratio([0,0,10,10], [5,5,15,15]),
        25.0 / (100 + 100 - 25),
    )
    _assert_close("zero-area box", box_overlap_ratio([5,5,5,5], [0,0,10,10]), 0.0)

    # 2. optimal_box_assignment
    print("\n[2] optimal_box_assignment")
    preds = [[0,0,10,10], [20,20,30,30], [100,100,110,110]]
    gts = [[1,1,11,11], [21,21,31,31]]
    matched, unm_p, unm_g = optimal_box_assignment(preds, gts, 0.5)
    _assert_close("2 matches", len(matched), 2)
    _assert_close("1 unmatched pred", len(unm_p), 1)
    _assert_close("0 unmatched gt", len(unm_g), 0)

    m, up, ug = optimal_box_assignment([], [[0,0,10,10]], 0.5)
    _assert_close("empty pred → 0 matches", len(m), 0)
    _assert_close("empty pred → 1 unmatched gt", len(ug), 1)

    # 3. average_precision_at_iou
    print("\n[3] average_precision_at_iou")
    perfect_ap = average_precision_at_iou(
        [[0,0,10,10],[20,20,30,30]], [0.9,0.8],
        [[0,0,10,10],[20,20,30,30]], 0.5
    )
    _assert_close("perfect AP", perfect_ap, 1.0)
    _assert_close("no-pred AP", average_precision_at_iou([],[],[[0,0,10,10]], 0.5), 0.0)
    _assert_close("empty AP", average_precision_at_iou([],[],[], 0.5), 1.0)

    # 4. mean_average_precision
    print("\n[4] mean_average_precision")
    map_out = mean_average_precision(
        [{"boxes": [[0,0,10,10]], "scores": [0.9]}],
        [{"boxes": [[0,0,10,10]]}],
    )
    _assert_close("perfect mAP@0.5", map_out["mAP@0.5"], 1.0)

    # 5. count_mean_absolute_error
    print("\n[5] count_mean_absolute_error")
    _assert_close("zero error", count_mean_absolute_error([5,10,3], [5,10,3]), 0.0)
    _assert_close("unit error", count_mean_absolute_error([5,10,3], [4,11,2]), 1.0)

    # 6. composite_evaluation
    print("\n[6] composite_evaluation")
    eval_preds = [
        {"boxes": [[0,0,10,10],[20,20,30,30]], "scores": [0.9,0.8]},
        {"boxes": [[50,50,60,60]], "scores": [0.7]},
    ]
    eval_gts = [
        {"boxes": [[0,0,10,10],[20,20,30,30]]},
        {"boxes": [[50,50,60,60],[70,70,80,80]]},
    ]
    eval_result = composite_evaluation(eval_preds, eval_gts)
    _assert_close("composite precision", eval_result["avg_precision"], 1.0)
    _assert_close("composite count_mae", eval_result["count_mae"], 0.5)
    _assert_close("total_images", eval_result["total_images"], 2)

    print(f"\n{divider}")
    print(f"  Results: {passed_count} passed, {failed_count} failed")
    print(f"{divider}\n")
    return failed_count == 0


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == "__main__":
    import argparse

    arg_parser = argparse.ArgumentParser(
        description="Run quality metric verification suite"
    )
    arg_parser.add_argument("--verbose", action="store_true")
    cli_args = arg_parser.parse_args()

    success = _run_verification_suite(verbose=cli_args.verbose)
    if not success:
        raise SystemExit(1)
