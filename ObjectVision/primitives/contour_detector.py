"""
contour_detector.py — Blob/Contour Baseline Detection
======================================================
BlobContourLocator implements a purely classical image-processing
pipeline for detecting tightly packed objects:

  Step 1  Greyscale conversion
  Step 2  Adaptive Gaussian thresholding
  Step 3  Morphological opening (noise removal) + closing (gap fill)
  Step 4  External contour extraction
  Step 5  Area-range filtering
  Step 6  Watershed splitting of oversized merged blobs

This baseline demonstrates the limitations of simple thresholding
in dense, occluded scenes and motivates the deep-learning approach.

CLI
---
  python -m ObjectVision.primitives.contour_detector
  python -m ObjectVision.primitives.contour_detector --image path/to/img.png
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PKG_ROOT = Path(__file__).resolve().parent.parent.parent
_SYNTHETIC_DATA = _PKG_ROOT / "data" / "synthetic"


# ===========================================================================
# BlobContourLocator
# ===========================================================================


class BlobContourLocator:
    """
    Classical blob detector based on adaptive thresholding and contour analysis.

    Parameters
    ----------
    adaptive_block : int
        Window size for adaptive Gaussian thresholding (must be odd, ≥ 3).
    adaptive_offset : int
        Constant subtracted from the local mean in adaptive thresholding.
    minimum_blob_area : int
        Minimum contour area in pixels to accept as a detection.
    maximum_area_fraction : float
        Contours occupying more than this fraction of the image are discarded.
    split_size_fraction : float
        Contours whose area exceeds (image_area × this) are split via watershed.
    opening_kernel : int
        Morphological opening kernel side-length for noise removal.
    closing_kernel : int
        Morphological closing kernel side-length for gap filling.
    watershed_seed_fraction : float
        Distance-transform peak threshold as a fraction of the max value.
    """

    def __init__(
        self,
        adaptive_block: int = 11,
        adaptive_offset: int = 2,
        minimum_blob_area: int = 100,
        maximum_area_fraction: float = 0.5,
        split_size_fraction: float = 0.05,
        opening_kernel: int = 3,
        closing_kernel: int = 5,
        watershed_seed_fraction: float = 0.4,
    ) -> None:
        self.adaptive_block = adaptive_block
        self.adaptive_offset = adaptive_offset
        self.minimum_blob_area = minimum_blob_area
        self.maximum_area_fraction = maximum_area_fraction
        self.split_size_fraction = split_size_fraction
        self.opening_kernel = opening_kernel
        self.closing_kernel = closing_kernel
        self.watershed_seed_fraction = watershed_seed_fraction

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def locate(self, image_path: str) -> List[Tuple[int, int, int, int]]:
        """
        Detect objects and return (x1, y1, x2, y2) bounding boxes.

        Parameters
        ----------
        image_path : str
            Path to input image.

        Returns
        -------
        list of (x1, y1, x2, y2) tuples.
        """
        frame = self._read_image(image_path)
        if frame is None:
            return []
        binary_mask = self._threshold_and_clean(frame)
        contours = self._extract_valid_contours(binary_mask, frame)
        return self._contours_to_xyxy(contours)

    def locate_with_masks(
        self, image_path: str
    ) -> Tuple[List[Tuple[int, int, int, int]], List[np.ndarray]]:
        """
        Detect objects and return both bounding boxes and per-instance masks.

        Returns
        -------
        boxes : list of (x1, y1, x2, y2)
        instance_masks : list of np.ndarray (H, W) uint8
        """
        frame = self._read_image(image_path)
        if frame is None:
            return [], []
        binary_mask = self._threshold_and_clean(frame)
        contours = self._extract_valid_contours(binary_mask, frame)
        boxes = self._contours_to_xyxy(contours)
        masks = self._contours_to_instance_masks(contours, frame.shape[:2])
        return boxes, masks

    def locate_array(self, bgr_array: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Run detection directly on an already-loaded BGR numpy array."""
        binary_mask = self._threshold_and_clean(bgr_array)
        contours = self._extract_valid_contours(binary_mask, bgr_array)
        return self._contours_to_xyxy(contours)

    # ------------------------------------------------------------------ #
    # Pipeline internals                                                   #
    # ------------------------------------------------------------------ #

    def _read_image(self, path: str) -> Optional[np.ndarray]:
        """Read a BGR image from disk, returning None on failure."""
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"[BlobContourLocator] ⚠ Cannot read: {path}")
        return frame

    def _threshold_and_clean(self, frame: np.ndarray) -> np.ndarray:
        """
        Convert to greyscale, apply adaptive thresholding, then morphological ops.

        Returns a binary mask with foreground objects as white (255).
        """
        if frame.ndim == 3:
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            grey = frame.copy()

        binary = cv2.adaptiveThreshold(
            grey,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=self.adaptive_block,
            C=self.adaptive_offset,
        )

        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.opening_kernel, self.opening_kernel),
        )
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.closing_kernel, self.closing_kernel),
        )
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
        return binary

    def _extract_valid_contours(
        self, binary_mask: np.ndarray, source_frame: np.ndarray
    ) -> List[np.ndarray]:
        """
        Find contours, filter by area, and split large merged blobs
        via watershed decomposition.
        """
        frame_h, frame_w = binary_mask.shape[:2]
        total_pixels = frame_h * frame_w
        max_allowed_area = total_pixels * self.maximum_area_fraction
        split_trigger_area = total_pixels * self.split_size_fraction

        raw_contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        accepted: List[np.ndarray] = []
        for contour in raw_contours:
            contour_area = cv2.contourArea(contour)

            if contour_area < self.minimum_blob_area or contour_area > max_allowed_area:
                continue

            if contour_area > split_trigger_area:
                sub_regions = self._split_via_watershed(
                    contour, binary_mask, source_frame
                )
                if sub_regions:
                    accepted.extend(sub_regions)
                else:
                    accepted.append(contour)
            else:
                accepted.append(contour)

        return accepted

    def _split_via_watershed(
        self,
        large_contour: np.ndarray,
        binary_mask: np.ndarray,
        source_frame: np.ndarray,
    ) -> List[np.ndarray]:
        """
        Decompose a large merged blob into sub-objects using watershed.

        Pipeline
        --------
        a. Isolate the blob region with a filled mask
        b. Distance transform on the isolated mask
        c. Threshold distance map → foreground seed regions
        d. Connected-components labelling of seeds → markers
        e. Watershed segmentation
        f. Extract per-region contours from watershed labels
        """
        frame_h, frame_w = binary_mask.shape[:2]

        # (a) Isolated mask
        isolation_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        cv2.drawContours(isolation_mask, [large_contour], -1, 255, thickness=cv2.FILLED)

        # (b) Distance transform
        dist_map = cv2.distanceTransform(isolation_mask, cv2.DIST_L2, 5)
        max_distance = dist_map.max()
        if max_distance < 1.0:
            return []

        # (c) Seed threshold
        seed_threshold = max_distance * self.watershed_seed_fraction
        _, foreground_seeds = cv2.threshold(
            dist_map, seed_threshold, 255, cv2.THRESH_BINARY
        )
        foreground_seeds = foreground_seeds.astype(np.uint8)

        # (d) Marker labelling
        num_components, component_labels = cv2.connectedComponents(foreground_seeds)
        if num_components <= 2:
            return []  # No meaningful split found

        # Shift markers: background=1, unknown=0
        shifted_markers = component_labels + 1
        boundary_region = cv2.subtract(isolation_mask, foreground_seeds)
        shifted_markers[boundary_region == 255] = 0

        # (e) Watershed
        colour_frame = (
            source_frame.copy()
            if source_frame.ndim == 3
            else cv2.cvtColor(source_frame, cv2.COLOR_GRAY2BGR)
        )
        watershed_labels = cv2.watershed(colour_frame, shifted_markers)

        # (f) Extract sub-contours
        sub_contours: List[np.ndarray] = []
        for region_label in range(2, num_components + 1):
            region_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
            region_mask[watershed_labels == region_label] = 255
            found_contours, _ = cv2.findContours(
                region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for sub_cnt in found_contours:
                if cv2.contourArea(sub_cnt) >= self.minimum_blob_area:
                    sub_contours.append(sub_cnt)

        return sub_contours

    # ------------------------------------------------------------------ #
    # Conversion helpers                                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _contours_to_xyxy(
        contour_list: List[np.ndarray],
    ) -> List[Tuple[int, int, int, int]]:
        """Convert OpenCV contours to (x1, y1, x2, y2) bounding boxes."""
        boxes = []
        for contour in contour_list:
            cx, cy, cw, ch = cv2.boundingRect(contour)
            boxes.append((cx, cy, cx + cw, cy + ch))
        return boxes

    @staticmethod
    def _contours_to_instance_masks(
        contour_list: List[np.ndarray],
        canvas_shape: Tuple[int, int],
    ) -> List[np.ndarray]:
        """Rasterise each contour into a full-size binary instance mask."""
        instance_masks = []
        for contour in contour_list:
            mask = np.zeros(canvas_shape, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
            instance_masks.append(mask)
        return instance_masks

    def __repr__(self) -> str:
        return (
            f"BlobContourLocator("
            f"adaptive_block={self.adaptive_block}, "
            f"adaptive_offset={self.adaptive_offset}, "
            f"minimum_blob_area={self.minimum_blob_area}, "
            f"maximum_area_fraction={self.maximum_area_fraction})"
        )


# ===========================================================================
# Evaluation helpers
# ===========================================================================


def _compute_single_iou(
    box_a: Tuple, box_b: Tuple
) -> float:
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def evaluate_against_ground_truth(
    predicted: List[Tuple],
    ground_truth: List[Tuple],
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Score predicted boxes against ground truth with Hungarian matching.

    Parameters
    ----------
    predicted : list of (x1, y1, x2, y2)
    ground_truth : list of (x1, y1, x2, y2)
    iou_threshold : float

    Returns
    -------
    dict with count_error, precision, recall, f1, mean_iou,
        num_predicted, num_gt, tp, fp, fn.
    """
    n_pred = len(predicted)
    n_gt = len(ground_truth)

    # Handle trivial edge cases cleanly
    if n_pred == 0 and n_gt == 0:
        return _build_metrics_dict(0, 1.0, 1.0, 1.0, 1.0, 0, 0, 0, 0, 0)
    if n_pred == 0:
        return _build_metrics_dict(n_gt, 0.0, 0.0, 0.0, 0.0, 0, n_gt, 0, 0, n_gt)
    if n_gt == 0:
        return _build_metrics_dict(n_pred, 0.0, 0.0, 0.0, 0.0, n_pred, 0, 0, n_pred, 0)

    # Build IoU cost matrix
    cost_matrix = np.zeros((n_pred, n_gt))
    for pred_idx, pred_box in enumerate(predicted):
        for gt_idx, gt_box in enumerate(ground_truth):
            cost_matrix[pred_idx, gt_idx] = _compute_single_iou(pred_box, gt_box)

    row_ids, col_ids = linear_sum_assignment(-cost_matrix)

    true_positives = 0
    matched_iou_values: List[float] = []
    for r, c in zip(row_ids, col_ids):
        if cost_matrix[r, c] >= iou_threshold:
            true_positives += 1
            matched_iou_values.append(cost_matrix[r, c])

    false_positives = n_pred - true_positives
    false_negatives = n_gt - true_positives

    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives) > 0
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives) > 0
        else 0.0
    )
    f1_score = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    avg_iou = float(np.mean(matched_iou_values)) if matched_iou_values else 0.0

    return _build_metrics_dict(
        abs(n_pred - n_gt),
        round(precision, 4),
        round(recall, 4),
        round(f1_score, 4),
        round(avg_iou, 4),
        n_pred,
        n_gt,
        true_positives,
        false_positives,
        false_negatives,
    )


def _build_metrics_dict(
    count_error, precision, recall, f1, mean_iou,
    num_predicted, num_gt, tp, fp, fn,
) -> Dict[str, Any]:
    """Assemble a standard metrics dictionary."""
    return {
        "count_error": count_error,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": mean_iou,
        "num_predicted": num_predicted,
        "num_gt": num_gt,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def batch_evaluate_on_synthetic(
    locator: BlobContourLocator,
    num_samples: int = 10,
    random_seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Run ``locator`` on a random sample of synthetic images and score results.

    Parameters
    ----------
    locator : BlobContourLocator
    num_samples : int
    random_seed : int

    Returns
    -------
    list of per-image metric dicts (augmented with 'image' key).
    """
    annotation_path = _SYNTHETIC_DATA / "annotations.json"
    if not annotation_path.exists():
        print(
            "[BlobContourLocator] ⚠ Synthetic data absent. "
            "Run the synthetic generator first."
        )
        return []

    with open(annotation_path) as fp:
        coco_data = json.load(fp)

    # Build ground-truth lookup: image_id → [(x1,y1,x2,y2), …]
    gt_lookup: Dict[int, List] = {}
    for annotation in coco_data["annotations"]:
        img_id = annotation["image_id"]
        bx, by, bw, bh = annotation["bbox"]
        gt_lookup.setdefault(img_id, []).append((bx, by, bx + bw, by + bh))

    all_images = coco_data["images"]
    rng = np.random.RandomState(random_seed)
    if len(all_images) > num_samples:
        selected_indices = rng.choice(len(all_images), num_samples, replace=False)
        selected_images = [all_images[i] for i in selected_indices]
    else:
        selected_images = all_images[:num_samples]

    evaluation_results = []
    for img_record in selected_images:
        img_id = img_record["id"]
        filename = img_record["file_name"]
        img_path = _SYNTHETIC_DATA / "images" / filename
        gt_boxes = gt_lookup.get(img_id, [])

        detected_boxes = locator.locate(str(img_path))
        per_image_metrics = evaluate_against_ground_truth(detected_boxes, gt_boxes)
        per_image_metrics["image"] = filename
        evaluation_results.append(per_image_metrics)

    return evaluation_results


# ===========================================================================
# CLI
# ===========================================================================


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(
        description="BlobContourLocator — classical baseline detector",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    cli.add_argument("--image", type=str, default=None)
    cli.add_argument("--num_samples", type=int, default=10)
    cli.add_argument("--adaptive_block", type=int, default=11)
    cli.add_argument("--minimum_area", type=int, default=100)
    args = cli.parse_args()

    locator = BlobContourLocator(
        adaptive_block=args.adaptive_block,
        minimum_blob_area=args.minimum_area,
    )
    print(f"\n{locator}\n")

    if args.image:
        detections = locator.locate(args.image)
        print(f"Found {len(detections)} objects in '{args.image}'")
        for det_idx, bbox in enumerate(detections):
            print(f"  [{det_idx + 1}] x1={bbox[0]}, y1={bbox[1]}, x2={bbox[2]}, y2={bbox[3]}")
    else:
        print(f"Evaluating on {args.num_samples} synthetic images…\n")
        results_list = batch_evaluate_on_synthetic(locator, num_samples=args.num_samples)

        if not results_list:
            sys.exit(1)

        header = (
            f"{'Image':<22} {'GT':>4} {'Pred':>5} {'Err':>7} "
            f"{'Prec':>6} {'Rec':>6} {'F1':>6} {'mIoU':>6}"
        )
        print(header)
        print("─" * 70)

        for result in results_list:
            print(
                f"{result['image']:<22} {result['num_gt']:>4} {result['num_predicted']:>5} "
                f"{result['count_error']:>7} {result['precision']:>6.3f} "
                f"{result['recall']:>6.3f} {result['f1']:>6.3f} "
                f"{result['mean_iou']:>6.3f}"
            )

        print("─" * 70)
        summary_keys = ["count_error", "precision", "recall", "f1", "mean_iou"]
        averages = {k: np.mean([r[k] for r in results_list]) for k in summary_keys}
        print(
            f"{'AVERAGE':<22} {'':>4} {'':>5} "
            f"{averages['count_error']:>7.1f} {averages['precision']:>6.3f} "
            f"{averages['recall']:>6.3f} {averages['f1']:>6.3f} "
            f"{averages['mean_iou']:>6.3f}"
        )
        print()
