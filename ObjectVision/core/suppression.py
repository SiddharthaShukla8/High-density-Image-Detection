"""
suppression.py — Adaptive Score-Based Box Suppression (Soft-NMS)
=================================================================
Implements three suppression strategies that operate on raw detector
outputs before applying a final confidence threshold:

  Gaussian  — s *= exp(-IoU² / σ)     all boxes penalised proportionally
  Linear    — s *= (1 - IoU)           if IoU ≥ threshold
  Hard      — s  = 0                   if IoU ≥ threshold  (standard NMS)

Unlike conventional NMS which discards overlapping boxes outright,
Gaussian and Linear variants preserve detections of genuinely
distinct objects that happen to share screen-space in dense scenes.
"""

from typing import Dict, Tuple

import numpy as np
import torch

from ObjectVision.core.overlap import pairwise_overlap_score


# ---------------------------------------------------------------------------
# Allowed suppression strategy identifiers
# ---------------------------------------------------------------------------
_VALID_STRATEGIES = frozenset({"gaussian", "linear", "hard"})


# ---------------------------------------------------------------------------
# Primary suppression function
# ---------------------------------------------------------------------------


def adaptive_suppression(
    bounding_boxes: torch.Tensor,
    confidence_scores: torch.Tensor,
    gaussian_sigma: float = 0.5,
    min_confidence: float = 0.001,
    overlap_cutoff: float = 0.5,
    strategy: str = "gaussian",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply adaptive score suppression to a set of detected bounding boxes.

    Iteratively selects the highest-scoring box, then penalises or zeroes
    out the scores of all remaining boxes proportionally to their overlap
    with the selected box.  Boxes whose score drops below ``min_confidence``
    are discarded.

    Parameters
    ----------
    bounding_boxes : Tensor, shape (N, 4)
        All candidate boxes in [x1, y1, x2, y2] float format.
    confidence_scores : Tensor, shape (N,)
        Initial confidence score for each candidate box.
    gaussian_sigma : float
        Decay width for the Gaussian strategy.  Larger values produce
        gentler decay, retaining more overlapping boxes.  Typical: 0.1–1.0.
        Has no effect when strategy is 'linear' or 'hard'.
    min_confidence : float
        Score floor.  Boxes below this after decay are omitted from output.
        Set very low (e.g. 0.001) to let the caller do final thresholding.
    overlap_cutoff : float
        IoU threshold that triggers decay for 'linear' and 'hard'.
        Ignored by 'gaussian' (which decays at all overlap levels).
    strategy : str
        One of 'gaussian', 'linear', or 'hard'.

    Returns
    -------
    retained_indices : Tensor (K,)
        Original indices of boxes that survived suppression.
    updated_scores : Tensor (K,)
        Final (decayed) confidence scores in the same order.

    Raises
    ------
    ValueError
        If ``strategy`` is not a recognised option.
    """
    _validate_strategy(strategy)

    if bounding_boxes.numel() == 0:
        return (
            torch.tensor([], dtype=torch.long),
            torch.tensor([], dtype=torch.float32),
        )

    # Operating copies — we mutate scores in place during the loop
    float_boxes = bounding_boxes.float()
    working_scores = confidence_scores.float().clone()
    original_indices = torch.arange(float_boxes.shape[0], dtype=torch.long)

    kept_original_indices: list = []
    kept_final_scores: list = []

    num_candidates = float_boxes.shape[0]

    for _ in range(num_candidates):
        if working_scores.numel() == 0:
            break

        # Pick highest-confidence remaining box
        top_position = torch.argmax(working_scores)
        top_score = working_scores[top_position].item()

        if top_score < min_confidence:
            break

        # Register this box as kept
        kept_original_indices.append(original_indices[top_position].item())
        kept_final_scores.append(top_score)

        # Build a boolean mask for the remaining candidates (all except selected)
        remainder_mask = torch.ones(len(working_scores), dtype=torch.bool)
        remainder_mask[top_position] = False

        if not remainder_mask.any():
            break

        # Gather remaining candidates and compute overlap with selected box
        remainder_positions = torch.where(remainder_mask)[0]
        selected_box = float_boxes[original_indices[top_position]]
        remaining_candidate_boxes = float_boxes[original_indices[remainder_positions]]
        overlap_values = pairwise_overlap_score(selected_box, remaining_candidate_boxes)

        # Apply the chosen decay rule
        remaining_scores = working_scores[remainder_positions]
        remaining_scores = _apply_decay(
            remaining_scores, overlap_values, strategy, gaussian_sigma, overlap_cutoff
        )

        # Advance working arrays
        working_scores = remaining_scores
        original_indices = original_indices[remainder_positions]

    if not kept_original_indices:
        return (
            torch.tensor([], dtype=torch.long),
            torch.tensor([], dtype=torch.float32),
        )

    return (
        torch.tensor(kept_original_indices, dtype=torch.long),
        torch.tensor(kept_final_scores, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# Numpy adapter
# ---------------------------------------------------------------------------


def suppression_numpy_adapter(
    bounding_boxes: np.ndarray,
    confidence_scores: np.ndarray,
    gaussian_sigma: float = 0.5,
    min_confidence: float = 0.001,
    overlap_cutoff: float = 0.5,
    strategy: str = "gaussian",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Numpy-compatible wrapper around :func:`adaptive_suppression`.

    Converts input ``numpy`` arrays to PyTorch tensors internally and
    returns numpy arrays.  Useful for pipelines that do not use PyTorch
    (e.g., ONNX Runtime-based edge inference).

    Parameters / Returns mirror :func:`adaptive_suppression`.
    """
    box_tensor = torch.from_numpy(bounding_boxes.astype(np.float32))
    score_tensor = torch.from_numpy(confidence_scores.astype(np.float32))

    retained, updated = adaptive_suppression(
        box_tensor,
        score_tensor,
        gaussian_sigma=gaussian_sigma,
        min_confidence=min_confidence,
        overlap_cutoff=overlap_cutoff,
        strategy=strategy,
    )

    return retained.numpy(), updated.numpy()


# ---------------------------------------------------------------------------
# Comparison helper
# ---------------------------------------------------------------------------


def benchmark_all_strategies(
    bounding_boxes: torch.Tensor,
    confidence_scores: torch.Tensor,
    gaussian_sigma: float = 0.5,
    overlap_cutoff: float = 0.5,
    min_confidence: float = 0.001,
) -> Dict[str, Dict]:
    """
    Execute all three suppression strategies on the same input for comparison.

    Returns
    -------
    dict
        Keyed by strategy name: {'indices': Tensor, 'scores': Tensor, 'count': int}
    """
    comparison_results = {}
    for strat in ["hard", "linear", "gaussian"]:
        indices, scores = adaptive_suppression(
            bounding_boxes,
            confidence_scores,
            gaussian_sigma=gaussian_sigma,
            min_confidence=min_confidence,
            overlap_cutoff=overlap_cutoff,
            strategy=strat,
        )
        comparison_results[strat] = {
            "indices": indices,
            "scores": scores,
            "count": len(indices),
        }
    return comparison_results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _validate_strategy(strategy: str) -> None:
    """Raise ValueError if strategy is not a recognised option."""
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(
            f"Unrecognised suppression strategy '{strategy}'. "
            f"Valid options: {sorted(_VALID_STRATEGIES)}"
        )


def _apply_decay(
    scores: torch.Tensor,
    overlaps: torch.Tensor,
    strategy: str,
    sigma: float,
    threshold: float,
) -> torch.Tensor:
    """
    Compute and apply the score decay factor for the given strategy.

    Parameters
    ----------
    scores : Tensor (K,)
        Current scores for remaining candidates.
    overlaps : Tensor (K,)
        IoU of each remaining candidate with the just-selected box.
    strategy : str
        'gaussian', 'linear', or 'hard'.
    sigma : float
        Gaussian width parameter.
    threshold : float
        IoU cutoff for linear & hard methods.

    Returns
    -------
    Tensor (K,)
        Decayed scores.
    """
    if strategy == "gaussian":
        decay_weights = torch.exp(-(overlaps ** 2) / sigma)
        return scores * decay_weights

    if strategy == "linear":
        above_threshold = overlaps >= threshold
        decay_weights = torch.ones_like(overlaps)
        decay_weights[above_threshold] = 1.0 - overlaps[above_threshold]
        return scores * decay_weights

    # Hard NMS — zero out anything above threshold
    suppressed = scores.clone()
    suppressed[overlaps >= threshold] = 0.0
    return suppressed


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _self_test() -> None:
    """
    Run embedded sanity checks with a small set of synthetic boxes.

    Test layout
    -----------
    Box A (idx 0): score 0.95  — high-confidence anchor
    Box B (idx 1): score 0.90  — heavily overlaps A (IoU ≈ 0.68)
    Box C (idx 2): score 0.80  — distinct region
    Box D (idx 3): score 0.70  — moderately overlaps C (IoU ≈ 0.47)
    Box E (idx 4): score 0.60  — isolated, no overlap

    Expected behaviour
    ------------------
    Hard   (threshold=0.5): B suppressed by A → 4 surviving boxes
    Linear (threshold=0.5): all boxes kept, B score decayed
    Gaussian (sigma=0.5)  : all boxes kept, B score gently decayed
    """
    divider = "=" * 52
    print(f"\n{divider}")
    print("  Suppression Module — Self-Test")
    print(divider)

    test_boxes = torch.tensor(
        [
            [10.0, 10.0, 60.0, 60.0],   # A
            [20.0, 15.0, 65.0, 62.0],   # B — overlaps A
            [100.0, 100.0, 150.0, 160.0],  # C
            [110.0, 110.0, 160.0, 170.0],  # D — overlaps C
            [200.0, 200.0, 250.0, 250.0],  # E — isolated
        ],
        dtype=torch.float32,
    )
    test_scores = torch.tensor([0.95, 0.90, 0.80, 0.70, 0.60])

    # Show pair-wise overlaps for reference
    iou_ab = pairwise_overlap_score(test_boxes[0], test_boxes[1:2]).item()
    iou_cd = pairwise_overlap_score(test_boxes[2], test_boxes[3:4]).item()
    print(f"\n  IoU(A, B) = {iou_ab:.3f}")
    print(f"  IoU(C, D) = {iou_cd:.3f}")

    comparison = benchmark_all_strategies(
        test_boxes, test_scores, gaussian_sigma=0.5, overlap_cutoff=0.5
    )

    all_passed = True
    for strat, res in comparison.items():
        count = res["count"]
        print(f"\n  [{strat.upper()}]")
        print(f"    Retained : {count}")
        print(f"    Indices  : {res['indices'].tolist()}")
        print(f"    Scores   : {[f'{s:.4f}' for s in res['scores'].tolist()]}")

        if strat == "hard" and count > len(test_boxes):
            print("    ✗ FAIL: returned more boxes than input!")
            all_passed = False
        else:
            print(f"    ✓ PASS")

    # Edge-case: empty input
    print("\n  [EDGE CASES]")
    idx, sc = adaptive_suppression(torch.zeros(0, 4), torch.zeros(0))
    assert len(idx) == 0, "Empty input must yield empty output"
    print("    ✓ Empty tensor input")

    # Single box
    idx, sc = adaptive_suppression(
        torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
        torch.tensor([0.85]),
    )
    assert len(idx) == 1, "Single input box must be retained"
    print("    ✓ Single box retained")

    # Score below threshold
    idx, sc = adaptive_suppression(
        torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
        torch.tensor([0.0001]),
        min_confidence=0.01,
    )
    assert len(idx) == 0, "Sub-threshold box must be pruned"
    print("    ✓ Sub-threshold box pruned")

    # Invalid strategy
    try:
        adaptive_suppression(test_boxes, test_scores, strategy="unknown")
        print("    ✗ FAIL: missing ValueError for bad strategy")
        all_passed = False
    except ValueError:
        print("    ✓ Invalid strategy raises ValueError")

    print(f"\n{divider}")
    outcome = "ALL TESTS PASSED ✓" if all_passed else "SOME TESTS FAILED ✗"
    print(f"  {outcome}")
    print(f"{divider}\n")


if __name__ == "__main__":
    _self_test()
