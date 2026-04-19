"""
display_helpers.py — Consistent Visualisation Utilities
=========================================================
Provides plot styling and bounding-box rendering helpers used
across all pipeline stages.  All outputs use a unified colour
palette and typography for publication-quality figures.

Style configuration
-------------------
  Font: 12 pt  |  Figure: (8, 5) in  |  Save DPI: 300
  Seaborn 'whitegrid' base style
"""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------
_OUTPUT_FIGURES_DIR = (
    Path(__file__).resolve().parent.parent.parent / "reports" / "figures"
)
_OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Named colour palette
# ---------------------------------------------------------------------------
COLOUR_PALETTE = {
    "accent_blue": "#2196F3",
    "accent_orange": "#FF5722",
    "success_green": "#4CAF50",
    "alert_amber": "#FFC107",
    "error_red": "#F44336",
    "ground_truth": "#00E676",
    "predicted": "#FF1744",
    "soft_nms_colour": "#2979FF",
    "hard_nms_colour": "#FF6D00",
}

# Ordered colour list for side-by-side method comparisons
METHOD_COLOUR_SEQUENCE = [
    "#2196F3",   # Blue — heuristic baseline
    "#4CAF50",   # Green — watershed
    "#FF9800",   # Orange — graph segmentation
    "#9C27B0",   # Purple — shelf-aware
    "#F44336",   # Red — deep learning + hard NMS
    "#00BCD4",   # Teal — deep learning + Soft-NMS
]


# ---------------------------------------------------------------------------
# Style configuration
# ---------------------------------------------------------------------------


def configure_plot_style() -> None:
    """
    Apply the project-wide matplotlib/seaborn style.

    Should be called once at module import (done automatically below).
    """
    sns.set_style("whitegrid")
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.figsize": (8, 5),
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# ---------------------------------------------------------------------------
# Box rendering
# ---------------------------------------------------------------------------


def draw_bounding_boxes(
    input_frame: np.ndarray,
    bounding_boxes: List[Tuple[int, int, int, int]],
    box_colour: Tuple[int, int, int] = (0, 255, 0),
    line_thickness: int = 2,
    annotation_labels: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Overlay filled bounding box borders on an image frame.

    Parameters
    ----------
    input_frame : np.ndarray
        Source image (BGR or RGB).
    bounding_boxes : list of (x1, y1, x2, y2)
        Integer pixel coordinates.
    box_colour : (B, G, R) or (R, G, B) tuple
        Colour for the rectangles.
    line_thickness : int
        Rectangle border width in pixels.
    annotation_labels : list of str, optional
        Text label to draw above each box.

    Returns
    -------
    np.ndarray
        Annotated image copy (does not modify the original).
    """
    annotated = input_frame.copy()

    for box_idx, (bx1, by1, bx2, by2) in enumerate(bounding_boxes):
        cv2.rectangle(
            annotated,
            (int(bx1), int(by1)),
            (int(bx2), int(by2)),
            box_colour,
            line_thickness,
        )
        if annotation_labels and box_idx < len(annotation_labels):
            cv2.putText(
                annotated,
                annotation_labels[box_idx],
                (int(bx1), int(by1) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_colour,
                1,
            )

    return annotated


# ---------------------------------------------------------------------------
# Figure persistence
# ---------------------------------------------------------------------------


def persist_figure(
    figure_handle: plt.Figure,
    file_name: str,
    target_directory: Optional[str] = None,
) -> None:
    """
    Save a matplotlib ``Figure`` to the reports directory.

    Parameters
    ----------
    figure_handle : plt.Figure
        Figure object to save.
    file_name : str
        Output filename (e.g., 'nms_comparison.png').
    target_directory : str, optional
        Override the default reports/figures/ directory.
    """
    save_dir = (
        Path(target_directory) if target_directory else _OUTPUT_FIGURES_DIR
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    full_path = save_dir / file_name
    figure_handle.savefig(str(full_path), dpi=300, bbox_inches="tight")
    print(f"[rendering] Figure saved → {full_path}")


# ---------------------------------------------------------------------------
# Auto-apply style on import
# ---------------------------------------------------------------------------
configure_plot_style()
