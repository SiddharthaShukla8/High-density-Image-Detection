"""
rendering — Visualisation & Plotting Utilities
===============================================
Provides publication-quality rendering functions:
  draw_bounding_boxes  — overlay boxes on a frame
  persist_figure       — save matplotlib figures to disk
  configure_plot_style — apply consistent chart formatting
"""

from ObjectVision.rendering.display_helpers import (
    draw_bounding_boxes,
    persist_figure,
    configure_plot_style,
    COLOUR_PALETTE,
    METHOD_COLOUR_SEQUENCE,
)

__all__ = [
    "draw_bounding_boxes",
    "persist_figure",
    "configure_plot_style",
    "COLOUR_PALETTE",
    "METHOD_COLOUR_SEQUENCE",
]
