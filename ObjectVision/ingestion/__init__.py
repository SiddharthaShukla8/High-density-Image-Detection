"""
ingestion — Dataset Loading, Validation & Partitioning
=======================================================
Handles all data ingestion tasks:
  - SKU-110K annotation download and CSV parsing
  - COCO-format synthetic dataset loading
  - Image-level train/val/test splits (no leakage)
  - JSON metadata export
  - Image availability reporting
"""

from ObjectVision.ingestion.dataset_manager import (
    fetch_sku110k_csv,
    parse_annotation_file,
    filter_images_by_density,
    partition_dataset,
    export_partition_metadata,
    report_partition_statistics,
    load_synthetic_coco_annotations,
    load_rgb_image,
)

__all__ = [
    "fetch_sku110k_csv",
    "parse_annotation_file",
    "filter_images_by_density",
    "partition_dataset",
    "export_partition_metadata",
    "report_partition_statistics",
    "load_synthetic_coco_annotations",
    "load_rgb_image",
]
