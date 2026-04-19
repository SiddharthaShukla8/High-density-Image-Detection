"""
dataset_manager.py — Annotation Ingestion & Dataset Partitioning
=================================================================
Manages the full lifecycle of raw annotation data:

  1. Download SKU-110K annotation CSV from mirror URLs (with ZIP extraction)
  2. Parse the CSV and validate required columns & bounding-box coordinates
  3. Filter to images within a configurable object-count range
  4. Partition at the image level into train/val/test with a fixed random seed
  5. Export partition metadata as JSON
  6. Provide human-readable summary statistics

Also provides loaders for the COCO-format synthetic dataset and a
graceful image-loader that returns None on missing files.
"""

import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image


# ---------------------------------------------------------------------------
# Directory layout (relative to this file's package root)
# ---------------------------------------------------------------------------
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
_DATA_STORAGE = _PACKAGE_ROOT / "data"
_RAW_STORAGE = _DATA_STORAGE / "raw"
_PROCESSED_STORAGE = _DATA_STORAGE / "processed"
_SYNTHETIC_STORAGE = _DATA_STORAGE / "synthetic"


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
_MIN_OBJECTS_PER_IMAGE = 1
_MAX_OBJECTS_PER_IMAGE = 50

# Annotation download mirror list (tried in order)
_ANNOTATION_MIRRORS = [
    "https://drive.usercontent.google.com/download?id=1iq93lCdhaPUN0fWbLieMtzfB1850pKwd",
    "https://github.com/eg4000/SKU110K_CVPR19/raw/master/annotations/annotations_train.csv",
]

# Expected CSV header fields
_REQUIRED_CSV_FIELDS = [
    "image_name",
    "x1",
    "y1",
    "x2",
    "y2",
    "class",
    "image_width",
    "image_height",
]

# Alternative spellings to auto-rename
_FIELD_ALIAS_MAP = {
    "image_name": ["filename", "img_name", "image", "file"],
    "class": ["label", "category", "class_id", "cls"],
}


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------


def fetch_sku110k_csv(
    destination: Optional[Path] = None,
    request_timeout: int = 120,
) -> Path:
    """
    Retrieve the SKU-110K annotation CSV, trying each mirror in order.

    If the file already exists at ``destination`` it is returned immediately.
    If the downloaded file is a ZIP archive, the first CSV inside is extracted
    and renamed to ``destination``.

    Parameters
    ----------
    destination : Path, optional
        Where to save the CSV.  Defaults to ``data/raw/annotations.csv``.
    request_timeout : int
        HTTP socket timeout in seconds.

    Returns
    -------
    Path
        Absolute path to the ready-to-use CSV file.

    Raises
    ------
    RuntimeError
        When all mirrors fail.
    """
    if destination is None:
        destination = _RAW_STORAGE / "annotations.csv"
    destination = Path(destination)

    if destination.exists():
        print(f"[dataset_manager] Annotation CSV already present: {destination}")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)

    for url in _ANNOTATION_MIRRORS:
        print(f"[dataset_manager] Trying mirror: {url[:80]}…")
        staging_file = destination.with_suffix(".tmp")
        try:
            _stream_download(url, staging_file, timeout=request_timeout)

            if zipfile.is_zipfile(staging_file):
                print("[dataset_manager] Archive detected — extracting CSV…")
                with zipfile.ZipFile(staging_file, "r") as archive:
                    csv_entries = [n for n in archive.namelist() if n.endswith(".csv")]
                    if not csv_entries:
                        raise ValueError("Archive contains no CSV files")
                    archive.extract(csv_entries[0], path=destination.parent)
                    extracted = destination.parent / csv_entries[0]
                    if extracted != destination:
                        extracted.rename(destination)
                staging_file.unlink(missing_ok=True)
            else:
                staging_file.rename(destination)

            print(f"[dataset_manager] ✓ Annotations saved → {destination}")
            return destination

        except Exception as error:
            print(f"[dataset_manager] ✗ Mirror failed: {error}")
            staging_file.unlink(missing_ok=True)
            continue

    raise RuntimeError(
        "Failed to download SKU-110K annotations from all configured mirrors.\n"
        "Please download manually and place the CSV at:\n"
        f"  {destination}\n\n"
        "Official source: https://github.com/eg4000/SKU110K_CVPR19"
    )


def _stream_download(url: str, target_path: Path, timeout: int = 120) -> None:
    """Download a URL to disk with a rolling progress indicator."""
    http_request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(http_request, timeout=timeout) as response:
        content_length_header = response.headers.get("Content-Length")
        total_bytes = int(content_length_header) if content_length_header else None
        received_bytes = 0
        chunk_bytes = 1024 * 256  # 256 KB per chunk

        with open(target_path, "wb") as output_file:
            while True:
                chunk = response.read(chunk_bytes)
                if not chunk:
                    break
                output_file.write(chunk)
                received_bytes += len(chunk)
                if total_bytes:
                    progress_pct = received_bytes / total_bytes * 100
                    received_mb = received_bytes / 1e6
                    print(
                        f"\r[dataset_manager]   {received_mb:.1f} MB / "
                        f"{total_bytes / 1e6:.1f} MB ({progress_pct:.0f}%)",
                        end="",
                        flush=True,
                    )
    if total_bytes:
        print()  # newline after inline progress


# ---------------------------------------------------------------------------
# Parsing & validation
# ---------------------------------------------------------------------------


def parse_annotation_file(
    csv_path: Optional[str] = None,
    allow_auto_download: bool = True,
) -> pd.DataFrame:
    """
    Load and validate the SKU-110K annotation CSV.

    Triggers an automatic download if the file is absent and
    ``allow_auto_download`` is True.

    Parameters
    ----------
    csv_path : str, optional
        Path to annotations CSV.  Defaults to ``data/raw/annotations.csv``.
    allow_auto_download : bool
        Attempt mirror download when file is missing.

    Returns
    -------
    pd.DataFrame
        Validated annotation table.
    """
    if csv_path is None:
        csv_path = _RAW_STORAGE / "annotations.csv"
    csv_path = Path(csv_path)

    if not csv_path.exists():
        if allow_auto_download:
            print("[dataset_manager] CSV not found — triggering download…")
            csv_path = fetch_sku110k_csv(csv_path)
        else:
            raise FileNotFoundError(
                f"Annotation CSV not found at {csv_path}. "
                "Set allow_auto_download=True or supply the file in data/raw/"
            )

    annotation_table = pd.read_csv(csv_path)
    print(
        f"[dataset_manager] Loaded {len(annotation_table):,} rows from {csv_path.name}"
    )

    _ensure_required_fields(annotation_table)
    _audit_box_geometry(annotation_table)

    return annotation_table


def _ensure_required_fields(table: pd.DataFrame) -> None:
    """Rename known aliases and raise if any required field is still absent."""
    absent_fields = set(_REQUIRED_CSV_FIELDS) - set(table.columns)

    rename_mapping = {}
    for canonical, aliases in _FIELD_ALIAS_MAP.items():
        if canonical in absent_fields:
            for alias in aliases:
                if alias in table.columns:
                    rename_mapping[alias] = canonical
                    absent_fields.discard(canonical)
                    break

    if rename_mapping:
        table.rename(columns=rename_mapping, inplace=True)
        print(f"[dataset_manager] Auto-renamed columns: {rename_mapping}")

    if absent_fields:
        raise ValueError(
            f"Annotation CSV is missing required fields: {absent_fields}. "
            f"Expected: {_REQUIRED_CSV_FIELDS}"
        )


def _audit_box_geometry(table: pd.DataFrame) -> None:
    """Warn about degenerate bounding boxes (x2 ≤ x1 or y2 ≤ y1)."""
    degenerate_width = (table["x2"] <= table["x1"]).sum()
    degenerate_height = (table["y2"] <= table["y1"]).sum()
    if degenerate_width or degenerate_height:
        print(
            f"[dataset_manager] ⚠ {degenerate_width} boxes with x2 ≤ x1, "
            f"{degenerate_height} boxes with y2 ≤ y1 (skipped during evaluation)"
        )


# ---------------------------------------------------------------------------
# Density filtering
# ---------------------------------------------------------------------------


def filter_images_by_density(
    annotation_table: pd.DataFrame,
    lower_bound: int = _MIN_OBJECTS_PER_IMAGE,
    upper_bound: int = _MAX_OBJECTS_PER_IMAGE,
) -> pd.DataFrame:
    """
    Keep only rows belonging to images within the object-count range.

    Filtering is image-level: if an image has 60 objects, all its rows
    are dropped (too crowded for balanced evaluation).

    Parameters
    ----------
    annotation_table : pd.DataFrame
        Full annotation table.
    lower_bound, upper_bound : int
        Inclusive bounds on per-image object count.

    Returns
    -------
    pd.DataFrame
        Filtered table with only qualifying image rows.
    """
    per_image_counts = (
        annotation_table.groupby("image_name")
        .size()
        .reset_index(name="annotation_count")
    )
    qualifying_images = per_image_counts[
        (per_image_counts["annotation_count"] >= lower_bound)
        & (per_image_counts["annotation_count"] <= upper_bound)
    ]["image_name"]

    filtered_table = annotation_table[
        annotation_table["image_name"].isin(qualifying_images)
    ].copy()

    dropped_image_count = (
        annotation_table["image_name"].nunique() - len(qualifying_images)
    )
    print(
        f"[dataset_manager] Retained {len(qualifying_images):,} images "
        f"({lower_bound}–{upper_bound} objects each), "
        f"{len(filtered_table):,} annotation rows. "
        f"Dropped {dropped_image_count:,} out-of-range images."
    )
    return filtered_table


# ---------------------------------------------------------------------------
# Train / val / test splitting
# ---------------------------------------------------------------------------


def partition_dataset(
    annotation_table: pd.DataFrame,
    training_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    random_seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Partition annotations into train/val/test splits at the image level.

    No image appears in more than one partition, preventing data leakage
    between training and evaluation.

    Parameters
    ----------
    annotation_table : pd.DataFrame
        Filtered annotation table.
    training_fraction, validation_fraction : float
        Relative size of each split (test = 1 - train - val).
    random_seed : int
        Seed for reproducible shuffling.

    Returns
    -------
    dict with keys 'train', 'val', 'test', each mapping to a DataFrame.
    """
    combined_fraction = training_fraction + validation_fraction
    assert 0.0 < combined_fraction < 1.0, (
        f"train + val fractions must be < 1.0, got {combined_fraction}"
    )

    rng = np.random.RandomState(random_seed)
    unique_image_ids = annotation_table["image_name"].unique()
    rng.shuffle(unique_image_ids)

    total_images = len(unique_image_ids)
    training_cutoff = int(total_images * training_fraction)
    validation_cutoff = training_cutoff + int(total_images * validation_fraction)

    training_set = set(unique_image_ids[:training_cutoff])
    validation_set = set(unique_image_ids[training_cutoff:validation_cutoff])
    test_set = set(unique_image_ids[validation_cutoff:])

    partitions = {
        "train": annotation_table[annotation_table["image_name"].isin(training_set)].copy(),
        "val": annotation_table[annotation_table["image_name"].isin(validation_set)].copy(),
        "test": annotation_table[annotation_table["image_name"].isin(test_set)].copy(),
    }

    print(f"\n[dataset_manager] Partition summary (seed={random_seed}):")
    for partition_name, partition_df in partitions.items():
        image_count = partition_df["image_name"].nunique()
        row_count = len(partition_df)
        print(
            f"  {partition_name:>5}: {image_count:>6,} images, "
            f"{row_count:>8,} annotations"
        )

    return partitions


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------


def export_partition_metadata(
    partitions: Dict[str, pd.DataFrame],
    output_directory: Optional[str] = None,
) -> Dict[str, Path]:
    """
    Write each partition's metadata to a JSON file.

    Each JSON contains a list of records:
        {image, annotation_count, bounding_boxes: [[x1, y1, x2, y2], …]}

    Parameters
    ----------
    partitions : dict
        Output of :func:`partition_dataset`.
    output_directory : str, optional
        Target directory.  Defaults to ``data/processed/``.

    Returns
    -------
    dict mapping partition name → saved file Path.
    """
    if output_directory is None:
        output_directory = _PROCESSED_STORAGE
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: Dict[str, Path] = {}
    for partition_name, partition_df in partitions.items():
        records = []
        for image_id, image_group in partition_df.groupby("image_name"):
            box_coords = image_group[["x1", "y1", "x2", "y2"]].values.tolist()
            records.append(
                {
                    "image": image_id,
                    "annotation_count": len(image_group),
                    "bounding_boxes": box_coords,
                }
            )

        out_path = output_dir / f"{partition_name}_metadata.json"
        with open(out_path, "w") as json_file:
            json.dump(records, json_file, indent=2)

        saved_paths[partition_name] = out_path
        print(f"[dataset_manager] Saved {partition_name} → {out_path.name}")

    return saved_paths


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------


def report_partition_statistics(
    partitions: Dict[str, pd.DataFrame],
    image_directory: Optional[Path] = None,
) -> None:
    """
    Print a detailed breakdown of each partition's object-count distribution.

    Optionally checks which images are physically present on disk.

    Parameters
    ----------
    partitions : dict
        Output of :func:`partition_dataset`.
    image_directory : Path, optional
        Folder containing the actual images for availability checking.
    """
    if image_directory is None:
        image_directory = _RAW_STORAGE

    separator = "=" * 70
    print(f"\n{separator}")
    print("  DATASET PARTITION STATISTICS")
    print(separator)

    all_count_series = []

    for partition_name, partition_df in partitions.items():
        per_image_counts = partition_df.groupby("image_name").size()
        all_count_series.append(per_image_counts)

        print(f"\n  [{partition_name.upper()}]")
        print(f"    Total images     : {len(per_image_counts):>8,}")
        print(f"    Total annotations: {len(partition_df):>8,}")
        print("    Objects per image:")
        print(f"       Minimum  : {per_image_counts.min():>8}")
        print(f"       Maximum  : {per_image_counts.max():>8}")
        print(f"       Mean     : {per_image_counts.mean():>8.1f}")
        print(f"       Median   : {per_image_counts.median():>8.1f}")
        print(f"       Std Dev  : {per_image_counts.std():>8.1f}")

    combined_counts = pd.concat(all_count_series)
    total_annotations = sum(len(df) for df in partitions.values())
    print("\n  [OVERALL]")
    print(f"    Total images     : {len(combined_counts):>8,}")
    print(f"    Total annotations: {total_annotations:>8,}")
    print("    Objects per image:")
    print(f"       Minimum  : {combined_counts.min():>8}")
    print(f"       Maximum  : {combined_counts.max():>8}")
    print(f"       Mean     : {combined_counts.mean():>8.1f}")
    print(f"       Median   : {combined_counts.median():>8.1f}")
    print(f"       Std Dev  : {combined_counts.std():>8.1f}")

    # Image availability check
    all_referenced_images: set = set()
    for df in partitions.values():
        all_referenced_images.update(df["image_name"].unique())

    print("\n  [IMAGE AVAILABILITY]")
    if image_directory.exists():
        present = {
            fn for fn in all_referenced_images
            if (image_directory / fn).exists()
        }
        absent = all_referenced_images - present
        print(f"    Directory  : {image_directory}")
        print(
            f"    Present    : {len(present):>8,} / {len(all_referenced_images):,}"
        )
        print(f"    Missing    : {len(absent):>8,}")

        if absent and len(absent) <= 5:
            for filename in sorted(absent):
                print(f"      • {filename}")
        elif absent:
            sample = sorted(absent)[:3]
            for filename in sample:
                print(f"      • {filename}")
            print(f"      • … and {len(absent) - 3:,} more")

        if absent:
            print(
                "\n    ℹ Pipeline works on annotations alone — "
                "missing images are handled gracefully."
            )
    else:
        print(f"    Directory {image_directory} does not yet exist.")
        print("    ℹ Annotation-only mode — images are not required for splitting.")

    print(f"\n{separator}")


# ---------------------------------------------------------------------------
# Synthetic data loader
# ---------------------------------------------------------------------------


def load_synthetic_coco_annotations(
    annotations_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load COCO-format annotations produced by the synthetic data generator.

    Parameters
    ----------
    annotations_file : str, optional
        Path to the JSON file.  Defaults to ``data/synthetic/annotations.json``.

    Returns
    -------
    dict
        COCO-format annotation dictionary with 'images', 'annotations',
        'categories' keys.
    """
    if annotations_file is None:
        annotations_file = _SYNTHETIC_STORAGE / "annotations.json"

    if not Path(annotations_file).exists():
        raise FileNotFoundError(
            f"Synthetic annotations not found at {annotations_file}. "
            "Run the synthetic generator first: "
            "python -m ObjectVision.synthesis.generator"
        )

    with open(annotations_file) as json_file:
        coco_data = json.load(json_file)

    image_count = len(coco_data.get("images", []))
    print(
        f"[dataset_manager] Loaded synthetic annotations: {image_count} images"
    )
    return coco_data


# ---------------------------------------------------------------------------
# Image loader
# ---------------------------------------------------------------------------


def load_rgb_image(image_file_path: str):
    """
    Load a single image from disk and return it as an RGB numpy array.

    Returns None (with a warning) when the file does not exist, so that
    callers can decide how to handle missing images gracefully.

    Parameters
    ----------
    image_file_path : str
        Absolute or relative path to the image file.

    Returns
    -------
    np.ndarray or None
        HxWx3 uint8 RGB array, or None if file not found.
    """
    import numpy as np

    path = Path(image_file_path)
    if not path.exists():
        print(f"[dataset_manager] ⚠ Not found: {path.name}")
        return None
    return np.array(Image.open(path).convert("RGB"))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("=" * 70)
    print("  ObjectVision — Dataset Manager")
    print("=" * 70)

    # SKU-110K flow
    try:
        annotation_df = parse_annotation_file()
        filtered_df = filter_images_by_density(annotation_df)
        partitions_dict = partition_dataset(filtered_df)
        export_partition_metadata(partitions_dict)
        report_partition_statistics(partitions_dict)

    except FileNotFoundError as exc:
        print(f"\n⚠  {exc}")
        print("Place annotations CSV in data/raw/ or allow auto-download.\n")
    except RuntimeError as exc:
        print(f"\n⚠  {exc}\n")

    # Synthetic flow
    try:
        synth_data = load_synthetic_coco_annotations()
        print(
            f"Synthetic dataset: {len(synth_data.get('images', []))} images loaded."
        )
    except FileNotFoundError as exc:
        print(f"\n⚠  {exc}")

    print("\nDone.")
