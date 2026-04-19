"""
run_training.py — Fine-Tune Faster R-CNN on Synthetic Dataset
==============================================================
Loads the COCO-format synthetic dataset, builds a Faster R-CNN
with a two-class head (background + object), and trains for a
configurable number of epochs.  The trained weights are saved to
the models_store directory.

Usage
-----
  python -m ObjectVision.runner.run_training
  python -m ObjectVision.runner.run_training --epochs 5 --batch_size 4
  python -m ObjectVision.runner.run_training --device cuda
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF


# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
_PKG_ROOT = Path(__file__).resolve().parent.parent.parent
_SYNTHETIC_DATA_ROOT = _PKG_ROOT / "data" / "synthetic"
_MODEL_CHECKPOINT_DIR = _PKG_ROOT / "ObjectVision" / "models_store"


# ===========================================================================
# Dataset wrapper
# ===========================================================================


class SyntheticAnnotationDataset(Dataset):
    """
    PyTorch Dataset wrapping the COCO-format synthetic detection data.

    Each item yields:
      image_tensor : float32 Tensor [3, H, W]
      target_dict  : {boxes, labels, image_id}
    """

    def __init__(self, augmentation_fn=None) -> None:
        self.augmentation_fn = augmentation_fn
        self.image_folder = _SYNTHETIC_DATA_ROOT / "images"

        annotation_file = _SYNTHETIC_DATA_ROOT / "annotations.json"
        with open(annotation_file) as fp:
            self._coco_data = json.load(fp)

        # Sorted list of filenames for indexed access
        self._image_filenames = sorted(os.listdir(self.image_folder))

        # Build bidirectional id ↔ filename mappings
        self._id_to_filename = {
            img_record["id"]: img_record["file_name"]
            for img_record in self._coco_data["images"]
        }
        self._filename_to_id = {
            img_record["file_name"]: img_record["id"]
            for img_record in self._coco_data["images"]
        }

        # Group annotations by image id
        self._annotations_by_id: dict = {}
        for ann in self._coco_data["annotations"]:
            img_id = ann["image_id"]
            self._annotations_by_id.setdefault(img_id, []).append(ann)

    def __len__(self) -> int:
        return len(self._image_filenames)

    def __getitem__(self, array_index: int):
        filename = self._image_filenames[array_index]
        img_path = os.path.join(self.image_folder, filename)
        pil_image = Image.open(img_path).convert("RGB")

        image_id = self._filename_to_id[filename]
        raw_annotations = self._annotations_by_id.get(image_id, [])

        # Convert COCO bbox [x, y, w, h] → xyxy format
        box_list = []
        category_list = []
        for ann in raw_annotations:
            bx, by, bw, bh = ann["bbox"]
            box_list.append([bx, by, bx + bw, by + bh])
            category_list.append(1)  # all objects share category 1

        box_tensor = torch.as_tensor(box_list, dtype=torch.float32)
        label_tensor = torch.as_tensor(category_list, dtype=torch.int64)
        image_id_tensor = torch.tensor([image_id])

        target = {
            "boxes": box_tensor,
            "labels": label_tensor,
            "image_id": image_id_tensor,
        }

        if self.augmentation_fn is not None:
            pil_image = self.augmentation_fn(pil_image, target)
        else:
            pil_image = TF.to_tensor(pil_image)

        return pil_image, target


# ===========================================================================
# Model factory
# ===========================================================================


def build_detection_model(num_output_classes: int) -> torch.nn.Module:
    """
    Construct a Faster R-CNN with ResNet-50 FPN backbone and a custom head.

    Replaces the original COCO-pretrained classification head with a new
    ``FastRCNNPredictor`` sized for ``num_output_classes``.

    Parameters
    ----------
    num_output_classes : int
        Total classes including background (typically 2 for binary detection).

    Returns
    -------
    torch.nn.Module
        Fully-initialised detection model.
    """
    base_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT"
    )
    feature_dim = base_model.roi_heads.box_predictor.cls_score.in_features
    base_model.roi_heads.box_predictor = FastRCNNPredictor(
        feature_dim, num_output_classes
    )
    return base_model


# ===========================================================================
# Training routine
# ===========================================================================


def execute_training_run(
    num_epochs: int = 1,
    batch_size: int = 2,
    learning_rate: float = 0.005,
    sgd_momentum: float = 0.9,
    weight_decay: float = 0.0005,
    compute_device: str = "cpu",
) -> None:
    """
    Run the full training loop and persist the final model weights.

    Parameters
    ----------
    num_epochs : int
        Number of full passes over the training data.
    batch_size : int
        Images per mini-batch.
    learning_rate : float
        SGD learning rate.
    sgd_momentum : float
        SGD momentum coefficient.
    weight_decay : float
        L2 regularisation weight.
    compute_device : str
        'cpu' or 'cuda'.
    """
    torch_device = torch.device(compute_device)

    annotation_file = _SYNTHETIC_DATA_ROOT / "annotations.json"
    if not annotation_file.exists():
        print(
            "[run_training] Synthetic annotations not found. "
            "Generate the dataset first."
        )
        return

    # Build dataset and loader
    training_dataset = SyntheticAnnotationDataset()
    training_loader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: tuple(zip(*batch)),
    )

    # 2 classes: 0 = background, 1 = generic object
    detection_model = build_detection_model(num_output_classes=2)
    detection_model.to(torch_device)

    # Optimiser — only tune trainable parameters
    trainable_params = [
        p for p in detection_model.parameters() if p.requires_grad
    ]
    optimiser = torch.optim.SGD(
        trainable_params,
        lr=learning_rate,
        momentum=sgd_momentum,
        weight_decay=weight_decay,
    )

    print("[run_training] Starting training…")
    for epoch_idx in range(num_epochs):
        detection_model.train()

        for batch_idx, (image_batch, target_batch) in enumerate(training_loader):
            images_on_device = [img.to(torch_device) for img in image_batch]
            targets_on_device = [
                {k: v.to(torch_device) for k, v in t.items()}
                for t in target_batch
            ]

            # Forward pass — model returns loss dict in training mode
            loss_components = detection_model(images_on_device, targets_on_device)
            combined_loss = sum(loss_components.values())

            optimiser.zero_grad()
            combined_loss.backward()
            optimiser.step()

            if batch_idx % 10 == 0:
                print(
                    f"  Epoch {epoch_idx:>2}  |  "
                    f"Batch {batch_idx:>4}  |  "
                    f"Loss {combined_loss.item():.4f}"
                )

    # Persist weights
    _MODEL_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = _MODEL_CHECKPOINT_DIR / "fasterrcnn_trained.pth"
    torch.save(detection_model.state_dict(), checkpoint_path)
    print(f"\n[run_training] ✓ Model weights saved → {checkpoint_path}")


# ===========================================================================
# CLI
# ===========================================================================


def main() -> None:
    """Parse command-line arguments and launch the training run."""
    arg_parser = argparse.ArgumentParser(
        description="Fine-tune Faster R-CNN on synthetic dense-object data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    arg_parser.add_argument("--epochs", type=int, default=1)
    arg_parser.add_argument("--batch_size", type=int, default=2)
    arg_parser.add_argument("--lr", type=float, default=0.005)
    arg_parser.add_argument("--device", type=str, default="cpu")
    cli_args = arg_parser.parse_args()

    execute_training_run(
        num_epochs=cli_args.epochs,
        batch_size=cli_args.batch_size,
        learning_rate=cli_args.lr,
        compute_device=cli_args.device,
    )


if __name__ == "__main__":
    main()
