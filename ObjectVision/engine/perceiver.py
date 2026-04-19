"""
perceiver.py — High-Density Object Perception Model with BDDA
==============================================================
Wraps torchvision Faster R-CNN and integrates the Boundary + Density
Dual Attention (BDDA) framework for research-grade performance.
"""

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms
from torchvision.models.detection.faster_rcnn import FasterRCNN

from ObjectVision.core.suppression import adaptive_suppression
from ObjectVision.engine.attention import BDDAAttentionBlock


class BDDADetector(nn.Module):
    """
    Enhanced Detector with Boundary + Density Dual Attention.
    
    Architecture:
      Backbone (ResNet/MobileNet) -> FPN -> BDDA -> ROI Heads
    """
    def __init__(self, backbone_name="resnet50"):
        super(BDDADetector, self).__init__()
        
        if backbone_name == "resnet50":
            self.base_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
        else:
            self.base_model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT")
            
        # Injected BDDA Block
        self.bdda = BDDAAttentionBlock(in_channels=256)
        
        # Auxiliary heads for Loss Calculation
        self.boundary_head = nn.Conv2d(256, 1, kernel_size=1)
        self.density_head = nn.Conv2d(256, 1, kernel_size=1)
        
    def forward(self, images, targets=None, density_priors=None, edge_priors=None):
        """
        Modified forward pass to include BDDA attention and hybrid loss.
        """
        if self.training and targets is None:
            raise ValueError("In training mode, targets must be passed.")

        # 1. Feature Extraction (Backbone + FPN)
        features = self.base_model.backbone(images.tensors)
        
        # 2. Apply BDDA Attention to each FPN level
        ordered_features = {}
        aux_predictions = []
        for k, f in features.items():
            level_density = density_priors if density_priors is not None else torch.zeros_like(f[:, :1, :, :])
            level_edge = edge_priors if edge_priors is not None else torch.zeros_like(f[:, :1, :, :])
            
            f_out, as_attn, ab_attn = self.bdda(f, level_density, level_edge)
            ordered_features[k] = f_out
            
            # Record predictions from auxiliary heads for loss
            if self.training and k == '0': # Focus loss on highest resolution level
                aux_predictions.append({
                    'pred_edge': self.boundary_head(f_out),
                    'pred_density': self.density_head(f_out),
                    'gt_edge': level_edge,
                    'gt_density': level_density
                })
            
        # 3. ROI Heads (Detection)
        if self.training:
            detections, detector_losses = self.base_model.roi_heads(ordered_features, self.base_model.rpn.proposals, images.image_sizes, targets)
            
            # --- Real Hybrid Loss Implementation ---
            if aux_predictions:
                aux = aux_predictions[0]
                # MSE regression to guide feature alignment
                detector_losses["loss_boundary"] = F.mse_loss(aux['pred_edge'], aux['gt_edge'])
                detector_losses["loss_density"] = F.mse_loss(aux['pred_density'], aux['gt_density'])
            
            return detector_losses
        else:
            detections, _ = self.base_model.roi_heads(ordered_features, self.base_model.rpn.proposals, images.image_sizes, targets)
            return detections



class CrowdPerceptionModel:
    """
    Top-level wrapper for the BDDADetector with Soft-NMS post-processing.
    """
    def __init__(self, backbone="resnet50", strategy="soft_gaussian", sigma=0.5, threshold=0.3, device="cpu"):
        self.device = torch.device(device)
        self.detector = BDDADetector(backbone).to(self.device)
        self.strategy = strategy
        self.sigma = sigma
        self.threshold = threshold
        self.transforms = transforms.Compose([transforms.ToTensor()])

    def infer(self, image_path):
        self.detector.eval()
        img = Image.open(image_path).convert("RGB")
        img_tensor = self.transforms(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Faster R-CNN expects a list of images or an ImageList
            from torchvision.models.detection.image_list import ImageList
            img_list = ImageList(img_tensor, [(img.height, img.width)])
            raw_output = self.detector(img_list)[0]
            
        boxes = raw_output["boxes"].cpu()
        scores = raw_output["scores"].cpu()
        labels = raw_output["labels"].cpu()
        
        # Apply Soft-NMS
        from ObjectVision.core.suppression import adaptive_suppression
        kept, new_scores = adaptive_suppression(
            boxes, scores, gaussian_sigma=self.sigma, min_confidence=self.threshold, strategy=self.strategy.replace('soft_', '')
        )
        
        return boxes[kept], new_scores, labels[kept]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    args = parser.parse_args()
    
    model = CrowdPerceptionModel()
    boxes, scores, labels = model.infer(args.image)
    print(f"Detected {len(boxes)} objects with BDDA Attention.")

if __name__ == "__main__":
    main()
