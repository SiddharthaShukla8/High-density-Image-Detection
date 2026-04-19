"""
attention.py — Boundary + Density Dual Attention Block (BDDA)
==============================================================
Implements the novel BDDA architecture module that fuses deep feature
maps with classical vision maps (Density D and Edge E).

Mathematical Formulation:
  As = sigmoid(conv(F ⊕ D))   (Spatial/Density Attention)
  Ab = sigmoid(conv(F ⊕ E))   (Boundary/Edge Attention)
  F' = F ⊙ (As + Ab)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class BDDAAttentionBlock(nn.Module):
    """
    Boundary + Density Dual Attention Block.
    
    This block takes input feature maps and auxiliary maps (Edge and Density)
    to perform dual-path attention guidance.
    """

    def __init__(self, in_channels: int):
        super(BDDAAttentionBlock, self).__init__()
        
        # Spatial/Density Attention Path
        # F ⊕ D (Assume D is concatenated or broadcasted)
        self.density_conv = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Boundary/Edge Attention Path
        # F ⊕ E (Assume E is concatenated or broadcasted)
        self.edge_conv = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, density_map: torch.Tensor, edge_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Calculates the dual attention and applies it to the feature map x.
        
        Returns:
            x_out (F'): Enhanced feature map
            as_attn (As): Spatial/Density attention heatmap
            ab_attn (Ab): Boundary/Edge attention heatmap
        """
        # Ensure maps match x's resolution
        if density_map.shape[-2:] != x.shape[-2:]:
            density_map = F.interpolate(density_map, size=x.shape[-2:], mode='bilinear', align_corners=False)
        if edge_map.shape[-2:] != x.shape[-2:]:
            edge_map = F.interpolate(edge_map, size=x.shape[-2:], mode='bilinear', align_corners=False)
            
        # Spatial Attention: As = sigmoid(conv(F ⊕ D))
        as_feat = torch.cat([x, density_map], dim=1)
        as_attn = self.density_conv(as_feat)
        
        # Boundary Attention: Ab = sigmoid(conv(F ⊕ E))
        ab_feat = torch.cat([x, edge_map], dim=1)
        ab_attn = self.edge_conv(ab_feat)
        
        # Final: F' = F ⊙ (As + Ab)
        x_out = x * (as_attn + ab_attn)
        
        return x_out, as_attn, ab_attn

