"""
interpretability.py — Explainability & Technical Validation
===========================================================
Implements Grad-CAM and Attention Map visualizations to validate
the BDDA model's focus in high-density scenes.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image


class InterpretabilityEngine:
    """
    Generates Grad-CAM and BDDA Attention maps for detection results.
    """

    def __init__(self, model_wrapper, device="cpu"):
        self.model = model_wrapper.detector
        self.device = torch.device(device)
        self.gradients = None
        self.activations = None

    def _hook_gradients(self, grad):
        self.gradients = grad

    def _hook_activations(self, module, input, output):
        self.activations = output

    def get_bdda_attention_maps(self, image_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extracts the Spatial (As) and Boundary (Ab) attention maps from the BDDA block.
        """
        self.model.eval()
        img = Image.open(image_path).convert("RGB")
        img_t = torch.from_numpy(np.array(img).transpose(2, 0, 1)).float() / 255.0
        img_t = img_t.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            from torchvision.models.detection.image_list import ImageList
            img_list = ImageList(img_t, [(img.height, img.width)])
            
            # Forward pass through backbone to get features
            features = self.model.base_model.backbone(img_list.tensors)
            
            # Apply BDDA to highest resolution level
            f0 = features['0']
            _, as_attn, ab_attn = self.model.bdda(f0, torch.zeros_like(f0[:, :1, :, :]), torch.zeros_like(f0[:, :1, :, :]))
            
        return as_attn.cpu().squeeze().numpy(), ab_attn.cpu().squeeze().numpy()


    def generate_gradcam(self, image_path, target_class=1):
        """
        Compute Grad-CAM for the backbone features.
        """
        self.model.eval()
        img = Image.open(image_path).convert("RGB")
        img_t = torch.from_numpy(np.array(img).transpose(2, 0, 1)).float() / 255.0
        img_t = img_t.unsqueeze(0).to(self.device)

        # Hook onto the last layer of the FPN or Backbone
        # For ResNet50-FPN, we hook onto features['0']
        features = self.model.base_model.backbone(img_t)
        target_layer = features['0']
        
        target_layer.register_hook(self._hook_gradients)
        self.activations = target_layer

        # Forward pass through ROI heads to get a score
        # (Simplified for visualization: we sum the feature map as a proxy)
        score = target_layer.sum()
        self.model.zero_grad()
        score.backward()

        grads = self.gradients.cpu().data.numpy()
        pooled_grads = np.mean(grads, axis=(0, 2, 3))
        
        acts = self.activations.cpu().data.numpy()[0]
        for i in range(acts.shape[0]):
            acts[i, :, :] *= pooled_grads[i]
            
        heatmap = np.mean(acts, axis=0)
        heatmap = np.maximum(heatmap, 0)
        heatmap /= (np.max(heatmap) + 1e-8)
        
        return heatmap

    def plot_comparison(self, image_path, heatmap, save_path=None):
        """
        Plot original image vs Grad-CAM heatmap.
        """
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        heatmap_resize = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resize), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        
        superimposed = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
        
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.title("Original Image")
        plt.imshow(img)
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.title("Backbone Grad-CAM (Density Focus)")
        plt.imshow(superimposed)
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            print(f"[interpretability] Saved diagnostic plot → {save_path}")
        else:
            plt.show()
