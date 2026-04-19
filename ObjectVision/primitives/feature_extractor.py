"""
feature_extractor.py — Distance Transform Peak Encoding
========================================================
Implements the 'Distance Transform Peak Encoding' feature engineering
breakthrough. This provides a spatial prior for overlapping objects
by converting binary segmentation masks into distance maps where
peaks represent object centers.
"""

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.feature import peak_local_max


class DistancePeakExtractor:
    """
    Extracts distance transform heatmaps and peak coordinates from images/masks.
    
    This helps the deep learning model learn instance separation by providing
    an explicit 'center-ness' signal.
    """

    def __init__(self, min_distance: int = 10, threshold_abs: float = 0.2):
        self.min_distance = min_distance
        self.threshold_abs = threshold_abs

    def compute_distance_heatmap(self, binary_mask: np.ndarray) -> np.ndarray:
        """
        Compute the Euclidean Distance Transform (EDT) of a binary mask.
        The intensity at each pixel represents its distance to the nearest background pixel.
        """
        if binary_mask.max() > 1:
            binary_mask = (binary_mask > 0).astype(np.float32)
        
        dist_map = distance_transform_edt(binary_mask)
        # Normalize to [0, 1]
        if dist_map.max() > 0:
            dist_map = dist_map / dist_map.max()
        return dist_map.astype(np.float32)

    def extract_peaks(self, dist_map: np.ndarray) -> np.ndarray:
        """
        Find local maxima in the distance map which correspond to object centers.
        """
        peaks = peak_local_max(
            dist_map, 
            min_distance=self.min_distance, 
            threshold_abs=self.threshold_abs
        )
        return peaks  # (N, 2) coords in (row, col)

    def generate_peak_heatmap(self, shape: tuple, peaks: np.ndarray, sigma: float = 2.0) -> np.ndarray:
        """
        Create a smooth Gaussian heatmap with peaks at the detected object centers.
        """
        heatmap = np.zeros(shape, dtype=np.float32)
        for r, c in peaks:
            # Draw a small Gaussian blob at each peak
            # For simplicity, we can use cv2.circle then GaussianBlur
            cv2.circle(heatmap, (c, r), int(sigma * 2), 1.0, -1)
        
        if heatmap.max() > 0:
            heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigma)
            # Re-normalize
            heatmap = heatmap / (heatmap.max() + 1e-6)
        
        return heatmap

    def get_hybrid_input_channels(self, image_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        """
        Generate the multi-channel 'Hybrid Input' for the DL model.
        Channels: [B, G, R, Edge, Distance, DensityPeak]
        """
        grey = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(grey, 50, 150).astype(np.float32) / 255.0
        
        dist_map = self.compute_distance_heatmap(binary_mask)
        peaks = self.extract_peaks(dist_map)
        peak_heatmap = self.generate_peak_heatmap(binary_mask.shape, peaks)
        
        # Stack all signals
        hybrid = np.stack([
            image_bgr[:, :, 0].astype(np.float32) / 255.0,
            image_bgr[:, :, 1].astype(np.float32) / 255.0,
            image_bgr[:, :, 2].astype(np.float32) / 255.0,
            edges,
            dist_map,
            peak_heatmap
        ], axis=0)
        
        return hybrid
