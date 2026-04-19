"""
cloud_refiner.py — Server-Side Detection Refinement
=====================================================
CloudRefinementLayer accepts compressed ROI payloads from edge
devices and optionally re-runs a full-precision detection model
on the complete frame for accuracy improvement.
"""

from typing import Any, Dict, Optional


class CloudRefinementLayer:
    """
    High-fidelity server-side detection refinement component.

    Receives the compact payload produced by
    :class:`~ObjectVision.services.edge_processor.LightweightEdgeProcessor`,
    and optionally re-detects on the full-resolution image using the
    complete backbone model for improved accuracy.

    Parameters
    ----------
    backbone_model : str
        Backbone for the full server model.  'resnet50' or 'mobilenet_v3'.
    suppression_strategy : str
        NMS strategy for the server-side pass.
    decay_sigma : float
        Gaussian decay width for server-side Soft-NMS.
    confidence_floor : float
        Minimum score for server-side detections.
    """

    def __init__(
        self,
        backbone_model: str = "resnet50",
        suppression_strategy: str = "soft_gaussian",
        decay_sigma: float = 0.5,
        confidence_floor: float = 0.3,
    ) -> None:
        self.backbone_model = backbone_model
        self.suppression_strategy = suppression_strategy
        self.decay_sigma = decay_sigma
        self.confidence_floor = confidence_floor
        self._full_detector = None

    def _load_full_model(self) -> None:
        """Lazy-initialise the CrowdPerceptionModel on first use."""
        from ObjectVision.engine.perceiver import CrowdPerceptionModel

        self._full_detector = CrowdPerceptionModel(
            network_backbone=self.backbone_model,
            suppression_strategy=self.suppression_strategy,
            gaussian_decay=self.decay_sigma,
            confidence_floor=self.confidence_floor,
        )
        self._full_detector.initialise()

    def refine(
        self,
        edge_payload: Dict[str, Any],
        full_resolution_image: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Merge edge results with optional full-model re-detection.

        Parameters
        ----------
        edge_payload : dict
            Compressed payload from
            :meth:`~LightweightEdgeProcessor.package_for_uplink`.
        full_resolution_image : optional
            If provided and the full model is loaded, run a second
            complete detection pass for higher accuracy.

        Returns
        -------
        dict
            ``refined_count``, ``edge_count``, ``count_delta``,
            ``refined_regions``, ``refined_scores``, ``refinement_method``.
        """
        edge_regions = edge_payload.get("regions", [])
        edge_scores = edge_payload.get("confidence_scores", [])
        edge_count = edge_payload.get("object_count", 0)

        if full_resolution_image is not None and self._full_detector is not None:
            boxes, scores, _ = self._full_detector.infer(full_resolution_image)
            refined_count = int(len(boxes))
            return {
                "refined_count": refined_count,
                "edge_count": edge_count,
                "count_delta": refined_count - edge_count,
                "refined_regions": (
                    boxes.tolist() if hasattr(boxes, "tolist") else list(boxes)
                ),
                "refined_scores": (
                    scores.tolist() if hasattr(scores, "tolist") else list(scores)
                ),
                "refinement_method": f"cloud_{self.backbone_model}",
            }

        # Passthrough — accept edge results as-is
        return {
            "refined_count": edge_count,
            "edge_count": edge_count,
            "count_delta": 0,
            "refined_regions": edge_regions,
            "refined_scores": edge_scores,
            "refinement_method": "passthrough (no full image supplied)",
        }

    def __repr__(self) -> str:
        return (
            f"CloudRefinementLayer("
            f"backbone='{self.backbone_model}', "
            f"strategy='{self.suppression_strategy}')"
        )
