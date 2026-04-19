"""
edge_processor.py — Lightweight ONNX-Based Edge Inference
==========================================================
LightweightEdgeProcessor runs a quantised ONNX export of the
detection model on resource-constrained hardware (Jetson Nano,
Raspberry Pi, mobile), applies Soft-NMS, and packages results
into a compact payload for cloud transmission.

CLI Usage
---------
  python -m ObjectVision.services.edge_processor                  # demo
  python -m ObjectVision.services.edge_processor --export-only    # ONNX export
  python -m ObjectVision.services.edge_processor --benchmark      # latency
"""

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Filesystem paths
# ---------------------------------------------------------------------------
_PKG_ROOT = Path(__file__).resolve().parent.parent.parent
_MODELS_STORE = _PKG_ROOT / "ObjectVision" / "models_store"
_SYNTH_DATA_DIR = _PKG_ROOT / "data" / "synthetic"


def _ensure_dirs() -> None:
    """Create required output directories if absent."""
    _MODELS_STORE.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# LightweightEdgeProcessor
# ---------------------------------------------------------------------------


class LightweightEdgeProcessor:
    """
    ONNX Runtime inference pipeline for edge deployment.

    Supports INT8/FP16 quantisation and Soft-NMS post-processing.
    Results are compressed into a minimal JSON payload for cloud
    uplink, minimising bandwidth consumption.

    Parameters
    ----------
    onnx_model_path : str or Path
        Location of the exported ``.onnx`` model file.
    suppression_mode : str
        Score suppression strategy: 'soft_gaussian', 'soft_linear', or 'hard'.
    decay_sigma : float
        Gaussian width for Soft-NMS decay.
    score_cutoff : float
        Minimum score for a detection to appear in the output.
    frame_resolution : tuple of (int, int)
        Target (height, width) for input resizing before ONNX inference.
    """

    _SUPPRESSION_MODE_MAP: Dict[str, str] = {
        "soft_gaussian": "gaussian",
        "soft_linear": "linear",
        "hard": "hard",
    }

    def __init__(
        self,
        onnx_model_path: str = "model.onnx",
        suppression_mode: str = "soft_gaussian",
        decay_sigma: float = 0.5,
        score_cutoff: float = 0.3,
        frame_resolution: Tuple[int, int] = (320, 320),
    ) -> None:
        self.onnx_model_path = Path(onnx_model_path)
        self.suppression_mode = suppression_mode
        self.decay_sigma = decay_sigma
        self.score_cutoff = score_cutoff
        self.frame_resolution = frame_resolution
        self._ort_session = None

        # Cached original frame dimensions (set during preprocess)
        self._source_height: int = 0
        self._source_width: int = 0

    # ------------------------------------------------------------------ #
    # ONNX Export                                                          #
    # ------------------------------------------------------------------ #

    @staticmethod
    def export_onnx_model(
        pytorch_model,
        destination_path: str,
        target_resolution: Tuple[int, int] = (320, 320),
        onnx_opset: int = 11,
    ) -> str:
        """
        Serialise a PyTorch detection model to ONNX format.

        Parameters
        ----------
        pytorch_model : torch.nn.Module
            Pretrained or fine-tuned detection network.
        destination_path : str
            File path for the exported ``.onnx`` file.
        target_resolution : (H, W)
            Spatial dimensions of the dummy export input.
        onnx_opset : int
            ONNX operator set version.

        Returns
        -------
        str
            Absolute path to the saved ONNX file.
        """
        import torch

        out_path = Path(destination_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        pytorch_model.eval()
        active_device = next(pytorch_model.parameters()).device
        dummy_frame = torch.randn(1, 3, *target_resolution).to(active_device)

        print(f"[edge] Exporting ONNX model → {out_path}")
        print(f"       Resolution: {target_resolution}  Opset: {onnx_opset}")

        torch.onnx.export(
            pytorch_model,
            (dummy_frame,),
            str(out_path),
            opset_version=onnx_opset,
            input_names=["images"],
            output_names=["boxes", "labels", "scores"],
            dynamic_axes={
                "images": {0: "batch_size"},
                "boxes": {0: "num_detections"},
                "labels": {0: "num_detections"},
                "scores": {0: "num_detections"},
            },
        )

        file_size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[edge] ✓ Export complete ({file_size_mb:.1f} MB)")
        return str(out_path)

    # ------------------------------------------------------------------ #
    # Frame normalisation                                                  #
    # ------------------------------------------------------------------ #

    def normalise_frame(self, raw_image) -> np.ndarray:
        """
        Prepare an input frame for ONNX inference.

        Processing steps: load → resize → RGB conversion → channel-first
        float32 normalisation to [0, 1] → batch dimension expansion.

        Parameters
        ----------
        raw_image : str, Path, or np.ndarray
            Source frame as a file path or BGR numpy array.

        Returns
        -------
        np.ndarray, shape (1, 3, H, W)
            Ready-to-infer float32 tensor.
        """
        if isinstance(raw_image, (str, Path)):
            loaded = cv2.imread(str(raw_image))
            if loaded is None:
                raise FileNotFoundError(f"Cannot read frame: {raw_image}")
        else:
            loaded = raw_image.copy()

        self._source_height, self._source_width = loaded.shape[:2]

        target_h, target_w = self.frame_resolution
        resized = cv2.resize(loaded, (target_w, target_h))

        rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        channel_first = rgb_frame.transpose(2, 0, 1).astype(np.float32) / 255.0

        return np.expand_dims(channel_first, axis=0)

    # ------------------------------------------------------------------ #
    # ONNX session management                                              #
    # ------------------------------------------------------------------ #

    def _initialise_ort_session(self) -> None:
        """Load the ONNX model into an ORT inference session."""
        try:
            import onnxruntime as ort
        except ImportError:
            print("[edge] ⚠ onnxruntime not installed. Run: pip install onnxruntime")
            raise

        if not self.onnx_model_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at: {self.onnx_model_path}"
            )

        execution_providers = ["CPUExecutionProvider"]
        try:
            if ort.get_device() == "GPU":
                execution_providers.insert(0, "CUDAExecutionProvider")
        except Exception:
            pass

        self._ort_session = ort.InferenceSession(
            str(self.onnx_model_path), providers=execution_providers
        )
        print(f"[edge] ✓ ORT session loaded: {self.onnx_model_path.name}")

    # ------------------------------------------------------------------ #
    # Inference                                                            #
    # ------------------------------------------------------------------ #

    def run(self, raw_image) -> Tuple[np.ndarray, np.ndarray]:
        """
        Execute the full edge pipeline: normalise → ONNX → Soft-NMS.

        Parameters
        ----------
        raw_image : str, Path, or np.ndarray
            Input frame.

        Returns
        -------
        detected_boxes : np.ndarray, shape (K, 4)  [x1, y1, x2, y2]
        detection_scores : np.ndarray, shape (K,)
        """
        if self._ort_session is None:
            self._initialise_ort_session()

        preprocessed = self.normalise_frame(raw_image)

        input_node_name = self._ort_session.get_inputs()[0].name
        raw_outputs = self._ort_session.run(None, {input_node_name: preprocessed})

        # Parse ONNX output format
        proposal_boxes, proposal_scores = self._extract_proposals(raw_outputs)

        if len(proposal_boxes) == 0:
            return np.empty((0, 4)), np.empty(0)

        # Scale boxes back to original resolution
        rescaled_boxes = self._rescale_boxes(proposal_boxes)

        # Apply adaptive suppression
        from ObjectVision.core.suppression import suppression_numpy_adapter

        resolved_strategy = self._SUPPRESSION_MODE_MAP.get(
            self.suppression_mode, "gaussian"
        )
        surviving_indices, refined_scores = suppression_numpy_adapter(
            rescaled_boxes,
            proposal_scores,
            gaussian_sigma=self.decay_sigma,
            min_confidence=self.score_cutoff,
            strategy=resolved_strategy,
        )

        if len(surviving_indices) == 0:
            return np.empty((0, 4)), np.empty(0)

        return rescaled_boxes[surviving_indices], refined_scores

    def _extract_proposals(
        self, ort_outputs
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Parse ONNX Runtime outputs into (boxes, scores) arrays."""
        if len(ort_outputs) >= 3:
            raw_boxes = ort_outputs[0]   # (N, 4)
            raw_scores = ort_outputs[2]  # (N,)
        elif len(ort_outputs) == 2:
            raw_boxes, raw_scores = ort_outputs[0], ort_outputs[1]
        else:
            raw_boxes = ort_outputs[0]
            raw_scores = np.ones(len(raw_boxes), dtype=np.float32)

        return raw_boxes, raw_scores

    def _rescale_boxes(self, boxes: np.ndarray) -> np.ndarray:
        """Scale ONNX output boxes from model resolution to original frame size."""
        scale_x = self._source_width / self.frame_resolution[1]
        scale_y = self._source_height / self.frame_resolution[0]
        rescaled = boxes.copy()
        rescaled[:, [0, 2]] *= scale_x
        rescaled[:, [1, 3]] *= scale_y
        return rescaled

    # ------------------------------------------------------------------ #
    # Payload compression                                                  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def package_for_uplink(
        detected_boxes: np.ndarray,
        detection_scores: np.ndarray,
        confidence_threshold: float = 0.5,
        max_detections: int = 50,
    ) -> Dict[str, Any]:
        """
        Compress detection results into a minimal JSON-serialisable payload.

        Filters by confidence, ranks by score, and truncates to ``max_detections``
        before packaging.  Includes summary statistics for quick server-side triage.

        Parameters
        ----------
        detected_boxes : np.ndarray (K, 4)
        detection_scores : np.ndarray (K,)
        confidence_threshold : float
            Only include detections above this score.
        max_detections : int
            Upper limit on detections included in the payload.

        Returns
        -------
        dict
            Keys: object_count, regions, confidence_scores, summary_stats,
            payload_bytes_estimate.
        """
        qualifying_mask = detection_scores >= confidence_threshold
        filtered_boxes = detected_boxes[qualifying_mask]
        filtered_scores = detection_scores[qualifying_mask]

        descending_order = np.argsort(-filtered_scores)[:max_detections]
        top_boxes = filtered_boxes[descending_order]
        top_scores = filtered_scores[descending_order]

        payload_preview = {
            "r": top_boxes.round(1).tolist(),
            "s": top_scores.round(4).tolist(),
        }

        return {
            "object_count": int(len(top_boxes)),
            "regions": top_boxes.round(1).tolist(),
            "confidence_scores": top_scores.round(4).tolist(),
            "summary_stats": {
                "min": float(top_scores.min()) if len(top_scores) else 0.0,
                "max": float(top_scores.max()) if len(top_scores) else 0.0,
                "mean": float(top_scores.mean()) if len(top_scores) else 0.0,
            },
            "payload_bytes_estimate": len(json.dumps(payload_preview)),
        }

    # ------------------------------------------------------------------ #
    # Latency benchmark                                                    #
    # ------------------------------------------------------------------ #

    def measure_latency(
        self,
        sample_image,
        trial_count: int = 50,
    ) -> Dict[str, Any]:
        """
        Profile edge inference latency over repeated runs.

        Falls back to preprocessing-only timing when the ONNX model
        is unavailable (e.g., during CI without a trained model).

        Returns
        -------
        dict with keys: avg_latency_ms, fps, peak_memory_mb,
            trial_count, model_name, frame_resolution, suppression_mode
        """
        import resource

        if self._ort_session is None:
            try:
                self._initialise_ort_session()
            except (FileNotFoundError, ImportError):
                return self._fallback_latency_report(sample_image, trial_count)

        # Warmup runs
        for _ in range(3):
            try:
                self.run(sample_image)
            except Exception:
                return self._fallback_latency_report(sample_image, trial_count)

        # Timed runs
        elapsed_times = []
        for _ in range(trial_count):
            start = time.perf_counter()
            self.run(sample_image)
            elapsed_times.append(time.perf_counter() - start)

        avg_ms = float(np.mean(elapsed_times)) * 1000
        mem_usage = resource.getrusage(resource.RUSAGE_SELF)
        peak_mb = mem_usage.ru_maxrss / (1024 * 1024)

        return {
            "avg_latency_ms": round(avg_ms, 2),
            "fps": round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0,
            "peak_memory_mb": round(peak_mb, 1),
            "trial_count": trial_count,
            "model_name": self.onnx_model_path.name,
            "frame_resolution": list(self.frame_resolution),
            "suppression_mode": self.suppression_mode,
        }

    def _fallback_latency_report(
        self, sample_image, trial_count: int
    ) -> Dict[str, Any]:
        """Return preprocessing-only latency when ONNX is unavailable."""
        elapsed_times = []
        for _ in range(trial_count):
            start = time.perf_counter()
            if not isinstance(sample_image, np.ndarray):
                self.normalise_frame(sample_image)
            elapsed_times.append(time.perf_counter() - start)

        avg_ms = float(np.mean(elapsed_times)) * 1000
        return {
            "avg_latency_ms": round(avg_ms, 2),
            "fps": round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0,
            "peak_memory_mb": 0.0,
            "trial_count": trial_count,
            "model_name": "preprocess_only (no ONNX available)",
            "frame_resolution": list(self.frame_resolution),
            "suppression_mode": self.suppression_mode,
            "note": "ONNX model unavailable; only preprocessing was timed",
        }

    def __repr__(self) -> str:
        return (
            f"LightweightEdgeProcessor("
            f"model={self.onnx_model_path.name}, "
            f"mode={self.suppression_mode}, "
            f"σ={self.decay_sigma}, "
            f"resolution={self.frame_resolution})"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """Demonstrate the edge inference pipeline from the command line."""
    _ensure_dirs()

    parser = argparse.ArgumentParser(
        description="LightweightEdgeProcessor — ONNX inference demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument(
        "--resolution", type=int, nargs=2, default=[320, 320],
        help="Model input resolution (H W)"
    )
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()

    target_resolution = tuple(args.resolution)

    # Locate a test image
    if args.image:
        test_frame = args.image
    else:
        img_dir = _SYNTH_DATA_DIR / "images"
        test_frame = None
        if img_dir.exists():
            available_frames = list(img_dir.glob("*.png"))
            if available_frames:
                test_frame = str(available_frames[0])

    # ONNX export
    onnx_dest = _MODELS_STORE / "mobilenet_v3_edge.onnx"

    if args.export_only or not onnx_dest.exists():
        print("\n=== ONNX Export ===")
        try:
            import torchvision
            backbone = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
                weights=(
                    torchvision.models.detection
                    .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
                )
            )
            backbone.eval()
            LightweightEdgeProcessor.export_onnx_model(
                backbone, str(onnx_dest), target_resolution
            )
        except Exception as exc:
            print(f"[edge] ⚠ Export failed: {exc}")
            traceback.print_exc()

    if args.export_only:
        return

    # Pipeline demo
    print("\n=== Edge Inference Pipeline ===")
    edge_pipeline = LightweightEdgeProcessor(
        onnx_model_path=str(onnx_dest),
        suppression_mode="soft_gaussian",
        decay_sigma=0.5,
        frame_resolution=target_resolution,
    )
    print(edge_pipeline)

    if test_frame:
        print(f"\nFrame: {test_frame}")
        try:
            det_boxes, det_scores = edge_pipeline.run(test_frame)
            print(f"Detections: {len(det_boxes)}")

            payload = edge_pipeline.package_for_uplink(det_boxes, det_scores)
            print("\nUplink payload summary:")
            print(f"  Count       : {payload['object_count']}")
            print(f"  Payload est : {payload['payload_bytes_estimate']} bytes")
            print(f"  Confidence  : {payload['summary_stats']}")
        except Exception as exc:
            print(f"[edge] Inference failed: {exc}")

        if args.benchmark:
            print(f"\n=== Latency Benchmark ({args.trials} trials) ===")
            latency_report = edge_pipeline.measure_latency(
                test_frame, trial_count=args.trials
            )
            for key, value in latency_report.items():
                print(f"  {key}: {value}")

    # Server tier preview
    print("\n=== Cloud Refinement Layer ===")
    from ObjectVision.services.cloud_refiner import CloudRefinementLayer
    cloud_layer = CloudRefinementLayer(backbone_model="resnet50")
    print(cloud_layer)
    print("(Cloud refinement requires a running full model — see cloud_refiner.py)")
    print()


if __name__ == "__main__":
    main()
