"""SAHI-compatible DetectionModel wrapper for ONNX exports.

Expected ONNX output layout:
  output[0]  dets    [1, N, 4]  normalized cx cy w h
  output[1]  labels  [1, N, C]  raw logits (C=1 → single-class sigmoid; C>1 → multi-class)
  output[2]  (optional) class logits  [1, N, C]
"""

from __future__ import annotations

import json
import logging
from calendar import error
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sahi.models.base import DetectionModel
from sahi.prediction import ObjectPrediction

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Module-level helpers (ported from the reference implementation)
# ---------------------------------------------------------------------------

def _preprocess_tile(image_bgr: np.ndarray, image_size: int) -> np.ndarray:
    """Resize a BGR tile to ``image_size`` and apply ImageNet normalization.

    Returns float32 NCHW tensor ``[1, 3, H, W]``.
    """
    tile = cv2.resize(image_bgr, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    tile = tile[:, :, ::-1].astype(np.float32) / 255.0  # BGR→RGB
    tile = (tile - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.transpose(tile, (2, 0, 1))[np.newaxis, ...]


def _decode_outputs(
    outputs: list[np.ndarray],
    *,
    tile_h: int,
    tile_w: int,
    confidence_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode RF-DETR ONNX outputs into tile-local xyxy boxes, scores, class ids.

    Coordinates are in the *tile* frame; SAHI applies ``shift_amount`` to map
    them back to the full image.

    Returns (xyxy, scores, class_ids) filtered to >= confidence_threshold.
    """
    _empty = (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.int64),
    )
    if not outputs:
        return _empty

    # --- boxes: output[0] ---
    dets = np.asarray(outputs[0])
    if dets.ndim == 3:
        dets = dets[0]
    if dets.ndim != 2 or dets.shape[-1] != 4:
        logger.warning("Unexpected RF-DETR box shape %s", getattr(dets, "shape", None))
        return _empty

    # --- scores / class ids: output[1] (logits) + optional output[2] ---
    labels = np.asarray(outputs[1]) if len(outputs) > 1 else np.zeros((dets.shape[0], 1))
    if labels.ndim == 3:
        labels = labels[0]
    if labels.ndim == 1:
        labels = labels[:, None]

    class_ids = np.zeros(dets.shape[0], dtype=np.int64)
    if labels.shape[-1] > 1:
        # Multi-class: pick the highest-logit class per detection
        class_ids = np.argmax(labels, axis=-1).astype(np.int64)
        logits = np.take_along_axis(labels, class_ids[:, None], axis=1)[:, 0]
    else:
        # Single-class: the one logit column is the foreground score
        logits = labels[:, 0]
        # Optional third output carries per-class probabilities
        if len(outputs) >= 3:
            extra = np.asarray(outputs[2])
            if extra.ndim == 3:
                extra = extra[0]
            if extra.ndim == 2 and extra.shape[-1] > 1:
                class_ids = np.argmax(extra, axis=-1).astype(np.int64)

    # Sigmoid converts raw logits to [0, 1] confidence scores
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float32), -50.0, 50.0)))

    keep = scores >= float(confidence_threshold)
    dets, scores, class_ids = dets[keep], scores[keep], class_ids[keep]
    if len(dets) == 0:
        return _empty

    # --- cxcywh (normalised) → xyxy (tile pixels) ---
    cx, cy, bw, bh = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
    x1 = np.clip((cx - bw / 2.0) * tile_w, 0.0, float(tile_w))
    y1 = np.clip((cy - bh / 2.0) * tile_h, 0.0, float(tile_h))
    x2 = np.clip((cx + bw / 2.0) * tile_w, 0.0, float(tile_w))
    y2 = np.clip((cy + bh / 2.0) * tile_h, 0.0, float(tile_h))

    # Drop degenerate boxes
    valid = (x2 > x1) & (y2 > y1)
    xyxy = np.stack([x1, y1, x2, y2], axis=1)[valid].astype(np.float32)
    return xyxy, scores[valid].astype(np.float32), class_ids[valid].astype(np.int64)


def _first_shift_and_shape(
    shift_amount_list: list | None,
    full_shape_list: list | None,
) -> tuple[list[float], list[float] | None]:
    """Unwrap SAHI's list-of-lists shift/shape into a single-image pair."""
    shift: list[float] = [0.0, 0.0]
    if shift_amount_list:
        first = shift_amount_list[0]
        shift = list(first) if isinstance(first, (list, tuple)) else list(shift_amount_list)
    full_shape: list[float] | None = None
    if full_shape_list:
        first = full_shape_list[0]
        full_shape = list(first) if isinstance(first, (list, tuple)) else list(full_shape_list)
    return shift, full_shape


# ---------------------------------------------------------------------------
# SAHI DetectionModel
# ---------------------------------------------------------------------------

class OnnxDetectionModel(DetectionModel):
    """SAHI ``DetectionModel`` wrapper for RF-DETR ONNX exports."""

    def __init__(
        self,
        model: Any | None = None,
        model_path: str | None = None,
        config_path: str | None = None,
        device: str | None = None,
        mask_threshold: float = 0.5,
        confidence_threshold: float = 0.3,
        category_mapping: dict | None = None,
        category_remapping: dict | None = None,
        image_size: int | None = None,
    ):
        self._device = device
        self._ort_session = None
        self._input_name: str | None = None
        self._model_image_size: int = 704  # overwritten from ONNX metadata in load_model
        self._tile_hw: tuple[int, int] = (self._model_image_size, self._model_image_size)

        super().__init__(
            model=model,
            model_path=model_path,
            config_path=config_path,
            device=device,
            mask_threshold=mask_threshold,
            confidence_threshold=confidence_threshold,
            category_mapping=category_mapping,
            category_remapping=category_remapping,
            load_at_init=True,
            image_size=image_size,
        )

    # ------------------------------------------------------------------
    # Pickling support (ort.InferenceSession is not picklable)
    # ------------------------------------------------------------------

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_ort_session"] = None
        state["model"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.load_model()

    # ------------------------------------------------------------------
    # SAHI interface
    # ------------------------------------------------------------------

    def set_model(self, model: Any, **kwargs):
        self.model = model

    def _load_category_mapping_from_coco(self) -> dict | None:
        if not self.model_path:
            return None
        coco_path = Path(self.model_path).parent / "coco.json"
        if not coco_path.exists():
            return None
        with open(coco_path) as f:
            coco_data = json.load(f)
        cats = coco_data.get("categories", [])
        mapping = {c["id"]: c["name"] for c in cats if "id" in c and "name" in c}
        return mapping or None

    def _load_category_mapping_from_config(self) -> dict | None:
        """Check training_config.json then config.json for an id2label mapping."""
        if not self.model_path:
            return None
        model_dir = Path(self.model_path).parent
        config_path = model_dir / "training_config.json"
        if not config_path.exists():
            print(f"{config_path} file missing")
            return None
        with open(config_path) as f:
            data = json.load(f)
        class_names = data.get("class_names")
        if not class_names:
            return None
        for idx, class_name in enumerate(class_names):
            mapping = {idx: class_name}
        return mapping or None

    def load_model(self):
        import onnxruntime as ort

        if not self.category_mapping:
            self.category_mapping = (
                self._load_category_mapping_from_coco()
                or self._load_category_mapping_from_config()
            )

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._device and "cuda" in str(self._device)
            else ["CPUExecutionProvider"]
        )
        self._ort_session = ort.InferenceSession(self.model_path, providers=providers)

        input_meta = self._ort_session.get_inputs()[0]
        self._input_name = input_meta.name
        shape = input_meta.shape  # e.g. [1, 3, 704, 704] or ['batch', 3, 'h', 'w']
        if len(shape) == 4 and isinstance(shape[2], int):
            self._model_image_size = shape[2]

        self.set_model(self._ort_session)

    def perform_inference(self, image: np.ndarray):
        """Preprocess one tile and run ONNX inference.

        ``image`` is a BGR numpy array of the tile (or full image) as supplied
        by SAHI. Its spatial dimensions are saved so ``_decode_outputs`` can
        map normalized boxes back to tile-pixel coordinates.
        """
        tile_h, tile_w = image.shape[:2]
        self._tile_hw = (tile_h, tile_w)
        image_size = int(self.image_size or self._model_image_size)
        tensor = _preprocess_tile(image, image_size)
        self._original_predictions = self._ort_session.run(None, {self._input_name: tensor})

    def _create_object_prediction_list_from_original_predictions(
        self,
        shift_amount_list: list[list[int]] | None = None,
        full_shape_list: list[list[int]] | None = None,
    ):
        tile_h, tile_w = getattr(self, "_tile_hw", (self._model_image_size, self._model_image_size))

        xyxy, scores, class_ids = _decode_outputs(
            list(self._original_predictions),
            tile_h=int(tile_h),
            tile_w=int(tile_w),
            confidence_threshold=float(self.confidence_threshold),
        )

        shift_amount, full_shape = _first_shift_and_shape(shift_amount_list, full_shape_list)

        mapping = self.category_mapping or {}
        preds: list[ObjectPrediction] = []
        for box, score, class_id in zip(xyxy, scores, class_ids):
            cid = int(class_id)
            category_name = mapping.get(cid, mapping.get(str(cid), f"class_{cid}"))
            preds.append(
                ObjectPrediction(
                    bbox=[float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    score=float(score),
                    category_id=cid,
                    category_name=str(category_name),
                    shift_amount=shift_amount,
                    full_shape=full_shape,
                )
            )

        self._object_prediction_list_per_image = [preds]
