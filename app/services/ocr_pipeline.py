"""OCR pipeline: text detection (comic-text-detector) -> text recognition (manga-ocr)."""

from __future__ import annotations

import logging
import threading
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.schemas import OcrPageResponse, OcrTextBlock
from app.services.models import ModelHolder

logger = logging.getLogger(__name__)

# process_page may run on worker threads; the models are not safe to share
# across concurrent inference calls, so serialize page processing.
_inference_lock = threading.Lock()

# Match mokuro's OCR defaults.
TEXT_HEIGHT = 64
MAX_RATIO_VERT = 16
MAX_RATIO_HOR = 8
ANCHOR_WINDOW = 2


def process_page(image: Image.Image) -> OcrPageResponse:
    """Run OCR on one page and return mokuro-compatible block data."""
    holder = ModelHolder.get()
    if not holder.is_loaded:
        raise RuntimeError("Models not loaded. Call ModelHolder.get().load() first.")

    with _inference_lock:
        return _process_page_locked(holder, image)


def _process_page_locked(holder: ModelHolder, image: Image.Image) -> OcrPageResponse:
    img_width, img_height = image.size
    img_array = np.array(image)

    # Use the same detector call parameters as mokuro.
    try:
        detector_result = holder.text_detector(
            img_array,
            refine_mode=1,
            keep_undetected_mask=True,
        )
    except TypeError:
        # Compatibility fallback for mocked/older signatures.
        detector_result = holder.text_detector(img_array)

    mask_refined, blk_list = _extract_detector_outputs(detector_result)

    if blk_list is None or len(blk_list) == 0:
        logger.info("No text blocks detected on this page.")
        return OcrPageResponse(
            img_width=img_width,
            img_height=img_height,
            blocks=[],
        )

    blocks: list[OcrTextBlock] = []
    for blk in blk_list:
        try:
            block = None
            if mask_refined is not None:
                block = _process_block_mokuro_like(img_array, mask_refined, blk, holder.ocr)
            if block is None:
                block = _process_block_simple(image, blk, holder.ocr)
            if block is not None:
                blocks.append(block)
        except Exception:
            logger.exception("Failed to process one text block, skipping.")

    logger.info("Processed page: %d text blocks found.", len(blocks))
    return OcrPageResponse(
        img_width=img_width,
        img_height=img_height,
        blocks=blocks,
    )


def _extract_detector_outputs(
    detector_result: Any,
) -> tuple[np.ndarray | None, list[Any] | None]:
    """Normalize detector output across comic-text-detector versions."""
    if isinstance(detector_result, tuple):
        if len(detector_result) < 3:
            raise RuntimeError("Unexpected detector output format.")
        mask_refined = detector_result[1]
        blk_list = detector_result[2]
        return mask_refined, blk_list

    blk_list = getattr(detector_result, "blk_list", None)
    return None, blk_list


def _process_block_mokuro_like(
    img_array: np.ndarray,
    mask_refined: np.ndarray,
    blk: Any,
    ocr_callable: Any,
) -> OcrTextBlock | None:
    """Process one block using mokuro's line-wise OCR + chunking logic."""
    if not hasattr(blk, "lines_array") or not hasattr(blk, "get_transformed_region"):
        return None

    lines_array = blk.lines_array()
    if lines_array is None or len(lines_array) == 0:
        return None

    vertical = bool(getattr(blk, "vertical", False))
    max_ratio = MAX_RATIO_VERT if vertical else MAX_RATIO_HOR

    lines_coords: list[list[list[float]]] = []
    lines_text: list[str] = []

    for line_idx, line in enumerate(lines_array):
        line_crops, _ = _split_into_chunks(
            img_array,
            mask_refined,
            blk,
            line_idx,
            textheight=TEXT_HEIGHT,
            max_ratio=max_ratio,
            anchor_window=ANCHOR_WINDOW,
        )

        line_text = ""
        for line_crop in line_crops:
            if line_crop is None or line_crop.size == 0:
                continue
            if vertical:
                line_crop = cv2.rotate(line_crop, cv2.ROTATE_90_CLOCKWISE)
            line_text += ocr_callable(Image.fromarray(line_crop))

        lines_coords.append(np.asarray(line).astype(float).tolist())
        lines_text.append(line_text)

    box_coords = _xyxy_to_box(blk.xyxy)
    font_size = _resolve_font_size(blk, box_coords, vertical)
    return OcrTextBlock(
        box=box_coords,
        vertical=vertical,
        font_size=font_size,
        lines_coords=lines_coords,
        lines=lines_text,
    )


def _process_block_simple(image: Image.Image, blk: Any, ocr_callable: Any) -> OcrTextBlock | None:
    """Fallback path when detector line metadata is unavailable."""
    x1, y1, x2, y2 = _xyxy_to_box(blk.xyxy)

    img_width, img_height = image.size
    x1 = max(0, min(x1, img_width))
    y1 = max(0, min(y1, img_height))
    x2 = max(0, min(x2, img_width))
    y2 = max(0, min(y2, img_height))

    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    crop = image.crop((int(x1), int(y1), int(x2), int(y2)))
    text = ocr_callable(crop)
    if not text or not text.strip():
        return None

    vertical = bool(getattr(blk, "vertical", False))
    font_size = _resolve_font_size(blk, [x1, y1, x2, y2], vertical)
    line_quad = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    return OcrTextBlock(
        box=[x1, y1, x2, y2],
        vertical=vertical,
        font_size=font_size,
        lines_coords=[line_quad],
        lines=[text],
    )


def _resolve_font_size(blk: Any, box_coords: list[float], vertical: bool) -> float:
    font_size = float(getattr(blk, "font_size", 0) or 0)
    if font_size > 0:
        return round(font_size, 1)

    x1, y1, x2, y2 = box_coords
    box_width = x2 - x1
    box_height = y2 - y1
    font_size = box_width * 0.8 if vertical else box_height * 0.8
    return round(float(font_size), 1)


def _xyxy_to_box(xyxy: Any) -> list[float]:
    vals = xyxy.tolist() if hasattr(xyxy, "tolist") else list(xyxy)
    if len(vals) != 4:
        raise ValueError("Expected xyxy to contain 4 values.")
    return [float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])]


def _split_into_chunks(
    img: np.ndarray,
    mask_refined: np.ndarray,
    blk: Any,
    line_idx: int,
    textheight: int,
    max_ratio: int = 16,
    anchor_window: int = 2,
) -> tuple[list[np.ndarray], list[int]]:
    """Chunk long lines by minima in smoothed line mask density."""
    line_crop = blk.get_transformed_region(img, line_idx, textheight)
    if line_crop is None or line_crop.size == 0:
        return [], []

    h, w = line_crop.shape[:2]
    if h <= 0:
        return [line_crop], []

    ratio = w / h
    if ratio <= max_ratio:
        return [line_crop], []

    line_mask = blk.get_transformed_region(mask_refined, line_idx, textheight)
    if line_mask is None or line_mask.size == 0:
        return [line_crop], []

    kernel = _gaussian_window(textheight * 2, max(textheight / 8, 1e-6))
    num_chunks = int(np.ceil(ratio / max_ratio))
    anchors = np.linspace(0, w, num_chunks + 1)[1:-1]

    line_density = line_mask.sum(axis=0).astype(np.float64)
    line_density = np.convolve(line_density, kernel, mode="same")
    max_density = float(line_density.max())
    if max_density <= 0:
        return [line_crop], []
    line_density /= max_density

    anchor_window_pixels = anchor_window * textheight
    cut_points: list[int] = []
    for anchor in anchors:
        anchor = int(anchor)
        n0 = int(np.clip(anchor - anchor_window_pixels // 2, 0, w))
        n1 = int(np.clip(anchor + anchor_window_pixels // 2, 0, w))
        if n1 <= n0:
            continue
        p = int(line_density[n0:n1].argmin()) + n0
        if 0 < p < w:
            cut_points.append(p)

    cut_points = sorted(set(cut_points))
    if not cut_points:
        return [line_crop], []

    return list(np.split(line_crop, cut_points, axis=1)), cut_points


def _gaussian_window(length: int, std: float) -> np.ndarray:
    """Small scipy-free gaussian window equivalent for chunk splitting."""
    if length <= 1:
        return np.ones(1, dtype=np.float64)
    if std <= 0:
        std = 1.0
    x = np.arange(length, dtype=np.float64) - (length - 1) / 2
    window = np.exp(-0.5 * (x / std) ** 2)
    total = float(window.sum())
    if total <= 0:
        return np.ones(length, dtype=np.float64) / length
    return window / total
