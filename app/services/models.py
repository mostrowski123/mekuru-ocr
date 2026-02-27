"""Singleton model holder — loads manga-ocr and comic-text-detector once."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import torch

from app.config import settings

if TYPE_CHECKING:
    from comic_text_detector.inference import TextDetector
    from manga_ocr import MangaOcr

logger = logging.getLogger(__name__)


class ModelHolder:
    """Holds ML models in memory. Loaded once at startup, shared across requests."""

    _instance: ModelHolder | None = None

    def __init__(self) -> None:
        self.text_detector: TextDetector | None = None
        self.ocr: MangaOcr | None = None

    @classmethod
    def get(cls) -> ModelHolder:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def is_loaded(self) -> bool:
        return self.text_detector is not None and self.ocr is not None

    def load(self) -> None:
        """Load both models onto the available device (GPU if available)."""
        if self.is_loaded:
            logger.info("Models already loaded, skipping.")
            return

        model_path = settings.comic_text_detector_model_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"comic-text-detector model not found at {model_path}. "
                "Set COMIC_TEXT_DETECTOR_MODEL_PATH to a valid .pt or .onnx file."
            )
        device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading comic-text-detector...")
        from comic_text_detector.inference import TextDetector

        self.text_detector = TextDetector(
            model_path=model_path,
            input_size=1024,
            device=device,
            act="leaky",
        )
        logger.info("comic-text-detector loaded (device=%s, path=%s).", device, model_path)

        logger.info("Loading manga-ocr...")
        from manga_ocr import MangaOcr

        self.ocr = MangaOcr(pretrained_model_name_or_path=settings.manga_ocr_model_name)
        logger.info("manga-ocr loaded (model=%s).", settings.manga_ocr_model_name)

    def unload(self) -> None:
        """Release models from memory."""
        self.text_detector = None
        self.ocr = None
        ModelHolder._instance = None
