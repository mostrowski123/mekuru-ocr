"""Singleton model holder — loads manga-ocr and comic-text-detector once."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from app.config import settings

if TYPE_CHECKING:
    from comic_text_detector.inference import TextDetector
    from manga_ocr import MangaOcr

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the OCR models cannot be loaded."""


def _ensure_tie_word_embeddings_disabled(config_path: Path) -> None:
    """Patch HF config to avoid benign tied-weights warnings from this checkpoint."""
    if not config_path.exists():
        return

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("Failed to read manga-ocr config at %s", config_path)
        return

    if config.get("tie_word_embeddings") is False:
        return

    config["tie_word_embeddings"] = False
    try:
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("Updated manga-ocr config: tie_word_embeddings=False (%s)", config_path)
    except Exception:
        logger.warning("Failed to update manga-ocr config at %s", config_path)


def _resolve_manga_ocr_model_ref(model_ref: str) -> str:
    """Resolve model ref to a local path and patch config when possible."""
    # Local paths can be patched directly.
    if os.path.isdir(model_ref):
        _ensure_tie_word_embeddings_disabled(Path(model_ref) / "config.json")
        return model_ref

    try:
        from huggingface_hub import snapshot_download
    except Exception:
        # Fallback to the original ref if hub tooling isn't available.
        return model_ref

    try:
        local_model_dir = snapshot_download(repo_id=model_ref)
    except Exception:
        logger.warning("Failed to resolve manga-ocr model %s via snapshot_download.", model_ref)
        return model_ref

    _ensure_tie_word_embeddings_disabled(Path(local_model_dir) / "config.json")
    return local_model_dir


class ModelHolder:
    """Holds ML models in memory. Loaded once at startup, shared across requests."""

    _instance: ModelHolder | None = None

    def __init__(self) -> None:
        self.text_detector: TextDetector | None = None
        self.ocr: MangaOcr | None = None
        self._load_lock = threading.Lock()

    @classmethod
    def get(cls) -> ModelHolder:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def is_loaded(self) -> bool:
        return self.text_detector is not None and self.ocr is not None

    def ensure_loaded(self) -> None:
        """Load models on first use when startup preloading is disabled."""
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            try:
                self.load()
            except Exception as exc:
                raise ModelLoadError(f"Failed to load OCR models: {exc}") from exc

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

        manga_ocr_model_ref = _resolve_manga_ocr_model_ref(settings.manga_ocr_model_name)
        self.ocr = MangaOcr(pretrained_model_name_or_path=manga_ocr_model_ref)
        logger.info(
            "manga-ocr loaded (requested=%s, resolved=%s).",
            settings.manga_ocr_model_name,
            manga_ocr_model_ref,
        )

    def unload(self) -> None:
        """Release models from memory."""
        self.text_detector = None
        self.ocr = None
        ModelHolder._instance = None
