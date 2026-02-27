"""Application configuration loaded from environment variables."""

import os


class Settings:
    """Server settings from environment variables with sensible defaults."""

    # Firebase
    firebase_credentials_path: str = os.getenv(
        "GOOGLE_APPLICATION_CREDENTIALS", "firebase-service-account.json"
    )

    # Rate limiting
    rate_limit_per_uid: int = int(os.getenv("RATE_LIMIT_PER_UID", "100"))
    rate_limit_window_seconds: int = int(
        os.getenv("RATE_LIMIT_WINDOW_SECONDS", "86400")
    )  # 24 hours

    # Server
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))

    # Max upload size (10 MB)
    max_image_size_bytes: int = int(
        os.getenv("MAX_IMAGE_SIZE_BYTES", str(10 * 1024 * 1024))
    )

    # Max decoded image area (25 MP) to guard against decompression bombs.
    max_image_pixels: int = int(os.getenv("MAX_IMAGE_PIXELS", str(25_000_000)))

    # comic-text-detector model path
    comic_text_detector_model_path: str = os.getenv(
        "COMIC_TEXT_DETECTOR_MODEL_PATH", "/models/comictextdetector.pt"
    )

    # Match mokuro's default manga-ocr checkpoint
    manga_ocr_model_name: str = os.getenv(
        "MANGA_OCR_MODEL_NAME", "kha-white/manga-ocr-base"
    )


settings = Settings()
