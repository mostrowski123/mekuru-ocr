"""OCR endpoint — accepts a manga page image, returns detected text blocks."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from PIL import Image

from app.config import settings
from app.middleware.firebase_auth import verify_firebase_token
from app.middleware.rate_limit import rate_limiter
from app.schemas import ErrorResponse, OcrPageResponse
from app.services.ocr_pipeline import process_page

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


@router.post(
    "/ocr",
    response_model=OcrPageResponse,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def ocr_page(
    image: UploadFile,
    token: dict = Depends(verify_firebase_token),
) -> OcrPageResponse:
    """Process a single manga page image and return OCR text blocks.

    Requires a valid Firebase ID token in the Authorization header.
    Rate limited per user UID.
    """
    uid = token.get("uid", "unknown")

    # Rate limit check
    rate_limiter.check(uid)

    # Validate content type
    if image.content_type and image.content_type not in ALLOWED_CONTENT_TYPES:
        logger.warning(
            "OCR 422 unsupported content type: uid=%s filename=%s content_type=%s",
            uid,
            image.filename,
            image.content_type,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported image type: {image.content_type}. Use JPEG, PNG, or WebP.",
        )

    # Read and validate image size
    contents = await image.read()
    if len(contents) == 0:
        logger.warning(
            "OCR 422 empty image: uid=%s filename=%s content_type=%s",
            uid,
            image.filename,
            image.content_type,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Empty image file.",
        )
    if len(contents) > settings.max_image_size_bytes:
        max_mb = settings.max_image_size_bytes / (1024 * 1024)
        logger.warning(
            "OCR 422 image too large: uid=%s filename=%s content_type=%s size=%d limit=%d",
            uid,
            image.filename,
            image.content_type,
            len(contents),
            settings.max_image_size_bytes,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Image too large. Maximum size is {max_mb:.0f} MB.",
        )

    # Decode image
    try:
        import io

        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        logger.exception(
            "OCR 422 decode failure: uid=%s filename=%s content_type=%s size=%d",
            uid,
            image.filename,
            image.content_type,
            len(contents),
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to decode image. Ensure it is a valid JPEG, PNG, or WebP file.",
        )

    # Run OCR pipeline
    try:
        result = process_page(pil_image)
    except Exception:
        logger.exception("OCR pipeline failed for uid=%s", uid)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OCR processing failed. Please try again.",
        )

    logger.info(
        "OCR complete: uid=%s, blocks=%d, size=%dx%d",
        uid,
        len(result.blocks),
        result.img_width,
        result.img_height,
    )
    return result
