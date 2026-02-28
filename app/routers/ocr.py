"""OCR endpoint — accepts a manga page image, returns detected text blocks."""

from __future__ import annotations

import io
import logging
import warnings

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, status
from PIL import Image

from app.config import settings
from app.middleware.firebase_auth import verify_firebase_token
from app.middleware.rate_limit import rate_limiter
from app.schemas import ErrorResponse, OcrPageResponse
from app.services.billing import BillingHttpError, get_billing_service
from app.services.ocr_pipeline import process_page

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
READ_CHUNK_SIZE = 1024 * 1024

# Enforce a safe global pixel budget for decoded images.
Image.MAX_IMAGE_PIXELS = settings.max_image_pixels


@router.post(
    "/ocr",
    response_model=OcrPageResponse,
    responses={
        402: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def ocr_page(
    image: UploadFile,
    job_id: str | None = Form(default=None),
    page_index: int | None = Form(default=None),
    token: dict = Depends(verify_firebase_token),
) -> OcrPageResponse:
    """Process a single manga page image and return OCR text blocks.

    Requires a valid bearer token in the Authorization header.
    The server accepts either a Firebase ID token or the configured AUTH_API_KEY.
    Rate limited per user UID.
    """
    uid = token.get("uid", "unknown")
    uses_api_key_auth = settings.auth_api_key is not None

    if not uses_api_key_auth:
        uses_billing_job = job_id is not None or page_index is not None

        if (job_id is None) != (page_index is None):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="job_id and page_index must be provided together.",
            )

        if settings.billing_enforced and not uses_billing_job:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="job_id and page_index are required when billing is enforced.",
            )

        if job_id is not None and page_index is not None:
            try:
                get_billing_service().validate_active_ocr_job(
                    uid=uid,
                    job_id=job_id,
                    page_index=page_index,
                )
            except BillingHttpError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail)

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

    # Read and validate image size without loading the entire body at once.
    chunks = bytearray()
    while True:
        chunk = await image.read(READ_CHUNK_SIZE)
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > settings.max_image_size_bytes:
            max_mb = settings.max_image_size_bytes / (1024 * 1024)
            logger.warning(
                "OCR 422 image too large: uid=%s filename=%s content_type=%s size>%d limit=%d",
                uid,
                image.filename,
                image.content_type,
                len(chunks),
                settings.max_image_size_bytes,
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Image too large. Maximum size is {max_mb:.0f} MB.",
            )

    contents = bytes(chunks)
    await image.close()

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
    # Decode image
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            pil_image = Image.open(io.BytesIO(contents))
            width, height = pil_image.size
            if width * height > settings.max_image_pixels:
                logger.warning(
                    "OCR 422 image dimensions too large: uid=%s filename=%s dims=%dx%d max_pixels=%d",
                    uid,
                    image.filename,
                    width,
                    height,
                    settings.max_image_pixels,
                )
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Image dimensions are too large to process safely.",
                )
            pil_image = pil_image.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        logger.warning(
            "OCR 422 decompression bomb: uid=%s filename=%s content_type=%s size=%d",
            uid,
            image.filename,
            image.content_type,
            len(contents),
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Image dimensions are too large to process safely.",
        )
    except HTTPException:
        raise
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

    if not uses_api_key_auth and job_id is not None and page_index is not None:
        try:
            get_billing_service().mark_ocr_page_completed(
                uid=uid,
                job_id=job_id,
                page_index=page_index,
            )
        except BillingHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail)

    return result
