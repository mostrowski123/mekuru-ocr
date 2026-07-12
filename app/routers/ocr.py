"""OCR endpoint that accepts a manga page image and returns detected text blocks."""

from __future__ import annotations

import io
import logging
import warnings
from email.parser import BytesParser
from email.policy import default as default_email_policy

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from PIL import Image

from app.config import settings
from app.middleware.firebase_auth import verify_firebase_token
from app.schemas import ErrorResponse, OcrPageResponse
from app.services.billing import BillingHttpError, get_billing_service
from app.services.models import ModelLoadError
from app.services.ocr_pipeline import process_page

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
EXPECTED_IMAGE_FORMATS = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
}
MAX_MULTIPART_OVERHEAD_BYTES = 256 * 1024
MAX_TEXT_FIELD_BYTES = 1024

# Enforce a safe global pixel budget for decoded images.
Image.MAX_IMAGE_PIXELS = settings.max_image_pixels


@router.post(
    "/ocr",
    response_model=OcrPageResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["image"],
                        "properties": {
                            "image": {"type": "string", "format": "binary"},
                            "job_id": {"type": "string"},
                            "page_index": {"type": "integer"},
                        },
                    }
                }
            },
        }
    },
    responses={
        402: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def ocr_page(
    request: Request,
    token: dict = Depends(verify_firebase_token),
) -> OcrPageResponse:
    """Process a single manga page image and return OCR text blocks.

    Requires a valid bearer token in the Authorization header.
    The server accepts either a Firebase ID token or the configured AUTH_API_KEY.
    """
    uid = token.get("uid", "unknown")
    uses_api_key_auth = settings.auth_api_key is not None

    request_content_type = _require_multipart_content_type(request)
    contents = await _read_request_body(request)
    image_content_type, image_filename, contents, job_id, page_index = (
        _parse_multipart_payload(request_content_type, contents)
    )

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
                await run_in_threadpool(
                    lambda: get_billing_service().validate_active_ocr_job(
                        uid=uid,
                        job_id=job_id,
                        page_index=page_index,
                    )
                )
            except BillingHttpError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail)

    if len(contents) == 0:
        logger.warning(
            "OCR 422 empty image: uid=%s filename=%s content_type=%s",
            uid,
            image_filename,
            image_content_type,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Empty image file.",
        )

    if image_content_type not in ALLOWED_CONTENT_TYPES:
        logger.warning(
            "OCR 422 unsupported content type: uid=%s filename=%s content_type=%s",
            uid,
            image_filename,
            image_content_type,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported image type: {image_content_type}. Use JPEG or PNG.",
        )

    if len(contents) > settings.max_image_size_bytes:
        logger.warning(
            "OCR 422 image too large: uid=%s filename=%s content_type=%s size=%d limit=%d",
            uid,
            image_filename,
            image_content_type,
            len(contents),
            settings.max_image_size_bytes,
        )
        _raise_image_too_large()

    try:
        Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with io.BytesIO(contents) as image_buffer:
                with Image.open(image_buffer) as source_image:
                    source_image.load()
                    actual_format = (source_image.format or "").upper()
                    expected_format = EXPECTED_IMAGE_FORMATS[image_content_type]
                    if actual_format != expected_format:
                        logger.warning(
                            "OCR 422 image format mismatch: uid=%s filename=%s content_type=%s actual=%s",
                            uid,
                            image_filename,
                            image_content_type,
                            actual_format or "unknown",
                        )
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="Image content does not match the declared content type.",
                        )

                    width, height = source_image.size
                    if width * height > settings.max_image_pixels:
                        logger.warning(
                            "OCR 422 image dimensions too large: uid=%s filename=%s dims=%dx%d max_pixels=%d",
                            uid,
                            image_filename,
                            width,
                            height,
                            settings.max_image_pixels,
                        )
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="Image dimensions are too large to process safely.",
                        )
                    pil_image = source_image.convert("RGB")
        contents = b""
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        logger.warning(
            "OCR 422 decompression bomb: uid=%s filename=%s content_type=%s size=%d",
            uid,
            image_filename,
            image_content_type,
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
            image_filename,
            image_content_type,
            len(contents),
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to decode image. Ensure it is a valid JPEG or PNG file.",
        )

    try:
        result = await run_in_threadpool(process_page, pil_image)
    except ModelLoadError:
        logger.exception("OCR models unavailable for uid=%s", uid)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OCR models are unavailable. Please try again later.",
        )
    except Exception:
        logger.exception("OCR pipeline failed for uid=%s", uid)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OCR processing failed. Please try again.",
        )
    finally:
        pil_image.close()

    logger.info(
        "OCR complete: uid=%s, blocks=%d, size=%dx%d",
        uid,
        len(result.blocks),
        result.img_width,
        result.img_height,
    )

    if not uses_api_key_auth and job_id is not None and page_index is not None:
        if await request.is_disconnected():
            # The client gave up (e.g. hit its timeout during a cold start).
            # Don't count the page as delivered; the retry will mark it.
            logger.warning(
                "Client disconnected before completion mark: uid=%s job_id=%s page_index=%d",
                uid,
                job_id,
                page_index,
            )
        else:
            try:
                await run_in_threadpool(
                    lambda: get_billing_service().mark_ocr_page_completed(
                        uid=uid,
                        job_id=job_id,
                        page_index=page_index,
                    )
                )
            except BillingHttpError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail)

    return result


async def _read_request_body(request: Request) -> bytes:
    """Read the multipart request body into memory with a hard byte limit."""
    max_body_bytes = settings.max_image_size_bytes + MAX_MULTIPART_OVERHEAD_BYTES
    body = bytearray()

    async for chunk in request.stream():
        if not chunk:
            continue
        body.extend(chunk)
        if len(body) > max_body_bytes:
            _raise_image_too_large()

    return bytes(body)


def _parse_multipart_payload(
    content_type: str,
    body: bytes,
) -> tuple[str, str | None, bytes, str | None, int | None]:
    """Extract the image and known form fields from a multipart request."""
    envelope = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
        + body
    )
    message = BytesParser(policy=default_email_policy).parsebytes(envelope)
    if not message.is_multipart():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Malformed multipart form data.",
        )

    image_bytes: bytes | None = None
    image_content_type: str | None = None
    image_filename: str | None = None
    job_id: str | None = None
    page_index: int | None = None

    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue

        field_name = part.get_param("name", header="content-disposition")
        if not field_name:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Malformed multipart form data.",
            )

        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()

        if field_name == "image":
            if image_bytes is not None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Exactly one image file must be provided.",
                )
            image_bytes = payload
            image_content_type = part.get_content_type().lower()
            image_filename = filename
            continue

        if filename is not None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Unexpected file field: {field_name}.",
            )

        if len(payload) > MAX_TEXT_FIELD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Form field too large: {field_name}.",
            )

        try:
            value = payload.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Form field must be UTF-8 text: {field_name}.",
            )

        if field_name == "job_id":
            if job_id is not None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="job_id may only be provided once.",
                )
            job_id = value
        elif field_name == "page_index":
            if page_index is not None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="page_index may only be provided once.",
                )
            try:
                page_index = int(value)
            except ValueError:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="page_index must be an integer.",
                )

    if image_bytes is None or image_content_type is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Exactly one image file must be provided.",
        )

    return image_content_type, image_filename, image_bytes, job_id, page_index


def _raise_image_too_large() -> None:
    max_mb = settings.max_image_size_bytes / (1024 * 1024)
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=f"Image too large. Maximum size is {max_mb:.0f} MB.",
    )


def _require_multipart_content_type(request: Request) -> str:
    """Return the Content-Type header when it is multipart/form-data."""
    content_type = request.headers.get("content-type")
    if content_type is None or "multipart/form-data" not in content_type.lower():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Content-Type must be multipart/form-data.",
        )
    return content_type
