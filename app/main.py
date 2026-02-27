"""Mekuru OCR Server — FastAPI application entry point."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError

from app.routers.ocr import router as ocr_router
from app.schemas import HealthResponse
from app.services.models import ModelHolder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Mekuru OCR Server",
    description="Manga OCR server using manga-ocr and comic-text-detector. "
    "Returns mokuro-compatible text block data for each manga page.",
    version="0.1.0",
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
):
    """Log FastAPI validation failures (422) with request context."""
    logger.warning(
        "Request validation failed: method=%s path=%s errors=%s",
        request.method,
        request.url.path,
        exc.errors(),
    )
    return await request_validation_exception_handler(request, exc)


@app.on_event("startup")
async def startup_load_models() -> None:
    """Load ML models into memory once at server startup."""
    logger.info("Loading ML models...")
    holder = ModelHolder.get()
    holder.load()
    logger.info("All models loaded and ready.")


@app.on_event("shutdown")
async def shutdown_unload_models() -> None:
    """Release ML models on shutdown."""
    ModelHolder.get().unload()
    logger.info("Models unloaded.")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint (no authentication required)."""
    return HealthResponse(status="ok")


app.include_router(ocr_router)


if __name__ == "__main__":
    import uvicorn

    from app.config import settings

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
