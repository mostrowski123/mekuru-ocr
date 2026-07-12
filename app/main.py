"""Mekuru OCR Server — FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError

from app.config import settings
from app.routers.ocr import router as ocr_router
from app.schemas import HealthResponse
from app.services.models import ModelHolder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML models once at startup and release them on shutdown."""
    if settings.auth_api_key is not None:
        logger.info("Authorization mode: static bearer key (AUTH_API_KEY).")
    else:
        logger.info("Authorization mode: Firebase ID tokens.")

    if settings.load_models_on_startup:
        logger.info("Loading ML models...")
        holder = ModelHolder.get()
        holder.load()
        logger.info("All models loaded and ready.")
    else:
        logger.info(
            "Skipping model load at startup (LOAD_MODELS_ON_STARTUP=false); "
            "models will lazy-load on the first OCR request."
        )

    yield

    if settings.load_models_on_startup:
        ModelHolder.get().unload()
        logger.info("Models unloaded.")


app = FastAPI(
    title="Mekuru OCR Server",
    description="Manga OCR server using manga-ocr and comic-text-detector. "
    "Returns mokuro-compatible text block data for each manga page.",
    version="0.2.0",
    lifespan=lifespan,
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


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint (no authentication required)."""
    return HealthResponse(status="ok", models_loaded=ModelHolder.get().is_loaded)


app.include_router(ocr_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
