# Mekuru OCR overview
- Purpose: FastAPI-based OCR backend for Mekuru that accepts one manga page image per request and returns mokuro-compatible OCR blocks.
- Stack: Python 3.10, FastAPI/Starlette/Uvicorn, Pillow, numpy, manga-ocr, comic-text-detector, Firebase Admin, pytest/httpx.
- Auth modes: Firebase bearer tokens by default, or shared bearer key via `AUTH_API_KEY`; shared-key requests use `AUTH_API_KEY_UID` as a synthetic uid.
- Main request flow: `/ocr` in `app/routers/ocr.py` validates multipart input and image safety constraints, optionally validates billing metadata, then delegates to `app/services/ocr_pipeline.py`.
- App structure: `app/config.py` for env settings, `app/main.py` for FastAPI app/startup/shutdown, `app/middleware/` for auth helpers, `app/routers/` for endpoints, `app/services/` for OCR/billing/model logic, `tests/` for pytest coverage.
- Deployment/runtime helpers: `Dockerfile`, `modal_app.py`, and `setup_models.py` support model setup and deployment workflows.
