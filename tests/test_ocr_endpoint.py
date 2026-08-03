"""Integration tests for the /ocr endpoint using FastAPI TestClient."""

import io
import threading
import time
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.schemas import OcrPageResponse, OcrTextBlock


def _create_test_image_bytes(
    width: int = 100, height: int = 150, fmt: str = "JPEG"
) -> bytes:
    """Create a minimal test image as bytes."""
    img = Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf.read()


def _mock_firebase_token():
    """Override Firebase auth dependency to return a test user."""
    return {"uid": "test-user-123", "email": "test@example.com"}


def _mock_process_page(image):
    """Return a simple mock OCR result."""
    w, h = image.size
    return OcrPageResponse(
        img_width=w,
        img_height=h,
        blocks=[
            OcrTextBlock(
                box=[10.0, 20.0, 90.0, 130.0],
                vertical=True,
                font_size=24.0,
                lines_coords=[[[10, 20], [90, 20], [90, 130], [10, 130]]],
                lines=["mock text"],
            )
        ],
    )


@pytest.fixture
def client():
    """Create a test client with mocked auth and OCR pipeline."""
    from app.config import settings
    from app.middleware.firebase_auth import verify_firebase_token

    app.dependency_overrides[verify_firebase_token] = _mock_firebase_token
    original_load_models = settings.load_models_on_startup
    settings.load_models_on_startup = False

    try:
        with patch("app.routers.ocr.process_page", side_effect=_mock_process_page):
            with TestClient(app) as c:
                yield c
    finally:
        settings.load_models_on_startup = original_load_models
        app.dependency_overrides.clear()


class TestHealthEndpoint:
    def test_health(self):
        """Health endpoint returns ok without auth."""
        from app.config import settings

        original_load_models = settings.load_models_on_startup
        settings.load_models_on_startup = False
        try:
            with TestClient(app) as c:
                response = c.get("/health")
        finally:
            settings.load_models_on_startup = original_load_models

        assert response.status_code == 200
        assert response.json() == {"status": "ok", "models_loaded": False}


class TestOcrEndpoint:
    def test_successful_ocr(self, client):
        """Valid image returns OCR results."""
        image_bytes = _create_test_image_bytes()
        response = client.post(
            "/ocr",
            files={"image": ("test.jpg", image_bytes, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["img_width"] == 100
        assert data["img_height"] == 150
        assert len(data["blocks"]) == 1
        assert data["blocks"][0]["lines"] == ["mock text"]
        assert data["blocks"][0]["font_size"] == 24.0

    def test_png_accepted(self, client):
        """PNG images are accepted."""
        image_bytes = _create_test_image_bytes(fmt="PNG")
        response = client.post(
            "/ocr",
            files={"image": ("test.png", image_bytes, "image/png")},
        )
        assert response.status_code == 200

    def test_webp_rejected(self, client):
        """WebP is no longer accepted."""
        response = client.post(
            "/ocr",
            files={"image": ("test.webp", b"not-webp", "image/webp")},
        )
        assert response.status_code == 422
        assert "Unsupported image type" in response.json()["detail"]

    def test_unsupported_content_type(self, client):
        """Non-image content type returns 422."""
        response = client.post(
            "/ocr",
            files={"image": ("test.txt", b"not an image", "text/plain")},
        )
        assert response.status_code == 422
        assert "Unsupported image type" in response.json()["detail"]

    def test_empty_image(self, client):
        """Empty file returns 422."""
        response = client.post(
            "/ocr",
            files={"image": ("empty.jpg", b"", "image/jpeg")},
        )
        assert response.status_code == 422
        assert "Empty" in response.json()["detail"]

    def test_image_too_large(self, client):
        """Payloads over MAX_IMAGE_SIZE_BYTES are rejected with 422."""
        from app.config import settings

        image_bytes = _create_test_image_bytes(width=128, height=128, fmt="PNG")
        original_max = settings.max_image_size_bytes
        settings.max_image_size_bytes = max(1, len(image_bytes) - 1)
        try:
            response = client.post(
                "/ocr",
                files={"image": ("big.png", image_bytes, "image/png")},
            )
        finally:
            settings.max_image_size_bytes = original_max

        assert response.status_code == 422
        assert "too large" in response.json()["detail"].lower()

    def test_image_dimensions_too_large(self, client):
        """Decoded images over MAX_IMAGE_PIXELS are rejected with 422."""
        from app.config import settings

        original_max_pixels = settings.max_image_pixels
        settings.max_image_pixels = 1000
        try:
            image_bytes = _create_test_image_bytes(width=50, height=50, fmt="JPEG")
            response = client.post(
                "/ocr",
                files={"image": ("large-dims.jpg", image_bytes, "image/jpeg")},
            )
        finally:
            settings.max_image_pixels = original_max_pixels

        assert response.status_code == 422
        assert "dimensions" in response.json()["detail"].lower()

    def test_content_type_must_match_image_bytes(self, client):
        """Declared content type must match the decoded image format."""
        image_bytes = _create_test_image_bytes(fmt="JPEG")
        response = client.post(
            "/ocr",
            files={"image": ("test.jpg", image_bytes, "image/png")},
        )
        assert response.status_code == 422
        assert "does not match" in response.json()["detail"].lower()

    def test_corrupt_image(self):
        """Corrupt image data returns 422."""
        from app.config import settings
        from app.middleware.firebase_auth import verify_firebase_token

        app.dependency_overrides[verify_firebase_token] = _mock_firebase_token
        original_load_models = settings.load_models_on_startup
        settings.load_models_on_startup = False

        try:
            with TestClient(app) as c:
                response = c.post(
                    "/ocr",
                    files={
                        "image": ("corrupt.jpg", b"not-valid-jpeg-data", "image/jpeg")
                    },
                )
        finally:
            settings.load_models_on_startup = original_load_models
            app.dependency_overrides.clear()

        assert response.status_code == 422
        assert "decode" in response.json()["detail"].lower()

    def test_missing_auth_returns_401(self):
        """Request without auth header returns 401 (FastAPI HTTPBearer default since 0.125)."""
        from app.config import settings

        image_bytes = _create_test_image_bytes()
        original_load_models = settings.load_models_on_startup
        settings.load_models_on_startup = False
        try:
            with TestClient(app) as c:
                response = c.post(
                    "/ocr",
                    files={"image": ("test.jpg", image_bytes, "image/jpeg")},
                )
        finally:
            settings.load_models_on_startup = original_load_models

        assert response.status_code == 401

    def test_static_api_key_auth(self):
        """A configured AUTH_API_KEY authorizes requests without Firebase."""
        from app.config import settings

        image_bytes = _create_test_image_bytes()
        original_auth_api_key = settings.auth_api_key
        original_auth_api_key_uid = settings.auth_api_key_uid
        original_load_models = settings.load_models_on_startup
        settings.auth_api_key = "shared-secret"
        settings.auth_api_key_uid = "self-hosted-user"
        settings.load_models_on_startup = False
        try:
            with patch("app.routers.ocr.process_page", side_effect=_mock_process_page):
                with TestClient(app) as c:
                    response = c.post(
                        "/ocr",
                        files={"image": ("test.jpg", image_bytes, "image/jpeg")},
                        headers={"Authorization": "Bearer shared-secret"},
                    )
        finally:
            settings.auth_api_key = original_auth_api_key
            settings.auth_api_key_uid = original_auth_api_key_uid
            settings.load_models_on_startup = original_load_models

        assert response.status_code == 200

    def test_ocr_pipeline_error(self):
        """Pipeline failure returns 500."""
        from app.config import settings
        from app.middleware.firebase_auth import verify_firebase_token

        app.dependency_overrides[verify_firebase_token] = _mock_firebase_token
        original_load_models = settings.load_models_on_startup
        settings.load_models_on_startup = False

        try:
            with patch(
                "app.routers.ocr.process_page",
                side_effect=RuntimeError("model crashed"),
            ):
                with TestClient(app) as c:
                    image_bytes = _create_test_image_bytes()
                    response = c.post(
                        "/ocr",
                        files={"image": ("test.jpg", image_bytes, "image/jpeg")},
                    )
        finally:
            settings.load_models_on_startup = original_load_models
            app.dependency_overrides.clear()

        assert response.status_code == 500
        assert "failed" in response.json()["detail"].lower()

    def test_model_load_failure_returns_503(self):
        """A failed lazy model load returns 503, not a generic 500."""
        from app.config import settings
        from app.middleware.firebase_auth import verify_firebase_token
        from app.services.models import ModelLoadError

        app.dependency_overrides[verify_firebase_token] = _mock_firebase_token
        original_load_models = settings.load_models_on_startup
        settings.load_models_on_startup = False

        try:
            with patch(
                "app.routers.ocr.process_page",
                side_effect=ModelLoadError("weights missing"),
            ):
                with TestClient(app) as c:
                    image_bytes = _create_test_image_bytes()
                    response = c.post(
                        "/ocr",
                        files={"image": ("test.jpg", image_bytes, "image/jpeg")},
                    )
        finally:
            settings.load_models_on_startup = original_load_models
            app.dependency_overrides.clear()

        assert response.status_code == 503
        assert "unavailable" in response.json()["detail"].lower()

    def test_health_responds_while_ocr_in_flight(self):
        """A long-running OCR request must not block the event loop (/health)."""
        from app.config import settings
        from app.middleware.firebase_auth import verify_firebase_token

        app.dependency_overrides[verify_firebase_token] = _mock_firebase_token
        original_load_models = settings.load_models_on_startup
        settings.load_models_on_startup = False

        def slow_process_page(image):
            time.sleep(1.0)
            return _mock_process_page(image)

        try:
            with patch("app.routers.ocr.process_page", side_effect=slow_process_page):
                with TestClient(app) as c:
                    image_bytes = _create_test_image_bytes()
                    ocr_result = {}

                    def do_ocr():
                        ocr_result["response"] = c.post(
                            "/ocr",
                            files={"image": ("test.jpg", image_bytes, "image/jpeg")},
                        )

                    ocr_thread = threading.Thread(target=do_ocr)
                    ocr_thread.start()
                    time.sleep(0.3)  # let the OCR request reach process_page

                    start = time.monotonic()
                    health_response = c.get("/health")
                    elapsed = time.monotonic() - start

                    ocr_thread.join(timeout=10)
        finally:
            settings.load_models_on_startup = original_load_models
            app.dependency_overrides.clear()

        assert health_response.status_code == 200
        assert elapsed < 0.5, f"/health blocked for {elapsed:.2f}s during OCR"
        assert ocr_result["response"].status_code == 200

    def test_billing_job_marks_completed_when_job_metadata_present(self, client):
        """Job metadata triggers Firestore-backed validation and completion tracking."""
        from app.config import settings

        image_bytes = _create_test_image_bytes()
        billing_service = Mock()
        original_billing_enforced = settings.billing_enforced
        settings.billing_enforced = False
        try:
            with patch(
                "app.routers.ocr.get_billing_service",
                return_value=billing_service,
            ):
                response = client.post(
                    "/ocr",
                    files={"image": ("test.jpg", image_bytes, "image/jpeg")},
                    data={"job_id": "job-123", "page_index": "0"},
                )
        finally:
            settings.billing_enforced = original_billing_enforced

        assert response.status_code == 200
        billing_service.validate_active_ocr_job.assert_called_once_with(
            uid="test-user-123",
            job_id="job-123",
            page_index=0,
        )
        billing_service.mark_ocr_page_completed.assert_called_once_with(
            uid="test-user-123",
            job_id="job-123",
            page_index=0,
        )

    def test_billing_completion_skipped_when_client_disconnected(self, client):
        """Pages abandoned by the client are not marked as delivered."""
        from app.config import settings

        image_bytes = _create_test_image_bytes()
        billing_service = Mock()
        original_billing_enforced = settings.billing_enforced
        settings.billing_enforced = False
        try:
            with patch(
                "app.routers.ocr.get_billing_service",
                return_value=billing_service,
            ):
                with patch(
                    "starlette.requests.Request.is_disconnected",
                    new=AsyncMock(return_value=True),
                ):
                    response = client.post(
                        "/ocr",
                        files={"image": ("test.jpg", image_bytes, "image/jpeg")},
                        data={"job_id": "job-123", "page_index": "0"},
                    )
        finally:
            settings.billing_enforced = original_billing_enforced

        assert response.status_code == 200
        billing_service.validate_active_ocr_job.assert_called_once()
        billing_service.mark_ocr_page_completed.assert_not_called()

    def test_billing_enforced_requires_job_metadata(self, client):
        """When billing is enforced, job metadata is mandatory."""
        from app.config import settings

        image_bytes = _create_test_image_bytes()
        original_billing_enforced = settings.billing_enforced
        settings.billing_enforced = True
        try:
            response = client.post(
                "/ocr",
                files={"image": ("test.jpg", image_bytes, "image/jpeg")},
            )
        finally:
            settings.billing_enforced = original_billing_enforced

        assert response.status_code == 422
        assert "job_id and page_index are required" in response.json()["detail"]

    def test_api_key_mode_bypasses_billing_enforcement(self, client):
        """AUTH_API_KEY mode treats /ocr as plain OCR even if billing is enforced."""
        from app.config import settings

        image_bytes = _create_test_image_bytes()
        billing_service = Mock()
        original_billing_enforced = settings.billing_enforced
        original_auth_api_key = settings.auth_api_key
        settings.billing_enforced = True
        settings.auth_api_key = "shared-secret"
        try:
            with patch(
                "app.routers.ocr.get_billing_service",
                return_value=billing_service,
            ):
                response = client.post(
                    "/ocr",
                    files={"image": ("test.jpg", image_bytes, "image/jpeg")},
                )
        finally:
            settings.billing_enforced = original_billing_enforced
            settings.auth_api_key = original_auth_api_key

        assert response.status_code == 200
        billing_service.validate_active_ocr_job.assert_not_called()
        billing_service.mark_ocr_page_completed.assert_not_called()

    def test_api_key_mode_ignores_job_fields(self, client):
        """AUTH_API_KEY mode ignores billing metadata, even if partial fields are sent."""
        from app.config import settings

        image_bytes = _create_test_image_bytes()
        billing_service = Mock()
        original_billing_enforced = settings.billing_enforced
        original_auth_api_key = settings.auth_api_key
        settings.billing_enforced = True
        settings.auth_api_key = "shared-secret"
        try:
            with patch(
                "app.routers.ocr.get_billing_service",
                return_value=billing_service,
            ):
                response = client.post(
                    "/ocr",
                    files={"image": ("test.jpg", image_bytes, "image/jpeg")},
                    data={"job_id": "job-123"},
                )
        finally:
            settings.billing_enforced = original_billing_enforced
            settings.auth_api_key = original_auth_api_key

        assert response.status_code == 200
        billing_service.validate_active_ocr_job.assert_not_called()
        billing_service.mark_ocr_page_completed.assert_not_called()
