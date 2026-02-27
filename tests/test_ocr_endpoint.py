"""Integration tests for the /ocr endpoint using FastAPI TestClient."""

import io
from unittest.mock import MagicMock, patch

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
    from app.middleware.firebase_auth import verify_firebase_token
    from app.middleware.rate_limit import rate_limiter

    app.dependency_overrides[verify_firebase_token] = _mock_firebase_token

    with patch("app.routers.ocr.process_page", side_effect=_mock_process_page):
        with TestClient(app) as c:
            yield c

    # Reset rate limiter and dependency overrides
    rate_limiter.reset("test-user-123")
    app.dependency_overrides.clear()


class TestHealthEndpoint:
    def test_health(self):
        """Health endpoint returns ok without auth."""
        # Don't use the fixture — test without auth override
        with TestClient(app) as c:
            response = c.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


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
        assert data["blocks"][0]["font_size"] == 24.0  # snake_case key

    def test_png_accepted(self, client):
        """PNG images are accepted."""
        image_bytes = _create_test_image_bytes(fmt="PNG")
        response = client.post(
            "/ocr",
            files={"image": ("test.png", image_bytes, "image/png")},
        )
        assert response.status_code == 200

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

        original_max = settings.max_image_size_bytes
        settings.max_image_size_bytes = 200
        try:
            image_bytes = _create_test_image_bytes(width=128, height=128, fmt="PNG")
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

    def test_corrupt_image(self, client):
        """Corrupt image data returns 422."""
        # Override process_page mock — we need the real image decode to fail
        from app.middleware.firebase_auth import verify_firebase_token

        app.dependency_overrides[verify_firebase_token] = _mock_firebase_token

        with TestClient(app) as c:
            response = c.post(
                "/ocr",
                files={
                    "image": ("corrupt.jpg", b"not-valid-jpeg-data", "image/jpeg")
                },
            )
        assert response.status_code == 422
        assert "decode" in response.json()["detail"].lower()
        app.dependency_overrides.clear()

    def test_missing_auth_returns_403(self):
        """Request without auth header returns 403 (FastAPI HTTPBearer default)."""
        image_bytes = _create_test_image_bytes()
        with TestClient(app) as c:
            response = c.post(
                "/ocr",
                files={"image": ("test.jpg", image_bytes, "image/jpeg")},
            )
        assert response.status_code == 403

    def test_rate_limiting(self, client):
        """Requests exceeding rate limit return 429."""
        from app.middleware.rate_limit import rate_limiter

        # Set a very low limit
        original_max = rate_limiter.max_requests
        rate_limiter.max_requests = 2

        image_bytes = _create_test_image_bytes()

        # First two should succeed
        for _ in range(2):
            resp = client.post(
                "/ocr",
                files={"image": ("test.jpg", image_bytes, "image/jpeg")},
            )
            assert resp.status_code == 200

        # Third should be rate limited
        resp = client.post(
            "/ocr",
            files={"image": ("test.jpg", image_bytes, "image/jpeg")},
        )
        assert resp.status_code == 429
        assert "Retry-After" in resp.headers

        # Restore
        rate_limiter.max_requests = original_max
        rate_limiter.reset("test-user-123")

    def test_ocr_pipeline_error(self):
        """Pipeline failure returns 500."""
        from app.middleware.firebase_auth import verify_firebase_token

        app.dependency_overrides[verify_firebase_token] = _mock_firebase_token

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

        assert response.status_code == 500
        assert "failed" in response.json()["detail"].lower()
        app.dependency_overrides.clear()
