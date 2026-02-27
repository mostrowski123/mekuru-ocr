"""Tests for Firebase ID token verification middleware."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from app.middleware.firebase_auth import verify_firebase_token


class FakeCredentials:
    """Mimics HTTPAuthorizationCredentials."""

    def __init__(self, token: str):
        self.credentials = token
        self.scheme = "Bearer"


class TestVerifyFirebaseToken:
    @patch("app.middleware.firebase_auth._get_firebase_app")
    @patch("app.middleware.firebase_auth.auth")
    def test_valid_token(self, mock_auth_module, mock_get_app):
        """Valid token returns decoded claims with uid."""
        mock_auth_module.verify_id_token.return_value = {
            "uid": "test-user-123",
            "email": "test@example.com",
        }

        result = verify_firebase_token(FakeCredentials("valid-token"))

        assert result["uid"] == "test-user-123"
        mock_auth_module.verify_id_token.assert_called_once_with("valid-token")

    @patch("app.middleware.firebase_auth._get_firebase_app")
    @patch("app.middleware.firebase_auth.auth")
    def test_expired_token(self, mock_auth_module, mock_get_app):
        """Expired token raises 401."""
        from firebase_admin import auth as fb_auth

        mock_auth_module.verify_id_token.side_effect = (
            mock_auth_module.ExpiredIdTokenError
        )
        mock_auth_module.ExpiredIdTokenError = fb_auth.ExpiredIdTokenError

        with pytest.raises(HTTPException) as exc_info:
            verify_firebase_token(FakeCredentials("expired-token"))

        assert exc_info.value.status_code == 401
        assert "expired" in exc_info.value.detail.lower()

    @patch("app.middleware.firebase_auth._get_firebase_app")
    @patch("app.middleware.firebase_auth.auth")
    def test_invalid_token(self, mock_auth_module, mock_get_app):
        """Invalid token raises 401."""
        from firebase_admin import auth as fb_auth

        mock_auth_module.verify_id_token.side_effect = (
            mock_auth_module.InvalidIdTokenError
        )
        mock_auth_module.InvalidIdTokenError = fb_auth.InvalidIdTokenError

        with pytest.raises(HTTPException) as exc_info:
            verify_firebase_token(FakeCredentials("garbage"))

        assert exc_info.value.status_code == 401
        assert "invalid" in exc_info.value.detail.lower()

    @patch("app.middleware.firebase_auth._get_firebase_app")
    @patch("app.middleware.firebase_auth.auth")
    def test_certificate_fetch_error(self, mock_auth_module, mock_get_app):
        """Certificate fetch failure raises 500."""
        from firebase_admin import auth as fb_auth

        mock_auth_module.verify_id_token.side_effect = (
            mock_auth_module.CertificateFetchError
        )
        mock_auth_module.CertificateFetchError = fb_auth.CertificateFetchError

        with pytest.raises(HTTPException) as exc_info:
            verify_firebase_token(FakeCredentials("valid-but-cant-verify"))

        assert exc_info.value.status_code == 500

    @patch("app.middleware.firebase_auth._get_firebase_app")
    @patch("app.middleware.firebase_auth.auth")
    def test_unexpected_error(self, mock_auth_module, mock_get_app):
        """Unexpected errors raise 401."""
        mock_auth_module.verify_id_token.side_effect = RuntimeError("unexpected")
        # Set exception classes so isinstance checks don't match
        mock_auth_module.ExpiredIdTokenError = type("E", (Exception,), {})
        mock_auth_module.InvalidIdTokenError = type("I", (Exception,), {})
        mock_auth_module.CertificateFetchError = type("C", (Exception,), {})

        with pytest.raises(HTTPException) as exc_info:
            verify_firebase_token(FakeCredentials("some-token"))

        assert exc_info.value.status_code == 401
