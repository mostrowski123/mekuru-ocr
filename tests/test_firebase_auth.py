"""Tests for Firebase ID token verification middleware."""

from unittest.mock import patch

import pytest
from fastapi import HTTPException

from app.config import settings
from app.middleware.firebase_auth import verify_firebase_token


class FakeCredentials:
    """Mimics HTTPAuthorizationCredentials."""

    def __init__(self, token: str):
        self.credentials = token
        self.scheme = "Bearer"


class TestVerifyFirebaseToken:
    def setup_method(self):
        self._original_auth_api_key = settings.auth_api_key
        self._original_auth_api_key_uid = settings.auth_api_key_uid
        settings.auth_api_key = None
        settings.auth_api_key_uid = "api-key-user"

    def teardown_method(self):
        settings.auth_api_key = self._original_auth_api_key
        settings.auth_api_key_uid = self._original_auth_api_key_uid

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
        expired_error = type("ExpiredError", (Exception,), {})
        mock_auth_module.ExpiredIdTokenError = expired_error
        mock_auth_module.InvalidIdTokenError = type("InvalidError", (Exception,), {})
        mock_auth_module.CertificateFetchError = type(
            "CertificateError", (Exception,), {}
        )
        mock_auth_module.verify_id_token.side_effect = expired_error()

        with pytest.raises(HTTPException) as exc_info:
            verify_firebase_token(FakeCredentials("expired-token"))

        assert exc_info.value.status_code == 401
        assert "expired" in exc_info.value.detail.lower()

    @patch("app.middleware.firebase_auth._get_firebase_app")
    @patch("app.middleware.firebase_auth.auth")
    def test_invalid_token(self, mock_auth_module, mock_get_app):
        """Invalid token raises 401."""
        mock_auth_module.ExpiredIdTokenError = type("ExpiredError", (Exception,), {})
        invalid_error = type("InvalidError", (Exception,), {})
        mock_auth_module.InvalidIdTokenError = invalid_error
        mock_auth_module.CertificateFetchError = type(
            "CertificateError", (Exception,), {}
        )
        mock_auth_module.verify_id_token.side_effect = invalid_error()

        with pytest.raises(HTTPException) as exc_info:
            verify_firebase_token(FakeCredentials("garbage"))

        assert exc_info.value.status_code == 401
        assert "invalid" in exc_info.value.detail.lower()

    @patch("app.middleware.firebase_auth._get_firebase_app")
    @patch("app.middleware.firebase_auth.auth")
    def test_certificate_fetch_error(self, mock_auth_module, mock_get_app):
        """Certificate fetch failure raises 500."""
        mock_auth_module.ExpiredIdTokenError = type("ExpiredError", (Exception,), {})
        mock_auth_module.InvalidIdTokenError = type("InvalidError", (Exception,), {})
        certificate_error = type("CertificateError", (Exception,), {})
        mock_auth_module.CertificateFetchError = certificate_error
        mock_auth_module.verify_id_token.side_effect = certificate_error()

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

    @patch("app.middleware.firebase_auth._get_firebase_app")
    def test_valid_api_key(self, mock_get_app):
        """A configured AUTH_API_KEY switches auth to static bearer-key mode."""
        settings.auth_api_key = "shared-secret"

        result = verify_firebase_token(FakeCredentials("shared-secret"))

        assert result == {
            "uid": "api-key-user",
            "auth_provider": "api_key",
        }
        mock_get_app.assert_not_called()

    def test_invalid_api_key(self):
        """Mismatched API keys raise 401."""
        settings.auth_api_key = "shared-secret"

        with pytest.raises(HTTPException) as exc_info:
            verify_firebase_token(FakeCredentials("wrong-secret"))

        assert exc_info.value.status_code == 401
        assert "api key" in exc_info.value.detail.lower()

    def test_non_ascii_api_key_rejected_with_401(self):
        """Non-ASCII bearer tokens must 401, not crash compare_digest."""
        settings.auth_api_key = "shared-secret"

        with pytest.raises(HTTPException) as exc_info:
            verify_firebase_token(FakeCredentials("シークレット"))

        assert exc_info.value.status_code == 401

    def test_non_ascii_configured_key_matches(self):
        """A non-ASCII configured key still authenticates its exact match."""
        settings.auth_api_key = "秘密のキー"

        result = verify_firebase_token(FakeCredentials("秘密のキー"))

        assert result["auth_provider"] == "api_key"
