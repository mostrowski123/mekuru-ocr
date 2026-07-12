"""Bearer-token verification as a FastAPI dependency."""

from __future__ import annotations

import logging
import secrets

import firebase_admin
from firebase_admin import auth
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

logger = logging.getLogger(__name__)

_security = HTTPBearer()


def _get_firebase_app() -> firebase_admin.App:
    """Get or initialize the default Firebase app."""
    try:
        return firebase_admin.get_app()
    except ValueError:
        # Not yet initialized — initialize with default credentials.
        # GOOGLE_APPLICATION_CREDENTIALS env var points to the service account.
        return firebase_admin.initialize_app()


def _verify_api_key(
    credentials: HTTPAuthorizationCredentials,
) -> dict:
    token = credentials.credentials
    expected_key = settings.auth_api_key
    if expected_key is None:
        logger.error("AUTH_API_KEY is not configured, but API key auth was requested.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server authentication is misconfigured.",
        )

    # Compare as bytes: compare_digest raises TypeError on non-ASCII str,
    # which would turn a bad token into a 500 instead of a 401.
    if not secrets.compare_digest(
        token.encode("utf-8"), expected_key.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    return {
        "uid": settings.auth_api_key_uid,
        "auth_provider": "api_key",
    }


def _verify_firebase_id_token(
    credentials: HTTPAuthorizationCredentials,
) -> dict:
    """Verify a Firebase ID token and return decoded claims."""
    token = credentials.credentials
    _get_firebase_app()

    try:
        return auth.verify_id_token(token)
    except auth.ExpiredIdTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Firebase ID token has expired. Please refresh and retry.",
        )
    except auth.InvalidIdTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Firebase ID token.",
        )
    except auth.CertificateFetchError:
        logger.exception("Failed to fetch Firebase public keys.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server failed to verify authentication. Please try again later.",
        )
    except Exception:
        logger.exception("Unexpected error verifying Firebase token.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed.",
        )


def verify_firebase_token(
    credentials: HTTPAuthorizationCredentials = Depends(_security),
) -> dict:
    """Verify the request bearer token and return a normalized user payload.

    If AUTH_API_KEY is set, the bearer token must match that shared secret.
    Otherwise, the bearer token is verified as a Firebase ID token.
    """
    if settings.auth_api_key is not None:
        return _verify_api_key(credentials)
    return _verify_firebase_id_token(credentials)
