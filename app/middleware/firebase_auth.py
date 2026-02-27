"""Firebase ID token verification as a FastAPI dependency."""

from __future__ import annotations

import logging

import firebase_admin
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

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


def verify_firebase_token(
    credentials: HTTPAuthorizationCredentials = Depends(_security),
) -> dict:
    """FastAPI dependency that verifies a Firebase ID token.

    Returns the decoded token dict containing 'uid' and other claims.
    Raises 401 if the token is invalid or expired.
    """
    from firebase_admin import auth

    _get_firebase_app()

    token = credentials.credentials
    try:
        decoded = auth.verify_id_token(token)
        return decoded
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
