"""Firestore-backed OCR job validation and page completion tracking."""

from __future__ import annotations

from datetime import datetime, timezone
import logging

import firebase_admin
from firebase_admin import firestore

logger = logging.getLogger(__name__)

_OCR_JOB_COLLECTION = "ocr_jobs"
_billing_service: BillingService | None = None


class BillingHttpError(Exception):
    """Structured billing error for HTTP responses."""

    def __init__(self, status_code: int, detail: str | dict):
        super().__init__(detail if isinstance(detail, str) else detail.get("message"))
        self.status_code = status_code
        self.detail = detail


def _get_firebase_app() -> firebase_admin.App:
    try:
        return firebase_admin.get_app()
    except ValueError:
        return firebase_admin.initialize_app()


class BillingService:
    """Reads OCR job state from Firestore and tracks page completion."""

    def __init__(self) -> None:
        _get_firebase_app()
        self._db = firestore.client()

    def _job_ref(self, job_id: str):
        return self._db.collection(_OCR_JOB_COLLECTION).document(job_id)

    @staticmethod
    def _coerce_utc(value) -> datetime:
        if isinstance(value, datetime):
            dt = value
        else:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _ensure_job_is_active(
        self,
        *,
        uid: str,
        job_id: str,
        page_index: int | None = None,
    ) -> dict:
        snapshot = self._job_ref(job_id).get()
        if not snapshot.exists:
            raise BillingHttpError(
                404,
                {
                    "code": "job_not_found",
                    "message": "The requested OCR job was not found.",
                },
            )

        data = snapshot.to_dict() or {}
        if data.get("uid") != uid:
            raise BillingHttpError(
                403,
                {
                    "code": "job_forbidden",
                    "message": "This OCR job belongs to a different user.",
                },
            )

        status = data.get("status")
        if status != "active":
            raise BillingHttpError(
                409,
                {
                    "code": "job_not_active",
                    "message": f"The OCR job is already {status}.",
                },
            )

        expires_at = data.get("expiresAt")
        if expires_at is not None and self._coerce_utc(expires_at) <= self._now():
            raise BillingHttpError(
                409,
                {
                    "code": "job_expired",
                    "message": "The OCR job has expired.",
                },
            )

        if page_index is not None:
            reserved_pages = int(data.get("reservedPages", 0))
            if page_index < 0 or page_index >= reserved_pages:
                raise BillingHttpError(
                    422,
                    {
                        "code": "page_index_out_of_range",
                        "message": "page_index is outside the reserved OCR job range.",
                    },
                )

        return data

    def validate_active_ocr_job(self, *, uid: str, job_id: str, page_index: int) -> None:
        self._ensure_job_is_active(uid=uid, job_id=job_id, page_index=page_index)

    def mark_ocr_page_completed(self, *, uid: str, job_id: str, page_index: int) -> None:
        job_ref = self._job_ref(job_id)
        page_ref = job_ref.collection("pages").document(str(page_index))
        now = self._now()
        transaction = self._db.transaction()

        @firestore.transactional
        def _apply(transaction):
            job_snapshot = job_ref.get(transaction=transaction)
            if not job_snapshot.exists:
                raise BillingHttpError(
                    404,
                    {
                        "code": "job_not_found",
                        "message": "The requested OCR job was not found.",
                    },
                )

            job_data = job_snapshot.to_dict() or {}
            if job_data.get("uid") != uid:
                raise BillingHttpError(
                    403,
                    {
                        "code": "job_forbidden",
                        "message": "This OCR job belongs to a different user.",
                    },
                )

            if job_data.get("status") != "active":
                raise BillingHttpError(
                    409,
                    {
                        "code": "job_not_active",
                        "message": "The OCR job is no longer active.",
                    },
                )

            page_snapshot = page_ref.get(transaction=transaction)
            if page_snapshot.exists:
                return

            current_completed = int(job_data.get("completedPages", 0))
            reserved_pages = int(job_data.get("reservedPages", 0))
            next_completed = min(current_completed + 1, reserved_pages)
            transaction.set(
                page_ref,
                {
                    "pageIndex": page_index,
                    "createdAt": now,
                },
            )
            transaction.set(
                job_ref,
                {
                    "completedPages": next_completed,
                    "updatedAt": now,
                },
                merge=True,
            )

        _apply(transaction)
        logger.info(
            "OCR page completion recorded: uid=%s job_id=%s page_index=%d",
            uid,
            job_id,
            page_index,
        )


def get_billing_service() -> BillingService:
    global _billing_service

    if _billing_service is None:
        _billing_service = BillingService()
    return _billing_service
