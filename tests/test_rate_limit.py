"""Tests for per-UID sliding window rate limiter."""

import time
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from app.middleware.rate_limit import RateLimiter


class TestRateLimiter:
    def test_allows_requests_within_limit(self):
        limiter = RateLimiter(max_requests=5, window_seconds=60)
        for _ in range(5):
            limiter.check("user-1")  # Should not raise

    def test_blocks_requests_over_limit(self):
        limiter = RateLimiter(max_requests=3, window_seconds=60)
        for _ in range(3):
            limiter.check("user-1")

        with pytest.raises(HTTPException) as exc_info:
            limiter.check("user-1")

        assert exc_info.value.status_code == 429
        assert "Retry-After" in exc_info.value.headers

    def test_different_uids_independent(self):
        limiter = RateLimiter(max_requests=2, window_seconds=60)
        limiter.check("user-a")
        limiter.check("user-a")

        # user-a is at limit, but user-b should be fine
        limiter.check("user-b")

        with pytest.raises(HTTPException):
            limiter.check("user-a")

    def test_expired_requests_freed(self):
        limiter = RateLimiter(max_requests=2, window_seconds=1)
        limiter.check("user-1")
        limiter.check("user-1")

        # Wait for window to expire
        time.sleep(1.1)

        # Should be allowed again
        limiter.check("user-1")

    def test_get_remaining(self):
        limiter = RateLimiter(max_requests=5, window_seconds=60)
        assert limiter.get_remaining("user-1") == 5

        limiter.check("user-1")
        limiter.check("user-1")
        assert limiter.get_remaining("user-1") == 3

    def test_reset(self):
        limiter = RateLimiter(max_requests=2, window_seconds=60)
        limiter.check("user-1")
        limiter.check("user-1")

        with pytest.raises(HTTPException):
            limiter.check("user-1")

        limiter.reset("user-1")
        limiter.check("user-1")  # Should work after reset

    def test_retry_after_header_value(self):
        limiter = RateLimiter(max_requests=1, window_seconds=60)
        limiter.check("user-1")

        with pytest.raises(HTTPException) as exc_info:
            limiter.check("user-1")

        retry_after = int(exc_info.value.headers["Retry-After"])
        assert 0 < retry_after <= 61

    def test_rate_limit_message_includes_limit_info(self):
        limiter = RateLimiter(max_requests=100, window_seconds=86400)
        for _ in range(100):
            limiter.check("user-1")

        with pytest.raises(HTTPException) as exc_info:
            limiter.check("user-1")

        assert "100" in exc_info.value.detail

    def test_prunes_stale_uids(self):
        limiter = RateLimiter(
            max_requests=1,
            window_seconds=1,
            prune_interval_seconds=1,
        )
        limiter.check("user-stale")
        time.sleep(1.1)

        # Trigger a prune pass from another request.
        limiter.check("user-fresh")

        assert "user-stale" not in limiter._requests
