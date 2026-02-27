"""Per-UID sliding window rate limiter."""

from __future__ import annotations

import time

from fastapi import HTTPException, status

from app.config import settings


class RateLimiter:
    """In-memory sliding window rate limiter keyed by user UID.

    Tracks request timestamps per UID within a configurable window.
    Resets naturally as old timestamps fall outside the window.
    """

    def __init__(
        self,
        max_requests: int | None = None,
        window_seconds: int | None = None,
        prune_interval_seconds: int = 60,
    ) -> None:
        self.max_requests = max_requests or settings.rate_limit_per_uid
        self.window_seconds = window_seconds or settings.rate_limit_window_seconds
        self.prune_interval_seconds = max(1, prune_interval_seconds)
        self._requests: dict[str, list[float]] = {}
        self._last_prune_at = time.time()

    def check(self, uid: str) -> None:
        """Check if the UID is within rate limits. Raises 429 if exceeded."""
        now = time.time()
        self._prune_stale_uids_if_needed(now)
        cutoff = now - self.window_seconds

        # Get existing timestamps and prune expired ones
        timestamps = self._requests.get(uid, [])
        timestamps = [t for t in timestamps if t > cutoff]

        if len(timestamps) >= self.max_requests:
            # Calculate when the earliest request will expire
            retry_after = int(timestamps[0] - cutoff) + 1
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Maximum {self.max_requests} requests per {self.window_seconds // 3600} hours.",
                headers={"Retry-After": str(retry_after)},
            )

        # Record this request
        timestamps.append(now)
        self._requests[uid] = timestamps

    def _prune_stale_uids_if_needed(self, now: float) -> None:
        if now - self._last_prune_at < self.prune_interval_seconds:
            return

        cutoff = now - self.window_seconds
        stale_uids = [
            uid
            for uid, timestamps in self._requests.items()
            if not any(ts > cutoff for ts in timestamps)
        ]
        for stale_uid in stale_uids:
            self._requests.pop(stale_uid, None)

        self._last_prune_at = now

    def get_remaining(self, uid: str) -> int:
        """Get the number of remaining requests for a UID."""
        now = time.time()
        cutoff = now - self.window_seconds
        timestamps = self._requests.get(uid, [])
        active = [t for t in timestamps if t > cutoff]
        return max(0, self.max_requests - len(active))

    def reset(self, uid: str) -> None:
        """Reset rate limit for a specific UID (for testing)."""
        self._requests.pop(uid, None)


# Global instance shared across requests
rate_limiter = RateLimiter()
