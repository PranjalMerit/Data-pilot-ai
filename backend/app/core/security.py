"""In-memory sliding-window rate limiter and HTTP security headers."""

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Tuple

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def reset(self) -> None:
        """Clear all recorded request timestamps (useful for isolated tests)."""
        with self._lock:
            self._hits.clear()

    def check(self, client_key: str) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for `client_key`."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0

    def enforce(self, request: Request) -> None:
        """FastAPI dependency enforcing rate limits per client IP."""
        client_ip = request.client.host if request.client else "unknown"
        key = f"{client_ip}:{request.url.path}"
        allowed, retry_after = self.check(key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry later.",
                headers={"Retry-After": str(retry_after)},
            )


upload_rate_limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=60)
job_rate_limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)
