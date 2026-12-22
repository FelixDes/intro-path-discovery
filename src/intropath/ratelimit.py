"""In-process sliding-window rate limiting for public deployments."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Sequence


class SlidingWindowLimiter:
    """Thread-safe sliding-window counter (shared across browser sessions)."""

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = limit
        self.window_s = window_s
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

    def is_limited(self, now: float | None = None) -> bool:
        if self.limit <= 0:
            return False
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._prune(ts)
            return len(self._events) >= self.limit

    def allow(self, now: float | None = None) -> bool:
        if self.limit <= 0:
            return True
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._prune(ts)
            if len(self._events) >= self.limit:
                return False
            self._events.append(ts)
            return True

    def record(self, now: float | None = None) -> None:
        if self.limit <= 0:
            return
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._prune(ts)
            self._events.append(ts)

    def retry_after_s(self, now: float | None = None) -> int:
        if self.limit <= 0:
            return 0
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._prune(ts)
            if len(self._events) < self.limit or not self._events:
                return 0
            remaining = self.window_s - (ts - self._events[0])
            return max(1, math.ceil(remaining))

    def is_idle(self, now: float | None = None) -> bool:
        """True when no events remain inside the current sliding window."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._prune(ts)
            return not self._events

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


_LIMITERS: dict[str, SlidingWindowLimiter] = {}
_STATIC_LIMITERS = frozenset({"llm_min", "llm_hour", "external_api", "auth_fail_global"})
_PRUNE_THRESHOLD = 256
_MAX_LIMITERS = 1024
_REGISTRY_LOCK = threading.Lock()


def get_limiter(name: str, limit: int, window_s: float) -> SlidingWindowLimiter:
    """Return the process-wide limiter registered under `name`."""
    with _REGISTRY_LOCK:
        limiter = _LIMITERS.get(name)
        if limiter is None or limiter.limit != limit or limiter.window_s != window_s:
            if limiter is None and len(_LIMITERS) >= _PRUNE_THRESHOLD:
                ts = time.monotonic()
                stale = [
                    key
                    for key, value in _LIMITERS.items()
                    if key not in _STATIC_LIMITERS and value.is_idle(ts)
                ]
                for key in stale:
                    _LIMITERS.pop(key, None)
                if len(_LIMITERS) >= _MAX_LIMITERS:
                    for key in list(_LIMITERS):
                        if key not in _STATIC_LIMITERS:
                            _LIMITERS.pop(key, None)
                            break
            limiter = SlidingWindowLimiter(limit=limit, window_s=window_s)
            _LIMITERS[name] = limiter
        return limiter


def allow_all(
    limiters: Sequence[SlidingWindowLimiter],
    now: float | None = None,
) -> SlidingWindowLimiter | None:
    """Atomically reserve one slot in every limiter.

    Returns the first limiter that blocks the request (leaving all limiters unchanged),
    or None when a slot was reserved across all limiters.
    """
    ts = time.monotonic() if now is None else now
    with _REGISTRY_LOCK:
        for limiter in limiters:
            if limiter.is_limited(ts):
                return limiter
        for limiter in limiters:
            limiter.record(ts)
        return None


def reset_all() -> None:
    """Clear all registered limiters (intended for tests)."""
    with _REGISTRY_LOCK:
        for limiter in _LIMITERS.values():
            limiter.reset()
        _LIMITERS.clear()
