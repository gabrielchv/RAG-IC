"""A small token bucket for the endpoints that spend model tokens.

Retrieval is cheap and local; generation is neither. Without a limit, one client
— a misbehaving script, a stuck retry loop, a colleague's notebook — can drain
the project's API quota, and every other user then gets a provider error that
looks like a bug in this code.

The limiter is in-process and per-instance, which is honest for a single-machine
proof of concept: it bounds one client against one server. It is *not* a
distributed quota (two instances would allow twice the rate), and the docstring
says so rather than implying otherwise. The algorithms are here rather than
inline in the route so the arithmetic can be tested with an injected clock.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

__all__ = ["Decision", "RateLimiter", "TokenBucket"]


@dataclass(frozen=True)
class Decision:
    allowed: bool
    """Seconds to wait before retrying; 0 when allowed."""
    retry_after_seconds: int
    remaining: int


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class TokenBucket:
    """Classic token bucket: ``capacity`` burst, refilled at a steady rate."""

    def __init__(self, *, capacity: int, refill_per_second: float) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if refill_per_second <= 0:
            raise ValueError("refill_per_second must be positive")
        self.capacity = capacity
        self.refill_per_second = refill_per_second

    def consume(self, bucket: _Bucket | None, now: float) -> tuple[Decision, _Bucket]:
        """Takes one token if there is one, returning the updated bucket.

        Refill is computed from elapsed time rather than a timer, so an idle
        process costs nothing and a sleeping one does not accumulate interest
        beyond the capacity.
        """
        if bucket is None:
            bucket = _Bucket(tokens=float(self.capacity), updated_at=now)

        elapsed = max(0.0, now - bucket.updated_at)
        tokens = min(float(self.capacity), bucket.tokens + elapsed * self.refill_per_second)
        updated = _Bucket(tokens=tokens, updated_at=now)

        if tokens < 1.0:
            missing = 1.0 - tokens
            retry = int(missing / self.refill_per_second) + 1
            return Decision(allowed=False, retry_after_seconds=retry, remaining=0), updated

        updated.tokens = tokens - 1.0
        return (
            Decision(allowed=True, retry_after_seconds=0, remaining=int(updated.tokens)),
            updated,
        )


class RateLimiter:
    """Per-key buckets, with the clock and the bucket lifetime injectable."""

    def __init__(
        self,
        *,
        capacity: int,
        refill_per_second: float,
        idle_ttl_seconds: float = 600.0,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._bucket = TokenBucket(capacity=capacity, refill_per_second=refill_per_second)
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()
        self._idle_ttl = idle_ttl_seconds
        self._now = now

    def check(self, key: str) -> Decision:
        now = self._now()
        with self._lock:
            decision, bucket = self._bucket.consume(self._buckets.get(key), now)
            self._buckets[key] = bucket
            self._prune(now)
            return decision

    def _prune(self, now: float) -> None:
        """Drops buckets that have not been touched for a while.

        Without this the dict grows with distinct client addresses — the same
        unbounded-growth mistake as an uncapped set, just slower.
        """
        if len(self._buckets) < 1024:
            return
        stale = [
            key for key, bucket in self._buckets.items() if now - bucket.updated_at > self._idle_ttl
        ]
        for key in stale:
            del self._buckets[key]

    def reset(self) -> None:
        """Clears all buckets. For tests."""
        with self._lock:
            self._buckets.clear()
