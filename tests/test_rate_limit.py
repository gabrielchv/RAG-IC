"""Token bucket arithmetic, with a clock the test controls."""

from __future__ import annotations

import pytest

from rag_ic.api.rate_limit import RateLimiter, TokenBucket


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_burst_is_allowed_then_refused() -> None:
    limiter = RateLimiter(capacity=3, refill_per_second=1 / 60, now=Clock())

    allowed = [limiter.check("client").allowed for _ in range(3)]
    assert allowed == [True, True, True]
    assert limiter.check("client").allowed is False


def test_refuses_with_a_useful_wait() -> None:
    clock = Clock()
    limiter = RateLimiter(capacity=1, refill_per_second=1 / 60, now=clock)
    limiter.check("client")

    decision = limiter.check("client")

    assert not decision.allowed
    # One token every 60 s: the wait must be a minute, not zero and not an hour.
    assert 55 <= decision.retry_after_seconds <= 61


def test_refills_over_time() -> None:
    clock = Clock()
    limiter = RateLimiter(capacity=2, refill_per_second=1 / 60, now=clock)
    limiter.check("client")
    limiter.check("client")
    assert not limiter.check("client").allowed

    clock.advance(60)
    assert limiter.check("client").allowed


def test_an_idle_client_does_not_bank_more_than_the_burst() -> None:
    clock = Clock()
    limiter = RateLimiter(capacity=2, refill_per_second=1 / 60, now=clock)
    clock.advance(3_600)

    # An hour of idleness refills to capacity (2), not to 60.
    assert [limiter.check("client").allowed for _ in range(2)] == [True, True]
    assert limiter.check("client").allowed is False


def test_clients_have_independent_buckets() -> None:
    limiter = RateLimiter(capacity=1, refill_per_second=1 / 60, now=Clock())
    assert limiter.check("a").allowed
    assert limiter.check("b").allowed
    assert not limiter.check("a").allowed


def test_elapsed_time_never_goes_backwards() -> None:
    # A monotonic clock should not, but a jumped clock must not create tokens.
    clock = Clock()
    limiter = RateLimiter(capacity=1, refill_per_second=1 / 60, now=clock)
    limiter.check("client")
    clock.now -= 500

    assert not limiter.check("client").allowed


def test_rejects_a_nonsensical_configuration() -> None:
    with pytest.raises(ValueError):
        TokenBucket(capacity=0, refill_per_second=1)
    with pytest.raises(ValueError):
        TokenBucket(capacity=1, refill_per_second=0)
