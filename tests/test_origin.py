"""Origin checks for the GET endpoint that spends tokens."""

from __future__ import annotations

import pytest

from rag_ic.api.origin import origin_is_trusted


def test_a_request_without_origin_is_allowed() -> None:
    # curl, a server-side caller, a same-origin EventSource.
    assert origin_is_trusted(origin=None, host="assist.aurora.local")


def test_same_origin_is_allowed() -> None:
    assert origin_is_trusted(
        origin="http://assist.aurora.local",
        host="assist.aurora.local",
    )
    assert origin_is_trusted(
        origin="https://assist.aurora.local:8443",
        host="assist.aurora.local:8443",
    )


def test_another_site_is_refused() -> None:
    # The <img src> case: the answer is discarded, but the tokens are spent.
    for origin in ("https://evil.example", "http://localhost:9999", "null"):
        assert not origin_is_trusted(origin=origin, host="assist.aurora.local"), origin


def test_a_configured_front_end_is_allowed() -> None:
    assert origin_is_trusted(
        origin="https://intranet.aurora.example",
        host="assist.aurora.local",
        allowed_origins=["https://intranet.aurora.example"],
    )


def test_origin_matching_is_not_prefix_based() -> None:
    # A suffix that merely *looks* like the host must not pass.
    assert not origin_is_trusted(
        origin="https://assist.aurora.local.evil.example",
        host="assist.aurora.local",
    )


def test_localhost_and_missing_host_still_behave() -> None:
    assert origin_is_trusted(origin="http://localhost:8000", host="localhost:8000")
    assert not origin_is_trusted(origin="http://localhost:8000", host=None)
    assert origin_is_trusted(origin=None, host=None)


@pytest.mark.parametrize("origin", ["not a url", "://", "ftp:/x"])
def test_a_malformed_origin_is_refused(origin: str) -> None:
    assert not origin_is_trusted(origin=origin, host="assist.aurora.local")


def test_an_empty_origin_header_is_treated_as_absent() -> None:
    # No browser lets a page set `Origin`, so an empty value can only come from
    # a non-browser client — the same call as a missing header.
    assert origin_is_trusted(origin="", host="assist.aurora.local")
