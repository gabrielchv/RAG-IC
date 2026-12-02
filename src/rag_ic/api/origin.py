"""Origin checks for the token-spending endpoints.

`GET /api/ask/stream` exists because ``EventSource`` can only issue GETs. A GET
that costs an LLM call is a liability the POST endpoints do not have: a
cross-origin ``<img src="…/api/ask/stream?q=…">`` or a bare ``fetch(..., {mode:
"no-cors"})`` reaches the server without a preflight, so the request executes and
the tokens are spent even though the browser discards the response.
``SameSite`` cookies do not help — there is no cookie; the endpoint is open by
design on a trusted network.

The defence that fits is an origin check. A browser sends ``Origin`` on
cross-origin requests, so a request whose ``Origin`` names another site is
refused before retrieval starts. A request with no ``Origin`` at all is not a
cross-origin browser request (curl, a server-side client, a same-origin
``EventSource``), and is allowed.
"""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import urlsplit

__all__ = ["origin_is_trusted"]


def _host(value: str) -> str | None:
    """Host (with port) of a URL, or of a bare authority."""
    parts = urlsplit(value if "//" in value else f"//{value}")
    if not parts.netloc:
        return None
    return parts.netloc.lower()


def origin_is_trusted(
    *,
    origin: str | None,
    host: str | None,
    allowed_origins: Sequence[str] = (),
) -> bool:
    """Whether a request from ``origin`` may reach a token-spending endpoint.

    - No ``Origin``: allowed. Only a non-browser (or same-origin) client omits
      it, and neither can be tricked into carrying a victim's credentials here.
    - ``Origin`` matching the ``Host`` the request arrived on: allowed. This is
      the ordinary same-origin page.
    - ``Origin`` matching an explicitly configured origin: allowed, so a
      separate front end (the ``web/`` app served elsewhere) keeps working.
    - Anything else: refused.
    """
    if not origin:
        return True

    origin_host = _host(origin)
    if origin_host is None:
        return False

    if host and origin_host == _host(host):
        return True

    return any(allowed and origin_host == _host(allowed) for allowed in allowed_origins)
