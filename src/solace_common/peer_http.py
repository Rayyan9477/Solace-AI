"""The connection limits of an HTTP client that lives longer than one call (WS-03.F5)."""
from __future__ import annotations

import httpx

# A POST that meets the close of an idle connection fails, and is not sent again. So a client closes first: before
# our servers (75 s, ``--timeout-keep-alive``) and before uvicorn's default of 5 s, which a peer of a rolling deploy
# still runs with.
CLIENT_KEEPALIVE_SECONDS = 3.0


def peer_limits() -> httpx.Limits:
    """httpx's own connection limits, with the shorter keep-alive."""
    return httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=CLIENT_KEEPALIVE_SECONDS)
