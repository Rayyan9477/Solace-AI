"""MVP-326 (session half): behind Caddy, sessions keep the real client IP, not the proxy's.

The consent-record half is ``test_mvp_326_consent_client_ip.py``.
"""
from __future__ import annotations

from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import pytest
from identity_testkit import (
    build_identity_app,
    claims,
    client_for,
    enable_google_oauth,
    google_round_trip,
    login,
    seed_user,
)
from starlette.requests import Request

from src import api_deps
from src.infrastructure.oauth_google import GoogleIdentity

XFF = {"X-Forwarded-For": "198.51.100.7"}


async def _session_ip(state, tokens) -> str:
    session = await state.session_manager.get_session(UUID(claims(tokens["access_token"])["sid"]))
    return session.ip_address


async def test_mvp_326_login_session_records_the_forwarded_client_ip(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c, headers=XFF)
    assert await _session_ip(state, tokens) == "198.51.100.7"


async def test_mvp_326_forwarded_header_is_ignored_without_trusted_hops(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "0")
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c, headers=XFF)
    assert await _session_ip(state, tokens) == "127.0.0.1"


async def test_mvp_326_google_exchange_session_records_the_forwarded_client_ip(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    app, state = build_identity_app()
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-1", email="g@example.com", email_verified=True))
    async with client_for(app) as c:
        cb = await google_round_trip(c)
        code = parse_qs(urlsplit(cb.headers["location"]).query)["code"][0]
        tokens = (await c.post("/api/v1/auth/oauth/google/exchange", json={"code": code}, headers=XFF)).json()
    assert await _session_ip(state, tokens) == "198.51.100.7"


async def test_mvp_326_what_the_caller_puts_in_the_header_itself_does_not_count(monkeypatch):
    """Caddy appends the address it sees; everything to the left of it is the caller's own text."""
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c, headers={"X-Forwarded-For": "203.0.113.9, 198.51.100.7"})
    assert await _session_ip(state, tokens) == "198.51.100.7"


def _request(*, client: tuple[str, int] | None, forwarded: str | None = None) -> Request:
    headers = [] if forwarded is None else [(b"x-forwarded-for", forwarded.encode())]
    return Request({"type": "http", "client": client, "headers": headers})


LONGEST_IPV6 = "0000:0000:0000:0000:0000:ffff:255.255.255.255"


@pytest.mark.parametrize(("client", "forwarded", "stored"), [
    (("127.0.0.1", 1), "198.51.100.7", "198.51.100.7"),
    (("127.0.0.1", 1), None, "127.0.0.1"),
    (("127.0.0.1", 1), LONGEST_IPV6, LONGEST_IPV6),  # 45 characters, the width of the column
    (("127.0.0.1", 1), LONGEST_IPV6 + "0", None),
    (("127.0.0.1", 1), "unknown", None),
    (None, None, None),
], ids=["forwarded", "peer", "longest", "too-long", "header-says-unknown", "no-peer"])
def test_mvp_326_request_ip_is_an_address_that_can_be_stored_or_none(monkeypatch, client, forwarded, stored):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    assert api_deps.request_ip(_request(client=client, forwarded=forwarded)) == stored
