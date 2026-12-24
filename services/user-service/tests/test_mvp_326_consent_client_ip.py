"""MVP-326 (consent half, request R-9): a consent record is evidence, so it holds the user's address, not the proxy's."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from fastapi import FastAPI
from identity_testkit import bearer, build_identity_state, client_for, login, seed_user

from solace_infrastructure.runtime import ServiceRuntimeSpec, create_service_app
from src.api import router as api_router
from src.api_auth import auth_router

CONSENT = {"consent_type": "terms_of_service", "granted": True, "version": "1.0"}


async def _record_consent(forwarded: str) -> tuple[int, str | None, str | None]:
    """The answer's status and address, and the stored address."""
    state = build_identity_state()
    user = await seed_user(state)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield

    app = create_service_app(ServiceRuntimeSpec(service_name="user-service", environment="test", edge=True),
                             lifespan=lifespan, routers=[(auth_router, ""), (api_router, "/api/v1")], title="consent-test")
    app.state.service = state
    async with client_for(app) as c:
        headers = bearer((await login(c))["access_token"])
        r = await c.post("/api/v1/users/me/consent", json=CONSENT, headers={**headers, "X-Forwarded-For": forwarded})
    [record] = await state.consent_repository.get_by_user_id(user.user_id)
    return r.status_code, r.json()["ip_address"], record.ip_address


async def test_mvp_326_a_consent_record_holds_the_forwarded_client_ip(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    assert await _record_consent("198.51.100.7") == (201, "198.51.100.7", "198.51.100.7")


async def test_mvp_326_without_trusted_hops_the_header_is_not_evidence(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "0")
    assert await _record_consent("198.51.100.7") == (201, "127.0.0.1", "127.0.0.1")


@pytest.mark.parametrize("forwarded", ["unknown", "x" * 46])
async def test_mvp_326_an_address_that_cannot_be_stored_does_not_refuse_the_consent(monkeypatch, forwarded):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    assert await _record_consent(forwarded) == (201, None, None)
