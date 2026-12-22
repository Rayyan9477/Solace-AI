"""MVP-101 on real Redis: two instances of a service share one login bucket per real client."""
from __future__ import annotations

import secrets
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from solace_security.rate_limit import install_rate_limiting

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
LOGIN = "/api/v1/auth/login"


def _instance() -> FastAPI:
    app = FastAPI()

    @app.post(LOGIN)
    async def login():
        return {"ok": False}

    @app.get("/api/v1/users/me")
    async def me():
        return {"ok": True}

    install_rate_limiting(app, SimpleNamespace(service_name="user-service", environment="development",
                                               rate_limited=True, edge=True), force=True)
    return app


def test_two_instances_share_one_login_bucket(redis_url, monkeypatch):
    monkeypatch.setenv("REDIS_URL", redis_url)
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    headers = {"x-forwarded-for": f"198.51.100.{secrets.randbelow(250) + 1}"}
    with TestClient(_instance()) as a, TestClient(_instance()) as b:
        codes = [a.post(LOGIN, headers=headers).status_code for _ in range(10)]
        codes += [b.post(LOGIN, headers=headers).status_code for _ in range(11)]
        other = b.post(LOGIN, headers={"x-forwarded-for": "203.0.113.9"})
    assert codes[:20] == [200] * 20
    assert codes[20] == 429
    assert other.status_code == 200


def test_unreachable_redis_answers_503_on_login_and_serves_other_routes(monkeypatch):
    """D-26 through the real client: a refused connection, not a stub that raises."""
    monkeypatch.setenv("REDIS_URL", "redis://:synthetic@127.0.0.1:1/0")
    with TestClient(_instance()) as client:
        denied = client.post(LOGIN)
        assert denied.status_code == 503
        assert denied.json()["error"]["code"] == "RATE_LIMIT_UNAVAILABLE"
        assert client.get("/api/v1/users/me").status_code == 200
