"""WS-09.F6 (AUD-WS-07-2): the limiter picks its bucket from the claims and never asks the revocation store."""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import fakeredis.aioredis
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request
from structlog.testing import capture_logs

from solace_security.auth import AuthSettings, JWTManager, RedisTokenBlacklist
from solace_security.middleware import configure_token_blacklist, get_current_user
from solace_security.rate_limit import _user_or_ip, install_rate_limiting

SECRET = "synthetic-limiter-secret-0123456789abcdef"  # synthetic
UNCHECKED = "sync_revocation_check_unavailable"


@pytest.fixture
def manager(monkeypatch):
    for name in ("REDIS_URL", "RATE_LIMIT_OVERRIDES_JSON", "AUTH_ALGORITHM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AUTH_SECRET_KEY", SECRET)
    store = RedisTokenBlacklist(fakeredis.aioredis.FakeRedis(decode_responses=True))
    configure_token_blacklist(store)
    yield JWTManager(AuthSettings(), token_blacklist=store)
    configure_token_blacklist(None)


def _request(token: str) -> Request:
    return Request({"type": "http", "path": "/api/v1/orchestrator/chat", "method": "POST",
                    "client": ("192.0.2.7", 1), "headers": [(b"authorization", f"Bearer {token}".encode())]})


def test_ws09_f6_a_limited_request_logs_no_unchecked_revocation(manager):
    app = FastAPI()

    @app.get("/api/v1/users/me")
    async def me(user=Depends(get_current_user)):
        return {"id": user.user_id}

    install_rate_limiting(app, SimpleNamespace(service_name="user-service", environment="development",
                                               rate_limited=True, edge=True), force=True)
    headers = {"Authorization": f"Bearer {manager.create_access_token(str(uuid4()))}"}
    with TestClient(app) as client, capture_logs() as logs:
        assert [client.get("/api/v1/users/me", headers=headers).status_code for _ in range(3)] == [200] * 3
    assert [line for line in logs if line["event"] == UNCHECKED] == []


def test_ws09_f6_the_bucket_is_the_user_of_a_good_access_token_only(manager):
    """A token that the limiter cannot verify, or that is no access token, stays on the address."""
    resolve, user = _user_or_ip(0), str(uuid4())
    with capture_logs() as logs:
        assert resolve(_request(manager.create_access_token(user))) == f"user:{user}"
        assert resolve(_request(manager.create_refresh_token(user))) == "ip:192.0.2.7"
        assert resolve(_request(manager.create_access_token(user) + "x")) == "ip:192.0.2.7"
    assert [line for line in logs if line["event"] == UNCHECKED] == []
