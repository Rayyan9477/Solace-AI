"""MVP-186 / MVP-188: one shared revocation store (Redis in strict), URL never logged, errors never 500."""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import jwt
import pytest
import structlog
from fastapi.security import HTTPAuthorizationCredentials
from prometheus_client import REGISTRY

from solace_security import auth
from solace_security import middleware as mw
from solace_security.auth import (
    AuthSettings,
    InMemoryTokenBlacklist,
    JWTManager,
    RedisTokenBlacklist,
    TokenBlacklist,
    TokenType,
)
from solace_security.keys import generate_rsa_keypair

SECRET = "test-secret-key-32-bytes-long!!!"
SID = "0b6f8a52-1111-4000-8000-000000000001"


class _URL:
    path = "/api/v1/x"


class _Req:
    url = _URL()


def _access(sid=SID, jti="j-1") -> str:
    now = int(time.time())
    return jwt.encode({"sub": "u-1", "type": "access", "jti": jti, "sid": sid, "iat": now, "exp": now + 600,
                       "iss": "solace-ai", "aud": "solace-ai-api"}, SECRET, algorithm="HS256")


@pytest.fixture(autouse=True)
def _isolated_manager(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", SECRET)
    monkeypatch.delenv("AUTH_BLACKLIST_BACKEND", raising=False)
    mw._get_jwt_manager.cache_clear()
    yield
    monkeypatch.undo()  # a test may have replaced _get_jwt_manager itself
    mw.configure_token_blacklist(None)
    mw._get_jwt_manager.cache_clear()


@pytest.mark.parametrize("env", ["staging", "production"])
def test_strict_environment_without_redis_url_fails_loud(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv("AUTH_ALGORITHM", "RS256")  # what strict asks of the settings before it (MVP-209)
    monkeypatch.setenv("AUTH_ACCEPT_LEGACY_HS256", "false")
    monkeypatch.setenv("AUTH_PUBLIC_KEYS_JSON", json.dumps({"u1": generate_rsa_keypair("u1")[1]}))
    monkeypatch.delenv("REDIS_URL", raising=False)
    with pytest.raises(RuntimeError, match="REDIS_URL"):
        mw._get_jwt_manager()


def test_memory_override_is_refused_in_strict(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("REDIS_URL", "redis://:pw-override@redis:6379/0")
    monkeypatch.setenv("AUTH_BLACKLIST_BACKEND", "memory")
    with patch("redis.asyncio.from_url", return_value=MagicMock()), pytest.raises(RuntimeError):
        mw.build_token_blacklist()


def test_redis_url_is_never_logged(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://:s3cr3t-pw-188@redis:6379/0")
    with patch("redis.asyncio.from_url", return_value=MagicMock()), structlog.testing.capture_logs() as logs:
        blacklist = mw.build_token_blacklist()
    assert isinstance(blacklist, RedisTokenBlacklist)
    assert "s3cr3t-pw-188" not in repr(logs)


@pytest.mark.asyncio
async def test_revoking_a_session_rejects_every_token_of_that_session_only():
    blacklist = InMemoryTokenBlacklist()
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=blacklist)
    await blacklist.revoke_session(SID, datetime.now(timezone.utc) + timedelta(minutes=15))
    for token in (_access(jti="a"), _access(jti="b")):
        result = await manager.validate_access_token_async(token)
        assert (result.success, result.error_code) == (False, "TOKEN_REVOKED")
    other = await manager.validate_access_token_async(_access(sid="0b6f8a52-2222-4000-8000-000000000002", jti="c"))
    assert other.success is True


class _DownRedis:
    async def get(self, key):
        raise ConnectionError("redis down")

    async def set(self, *args, **kwargs):
        raise ConnectionError("redis down")


@pytest.mark.asyncio
async def test_revocation_backend_error_fails_open_with_one_metric_increment(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=RedisTokenBlacklist(_DownRedis()))
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    before = REGISTRY.get_sample_value("solace_token_revocation_check_errors_total") or 0.0
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=_access())
    user = await mw.get_current_user(_Req(), creds)
    assert user.user_id == "u-1"
    assert REGISTRY.get_sample_value("solace_token_revocation_check_errors_total") == before + 1


def test_configured_blacklist_is_used_by_the_middleware():
    shared = InMemoryTokenBlacklist()
    mw.configure_token_blacklist(shared)
    assert mw._get_jwt_manager()._blacklist is shared


def test_configuring_and_clearing_both_drop_the_cached_manager(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    before = mw._get_jwt_manager()
    shared = InMemoryTokenBlacklist()
    mw.configure_token_blacklist(shared)
    assert mw._get_jwt_manager() is not before
    mw.configure_token_blacklist(None)
    assert mw._get_jwt_manager()._blacklist is not shared


# --- how the store is built --------------------------------------------------------------------

BAD_PORT_URL = "redis://:synthetic/pw-188@redis:6379/0"  # an unquoted "/" makes "synthetic" the port


def test_the_given_client_is_used_without_redis_url(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    client = MagicMock()
    blacklist = mw.build_token_blacklist(client, strict=True)
    assert isinstance(blacklist, RedisTokenBlacklist) and blacklist._redis is client


def test_strict_argument_overrides_the_environment(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setenv("ENVIRONMENT", "development")
    with pytest.raises(RuntimeError, match="^REDIS_URL is required for token revocation in strict environments"):
        mw.build_token_blacklist(strict=True)
    monkeypatch.setenv("ENVIRONMENT", "production")
    assert isinstance(mw.build_token_blacklist(strict=False), InMemoryTokenBlacklist)


def test_memory_override_is_refused_in_strict_even_with_a_client(monkeypatch):
    monkeypatch.setenv("AUTH_BLACKLIST_BACKEND", " Memory ")
    with pytest.raises(RuntimeError, match="AUTH_BLACKLIST_BACKEND"):
        mw.build_token_blacklist(MagicMock(), strict=True)
    assert isinstance(mw.build_token_blacklist(MagicMock(), strict=False), InMemoryTokenBlacklist)


def test_development_without_redis_warns_and_uses_memory(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    with structlog.testing.capture_logs() as logs:
        assert isinstance(mw.build_token_blacklist(), InMemoryTokenBlacklist)
    assert [(e["event"], e["log_level"]) for e in logs] == [("token_blacklist_initialized", "warning")]


def test_strict_refuses_a_client_that_cannot_be_built_and_names_no_value(monkeypatch):
    monkeypatch.setenv("REDIS_URL", BAD_PORT_URL)
    with structlog.testing.capture_logs() as logs, pytest.raises(RuntimeError) as exc:
        mw.build_token_blacklist(strict=True)
    assert "synthetic" not in str(exc.value) + repr(logs)
    assert exc.value.__suppress_context__ is True  # a traceback would print the parser's text


def test_development_falls_back_when_the_client_cannot_be_built_and_logs_no_value(monkeypatch):
    monkeypatch.setenv("REDIS_URL", BAD_PORT_URL)
    with structlog.testing.capture_logs() as logs:
        assert isinstance(mw.build_token_blacklist(strict=False), InMemoryTokenBlacklist)
    assert "synthetic" not in repr(logs)
    assert any(e["event"] == "redis_blacklist_unavailable" and e["error_type"] == "ValueError" for e in logs)


@pytest.mark.parametrize("raw, expected", [(None, 1.0), ("", 1.0), ("0.25", 0.25)])
def test_the_lazy_client_has_a_short_socket_timeout(monkeypatch, raw, expected):
    monkeypatch.setenv("REDIS_URL", "redis://:synthetic@redis:6379/0")
    monkeypatch.delenv("REDIS_TIMEOUT", raising=False)
    if raw is not None:
        monkeypatch.setenv("REDIS_TIMEOUT", raw)
    with patch("redis.asyncio.from_url", return_value=MagicMock()) as from_url:
        mw.build_token_blacklist()
    assert from_url.call_args.kwargs["socket_timeout"] == expected


def test_a_rejected_signing_key_is_never_logged(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "synthetic-short-key")
    with structlog.testing.capture_logs() as logs, pytest.raises(ValueError):
        mw._get_jwt_manager()
    assert logs and "synthetic-short-key" not in repr(logs)


# --- the check while the backend is away (D13, option A) -----------------------------------------

METRIC = "solace_token_revocation_check_errors_total"
EVENT = "token_revocation_check_unavailable"


def _errors() -> float:
    return REGISTRY.get_sample_value(METRIC)


class _Store(TokenBlacklist):
    """Each lookup answers a bool, raises an exception, or hangs (``...``)."""

    def __init__(self, token, session):
        self._answers = {"token": token, "session": session}

    async def add(self, jti, expires_at):
        raise AssertionError("not used")

    async def is_blacklisted(self, jti):
        answer = self._answers["session" if jti.startswith("sid:") else "token"]
        if answer is ...:
            await asyncio.sleep(30)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _manager(token, session) -> JWTManager:
    return JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=_Store(token, session))


def test_the_counter_exists_at_zero_from_import_and_a_second_registration_reuses_it():
    # increase() never sees a series that is born with its first error
    assert _errors() is not None
    assert auth._counter(METRIC, "again") is auth.TOKEN_REVOCATION_CHECK_ERRORS


async def test_two_failed_lookups_are_one_warning_without_identifiers():
    token, before = _access(jti="jti-secret"), _errors()
    with structlog.testing.capture_logs() as logs:
        result = await _manager(ConnectionError("redis://:pw@redis"), ConnectionError("x")).decode_token_async(token)
    assert result.success is True and _errors() == before + 1
    [event] = [e for e in logs if e["event"] == EVENT]
    assert event == {"event": EVENT, "log_level": "warning", "error_type": "ConnectionError", "token_type": "access"}
    assert not any(text in repr(logs) for text in ("jti-secret", SID, token, "redis://"))


@pytest.mark.parametrize("token, session", [(..., ...), (False, ...), (..., False)])
async def test_a_hung_backend_is_given_up_after_one_overall_limit(token, session):
    before, started = _errors(), time.monotonic()
    result = await _manager(token, session).decode_token_async(_access())
    elapsed = time.monotonic() - started
    assert result.success is True and _errors() == before + 1
    assert auth.REVOCATION_CHECK_TIMEOUT_SECONDS == 0.5
    assert 0.4 < elapsed < 0.95, elapsed  # one limit for both lookups, not one each


@pytest.mark.parametrize("token, session", [
    (ConnectionError(), True), (True, ConnectionError()), (..., True), (True, ...),
])
async def test_a_lookup_that_answered_revoked_still_rejects(token, session):
    result = await _manager(token, session).decode_token_async(_access())
    assert (result.success, result.error_code) == (False, "TOKEN_REVOKED")


async def test_a_working_check_counts_and_warns_nothing():
    before = _errors()
    with structlog.testing.capture_logs() as logs:
        assert (await _manager(False, False).decode_token_async(_access())).success is True
        assert (await _manager(False, ConnectionError()).decode_token_async(_access(sid=None))).success is True
    assert _errors() == before and logs == []


async def test_cancelling_the_request_is_not_a_backend_error():
    before = _errors()
    task = asyncio.create_task(_manager(..., ...).decode_token_async(_access()))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _errors() == before
    await asyncio.sleep(0)
    assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]


async def test_a_service_token_passes_while_the_backend_is_away(monkeypatch):
    manager = _manager(ConnectionError(), ConnectionError())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    creds = HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=manager.create_service_token("orchestrator-service"))
    assert (await mw.get_current_service(_Req(), creds)).service_name == "orchestrator-service"


@pytest.mark.parametrize("kind", [TokenType.REFRESH, TokenType.API_KEY])
async def test_long_lived_tokens_are_refused_while_the_backend_is_away(kind):
    # a refresh token mints new tokens: failing open would outlive the access token's lifetime
    manager = _manager(ConnectionError(), ConnectionError())
    token = manager.create_refresh_token("u-1") if kind is TokenType.REFRESH else manager.create_api_key("u-1", "k")
    result = await manager.decode_token_async(token, kind)
    assert (result.success, result.error_code) == (False, "REVOCATION_CHECK_UNAVAILABLE")
    if kind is TokenType.REFRESH:
        assert (await manager.refresh_token_pair(token))[0] is None


# --- the synchronous path --------------------------------------------------------------------------


async def test_the_sync_path_sees_a_revoked_session_in_memory():
    blacklist = InMemoryTokenBlacklist()
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=blacklist)
    assert manager.validate_access_token(_access()).success is True
    await blacklist.revoke_session(SID, datetime.now(timezone.utc) + timedelta(minutes=15))
    assert manager.validate_access_token(_access()).error_code == "TOKEN_REVOKED"
    assert manager.validate_access_token(_access(sid=None)).success is True


async def test_a_store_without_a_sync_check_warns_once_and_only_on_the_sync_path():
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=_Store(False, False))
    with structlog.testing.capture_logs() as logs:
        assert manager.validate_access_token(_access()).success is True
    assert [e["event"] for e in logs] == ["sync_revocation_check_unavailable"]
    with structlog.testing.capture_logs() as logs:
        assert (await manager.validate_access_token_async(_access())).success is True
    assert logs == []  # the async check does ask the revocation list
