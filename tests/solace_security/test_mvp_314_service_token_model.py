"""MVP-314 / MVP-021 (supporting): one inter-service credential with receiver-side permissions (IF-04)."""
from __future__ import annotations

from uuid import uuid4

import jwt
import pytest
import structlog
from starlette.requests import Request

from solace_security import service_auth as sa
from solace_security.auth import AuthSettings
from solace_security.service_auth import (
    SERVICE_PERMISSIONS, ServiceAuthSettings, ServiceIdentity, ServicePermission, ServiceTokenManager,
    forwarded_auth_headers, initialize_service_auth, resolve_service_permissions, service_auth_headers,
)

SECRET = "test-secret-key-32-bytes-long!!!"


def _manager(name: str) -> ServiceTokenManager:
    return ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=name))


def _claims(token: str) -> dict:
    return jwt.decode(token, SECRET, algorithms=["HS256"], audience="solace-ai-api", issuer="solace-ai")


def _holders(permission) -> set:
    return {identity for identity, perms in SERVICE_PERMISSIONS.items() if permission in perms}


def test_permission_matrix_matches_if04():
    assert ServicePermission.ACT_FOR_USER.value == "service:act_for_user"
    assert ServicePermission.READ_ONCALL_ROSTER.value == "service:read:oncall"
    assert _holders(ServicePermission.ACT_FOR_USER) == {ServiceIdentity.ORCHESTRATOR}
    assert _holders(ServicePermission.READ_ONCALL_ROSTER) == {ServiceIdentity.NOTIFICATION}
    assert _holders(ServicePermission.WRITE_NOTIFICATION) == {ServiceIdentity.USER}
    assert _holders(ServicePermission.WRITE_ANALYTICS) == set()
    assert ServicePermission.READ_SAFETY in SERVICE_PERMISSIONS[ServiceIdentity.ORCHESTRATOR]
    assert ServicePermission.WRITE_PERSONALITY in SERVICE_PERMISSIONS[ServiceIdentity.ORCHESTRATOR]
    assert SERVICE_PERMISSIONS[ServiceIdentity("analytics-service")] == []


def test_resolve_service_permissions_comes_from_the_matrix_and_rejects_unknown():
    assert "service:escalate" not in resolve_service_permissions("memory-service")
    assert "service:escalate" in resolve_service_permissions("safety-service")
    with pytest.raises(ValueError):
        resolve_service_permissions("config-service")


def test_obo_token_claims_and_ttl():
    uid = uuid4()
    creds = _manager("orchestrator-service").create_service_token(
        "orchestrator-service", "therapy-service", on_behalf_of=str(uid))
    claims = _claims(creds.token)
    assert claims["sub"] == "service:orchestrator-service"
    assert claims["type"] == "service"
    assert claims["metadata"]["service_name"] == "orchestrator-service"
    assert claims["metadata"]["obo_sub"] == str(uid)
    assert claims["exp"] - claims["iat"] <= sa.OBO_TOKEN_TTL_SECONDS == 300


def test_obo_tokens_are_never_cached():
    manager = _manager("orchestrator-service")
    a = manager.create_service_token("orchestrator-service", "memory-service", on_behalf_of=str(uuid4()))
    b = manager.create_service_token("orchestrator-service", "memory-service", on_behalf_of=str(uuid4()))
    assert a.token != b.token
    assert manager.get_cached_token("orchestrator-service", "memory-service") is None


@pytest.mark.parametrize("bad", ["not-a-uuid", "", "123"])
def test_obo_requires_a_uuid(bad):
    with pytest.raises(ValueError):
        _manager("orchestrator-service").create_service_token("orchestrator-service", on_behalf_of=bad)


def test_validate_service_token_ignores_claimed_permissions():
    manager = _manager("orchestrator-service")
    forged = manager._get_jwt_manager().create_service_token("memory-service", permissions=["service:escalate"])
    assert manager.validate_service_token(forged, required_permissions=["service:escalate"]).authenticated is False


@pytest.mark.asyncio
async def test_service_auth_headers_carry_identity_and_correlation(monkeypatch):
    monkeypatch.setattr(sa, "_service_token_manager", None)
    initialize_service_auth(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name="notification-service"))
    structlog.contextvars.bind_contextvars(request_id="r-1", correlation_id="c-1", turn_id="t-1")
    try:
        headers = await service_auth_headers("user-service")
    finally:
        structlog.contextvars.clear_contextvars()
        monkeypatch.setattr(sa, "_service_token_manager", None)
    assert headers["Authorization"].startswith("Bearer ")
    assert _claims(headers["Authorization"][7:])["sub"] == "service:notification-service"
    assert (headers["X-Request-ID"], headers["X-Correlation-ID"], headers["X-Turn-ID"]) == ("r-1", "c-1", "t-1")


@pytest.mark.asyncio
async def test_request_context_ids_are_used_and_structlog_bindings_win(monkeypatch):
    from solace_common.request_context import clear_correlation_ids, set_correlation_ids
    monkeypatch.setattr(sa, "_service_token_manager", None)
    initialize_service_auth(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name="orchestrator-service"))
    set_correlation_ids(request_id="req-ctx", correlation_id="corr-ctx", turn_id="turn-request")
    structlog.contextvars.bind_contextvars(turn_id="turn-frame")
    try:
        headers = await service_auth_headers("safety-service", on_behalf_of=str(uuid4()))
    finally:
        structlog.contextvars.clear_contextvars()
        clear_correlation_ids()
        monkeypatch.setattr(sa, "_service_token_manager", None)
    assert (headers["X-Request-ID"], headers["X-Correlation-ID"], headers["X-Turn-ID"]) == (
        "req-ctx", "corr-ctx", "turn-frame")


@pytest.mark.asyncio
async def test_service_auth_headers_require_an_initialized_identity(monkeypatch):
    monkeypatch.setattr(sa, "_service_token_manager", None)
    with pytest.raises(RuntimeError, match="service auth"):
        await service_auth_headers("user-service")


def test_forwarded_auth_headers_copy_the_inbound_authorization():
    request = Request({"type": "http", "headers": [(b"authorization", b"Bearer inbound-token")]})
    assert forwarded_auth_headers(request)["Authorization"] == "Bearer inbound-token"


# ---------------------------------------------------------------------------
# Hardening beyond the brief's verbatim tests (WS-07.3 rulings, see the report).
# ---------------------------------------------------------------------------


def test_validate_service_token_returns_the_matrix_permissions_not_the_claims():
    manager = _manager("safety-service")
    forged = manager._get_jwt_manager().create_service_token(
        "memory-service", permissions=["service:escalate", "service:delete_user_data"])
    result = manager.validate_service_token(forged)
    assert result.authenticated is True
    assert sorted(result.permissions) == sorted(resolve_service_permissions("memory-service"))


def test_validate_service_token_rejects_an_unknown_identity_even_without_an_allow_list():
    # No ServiceAuthSettings: the allow-list check is skipped, so only the matrix can refuse it.
    manager = ServiceTokenManager(AuthSettings(secret_key=SECRET))
    token = manager._get_jwt_manager().create_service_token("config-service", permissions=["service:escalate"])
    result = manager.validate_service_token(token)
    assert result.authenticated is False
    assert result.permissions == []


def test_validate_service_token_rejects_a_metadata_identity_that_disagrees_with_sub():
    manager = _manager("safety-service")
    claims = _claims(manager._get_jwt_manager().create_service_token("memory-service"))
    claims["metadata"]["service_name"] = "orchestrator-service"
    token = jwt.encode(claims, SECRET, algorithm="HS256")
    assert manager.validate_service_token(token).authenticated is False


def test_obo_ttl_is_capped_even_when_a_longer_expiry_is_requested():
    creds = _manager("orchestrator-service").create_service_token(
        "orchestrator-service", on_behalf_of=str(uuid4()), expire_minutes=60)
    claims = _claims(creds.token)
    assert claims["exp"] - claims["iat"] <= sa.OBO_TOKEN_TTL_SECONDS


def test_obo_subject_is_canonicalised():
    uid = uuid4()
    creds = _manager("orchestrator-service").create_service_token(
        "orchestrator-service", on_behalf_of=str(uid).upper())
    assert _claims(creds.token)["metadata"]["obo_sub"] == str(uid)


def test_only_a_service_granted_act_for_user_may_mint_an_obo_token():
    with pytest.raises(ValueError):
        _manager("therapy-service").create_service_token("therapy-service", on_behalf_of=str(uuid4()))


def test_obo_minting_does_not_disturb_the_cached_plain_token():
    manager = _manager("orchestrator-service")
    plain = manager.get_or_create_token("orchestrator-service", "safety-service")
    manager.create_service_token("orchestrator-service", "safety-service", on_behalf_of=str(uuid4()))
    cached = manager.get_cached_token("orchestrator-service", "safety-service")
    assert cached is not None and cached.token == plain.token
    assert "obo_sub" not in _claims(cached.token)["metadata"]


def test_jwt_extra_metadata_may_not_override_service_name():
    manager = _manager("orchestrator-service")._get_jwt_manager()
    with pytest.raises(ValueError):
        manager.create_service_token("therapy-service", extra_metadata={"service_name": "orchestrator-service"})
    token = manager.create_service_token("therapy-service", extra_metadata={"obo_sub": "x"})
    assert _claims(token)["metadata"] == {"service_name": "therapy-service", "obo_sub": "x"}


def test_service_manager_exposes_its_own_service_name():
    assert _manager("notification-service").service_name == "notification-service"
    assert ServiceTokenManager(AuthSettings(secret_key=SECRET)).service_name is None


@pytest.mark.asyncio
async def test_service_auth_headers_refuse_a_manager_without_a_service_name(monkeypatch):
    monkeypatch.setattr(sa, "_service_token_manager", None)
    initialize_service_auth(AuthSettings(secret_key=SECRET), None)
    try:
        with pytest.raises(RuntimeError, match="service auth"):
            await service_auth_headers("user-service")
    finally:
        monkeypatch.setattr(sa, "_service_token_manager", None)


@pytest.mark.asyncio
async def test_obo_service_auth_headers_mint_a_fresh_obo_token_per_call(monkeypatch):
    monkeypatch.setattr(sa, "_service_token_manager", None)
    initialize_service_auth(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name="orchestrator-service"))
    uid = uuid4()
    try:
        first = await service_auth_headers("safety-service", on_behalf_of=str(uid))
        second = await service_auth_headers("safety-service", on_behalf_of=str(uid))
        plain = await service_auth_headers("safety-service")
    finally:
        monkeypatch.setattr(sa, "_service_token_manager", None)
    assert first["Authorization"] != second["Authorization"]
    assert _claims(first["Authorization"][7:])["metadata"]["obo_sub"] == str(uid)
    assert "obo_sub" not in _claims(plain["Authorization"][7:])["metadata"]


@pytest.mark.parametrize("bad", ["t-1\r\nX-Injected: 1", "t 1", "x" * 129, "t-é"])
def test_correlation_headers_drop_malformed_ids_and_fall_back_to_the_request_context(bad):
    from solace_common.request_context import clear_correlation_ids, set_correlation_ids
    set_correlation_ids(request_id="req-ctx", correlation_id="corr-ctx", turn_id="turn-request")
    structlog.contextvars.bind_contextvars(turn_id=bad, correlation_id="")
    try:
        headers = sa.correlation_headers()
    finally:
        structlog.contextvars.clear_contextvars()
        clear_correlation_ids()
    assert headers == {"X-Request-ID": "req-ctx", "X-Correlation-ID": "corr-ctx", "X-Turn-ID": "turn-request"}


def test_forwarded_auth_headers_add_correlation_and_omit_a_missing_authorization():
    from solace_common.request_context import clear_correlation_ids
    clear_correlation_ids()
    structlog.contextvars.bind_contextvars(request_id="r-9")
    try:
        headers = forwarded_auth_headers(Request({"type": "http", "headers": []}))
    finally:
        structlog.contextvars.clear_contextvars()
    assert headers == {"X-Request-ID": "r-9"}
