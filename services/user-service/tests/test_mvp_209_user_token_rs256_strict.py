"""Supports MVP-209: user-service signs RS256 only in strict envs, fails startup on partial keys, and rotates by kid."""
from __future__ import annotations

import functools
import json
from uuid import uuid4

import fakeredis.aioredis
import httpx
import jwt
import pytest
from fastapi import FastAPI
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

from solace_infrastructure.runtime import StartupDependencyError
from solace_security.auth import InMemoryTokenBlacklist
from solace_security.keys import KeyManager, generate_rsa_keypair
from src import identity_wiring, main
from src.api_auth import auth_router
from src.config import UserServiceSettings
from src.identity_wiring import IdentityConfigError, build_jwt_service
from src.infrastructure.jwt_service import JWTConfig, JWTService, TokenInvalidError

SECRET = "test_secret_key_for_pytest_only_not_for_production_use_minimum_32_chars"
VARIABLES = ("AUTH_ALGORITHM", "AUTH_ACCEPT_LEGACY_HS256", "AUTH_PRIVATE_KEY_PEM", "AUTH_ACTIVE_KID", "AUTH_PUBLIC_KEYS_JSON")


@pytest.fixture(autouse=True)
def nothing_from_outside(monkeypatch, tmp_path):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # AuthSettings reads a .env from the working directory


def _build(strict=True):
    return build_jwt_service(secret_key=SECRET, access_token_expire_minutes=15, refresh_token_expire_days=30,
                             blacklist=InMemoryTokenBlacklist(), strict=strict)


@functools.cache
def _pair(kid: str) -> tuple[str, str]:
    return generate_rsa_keypair(kid)[:2]


def _rs256_env(monkeypatch, active="k-new", keyset=("k-old", "k-new")):
    keys = {kid: _pair(kid) for kid in keyset}
    monkeypatch.setenv("AUTH_SECRET_KEY", SECRET)
    monkeypatch.setenv("AUTH_ALGORITHM", "RS256")
    monkeypatch.setenv("AUTH_ACCEPT_LEGACY_HS256", "false")
    monkeypatch.setenv("AUTH_ACTIVE_KID", active)
    monkeypatch.setenv("AUTH_PRIVATE_KEY_PEM", keys[active][0])
    monkeypatch.setenv("AUTH_PUBLIC_KEYS_JSON", json.dumps({kid: pub for kid, (_p, pub) in keys.items()}))
    return keys


# ENVIRONMENT may stay "test" while the service's own variable makes it strict: `strict` alone decides.
@pytest.mark.parametrize("env", ["staging", "production", "test"])
def test_mvp_209_strict_issuer_refuses_hs256(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv("AUTH_SECRET_KEY", SECRET)
    with pytest.raises(IdentityConfigError, match="RS256"):
        _build()


@pytest.mark.parametrize("env", ["production", "test"])
@pytest.mark.parametrize("blank", [False, True])
@pytest.mark.parametrize("missing", ["AUTH_PUBLIC_KEYS_JSON", "AUTH_PRIVATE_KEY_PEM", "AUTH_ACTIVE_KID"])
def test_mvp_209_partial_key_material_fails_startup(monkeypatch, missing, blank, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    _rs256_env(monkeypatch)
    if blank:
        monkeypatch.setenv(missing, "\n")
    else:
        monkeypatch.delenv(missing)
    with pytest.raises(IdentityConfigError, match=missing):
        _build()


@pytest.mark.parametrize("variable, value", [
    ("AUTH_ACCEPT_LEGACY_HS256", "true"),
    ("AUTH_ACTIVE_KID", "sentinel-kid"),
    ("AUTH_PRIVATE_KEY_PEM", "sentinel-key"),
    ("AUTH_PRIVATE_KEY_PEM", "k-old"),
    ("AUTH_PUBLIC_KEYS_JSON", "{sentinel-keyset"),
], ids=["legacy", "unknown-kid", "no-pem", "another-key", "no-json"])
def test_mvp_209_wrong_key_material_fails_startup_and_shows_no_value(monkeypatch, variable, value):
    monkeypatch.setenv("ENVIRONMENT", "production")
    keys = _rs256_env(monkeypatch)
    monkeypatch.setenv(variable, keys["k-old"][0] if value == "k-old" else value)
    with capture_logs() as logs, pytest.raises(IdentityConfigError, match=variable) as refused:
        _build()
    shown = str(refused.value) + repr(logs)
    assert "sentinel" not in shown and "BEGIN" not in shown and refused.value.__cause__ is None
    assert refused.value.__suppress_context__ is True


def test_mvp_209_an_unusable_secret_key_fails_startup_too(monkeypatch):
    _rs256_env(monkeypatch)
    monkeypatch.setenv("AUTH_SECRET_KEY", "sentinel-short")
    with pytest.raises(IdentityConfigError, match="AUTH_") as refused:
        _build()
    assert "sentinel" not in str(refused.value)


async def test_mvp_209_strict_tokens_are_rs256_and_hs256_is_rejected(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    _rs256_env(monkeypatch)
    svc = _build()
    pair = svc.generate_token_pair(uuid4(), "u@example.com", "user")
    header = jwt.get_unverified_header(pair.access_token)
    assert (header["alg"], header["kid"]) == ("RS256", "k-new")
    forged = jwt.encode({"sub": str(uuid4()), "user_id": str(uuid4()), "email": "x@example.com", "role": "admin",
                         "type": "access", "jti": "j", "iss": "solace-ai", "aud": "solace-ai-api",
                         "exp": 9999999999}, SECRET, algorithm="HS256")
    with pytest.raises(TokenInvalidError):
        await svc.verify_token(forged)


async def test_mvp_209_token_signed_with_a_retired_kid_still_verifies(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    keys = _rs256_env(monkeypatch)
    svc = _build()
    uid = uuid4()
    old = jwt.encode({"sub": str(uid), "user_id": str(uid), "email": "u@example.com", "role": "user", "type": "access",
                      "jti": "j-old", "iss": "solace-ai", "aud": "solace-ai-api", "exp": 9999999999},
                     keys["k-old"][0], algorithm="RS256", headers={"kid": "k-old"})
    assert (await svc.verify_token(old)).user_id == uid


def test_mvp_209_legacy_hs256_acceptance_is_off_by_default():
    assert JWTConfig(secret_key=SECRET).accept_legacy_hs256 is False


@pytest.mark.parametrize("material", [
    {}, {"private_key_pem": True}, {"private_key_pem": True, "active_kid": "k-new"},
], ids=["nothing", "no-kid", "no-keyset"])
def test_mvp_209_an_rs256_service_without_its_keys_cannot_be_built(material):
    if "private_key_pem" in material:
        material = material | {"private_key_pem": _pair("k-new")[0]}
    with pytest.raises(IdentityConfigError):
        JWTService(JWTConfig(secret_key=SECRET, algorithm="RS256", **material))
    with pytest.raises(IdentityConfigError):
        JWTService(JWTConfig(secret_key=SECRET, algorithm="RS256"), key_manager=KeyManager())


# ---- outside strict ----


def test_mvp_209_dev_without_keys_signs_hs256_without_a_warning(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", SECRET)
    with capture_logs() as logs:
        svc = _build(strict=False)
    assert svc.config.algorithm == "HS256" and svc.jwks() == {"keys": []}
    assert not [log for log in logs if log["log_level"] == "warning"]


@pytest.mark.parametrize("variable", ["AUTH_PRIVATE_KEY_PEM", "AUTH_ACTIVE_KID"])
def test_mvp_209_dev_with_partial_keys_warns_and_falls_back(monkeypatch, variable):
    _rs256_env(monkeypatch)
    monkeypatch.setenv(variable, "")
    with capture_logs() as logs:
        svc = _build(strict=False)
    token = svc.generate_token_pair(uuid4(), "u@example.com", "user").access_token
    assert jwt.get_unverified_header(token)["alg"] == "HS256"
    [warning] = [log for log in logs if log["event"] == "jwt_issuer_rs256_unavailable"]
    assert warning["log_level"] == "warning" and variable in warning["reason"] and "BEGIN" not in repr(logs)


@pytest.mark.parametrize("legacy", ["true", "false"])
def test_mvp_209_dev_with_keys_signs_rs256_and_follows_the_legacy_setting(monkeypatch, legacy):
    _rs256_env(monkeypatch)
    monkeypatch.setenv("AUTH_ACCEPT_LEGACY_HS256", legacy)
    config = _build(strict=False).config
    assert (config.algorithm, config.accept_legacy_hs256) == ("RS256", legacy == "true")


# ---- the running service ----


async def _start(environment="production") -> FastAPI:
    app = FastAPI()
    app.state.service = main.ServiceState()
    app.state.service.settings = UserServiceSettings()
    await identity_wiring.start_identity(
        fake_runtime(redis=fakeredis.aioredis.FakeRedis(), pg_pool=object(), environment=environment), app)
    return app


async def test_mvp_209_a_strict_start_names_the_missing_variable(monkeypatch):
    _rs256_env(monkeypatch)
    monkeypatch.delenv("AUTH_ACTIVE_KID")
    with pytest.raises(StartupDependencyError, match="AUTH_ACTIVE_KID") as refused:
        await _start()
    assert refused.value.component == "token_signing_keys" and refused.value.__suppress_context__ is True


async def _jwks(app: FastAPI) -> list[str]:
    app.include_router(auth_router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://auth.example") as client:
        return [key["kid"] for key in (await client.get("/.well-known/jwks.json")).json()["keys"]]


async def test_mvp_209_jwks_publishes_every_key_of_the_running_service(monkeypatch):
    _rs256_env(monkeypatch)
    app = await _start()
    monkeypatch.setenv("AUTH_PUBLIC_KEYS_JSON", "")  # read once, at the start
    assert await _jwks(app) == ["k-old", "k-new"]


async def test_mvp_209_jwks_in_dev_holds_the_key_that_signs(monkeypatch):
    """RS256 without a keyset makes a key at the start; the route made another one on every call."""
    monkeypatch.setenv("AUTH_SECRET_KEY", SECRET)
    monkeypatch.setenv("AUTH_ALGORITHM", "RS256")
    app = await _start("development")
    token = app.state.service.jwt_service.generate_token_pair(uuid4(), "u@example.com", "user").access_token
    app.include_router(auth_router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://auth.example") as client:
        [key] = (await client.get("/.well-known/jwks.json")).json()["keys"]
    assert jwt.decode(token, jwt.PyJWK(key), algorithms=["RS256"], audience="solace-ai-api")["email"] == "u@example.com"
