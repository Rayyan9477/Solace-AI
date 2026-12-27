"""Shared fixtures and the Docker opt-in gate for the tests/bootstrap suite (WS-04).

Gate: items in this directory marked ``realinfra`` or ``e2e`` are skipped unless
``SOLACE_RUN_DOCKER_TESTS=1`` or ``SOLACE_REQUIRE_REALINFRA=1`` is set. With either set, a
missing ``docker`` CLI fails those items instead of skipping them.

Fixtures:
- ``make_spec``: factory for a development ``ServiceRuntimeSpec`` for ``safety-service``;
  keyword overrides replace any field. The runtime is imported lazily, so this module loads
  before ``solace_infrastructure.runtime`` exists (WS-04.1 lands before WS-04.2).
- ``strict_secrets``: sets random values for the variables strict environments require, plus
  a non-superuser ``POSTGRES_USER`` and ``POSTGRES_SSL_MODE=verify-full``, and the ``NAME_FILE``
  that docker/entrypoint.sh leaves beside each secret (WS-04.11); removes the retired and debug
  variables, and returns the mapping it set (without the ``NAME_FILE`` ones).
- ``calls`` and ``fakes`` (WS-04.4): ``fakes`` replaces the guards, logging, the Postgres pool
  manager, the schema-head check and the Redis client with fakes that append to ``calls``, sets
  ``REDIS_URL``, a random ``AUTH_SECRET_KEY`` (the runtime mints a service token) and valid
  ``ENCRYPTION_*`` and ``AUDIT_HMAC_*`` values (it loads the PHI codec, WS-04.8, and configures the
  audit trail, WS-04.10) and the RS256 token settings of strict (MVP-209; the fake guard gives the
  starting service its own key, as its container mounts it), forgets both process-wide objects before and after, and returns the fake
  pool. The runtime modules are imported inside the fixture body, so collection never breaks before
  they exist.
- ``token_keys`` (MVP-209): the public keysets of user and service tokens, and the private key of
  each service in ``private``; made once per session.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_BOOTSTRAP_DIR = Path(__file__).resolve().parent
_DOCKER_MARKERS = ("realinfra", "e2e")
_OPT_IN_VARS = ("SOLACE_RUN_DOCKER_TESTS", "SOLACE_REQUIRE_REALINFRA")
_DOCKER_MISSING = pytest.StashKey[str]()

_RETIRED_AND_DEBUG_VARS = (
    "SECRET_KEY",
    "ENCRYPTION_KEY",
    "JWT_SECRET",
    "API_KEY",
    "DEBUG",
    "TESTING",
    "MOCK_SERVICES",
    "USE_IN_MEMORY_DB",
)


def _in_bootstrap_dir(item: pytest.Item) -> bool:
    # pytest_collection_modifyitems sees every item in the session, so the gate is
    # limited to this directory and never changes other suites' realinfra handling.
    try:
        Path(item.path).resolve().relative_to(_BOOTSTRAP_DIR)
    except ValueError:
        return False
    return True


def _docker_opted_in() -> bool:
    return any(os.environ.get(name) == "1" for name in _OPT_IN_VARS)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    gated = [
        item
        for item in items
        if _in_bootstrap_dir(item)
        and any(item.get_closest_marker(marker) is not None for marker in _DOCKER_MARKERS)
    ]
    if not gated:
        return
    if not _docker_opted_in():
        skip = pytest.mark.skip(
            reason="Docker-backed test: set SOLACE_RUN_DOCKER_TESTS=1 or SOLACE_REQUIRE_REALINFRA=1 to run it"
        )
        for item in gated:
            item.add_marker(skip)
        return
    if shutil.which("docker") is None:
        reason = (
            "SOLACE_RUN_DOCKER_TESTS=1 or SOLACE_REQUIRE_REALINFRA=1 is set "
            "but the docker CLI is not on PATH"
        )
        for item in gated:
            item.stash[_DOCKER_MISSING] = reason


def pytest_runtest_setup(item: pytest.Item) -> None:
    reason = item.stash.get(_DOCKER_MISSING, None)
    if reason is not None:
        pytest.fail(reason, pytrace=False)


@pytest.fixture
def make_spec() -> Callable[..., Any]:
    """Return a factory building ``ServiceRuntimeSpec`` with development defaults."""

    def _make(**overrides: Any) -> Any:
        from solace_infrastructure.runtime import ServiceRuntimeSpec

        fields: dict[str, Any] = {"service_name": "safety-service", "environment": "development"}
        fields.update(overrides)
        return ServiceRuntimeSpec(**fields)

    return _make


@pytest.fixture
def strict_secrets(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Set what a strict environment needs (random values) and return the mapping."""
    for gone in _RETIRED_AND_DEBUG_VARS:
        monkeypatch.delenv(gone, raising=False)
    values = {
        "AUTH_SECRET_KEY": secrets.token_urlsafe(48),
        "ENCRYPTION_MASTER_KEY": secrets.token_hex(32),
        "ENCRYPTION_SEARCH_HASH_SALT": secrets.token_urlsafe(32),
        "POSTGRES_PASSWORD": secrets.token_urlsafe(24),
    }
    for name in values:
        monkeypatch.setenv(f"{name}_FILE", f"/run/secrets/{name}")
    values |= {"POSTGRES_USER": "solace_app", "POSTGRES_SSL_MODE": "verify-full"}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return values


@pytest.fixture(scope="session")
def token_keys() -> SimpleNamespace:
    from solace_security.keys import generate_rsa_keypair
    from solace_security.service_auth import ServiceIdentity
    pairs = {s.value: generate_rsa_keypair(s.value) for s in ServiceIdentity}
    return SimpleNamespace(
        user_public=json.dumps({"u1": generate_rsa_keypair("u1")[1]}),
        service_public=json.dumps({name: pair[1] for name, pair in pairs.items()}),
        private={name: pair[0] for name, pair in pairs.items()},
    )


@pytest.fixture
def calls():
    return []


@pytest.fixture
def fakes(monkeypatch, calls, token_keys):
    from solace_infrastructure.runtime import bootstrap as bs, datastores as ds
    from solace_security.audit_runtime import reset_audit_runtime
    from solace_security.phi_codec import reset_phi_codec
    class Pool:
        pass
    pool = Pool()
    async def get_pool(name="default"):
        calls.append(f"get_pool:{name}")
        return pool
    async def close_all():
        calls.append("pg.close_all")
    async def head(p):
        calls.append("schema_head")
    class Redis:
        async def ping(self):
            calls.append("redis.ping"); return True
        async def aclose(self):
            calls.append("redis.aclose")
    monkeypatch.setattr(ds.ConnectionPoolManager, "get_pool", get_pool)
    monkeypatch.setattr(ds.ConnectionPoolManager, "close_all_pools", close_all)
    monkeypatch.setattr(ds, "_schema_head_check", head)
    class Connection:
        async def fetchval(self, sql):
            return await pool.fetchval(sql)  # a test that probes Postgres sets one on the returned pool
        def terminate(self):
            calls.append("pg.terminate")
    async def release(conn, *, timeout=None):
        assert timeout is not None, "a silent reset query would hold the connection for a minute"
        calls.append("pg.release")
    pool.acquire, pool.release = (lambda: asyncio.sleep(0, result=Connection())), release
    monkeypatch.setattr(ds.redis_asyncio, "from_url", lambda url, **kw: Redis())
    monkeypatch.setenv("REDIS_URL", "redis://:p4ss@redis:6379/0")
    monkeypatch.setenv("AUTH_SECRET_KEY", secrets.token_urlsafe(48))
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", secrets.token_hex(32))
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", secrets.token_urlsafe(32))
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "k1")
    monkeypatch.setenv("ENCRYPTION_RETIRED_KEYS_JSON", "")
    monkeypatch.setenv("AUDIT_HMAC_KEY", secrets.token_hex(32))
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "")
    # The runtime replaces the process's token manager; put the old one back afterwards.
    monkeypatch.setattr("solace_security.service_auth._service_token_manager", None)
    monkeypatch.setenv("AUTH_ALGORITHM", "RS256")
    monkeypatch.setenv("AUTH_ACCEPT_LEGACY_HS256", "false")
    monkeypatch.setenv("AUTH_PUBLIC_KEYS_JSON", token_keys.user_public)
    monkeypatch.setenv("SERVICE_TOKEN_PUBLIC_KEYS_JSON", token_keys.service_public)
    def guard(cls, env, *, service_name, required_vars):
        calls.append(("guards", tuple(sorted(required_vars))))
        monkeypatch.setenv("SERVICE_TOKEN_PRIVATE_KEY_PEM", token_keys.private[service_name])
    monkeypatch.setattr(bs.ProductionGuards, "assert_startup", classmethod(guard))
    monkeypatch.setattr(bs, "configure_service_logging", lambda spec: calls.append("logging"))
    reset_phi_codec()
    reset_audit_runtime()
    yield pool
    reset_phi_codec()
    reset_audit_runtime()
