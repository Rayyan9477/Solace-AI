"""Test double for the IF-01 ServiceRuntime (helper module, not collected)."""
from __future__ import annotations

import functools
import json
from types import SimpleNamespace
from typing import Any


@functools.cache
def _token_keys() -> dict[str, str]:
    from solace_security.keys import generate_rsa_keypair

    private, public, kid = generate_rsa_keypair("test-k1")
    own_private, own_public, own = generate_rsa_keypair("user-service")
    return {
        "AUTH_SECRET_KEY": "synthetic-signing-key-for-tests-0123456789",
        "AUTH_ALGORITHM": "RS256",
        "AUTH_ACCEPT_LEGACY_HS256": "false",
        "AUTH_PRIVATE_KEY_PEM": private,
        "AUTH_ACTIVE_KID": kid,
        "AUTH_PUBLIC_KEYS_JSON": json.dumps({kid: public}),
        "SERVICE_TOKEN_PRIVATE_KEY_PEM": own_private,
        "SERVICE_TOKEN_PUBLIC_KEYS_JSON": json.dumps({own: own_public}),
    }


def strict_token_env(monkeypatch: Any) -> None:
    """What a strict start of user-service needs: the RS256 keys (MVP-209) and the list of who may register (WS-14.F7)."""
    monkeypatch.setenv("REGISTRATION_ADMISSION", "list")
    for name, value in _token_keys().items():
        monkeypatch.setenv(name, value)


def fake_runtime(
    *,
    redis: Any = None,
    pg_pool: Any = None,
    event_plane: Any = None,
    phi_codec: Any = None,
    environment: str = "test",
) -> SimpleNamespace:
    """Stand-in for ``ServiceRuntime`` exposing the registration surface a composition uses."""
    readiness_checks: dict[str, tuple[Any, bool]] = {}
    shutdowns: dict[str, Any] = {}
    background_tasks: dict[str, Any] = {}

    def register_readiness_check(name: str, check: Any, *, critical: bool = True) -> None:
        readiness_checks[name] = (check, critical)

    def register_shutdown(name: str, closer: Any) -> None:
        shutdowns[name] = closer

    def register_background_task(name: str, task: Any) -> None:
        background_tasks[name] = task

    def outbound_headers() -> dict[str, str]:
        return {}

    return SimpleNamespace(
        redis=redis,
        pg_pool=pg_pool,
        event_plane=event_plane,
        phi_codec=phi_codec,
        spec=SimpleNamespace(environment=environment, service_name="user-service"),
        readiness_checks=readiness_checks,
        shutdowns=shutdowns,
        background_tasks=background_tasks,
        register_readiness_check=register_readiness_check,
        register_shutdown=register_shutdown,
        register_background_task=register_background_task,
        outbound_headers=outbound_headers,
    )
