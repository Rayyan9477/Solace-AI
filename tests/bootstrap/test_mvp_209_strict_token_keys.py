"""MVP-209: a strict service starts only with RS256 user tokens and a signing key of its own, whichever environment
variable makes it strict; the refusal names the variable to fix and never a value."""
import jwt
import pytest
from fastapi import FastAPI
from structlog.testing import capture_logs

from solace_infrastructure.runtime import (
    ServiceRuntimeSpec,
    StartupDependencyError,
    start_service_runtime,
    stop_service_runtime,
)

# `fakes` and `token_keys` come from tests/bootstrap/conftest.py

NAME = "safety-service"
OWN, ALL = "SERVICE_TOKEN_PRIVATE_KEY_PEM", "SERVICE_TOKEN_PUBLIC_KEYS_JSON"


@pytest.fixture(params=[("staging", "development"), ("development", "production"), ("production", "production")],
                ids="own-{0[0]}-bare-{0[1]}".format)
def strict_spec(request, fakes, monkeypatch):
    own, bare = request.param
    monkeypatch.setenv("ENVIRONMENT", bare)
    return ServiceRuntimeSpec(service_name=NAME, environment=own, uses_postgres=False, uses_redis=True, event_plane="none")


@pytest.fixture
def mounted_key(monkeypatch):
    """Replace what the start finds as the service's own key, after the fake guard has mounted the right one."""
    from solace_infrastructure.runtime import bootstrap as bs

    def mount(value):
        monkeypatch.setattr(bs, "configure_service_logging", lambda spec: monkeypatch.setenv(OWN, value))
    return mount


async def _refusal(spec, *values):
    with capture_logs() as logs, pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(FastAPI(), spec)
    assert exc.value.component == "service_tokens" and exc.value.__suppress_context__ is True
    shown = str(exc.value) + repr(logs)
    assert not [value for value in ("BEGIN", *values) if value in shown]
    return str(exc.value)


async def test_a_strict_service_signs_with_its_own_key(strict_spec):
    rt = await start_service_runtime(FastAPI(), strict_spec)
    header = jwt.get_unverified_header(rt.service_tokens.create_service_token(NAME).token)
    assert (header["alg"], header["kid"]) == ("RS256", NAME)
    await stop_service_runtime(rt)


@pytest.mark.parametrize("variable, value", [
    ("AUTH_ALGORITHM", "HS256"), ("AUTH_ACCEPT_LEGACY_HS256", "true"), ("AUTH_PUBLIC_KEYS_JSON", "\n"),
    ("AUTH_PUBLIC_KEYS_JSON", "{sentinel-value"), (ALL, "{sentinel-value"), (ALL, ""),
])
async def test_a_strict_service_refuses_unsafe_token_settings(strict_spec, monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)
    assert variable in await _refusal(strict_spec, "sentinel-value")


async def test_a_strict_service_refuses_to_start_without_a_key_of_its_own(strict_spec, monkeypatch, mounted_key):
    monkeypatch.setenv(ALL, "")
    mounted_key("\n")
    assert OWN in await _refusal(strict_spec)


async def test_a_strict_service_refuses_the_key_of_another_one(strict_spec, mounted_key, token_keys):
    mounted_key(token_keys.private["memory-service"])
    assert OWN in await _refusal(strict_spec)


def _dev():
    return ServiceRuntimeSpec(service_name=NAME, environment="development", uses_postgres=False, uses_redis=True,
                              event_plane="none")


async def test_plain_dev_starts_without_any_key(fakes, monkeypatch, mounted_key):
    for name in ("AUTH_ALGORITHM", "AUTH_PUBLIC_KEYS_JSON", ALL):
        monkeypatch.delenv(name)
    monkeypatch.setenv("AUTH_ACCEPT_LEGACY_HS256", "true")
    mounted_key("\n")
    rt = await start_service_runtime(FastAPI(), _dev())
    assert (await rt.evaluate_readiness()).checks["service_tokens"].ok is True
    assert jwt.get_unverified_header(rt.service_tokens.create_service_token(NAME).token)["alg"] == "HS256"
    await stop_service_runtime(rt)


async def test_dev_with_half_a_keyring_is_not_ready_and_says_why(fakes, monkeypatch):
    monkeypatch.setenv(ALL, "")
    with capture_logs() as logs:
        rt = await start_service_runtime(FastAPI(), _dev())
    assert (await rt.evaluate_readiness()).checks["service_tokens"].ok is False
    [line] = [log for log in logs if log["event"] == "service_auth_unavailable"]
    assert ALL in line["hint"] and "BEGIN" not in repr(logs)
    await stop_service_runtime(rt)
