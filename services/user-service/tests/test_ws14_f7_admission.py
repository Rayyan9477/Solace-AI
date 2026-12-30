"""WS-14.F7: with REGISTRATION_ADMISSION=list only an address that an operator admitted gets an account."""
from __future__ import annotations

import dataclasses

import fakeredis.aioredis
import pytest
from fastapi import FastAPI
from identity_testkit import (
    PASSWORD,
    GoogleIdentity,
    build_identity_app,
    client_for,
    enable_google_oauth,
    google_round_trip,
    google_sign_in,
    install_audit_spy,
    seed_user,
)
from pydantic import ValidationError
from runtime_fakes import fake_runtime, strict_token_env
from structlog.testing import capture_logs

import src.main as main
from solace_infrastructure.runtime import StartupDependencyError
from solace_security import service_auth
from solace_security.audit import AuditOutcome
from src import api_auth, config

REGISTER = "/api/v1/auth/register"
ADMITTED, STRANGER = "pat.admitted@example.com", "sam.stranger@example.com"


@pytest.fixture(autouse=True)
def _fresh_throttle():
    api_auth._reset_resend_throttle()
    yield
    api_auth._reset_resend_throttle()


@pytest.fixture
def pilot(monkeypatch):
    """The identity app with a list that names ``ADMITTED``, and the mails it sent."""
    app, state = build_identity_app()
    state.user_service._admitted_only = True
    state.user_repository.admitted.add(ADMITTED)
    state.mails = []

    async def _mail(email, template_type, _variables, *, log_name):
        state.mails.append((template_type, email))
        return True

    monkeypatch.setattr(state.user_service, "_send_account_email", _mail)
    return app, state


def _body(email: str) -> dict[str, str]:
    return {"email": email, "password": PASSWORD, "display_name": "Synthetic"}


async def test_ws14_f7_a_stranger_gets_the_same_answer_and_no_account_and_no_mail(pilot, monkeypatch):
    app, state = pilot
    audit = install_audit_spy(monkeypatch)
    with capture_logs() as logs:
        async with client_for(app) as c:
            admitted, stranger = [await c.post(REGISTER, json=_body(email)) for email in (ADMITTED, STRANGER)]
    assert (admitted.status_code, admitted.json()) == (stranger.status_code, stranger.json()) == (202, {"status": "accepted"})
    assert set(admitted.headers) == set(stranger.headers)
    assert [user.email for user in await state.user_repository.list_users()] == [ADMITTED]
    assert state.mails == [("email_verification", ADMITTED)]
    assert state.stats == {"registrations": 1}
    assert [(row["outcome"], row["details"]["reason_code"]) for row in audit.calls] == [
        (AuditOutcome.SUCCESS, "account_created"), (AuditOutcome.DENIED, "address_not_admitted")]
    assert STRANGER not in repr(logs) + repr(audit.calls)


async def test_ws14_f7_a_known_address_that_is_not_on_the_list_gets_no_notice_either(pilot):
    app, state = pilot
    known = await seed_user(state, email=STRANGER)
    async with client_for(app) as c:
        assert (await c.post(REGISTER, json=_body(STRANGER))).status_code == 202
    assert state.mails == []
    assert (await state.user_repository.get_by_email(STRANGER)).user_id == known.user_id


async def test_ws14_f7_the_password_is_hashed_for_everybody(pilot, monkeypatch):
    """The hash takes nearly all the time of the answer, so it must not depend on the list."""
    app, state = pilot
    hashed: list[str] = []
    real = state.password_service.hash_password_async

    async def _count(password):
        hashed.append(password)
        return await real(password)

    monkeypatch.setattr(state.password_service, "hash_password_async", _count)
    async with client_for(app) as c:
        for email in (ADMITTED, STRANGER):
            await c.post(REGISTER, json=_body(email))
    assert len(hashed) == 2


async def test_ws14_f7_google_makes_no_account_for_a_stranger(pilot, monkeypatch):
    app, state = pilot
    audit = install_audit_spy(monkeypatch)
    enable_google_oauth(state, identity=GoogleIdentity("sub-stranger", STRANGER, True, "Sam"))
    async with client_for(app) as c:
        answer = await google_round_trip(c)
    assert answer.headers["location"] == "https://app.example/auth/done?error=account_unavailable"
    assert await state.user_repository.count() == 0 and state.mails == []
    assert await state.oauth_account_repository.get_user_id("google", "sub-stranger") is None
    assert "address_not_admitted" in [row["details"].get("reason_code") for row in audit.calls]
    assert STRANGER not in repr(audit.calls)


async def test_ws14_f7_google_makes_the_account_of_an_admitted_address(pilot):
    app, state = pilot
    enable_google_oauth(state, identity=GoogleIdentity("sub-pat", ADMITTED, True, "Pat"))
    async with client_for(app) as c:
        assert (await google_sign_in(c)).status_code == 200
        # Withdrawn since: the account goes on.
        state.user_repository.admitted.clear()
        assert (await google_sign_in(c)).status_code == 200
    assert await state.user_repository.count() == 1


async def test_ws14_f7_an_open_service_asks_no_list():
    app, state = build_identity_app()
    async with client_for(app) as c:
        assert (await c.post(REGISTER, json=_body(STRANGER))).status_code == 202
    assert await state.user_repository.count() == 1


# --------------------------------------------------------------------------------------------------- the setting


def test_ws14_f7_dev_is_open_by_default_and_only_two_values_exist(monkeypatch):
    monkeypatch.delenv("REGISTRATION_ADMISSION", raising=False)
    assert config.RegistrationConfig().admission == "open"
    for value in ("list", "open"):
        monkeypatch.setenv("REGISTRATION_ADMISSION", value)
        assert config.RegistrationConfig().admission == value
    for value in ("", "closed", "LIST "):
        monkeypatch.setenv("REGISTRATION_ADMISSION", value)
        with pytest.raises(ValidationError):
            config.RegistrationConfig()


@pytest.mark.parametrize(("own", "bare"), [("production", "test"), ("staging", "test"), ("test", "production"), ("test", "staging")])
@pytest.mark.parametrize("value", [None, "open"])
async def test_ws14_f7_strict_refuses_to_start_open(monkeypatch, own, bare, value):
    _strict_composition(monkeypatch, own, bare)
    if value is None:
        monkeypatch.delenv("REGISTRATION_ADMISSION")
    else:
        monkeypatch.setenv("REGISTRATION_ADMISSION", value)
    with pytest.raises(StartupDependencyError, match="REGISTRATION_ADMISSION must be list"):
        await _compose(own)


async def test_ws14_f7_strict_starts_with_the_list_and_the_service_uses_it(monkeypatch):
    _strict_composition(monkeypatch, "production", "test")
    monkeypatch.setenv("REGISTRATION_ADMISSION", "list")
    assert (await _compose("production")).user_service._admitted_only is True


@pytest.mark.parametrize(("value", "listed"), [("open", False), ("list", True)])
async def test_ws14_f7_dev_starts_with_either(monkeypatch, value, listed):
    monkeypatch.setenv("REGISTRATION_ADMISSION", value)
    assert (await _compose("test")).user_service._admitted_only is listed


def _strict_composition(monkeypatch, own: str, bare: str) -> None:
    monkeypatch.setattr(service_auth, "_service_token_manager", None)
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    monkeypatch.setenv("ENVIRONMENT", bare)
    strict_token_env(monkeypatch)
    monkeypatch.setattr(main, "SPEC", dataclasses.replace(main.SPEC, environment=own))


async def _compose(environment: str):
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    return await main.build_user_service_state(
        fake_runtime(redis=client, pg_pool=object(), environment=environment), FastAPI())
