"""MVP-344 (supporting): the staff routes need MFA, the one-time link does not, and an acknowledgement names the patient."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import jwt
import pytest
from fastapi import FastAPI

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_security import middleware
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from src import api
from src.domain.channels import EmailConfig
from src.domain.service import create_notification_service
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

SECRET = "synthetic-test-secret-of-32-bytes!!"
CLINICIAN = str(uuid4())
CHANNELS = "/api/v1/notifications/channels"
ALERTS = "/api/v1/notifications/crisis-alerts"
STAFF_ROUTES = [("GET", f"{ALERTS}?status=open"), ("POST", ALERTS + "/{id}/acknowledge"), ("POST", ALERTS + "/{id}/resolve")]


def _token(*roles: str, mfa: object = True, sub: str = CLINICIAN) -> dict[str, str]:
    now = int(time.time())
    claims = {"sub": sub, "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600, "iss": "solace-ai",
              "aud": "solace-ai-api", "roles": list(roles), "mfa": mfa, "amr": ["pwd", "otp"] if mfa is True else ["pwd"]}
    return {"Authorization": f"Bearer {jwt.encode(claims, SECRET, algorithm='HS256')}"}


@pytest.fixture
async def h(monkeypatch):
    """Both routers behind the real middleware: every principal is a signed token."""
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(middleware, "_get_jwt_manager", lambda: manager)
    clock, repo = FixedClock(), InMemoryCrisisAlertRepository()
    app = FastAPI()
    app.include_router(api.router)
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    app.state.notification_service = create_notification_service(email_config=EmailConfig(smtp_host="smtp.test.invalid"))
    episode = await contract.open_episode(repo, clock)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield SimpleNamespace(client=client, repo=repo, clock=clock, episode=episode)


async def _link(h) -> str:
    token = await h.repo.issue_ack_token(h.episode.alert_id, recipient_hash="a" * 64, now=h.clock(), ttl_seconds=86_400)
    return f"{ALERTS}/ack/{token}"


# --- The second factor ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["clinician", "admin"])
@pytest.mark.parametrize("method,path", STAFF_ROUTES, ids=["list", "acknowledge", "resolve"])
async def test_mvp_344_clinician_routes_require_mfa(h, method, path, role) -> None:
    url = path.format(id=h.episode.alert_id)
    refused = await h.client.request(method, url, headers=_token(role, mfa=False))
    assert refused.status_code == 403 and refused.json()["detail"]["code"] == "MFA_REQUIRED"
    assert (await h.repo.get(h.episode.alert_id)).status == "open"
    assert (await h.client.request(method, url, headers=_token(role))).status_code == 200


async def test_mvp_344_the_channel_list_requires_mfa(h) -> None:
    refused = await h.client.get(CHANNELS, headers=_token("admin", mfa=False))
    assert refused.status_code == 403 and refused.json()["detail"]["code"] == "MFA_REQUIRED"
    assert (await h.client.get(CHANNELS, headers=_token("admin"))).status_code == 200


@pytest.mark.parametrize("mfa", [False, True])
@pytest.mark.parametrize("method,path,role", [*((*route, "user") for route in STAFF_ROUTES), ("GET", CHANNELS, "clinician")],
                         ids=["list", "acknowledge", "resolve", "channels"])
async def test_mvp_344_a_second_factor_does_not_replace_the_role(h, method, path, role, mfa) -> None:
    """The role is asked first: somebody without it is not told to set up a second factor."""
    refused = await h.client.request(method, path.format(id=h.episode.alert_id), headers=_token(role, mfa=mfa))
    assert refused.status_code == 403 and "MFA_REQUIRED" not in refused.text


@pytest.mark.parametrize("headers", [{}, _token("clinician", mfa=False), {"Authorization": "Bearer not-a-token"}],
                         ids=["no-login", "login-without-mfa", "broken-login"])
async def test_d08_one_time_link_needs_no_login(h, headers) -> None:
    path = await _link(h)
    assert (await h.client.get(path, headers=headers)).status_code == 200
    assert (await h.client.post(path, headers=headers)).status_code == 200
    assert (await h.repo.get(h.episode.alert_id)).status == "acknowledged"


# --- Who the patient is (hand-off of WS-13.10) ------------------------------------------------------------------------------


async def _acknowledge(h, headers: dict[str, str]) -> dict:
    response = await h.client.post(f"{ALERTS}/{h.episode.alert_id}/acknowledge", headers=headers)
    assert response.status_code == 200 and response.json()["status"] == "acknowledged"
    return response.json()


@pytest.mark.parametrize("roles", [("clinician",), ("admin", "clinician")], ids=["clinician", "clinician-and-admin"])
async def test_the_clinician_who_acknowledged_is_told_the_patient_each_time(h, roles) -> None:
    """A page without the patient's consent names nobody, and D-21 opens the record to exactly this clinician."""
    for _ in range(2):  # an answer that was lost can be asked for again
        assert (await _acknowledge(h, _token(*roles)))["user_id"] == str(h.episode.user_id)


async def test_an_admin_is_not_told_the_patient(h) -> None:
    for _ in range(2):
        assert (await _acknowledge(h, _token("admin")))["user_id"] is None


@pytest.mark.parametrize("first", ["another clinician", "the link"])
async def test_a_clinician_who_came_second_is_not_told_the_patient(h, first) -> None:
    """The link names nobody, so the first clinician who signs in after it has the alert (WS-13.F7)."""
    if first == "the link":
        assert (await h.client.post(await _link(h))).status_code == 200
    earlier = await _acknowledge(h, _token("clinician", sub=str(uuid4())))
    assert earlier["user_id"] == str(h.episode.user_id)
    assert (await _acknowledge(h, _token("clinician")))["user_id"] is None


@pytest.mark.parametrize("answer", ["fails", "hangs", "is gone"])
async def test_a_failed_lookup_of_the_patient_costs_only_the_name(monkeypatch, h, answer) -> None:
    async def lookup(alert_id):
        if answer == "fails":
            raise RuntimeError("synthetic")
        if answer == "hangs":
            await asyncio.sleep(60)

    with monkeypatch.context() as patch:
        patch.setattr(h.repo, "get", lookup)
        for _ in range(2):
            started = time.monotonic()
            assert (await _acknowledge(h, _token("clinician")))["user_id"] is None
            assert time.monotonic() - started < 2
    assert (await h.repo.get(h.episode.alert_id)).status == "acknowledged"
