"""WS-13.F11: the crisis-alert routes, which the edge publishes, on the app as ``main`` builds it.

The page of the link keeps its own headers, a browser app can acknowledge, resolve and list, and nothing else of the service
opens up. That the limits hold under load is in tests/bootstrap/test_ws13_f11_published_services.py.
"""
from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_infrastructure.runtime import create_service_app
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from src import main
from src.api import crisis_router
from src.api import router as notification_router
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

ALERTS = "/api/v1/notifications/crisis-alerts"
ALERT_ID = "6f1c1d2e-0000-4000-8000-000000000001"
APP_ORIGIN = "https://app.example.test"
LINK_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex",
    "Content-Security-Policy": "default-src 'none'; form-action 'self'",
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", APP_ORIGIN)
    app = create_service_app(main.SPEC, lifespan=main.lifespan, title="t", routers=[(notification_router, ""), (crisis_router, "")])
    app.state.crisis_alerts, app.state.clock = InMemoryCrisisAlertRepository(), FixedClock()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uuid4()), token_type=TokenType.ACCESS, roles=["clinician"], permissions=[], mfa=True)
    return TestClient(app, headers={"Origin": APP_ORIGIN})  # not entered: the lifespan is for the whole service


def test_the_spec_publishes_the_crisis_alert_routes_and_nothing_else() -> None:
    assert (main.SPEC.edge, main.SPEC.public_paths, main.SPEC.rate_limited) == (False, (ALERTS,), True)
    assert main.SPEC.max_public_body_bytes == 8192


def _preflight(client: TestClient, method: str, path: str):
    return client.options(path, headers={"Access-Control-Request-Method": method,
                                         "Access-Control-Request-Headers": "authorization,content-type"})


@pytest.mark.parametrize("method,path", [("POST", f"{ALERTS}/{ALERT_ID}/acknowledge"), ("POST", f"{ALERTS}/{ALERT_ID}/resolve"),
                                         ("GET", ALERTS)])
def test_the_browser_app_may_ask(client, method, path) -> None:
    answer = _preflight(client, method, path)
    assert (answer.status_code, answer.headers["access-control-allow-origin"]) == (200, APP_ORIGIN)


@pytest.mark.parametrize("path", ["send", "email", "sms", "push", "templates", "channels", "health"])
def test_the_internal_routes_stay_closed_to_browsers(client, path) -> None:
    answer = _preflight(client, "POST", f"/api/v1/notifications/{path}")
    assert answer.status_code == 405 and not [name for name in answer.headers if name.startswith("access-control")]


async def test_the_browser_app_acknowledges_and_can_read_the_advice(client) -> None:
    episode = await contract.open_episode(client.app.state.crisis_alerts, client.app.state.clock)
    answer = client.post(f"{ALERTS}/{episode.alert_id}/acknowledge")
    assert (answer.status_code, answer.json()["user_id"]) == (200, str(episode.user_id))
    assert "X-Advice" in answer.headers and "X-Advice" in answer.headers["access-control-expose-headers"]


async def test_the_pages_of_the_link_keep_their_own_headers(client) -> None:
    repo, clock = client.app.state.crisis_alerts, client.app.state.clock
    episode = await contract.open_episode(repo, clock)
    token = await repo.issue_ack_token(episode.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    pages = [client.get(f"{ALERTS}/ack/unknown"), client.get(f"{ALERTS}/ack/{token}"),
             client.post(f"{ALERTS}/ack/{token}", data={"level": episode.max_level})]
    assert [page.status_code for page in pages] == [404, 200, 200]
    for page in pages:
        assert {name: page.headers[name] for name in LINK_HEADERS} == LINK_HEADERS
        assert page.headers["content-type"].startswith("text/html")


def test_a_body_that_no_alert_route_needs_is_refused(client) -> None:
    answer = client.post(f"{ALERTS}/{ALERT_ID}/acknowledge", content=b"x" * 8193, headers={"Content-Type": "application/json"})
    assert (answer.status_code, answer.json()["error"]["code"]) == (413, "REQUEST_TOO_LARGE")


def test_a_mail_of_the_other_services_may_still_be_large(client) -> None:
    answer = client.post("/api/v1/notifications/email", content=b"x" * 100_000, headers={"Content-Type": "application/json"})
    assert answer.status_code == 422  # read whole, and only then refused for what it holds
