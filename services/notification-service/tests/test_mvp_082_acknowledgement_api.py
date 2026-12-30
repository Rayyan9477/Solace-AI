"""MVP-082: the escalation lifecycle closes: one-time link, clinician acknowledge/resolve and list."""
from __future__ import annotations

import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from src import api
from src import main as service_main
from src.domain.ack_pages import render_confirm_page, render_result_page
from src.domain.episodes import AckOutcome, CrisisEpisode
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

CLINICIAN = uuid4()
ALERTS = "/api/v1/notifications/crisis-alerts"
# Written out on purpose: a comparison with the constant of the service would accept any change to it.
LINK_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex",
    "Content-Security-Policy": "default-src 'none'; form-action 'self'",
}


@pytest.fixture
def harness():
    clock, repo = FixedClock(), InMemoryCrisisAlertRepository()
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    principal = {"roles": ["clinician"], "user_id": str(CLINICIAN)}
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=principal["user_id"], token_type=TokenType.ACCESS, roles=principal["roles"], permissions=[], mfa=True)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    return SimpleNamespace(app=app, repo=repo, clock=clock, client=client, principal=principal)


async def _seed(h):
    ep = await contract.open_episode(h.repo, h.clock)
    token = await h.repo.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=h.clock(), ttl_seconds=86_400)
    return ep, f"/api/v1/notifications/crisis-alerts/ack/{token}", token


async def test_mvp_082_get_shows_a_confirm_form_and_changes_nothing(harness) -> None:
    ep, path, _ = await _seed(harness)
    r = await harness.client.get(path)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert '<form method="post"' in r.text and ep.ref in r.text
    assert r.headers["cache-control"] == "no-store" and r.headers["referrer-policy"] == "no-referrer"
    assert (await harness.repo.get(ep.alert_id)).status == "open"


async def test_mvp_082_post_acknowledges_exactly_once(harness) -> None:
    ep, path, _ = await _seed(harness)
    first = await harness.client.post(path)
    assert first.status_code == 200 and "acknowledged" in first.text.lower()
    stored = await harness.repo.get(ep.alert_id)
    assert (stored.status, stored.acknowledged_by) == ("acknowledged", None)
    harness.clock.advance(60)
    second = await harness.client.post(path)
    assert second.status_code == 200 and "already acknowledged" in second.text.lower()
    assert (await harness.repo.get(ep.alert_id)).acknowledged_at == stored.acknowledged_at


@pytest.mark.parametrize("method", ["GET", "POST"])
async def test_mvp_082_unknown_or_expired_tokens_are_404_and_never_echoed(harness, method) -> None:
    _, path, token = await _seed(harness)
    unknown = await harness.client.request(method, "/api/v1/notifications/crisis-alerts/ack/" + "x" * 43)
    harness.clock.advance(86_401)
    expired = await harness.client.request(method, path)
    assert (unknown.status_code, expired.status_code) == (404, 404) and token not in expired.text
    for page in (unknown.text, expired.text):
        assert _heading(page) == "Link not valid"
        assert "was not acknowledged" in page and "Alert acknowledged" not in page


async def test_review_focus_3_a_token_acknowledges_only_its_own_episode(harness) -> None:
    a, path_a, _ = await _seed(harness)
    b, _, _ = await _seed(harness)
    await harness.client.post(path_a)
    assert ((await harness.repo.get(a.alert_id)).status, (await harness.repo.get(b.alert_id)).status) == ("acknowledged", "open")


async def test_mvp_082_clinician_acknowledges_then_resolves_by_id(harness) -> None:
    ep, _, _ = await _seed(harness)
    base = f"/api/v1/notifications/crisis-alerts/{ep.alert_id}"
    r = await harness.client.post(f"{base}/acknowledge")
    assert r.status_code == 200 and r.json()["status"] == "acknowledged"
    assert (await harness.repo.get(ep.alert_id)).acknowledged_by == CLINICIAN
    assert (await harness.client.post(f"{base}/resolve")).json()["status"] == "resolved"
    conflict = await harness.client.post(f"{base}/acknowledge")
    assert (conflict.status_code, conflict.json()) == (409, {"detail": "ALERT_RESOLVED"})


async def test_mvp_082_end_users_are_refused_and_unknown_alerts_are_404(harness) -> None:
    ep, _, _ = await _seed(harness)
    missing = await harness.client.post(f"/api/v1/notifications/crisis-alerts/{uuid4()}/acknowledge")
    assert (missing.status_code, missing.json()) == (404, {"detail": "ALERT_NOT_FOUND"})
    harness.principal["roles"] = ["user"]
    assert (await harness.client.post(f"/api/v1/notifications/crisis-alerts/{ep.alert_id}/acknowledge")).status_code == 403
    assert (await harness.client.get("/api/v1/notifications/crisis-alerts?status=open")).status_code == 403


async def test_mvp_082_clinicians_list_open_alerts_without_contact_data(harness) -> None:
    ep, _, _ = await _seed(harness)
    body = (await harness.client.get("/api/v1/notifications/crisis-alerts?status=open")).json()
    [item] = [a for a in body["alerts"] if a["alert_id"] == str(ep.alert_id)]
    assert set(item) == {"alert_id", "user_id", "opened_at", "max_level", "status", "page_count", "sources", "categories", "acknowledged_at"}


async def _link(h, ep) -> str:
    raw = await h.repo.issue_ack_token(ep.alert_id, recipient_hash="b" * 64, now=h.clock(), ttl_seconds=86_400)
    return f"{ALERTS}/ack/{raw}"


def _form(page: str) -> dict[str, str]:
    """What a browser posts when the clinician confirms."""
    return dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)"', page))


def _heading(page: str) -> str:
    """The one heading of a link page, which is also its title."""
    [title], [heading] = re.findall(r"<title>(.*)</title>", page), re.findall(r"<h1>(.*)</h1>", page)
    assert title == heading
    return heading


def _assert_link_headers(response) -> None:
    assert response.headers["content-type"].startswith("text/html")
    assert {name: response.headers.get_list(name) for name in LINK_HEADERS} == {n: [v] for n, v in LINK_HEADERS.items()}


@pytest.mark.parametrize("outcome,heading,text", [
    (AckOutcome.ACKNOWLEDGED, "Alert acknowledged", "The alert is acknowledged."),
    (AckOutcome.ALREADY_ACKNOWLEDGED, "Alert already acknowledged", "This alert was already acknowledged."),
    (AckOutcome.RESOLVED, "Alert already resolved", "This alert was already resolved."),
    (AckOutcome.ALREADY_RESOLVED, "Alert already resolved", "This alert was already resolved."),
    (AckOutcome.EXPIRED, "Link not valid", "The alert was not acknowledged."),
    (AckOutcome.INVALID, "Link not valid", "The alert was not acknowledged."),
    (AckOutcome.NOT_FOUND, "Link not valid", "The alert was not acknowledged."),
    (AckOutcome.NEWER_CRISIS, "Link not valid", "The alert was not acknowledged."),
    (AckOutcome.OWN_ALERT, "Link not valid", "The alert was not acknowledged.")], ids=[outcome.name for outcome in AckOutcome])  # a new outcome needs a line here
def test_mvp_082_every_outcome_has_its_own_page_text(outcome, heading, text) -> None:
    page = render_result_page(outcome)
    assert _heading(page) == heading and text in page


async def test_mvp_082_each_step_of_a_link_says_what_happened(harness) -> None:
    ep, path, _ = await _seed(harness)
    opened = await harness.client.get(path)
    assert _heading(opened.text) == "Acknowledge crisis alert" and "Until then it stays open." in opened.text
    assert "not acknowledged" not in opened.text  # nothing was refused yet
    assert _heading((await harness.client.post(path, data=_form(opened.text))).text) == "Alert acknowledged"
    for method in ("GET", "POST"):
        assert _heading((await harness.client.request(method, path)).text) == "Alert already acknowledged"
    await harness.repo.resolve(ep.alert_id, clinician_id=CLINICIAN, now=harness.clock())
    for method in ("GET", "POST"):
        assert _heading((await harness.client.request(method, path)).text) == "Alert already resolved"


async def test_mvp_082_a_link_that_dies_during_the_confirmation_reads_as_not_acknowledged(harness, monkeypatch) -> None:
    """Between the read and the acknowledgement another click uses the link and a rise opens the alert again."""
    ep = await contract.open_episode(harness.repo, harness.clock, level="HIGH")
    path, acknowledge = await _link(harness, ep), harness.repo.acknowledge_with_token

    async def used_first(raw, **kwargs):
        monkeypatch.undo()
        assert (await acknowledge(raw, **kwargs)).outcome is AckOutcome.ACKNOWLEDGED
        await contract.raise_level(harness.repo, harness.clock, ep)
        return await acknowledge(raw, **kwargs)

    monkeypatch.setattr(harness.repo, "acknowledge_with_token", used_first)
    refused = await harness.client.post(path, data={"level": "HIGH"})
    assert (refused.status_code, _heading(refused.text)) == (404, "Link not valid") and "was not acknowledged" in refused.text
    _assert_link_headers(refused)
    assert (await harness.repo.get(ep.alert_id)).status == "open"


async def test_mvp_082_the_confirm_page_shows_ref_and_level_and_holds_no_token_or_identity(harness) -> None:
    ep, path, token = await _seed(harness)
    page = (await harness.client.get(path)).text
    assert ep.ref in page and "CRITICAL" in page and _form(page) == {"level": "CRITICAL"}
    assert '<meta name="referrer" content="no-referrer">' in page  # the edge replaces the Referrer-Policy header
    assert "action=" not in page and token not in page
    assert str(ep.user_id) not in page and "suicidal_ideation" not in page


async def test_mvp_082_every_link_response_carries_the_private_headers(harness) -> None:
    _, path, _ = await _seed(harness)
    unknown = f"{ALERTS}/ack/{'x' * 43}"
    for method, url, status in (("GET", path, 200), ("POST", path, 200), ("GET", path, 200), ("POST", path, 200),
                                ("GET", unknown, 404), ("POST", unknown, 404)):
        response = await harness.client.request(method, url)
        assert response.status_code == status
        _assert_link_headers(response)
    harness.app.state.crisis_alerts = None
    for method in ("GET", "POST"):
        response = await harness.client.request(method, path)
        assert response.status_code == 503 and "not acknowledged" in response.text
        assert _heading(response.text) == "Try again"
        _assert_link_headers(response)


@pytest.mark.parametrize("method", ["GET", "POST"])
async def test_mvp_082_a_failing_store_answers_503_and_never_reports_success(harness, monkeypatch, method) -> None:
    _, path, token = await _seed(harness)

    async def broken(*_args, **_kwargs):
        raise ConnectionError(f"lost while reading {token}")

    monkeypatch.setattr(harness.repo, "peek_ack_token", broken)
    with capture_logs() as logs:
        response = await harness.client.request(method, path)
    assert response.status_code == 503 and "not acknowledged" in response.text and token not in response.text
    _assert_link_headers(response)
    assert [(line["log_level"], line["error_type"]) for line in logs] == [("error", "ConnectionError")]
    assert token not in str(logs)


async def test_mvp_082_a_closed_episode_shows_its_state_instead_of_a_form(harness) -> None:
    ep, path, _ = await _seed(harness)
    await harness.repo.acknowledge(ep.alert_id, clinician_id=CLINICIAN, now=harness.clock())
    page = await harness.client.get(path)
    assert page.status_code == 200 and "already acknowledged" in page.text and "<form" not in page.text
    await harness.repo.resolve(ep.alert_id, clinician_id=CLINICIAN, now=harness.clock())
    for method in ("GET", "POST"):
        page = await harness.client.request(method, path)
        assert page.status_code == 200 and "already resolved" in page.text and "<form" not in page.text


async def test_mvp_082_a_form_that_showed_a_lower_level_acknowledges_nothing(harness) -> None:
    ep = await contract.open_episode(harness.repo, harness.clock, level="HIGH")
    path = await _link(harness, ep)
    shown = _form((await harness.client.get(path)).text)
    await contract.raise_level(harness.repo, harness.clock, ep)
    refused = await harness.client.post(path, data=shown)
    assert refused.status_code == 409 and "not acknowledged" in refused.text and "CRITICAL" in refused.text
    _assert_link_headers(refused)
    assert (await harness.repo.get(ep.alert_id)).status == "open"
    confirmed = await harness.client.post(path, data=_form(refused.text))
    assert confirmed.status_code == 200
    assert (await harness.repo.get(ep.alert_id)).status == "acknowledged"


async def test_mvp_082_a_rise_between_the_read_and_the_acknowledgement_is_not_silenced(harness, monkeypatch) -> None:
    ep = await contract.open_episode(harness.repo, harness.clock, level="HIGH")
    path, acknowledge = await _link(harness, ep), harness.repo.acknowledge_with_token

    async def rise_first(raw, **kwargs):
        monkeypatch.undo()
        await contract.raise_level(harness.repo, harness.clock, ep)
        return await acknowledge(raw, **kwargs)

    monkeypatch.setattr(harness.repo, "acknowledge_with_token", rise_first)
    refused = await harness.client.post(path)
    assert refused.status_code == 409 and _form(refused.text) == {"level": "CRITICAL"}
    assert (await harness.repo.get(ep.alert_id)).status == "open"


@pytest.mark.parametrize("body", ["", "level=", "level=NONE", "level=critical", "level=CRITICAL&level=CRITICAL", "level=%ff", "x=1"])
async def test_mvp_082_an_unknown_shown_level_shows_the_page_again_once_the_alert_was_paged_again(harness, body) -> None:
    ep, path, _ = await _seed(harness)
    await contract.raise_level(harness.repo, harness.clock, ep)
    refused = await harness.client.post(path, content=body, headers={"content-type": "application/x-www-form-urlencoded"})
    assert refused.status_code == 409 and _form(refused.text) == {"level": "CRITICAL"}
    assert (await harness.repo.get(ep.alert_id)).status == "open"


async def test_mvp_082_a_used_link_is_dead_after_a_rise_reopened_the_episode(harness) -> None:
    ep = await contract.open_episode(harness.repo, harness.clock, level="HIGH")
    path = await _link(harness, ep)
    assert (await harness.client.post(path, data={"level": "HIGH"})).status_code == 200
    await contract.raise_level(harness.repo, harness.clock, ep)
    for method in ("GET", "POST"):
        assert (await harness.client.request(method, path)).status_code == 404
    assert (await harness.client.post(path, data={"level": "CRITICAL"})).status_code == 404
    assert (await harness.repo.get(ep.alert_id)).status == "open"


def test_mvp_082_every_value_on_the_confirm_page_is_escaped() -> None:
    now = FixedClock()()
    page = render_confirm_page(CrisisEpisode(alert_id="<b>&\"x", user_id=uuid4(), opened_at=now, last_event_at=now,
                                             max_level='"><script>'))
    assert "<b>" not in page and "<script>" not in page and "&lt;b&gt;&amp;&quot;x" in page


async def test_mvp_082_repeated_clinician_calls_report_the_first_acknowledgement_and_resolution(harness) -> None:
    ep, _, _ = await _seed(harness)
    base, acked_at = f"{ALERTS}/{ep.alert_id}", harness.clock().isoformat().replace("+00:00", "Z")
    for _ in range(2):
        r = await harness.client.post(f"{base}/acknowledge")
        assert (r.status_code, r.json()) == (200, {"alert_id": str(ep.alert_id), "status": "acknowledged", "acknowledged_at": acked_at,
                                                   "user_id": str(ep.user_id)})
        harness.clock.advance(60)
    resolved_at = harness.clock().isoformat().replace("+00:00", "Z")
    for _ in range(2):
        r = await harness.client.post(f"{base}/resolve")
        assert (r.status_code, r.json()) == (200, {"alert_id": str(ep.alert_id), "status": "resolved", "resolved_at": resolved_at})
        harness.clock.advance(60)
    assert (await harness.repo.get(ep.alert_id)).resolved_by == CLINICIAN
    missing = await harness.client.post(f"{ALERTS}/{uuid4()}/resolve")
    assert (missing.status_code, missing.json()) == (404, {"detail": "ALERT_NOT_FOUND"})


@pytest.mark.parametrize("roles,user_id,status", [
    (["admin"], str(CLINICIAN), 200), (["clinician"], str(CLINICIAN), 200), (["clinician"], "not-a-uuid", 403),
    (["admin"], "", 403), (["user"], str(CLINICIAN), 403), (["service"], str(CLINICIAN), 403), ([], str(CLINICIAN), 403)],
    ids=["admin", "clinician", "id-not-a-uuid", "id-blank", "user", "service", "no-role"])
async def test_mvp_082_only_a_clinician_or_admin_with_a_uuid_reaches_the_clinician_routes(harness, roles, user_id, status) -> None:
    ep, _, _ = await _seed(harness)
    harness.principal.update(roles=roles, user_id=user_id)
    for method, url in (("GET", f"{ALERTS}?status=open"), ("POST", f"{ALERTS}/{ep.alert_id}/acknowledge"),
                        ("POST", f"{ALERTS}/{ep.alert_id}/resolve")):
        assert (await harness.client.request(method, url)).status_code == status
    assert (await harness.repo.get(ep.alert_id)).status == ("resolved" if status == 200 else "open")


async def test_mvp_082_the_clinician_routes_need_a_token_and_the_link_does_not(harness) -> None:
    ep, path, _ = await _seed(harness)
    harness.app.dependency_overrides.clear()
    for method, url in (("GET", f"{ALERTS}?status=open"), ("POST", f"{ALERTS}/{ep.alert_id}/acknowledge"),
                        ("POST", f"{ALERTS}/{ep.alert_id}/resolve")):
        assert (await harness.client.request(method, url)).status_code == 401
    assert (await harness.client.post(path)).status_code == 200


async def test_mvp_082_the_list_filters_by_status_and_refuses_any_other(harness) -> None:
    ep, path, _ = await _seed(harness)
    other, _, _ = await _seed(harness)
    await harness.client.post(path)

    async def listed(status: str) -> list[str]:
        return [a["alert_id"] for a in (await harness.client.get(f"{ALERTS}?status={status}")).json()["alerts"]]

    assert (await listed("open"), await listed("acknowledged")) == ([str(other.alert_id)], [str(ep.alert_id)])
    for query in ("?status=resolved", "?status=", ""):
        assert (await harness.client.get(ALERTS + query)).status_code == 422


async def test_mvp_082_the_list_does_not_hide_the_oldest_open_alerts(harness) -> None:
    for _ in range(120):
        await contract.open_episode(harness.repo, harness.clock)
    assert len((await harness.client.get(f"{ALERTS}?status=open")).json()["alerts"]) == 120


async def test_mvp_082_clinician_routes_answer_503_without_a_store(harness) -> None:
    del harness.app.state.crisis_alerts
    assert (await harness.client.get(f"{ALERTS}?status=open")).status_code == 503


async def test_mvp_082_an_acknowledgement_is_logged_once_with_its_ref_and_way_only(harness) -> None:
    by_link, path, _ = await _seed(harness)
    by_api, _, _ = await _seed(harness)
    with capture_logs() as logs:
        for _ in range(2):
            await harness.client.post(path)
            await harness.client.post(f"{ALERTS}/{by_api.alert_id}/acknowledge")
    assert [line for line in logs if line["event"] == "crisis_alert_acknowledged"] == [
        {"event": "crisis_alert_acknowledged", "log_level": "info", "alert_ref": ep.ref, "via": via}
        for ep, via in ((by_link, "link"), (by_api, "api"))]


def test_mvp_082_the_real_app_serves_the_link_and_logs_no_token(monkeypatch, capfd) -> None:
    """The runtime's middleware, error handlers and access line are around the routes; no store is replaced."""
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    app = service_main.app
    monkeypatch.setitem(app.dependency_overrides, get_current_user, lambda: AuthenticatedUser(
        user_id=str(CLINICIAN), token_type=TokenType.ACCESS, roles=["clinician"], permissions=[], mfa=True))
    with TestClient(app) as client:
        repo = app.state.crisis_alerts
        ep = client.portal.call(contract.open_episode, repo, lambda: datetime.now(UTC))

        async def issue() -> str:
            return await repo.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=datetime.now(UTC), ttl_seconds=3600)

        token = client.portal.call(issue)
        unknown = "u" * 43
        shown = client.get(f"{ALERTS}/ack/{token}")
        assert shown.status_code == 200 and client.get(f"{ALERTS}/ack/{unknown}").status_code == 404
        done = client.post(f"{ALERTS}/ack/{token}", data=_form(shown.text))
        for response in (shown, done, client.post(f"{ALERTS}/ack/{unknown}")):
            _assert_link_headers(response)  # nothing around the routes changes or repeats a header
        assert done.status_code == 200 and done.headers["referrer-policy"] == "no-referrer"
        missing = client.post(f"{ALERTS}/{uuid4()}/acknowledge")
        assert (missing.status_code, missing.json()) == (404, {"detail": "ALERT_NOT_FOUND"})
        [listed] = [a for a in client.get(f"{ALERTS}?status=acknowledged").json()["alerts"] if a["alert_id"] == str(ep.alert_id)]
        assert listed["status"] == "acknowledged"
    output = "".join(capfd.readouterr())
    assert "/crisis-alerts/ack/{token}" in output  # the access line is there, so the next check means something
    assert token not in output and unknown not in output
