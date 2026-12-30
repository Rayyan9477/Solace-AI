"""WS-13.F5: whoever is shown a patient's crisis alert, or is refused one, is in the audit trail with the patient."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from structlog.testing import capture_logs

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_infrastructure.runtime.metrics import AUDIT_WRITE_FAILURES
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from src import api
from src import main as service_main
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

CLINICIAN, OTHER = str(uuid4()), str(uuid4())
ALERTS = "/api/v1/notifications/crisis-alerts"
LIST = f"{ALERTS}?status=open"
READ, WRITE = AuditEventType.PHI_READ, AuditEventType.PHI_WRITE
ACKNOWLEDGED = AuditEventType.CRISIS_ALERT_ACKNOWLEDGED

# Every route of the running service: it leaves a row when a patient's data is shown or changed, or here is why not.
AUDITED = {("GET", ALERTS), ("POST", ALERTS + "/{alert_id}/acknowledge"), ("POST", ALERTS + "/{alert_id}/resolve"),
           ("POST", ALERTS + "/ack/{token}")}
_DELIVERY = "a delivery for user-service, whose own route has the row; the answer holds counts only"
_PROBE = "a probe, the metrics or the API description of the shared runtime"
NO_ROW = {
    ("GET", ALERTS + "/ack/{token}"): "shows a level and a reference and names nobody; whoever holds the link is not known",
    ("GET", ALERTS + "/sign-in"): "a static page, the same for everybody; the routes that it calls have the rows",
    ("POST", "/api/v1/notifications/send"): _DELIVERY, ("POST", "/api/v1/notifications/email"): _DELIVERY,
    ("POST", "/api/v1/notifications/sms"): _DELIVERY, ("POST", "/api/v1/notifications/push"): _DELIVERY,
    ("GET", "/api/v1/notifications/templates"): "the fixed templates",
    ("GET", "/api/v1/notifications/templates/{template_type}"): "a fixed template",
    ("GET", "/api/v1/notifications/channels"): "the configured channels",
    ("GET", "/api/v1/notifications/health"): "the state of the channels",
    **{("GET", path): _PROBE for path in ("/live", "/ready", "/health", "/metrics", "/openapi.json", "/docs",
                                          "/docs/oauth2-redirect", "/redoc")},
}


@pytest.fixture
def h(monkeypatch):
    clock, repo, calls = FixedClock(), InMemoryCrisisAlertRepository(), []
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    caller = {"user_id": CLINICIAN, "roles": ["clinician"], "mfa": True, "token_type": TokenType.ACCESS}
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(permissions=[], **caller)

    async def record(event_type, **kw):
        calls.append((event_type, kw))

    h = SimpleNamespace(app=app, repo=repo, clock=clock, calls=calls, caller=caller,
                        client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"))
    h.audit_with = lambda audit: [monkeypatch.setattr(module, "audit", audit) for module in (api, audit_runtime)]
    h.audit_with(record)
    return h


async def _open(h, count: int = 1) -> list:
    return [await contract.open_episode(h.repo, h.clock) for _ in range(count)]


def _shown(calls) -> list[tuple]:
    """Alert, patient and reader of the rows that name a patient who was shown in the list."""
    return [(kw["resource_id"], kw["subject_user_id"], kw["actor_id"]) for event_type, kw in calls
            if event_type is READ and kw.get("resource_id")]


# --- Every route ----------------------------------------------------------------------------------------------------------


def test_every_route_of_the_running_service_is_audited_or_says_why_not() -> None:
    routes = {(method, route.path) for route in service_main.app.routes for method in route.methods if method != "HEAD"}
    assert routes == AUDITED | set(NO_ROW) and not AUDITED & set(NO_ROW)


@pytest.mark.parametrize("route", sorted(AUDITED), ids=lambda route: route[1].removeprefix(ALERTS) or "list")
async def test_every_audited_route_leaves_a_row_that_names_the_patient(h, route) -> None:
    [ep] = await _open(h)
    method, path = route
    token = await h.repo.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=h.clock(), ttl_seconds=86_400)
    response = await h.client.request(method, path.format(alert_id=ep.alert_id, token=token), params={"status": "open"})
    assert response.status_code == 200
    assert (str(ep.alert_id), str(ep.user_id)) in {(kw.get("resource_id"), kw["subject_user_id"]) for _, kw in h.calls}
    assert token not in repr(h.calls)


# --- The list -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["clinician", "admin"])
async def test_the_list_leaves_one_row_for_the_request_and_one_for_each_patient_shown(h, role) -> None:
    h.caller["roles"] = [role]
    first, second = await _open(h, 2)
    assert len((await h.client.get(LIST)).json()["alerts"]) == 2
    (event_type, request), *patients = h.calls
    assert (event_type, request["actor_type"], request["actor_id"], request["subject_user_id"]) == (
        READ, "user", CLINICIAN, None)
    assert (request["action"], request["outcome"], request["resource_type"]) == (
        f"GET {ALERTS}", AuditOutcome.SUCCESS, "crisis_alert")
    assert sorted(_shown(patients)) == sorted((str(e.alert_id), str(e.user_id), CLINICIAN) for e in (first, second))
    for event_type, kw in patients:
        assert (event_type, kw["actor_type"], kw["outcome"], kw["resource_type"], kw["action"]) == (
            READ, "user", AuditOutcome.SUCCESS, "crisis_alert", "list")
    assert "suicidal_ideation" not in repr(h.calls) and "CRITICAL" not in repr(h.calls)


async def test_only_the_alerts_that_are_shown_are_named(h) -> None:
    waiting, taken = await _open(h, 2)
    await h.repo.acknowledge(taken.alert_id, clinician_id=UUID(OTHER), now=h.clock())
    await h.client.get(f"{ALERTS}?status=acknowledged")
    assert _shown(h.calls) == [(str(taken.alert_id), str(taken.user_id), CLINICIAN)]
    assert str(waiting.user_id) not in repr(h.calls)


async def test_an_empty_list_leaves_the_row_of_the_request_only(h) -> None:
    assert (await h.client.get(LIST)).json() == {"alerts": []}
    assert len(h.calls) == 1


@pytest.mark.parametrize("changed,status", [({"roles": ["user"]}, 403), ({"mfa": False}, 403), ({"user_id": "not-an-id"}, 403)],
                         ids=["role", "mfa", "no-id"])
async def test_a_refused_list_leaves_one_denied_row_and_no_patient(h, changed, status) -> None:
    h.caller.update(changed)
    [ep] = await _open(h)
    assert (await h.client.get(LIST)).status_code == status
    [(event_type, kw)] = h.calls
    assert (event_type, kw["outcome"], kw["actor_id"], kw["subject_user_id"], kw["details"]["status_code"]) == (
        READ, AuditOutcome.DENIED, h.caller["user_id"], None, status)
    assert str(ep.user_id) not in repr(h.calls)


async def test_a_list_that_cannot_be_read_names_nobody(h, monkeypatch) -> None:
    async def down(**_kw):
        raise ConnectionError("synthetic")

    monkeypatch.setattr(h.repo, "list_episodes", down)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=h.app, raise_app_exceptions=False), base_url="http://test")
    assert (await client.get(LIST)).status_code == 500
    [(_, kw)] = h.calls
    assert (kw["outcome"], kw["subject_user_id"]) == (AuditOutcome.FAILURE, None)


async def test_a_service_that_acts_for_a_clinician_is_the_reader(h) -> None:
    h.caller.update(token_type=TokenType.SERVICE, via_service="orchestrator-service")
    await _open(h)
    assert (await h.client.get(LIST)).status_code == 200
    assert {(kw["actor_type"], kw["actor_id"]) for _, kw in h.calls} == {("service", "orchestrator-service")}
    assert len(h.calls) == 2
    for _, kw in h.calls:
        assert (kw["details"]["via_service"], kw["details"]["on_behalf_of"]) == ("orchestrator-service", CLINICIAN)
        assert audit_runtime.sanitize_details(kw["details"]) == kw["details"]


async def _call_the_app(h, answered: asyncio.Event, method: str = "GET", path: str = ALERTS, query: bytes = b"status=open",
                        sending=None):
    """One request as the server makes it: the answer counts when its last byte is out, not when the app returns."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if sending is not None:
            await sending(message)
        sent.append(message.get("status", message.get("body")))
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            answered.set()

    await h.app({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
                 "method": method, "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": query,
                 "root_path": "", "headers": [], "client": ("127.0.0.1", 1), "server": ("test", 80)}, receive, send)
    return sent


async def test_the_list_is_sent_before_any_row_is_written_and_the_rows_come_one_after_the_other(h) -> None:
    """A row waits for the chain that all services share, so a long list must not queue many of them at once."""
    answered, episodes, state = asyncio.Event(), await _open(h, 5), {"open": 0, "most": 0, "early": False}

    async def slow(event_type, **kw):
        state["early"] |= not answered.is_set()
        state["open"] += 1
        state["most"] = max(state["most"], state["open"])
        await asyncio.sleep(0.01)
        state["open"] -= 1
        h.calls.append((event_type, kw))

    h.audit_with(slow)
    await _call_the_app(h, answered)
    assert (state["early"], state["most"]) == (False, 1)
    assert {row[0] for row in _shown(h.calls)} == {str(e.alert_id) for e in episodes}


async def _hanging_rows(h, *, after: int) -> None:
    """The trail takes the row of the request and ``after`` patients, and then hangs."""
    async def audit(event_type, **kw):
        h.calls.append((event_type, kw))
        if len(h.calls) > after + 1:
            await asyncio.Event().wait()

    h.audit_with(audit)


def _lost() -> float:
    return AUDIT_WRITE_FAILURES.labels(service="notification-service")._value.get()


@pytest.mark.parametrize("ends", ["at the limit", "with the process"])
async def test_the_rows_that_a_hanging_trail_keeps_out_are_counted(h, monkeypatch, ends: str) -> None:
    """The row under way reports its own loss (``audit``); the ones after it were never begun."""
    answered, before = asyncio.Event(), _lost()
    await _open(h, 5)
    await _hanging_rows(h, after=1)
    if ends == "at the limit":
        monkeypatch.setattr(api, "SHOWN_PATIENTS_AUDIT_SECONDS", 0.2)
    with capture_logs() as logs:
        request = asyncio.create_task(_call_the_app(h, answered))
        async with asyncio.timeout(20):
            await answered.wait()
            while len(h.calls) < 3:
                await asyncio.sleep(0.01)
            if ends == "with the process":
                request.cancel()
            await asyncio.wait({request})
    assert request.cancelled() is (ends == "with the process")
    assert _lost() - before == 3
    [line] = [line for line in logs if line["event"] == "audit_write_failed"]
    assert (line["count"], line["event_type"], line["service"]) == (3, "phi_read", "notification-service")
    assert not [ep for ep in await h.repo.list_episodes(statuses=["open"]) if str(ep.user_id) in repr(logs)]


@pytest.mark.parametrize("ends", ["cancelled in the row of the request", "cancelled while it is sent", "connection lost"])
async def test_patients_whose_rows_never_had_their_turn_are_counted(h, ends: str) -> None:
    """Their rows wait for the answer and for the row of the request, so a request can end before the first of them."""
    answered, waiting, before = asyncio.Event(), asyncio.Event(), _lost()
    await _open(h, 5)

    async def sending(_message):
        if ends == "connection lost":
            raise OSError("synthetic")
        if ends == "cancelled while it is sent":
            waiting.set()
            await asyncio.Event().wait()

    async def audit(event_type, **kw):
        h.calls.append((event_type, kw))
        if ends == "cancelled in the row of the request":
            waiting.set()
            await asyncio.Event().wait()

    h.audit_with(audit)
    with capture_logs() as logs:
        request = asyncio.create_task(_call_the_app(h, answered, sending=sending))
        if ends != "connection lost":
            async with asyncio.timeout(20):
                await waiting.wait()
            request.cancel()
        with pytest.raises(OSError if ends == "connection lost" else asyncio.CancelledError):
            await request
    assert answered.is_set() is (ends == "cancelled in the row of the request")
    assert _shown(h.calls) == [] and _lost() - before == 5
    [line] = [line for line in logs if line["event"] == "audit_write_failed"]
    assert (line["count"], line["event_type"]) == (5, "phi_read")
    assert not [ep for ep in await h.repo.list_episodes(statuses=["open"]) if str(ep.user_id) in repr(logs)]


async def test_a_list_that_was_read_but_could_not_be_built_showed_nobody_and_counts_no_loss(h, monkeypatch) -> None:
    before = _lost()
    await _open(h, 2)

    def broken(_episode):
        raise ValueError("synthetic")

    monkeypatch.setattr(api.CrisisAlertInfo, "model_validate", broken)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=h.app, raise_app_exceptions=False), base_url="http://test")
    assert (await client.get(LIST)).status_code == 500
    assert _shown(h.calls) == [] and _lost() == before


async def test_a_full_list_counts_no_loss(h) -> None:
    before = _lost()
    await _open(h, 3)
    await h.client.get(LIST)
    assert len(_shown(h.calls)) == 3 and _lost() == before


# --- A repeated acknowledgement ---------------------------------------------------------------------------------------------


async def test_a_repeat_that_names_the_patient_is_a_read_and_not_a_second_acknowledgement(h) -> None:
    [ep] = await _open(h)
    path = f"{ALERTS}/{ep.alert_id}/acknowledge"
    for _ in range(2):
        assert (await h.client.post(path)).json()["user_id"] == str(ep.user_id)
    assert [event_type for event_type, _ in h.calls] == [ACKNOWLEDGED, READ]
    assert h.calls[1][1] == {
        "actor_id": CLINICIAN, "actor_type": "user", "action": "acknowledge_repeat", "outcome": AuditOutcome.SUCCESS,
        "resource_type": "crisis_alert", "resource_id": str(ep.alert_id), "subject_user_id": str(ep.user_id)}


async def test_the_repeat_links_the_patient_that_the_first_row_could_not_name(h, monkeypatch) -> None:
    [ep] = await _open(h)
    path = f"{ALERTS}/{ep.alert_id}/acknowledge"

    async def down(_alert_id):
        raise ConnectionError("synthetic")

    with monkeypatch.context() as outage:
        outage.setattr(h.repo, "get", down)
        assert (await h.client.post(path)).json()["user_id"] is None
    await h.client.post(path)
    assert [kw["subject_user_id"] for _, kw in h.calls] == [None, str(ep.user_id)]


@pytest.mark.parametrize("second", [{"user_id": OTHER}, {"roles": ["admin"]}], ids=["another-clinician", "admin"])
async def test_a_repeat_that_names_nobody_has_no_row(h, second) -> None:
    [ep] = await _open(h)
    await h.client.post(f"{ALERTS}/{ep.alert_id}/acknowledge")
    h.caller.update(second)
    assert (await h.client.post(f"{ALERTS}/{ep.alert_id}/acknowledge")).json()["user_id"] is None
    assert [event_type for event_type, _ in h.calls] == [ACKNOWLEDGED]


async def test_a_hanging_trail_holds_the_repeat_back_for_a_second_at_most(h) -> None:
    [ep] = await _open(h)
    await h.client.post(f"{ALERTS}/{ep.alert_id}/acknowledge")

    async def hangs(*_args, **_kw):
        await asyncio.sleep(60)

    h.audit_with(hangs)
    started = time.monotonic()
    assert (await h.client.post(f"{ALERTS}/{ep.alert_id}/acknowledge")).json()["user_id"] == str(ep.user_id)
    assert time.monotonic() - started < 3


# --- A refusal --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("step", ["acknowledge", "resolve"])
@pytest.mark.parametrize("changed", [{"roles": ["user"]}, {"mfa": False}], ids=["role", "mfa"])
async def test_a_refused_change_leaves_one_denied_row_with_the_actor(h, step, changed) -> None:
    h.caller.update(changed)
    [ep] = await _open(h)
    assert (await h.client.post(f"{ALERTS}/{ep.alert_id}/{step}")).status_code == 403
    route = ALERTS + "/{alert_id}/" + step
    assert h.calls == [(WRITE, {
        "actor_id": CLINICIAN, "actor_type": "user", "action": f"POST {route}", "outcome": AuditOutcome.DENIED,
        "resource_type": "crisis_alert", "resource_id": str(ep.alert_id), "subject_user_id": None,
        "details": {"method": "POST", "route": route, "status_code": 403}})]
    assert audit_runtime.sanitize_details(h.calls[0][1]["details"]) == h.calls[0][1]["details"]


@pytest.mark.parametrize("step", ["acknowledge", "resolve"])
@pytest.mark.parametrize("named_by", ["the token", "its metadata"])
async def test_a_refused_change_through_a_service_also_names_the_user_it_acted_for(h, step, named_by) -> None:
    via = {"via_service": "orchestrator-service"}
    h.caller.update(roles=["user"], token_type=TokenType.SERVICE, **(via if named_by == "the token" else {"metadata": via}))
    assert (await h.client.post(f"{ALERTS}/{uuid4()}/{step}")).status_code == 403
    [(_, kw)] = h.calls
    assert (kw["actor_type"], kw["actor_id"], kw["subject_user_id"]) == ("service", "orchestrator-service", None)
    assert (kw["details"]["via_service"], kw["details"]["on_behalf_of"]) == ("orchestrator-service", CLINICIAN)
    assert audit_runtime.sanitize_details(kw["details"]) == kw["details"]


async def test_a_refused_path_that_is_no_id_is_not_stored(h) -> None:
    h.caller["roles"] = ["user"]
    assert (await h.client.post(f"{ALERTS}/zz-somebodys-name/acknowledge")).status_code == 403
    [(_, kw)] = h.calls
    assert kw["resource_id"] is None and "somebody" not in repr(kw)


async def test_a_hanging_trail_holds_a_refusal_back_for_a_second_at_most(h) -> None:
    async def hangs(*_args, **_kw):
        await asyncio.sleep(60)

    h.audit_with(hangs)
    h.caller["roles"] = ["user"]
    started = time.monotonic()
    assert (await h.client.post(f"{ALERTS}/{uuid4()}/resolve")).status_code == 403
    assert time.monotonic() - started < 3
