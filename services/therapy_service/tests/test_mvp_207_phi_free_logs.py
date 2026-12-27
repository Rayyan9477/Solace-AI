"""MVP-207: therapy logs never carry a diagnosis, crisis text or category codes, and PHI routes are audited.

Synthetic data only."""
from __future__ import annotations

import ast
import asyncio
import json
import time
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
import structlog

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src import events
from services.therapy_service.src.domain.homework import HomeworkManager, HomeworkType
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.progress import InstrumentType, ProgressTracker
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import SessionPhase, SeverityLevel, TherapyModality
from services.therapy_service.tests.test_mvp_201_crisis_reply_integrity import CRITICAL_MESSAGE
from solace_clinical import CATEGORIES, crisis_resources, screen_text
from solace_infrastructure.gdpr.erasure import ErasureReport
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

UID = UUID("00000000-0000-4000-a000-000000000001")
OTHER = UUID("00000000-0000-4000-a000-0000000000aa")
DIAGNOSIS = "Bipolar disorder"
NORMAL = "Work was stressful this week"
TITLE = "Write a letter to Synthetic Sam"
SECRET = "secret detail"
BASE = "/api/v1/therapy"
SRC = Path(therapy_api.__file__).parent

FORBIDDEN_TEXT = ("Bipolar", CRITICAL_MESSAGE, "Work was stressful", TITLE, SECRET, *sorted(CATEGORIES))
CLINICAL_KEYS = {"diagnosis", "alerts", "categories", "safety_flags"}
# Attributes that say how a person is: none of them stands next to the person's id.
STATE_KEYS = {"level", "risk", "risk_level", "severity", "score", "change", "overall_change", "measure", "instrument",
              "technique", "template", "modality"}


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no timed case below pays for it."""
    screen_text("warm up")


async def _orch() -> TherapyOrchestrator:
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               treatment_planner=TreatmentPlanner(), homework_manager=HomeworkManager())
    await orch.initialize()
    return orch


def _assert_phi_free(logs: list[dict]) -> None:
    assert logs
    for entry in logs:
        blob = json.dumps(entry, default=str)
        assert not CLINICAL_KEYS & set(entry), entry["event"]
        assert not any(text in blob for text in FORBIDDEN_TEXT), entry["event"]
        if STATE_KEYS & set(entry):
            assert "user_id" not in entry, entry["event"]


# ---- The logs ----


async def test_mvp_207_no_diagnosis_or_crisis_text_in_logs() -> None:
    orch, uid = await _orch(), uuid4()
    with structlog.testing.capture_logs() as logs:
        start = await orch.start_session(uid, uuid4(), {"diagnosis": DIAGNOSIS})
        await orch.process_message(start.session_id, uid, CRITICAL_MESSAGE, [])
        await orch.process_message(start.session_id, uid, NORMAL, [])
        await orch.end_session(start.session_id, uid)
    _assert_phi_free(logs)
    [crisis] = [entry for entry in logs if entry["event"] == "crisis_intervention_triggered"]
    assert crisis["alert_count"] >= 1 and crisis["session_id"] == str(start.session_id)


async def test_mvp_207_a_technique_selection_names_neither_the_user_nor_the_diagnosis() -> None:
    selector = TechniqueSelector()
    ask = {"user_id": uuid4(), "diagnosis": DIAGNOSIS, "severity": SeverityLevel.MODERATE,
           "modality": TherapyModality.CBT, "session_phase": SessionPhase.WORKING, "user_context": {},
           "treatment_plan": {}}
    with structlog.testing.capture_logs() as logs:
        assert (await selector.select_technique(**ask))["selected"] is not None
        selector._stage1_clinical_filter = lambda *_args: []
        assert (await selector.select_technique(**ask))["selected"] is None
    assert {"technique_selected", "no_clinical_candidates"} <= {entry["event"] for entry in logs}
    _assert_phi_free(logs)


def test_mvp_207_homework_and_progress_logs_do_not_tell_whose_they_are() -> None:
    uid, homework, progress = uuid4(), HomeworkManager(), ProgressTracker()
    with structlog.testing.capture_logs() as logs:
        homework.assign_homework(uid, "thought_record")
        homework.create_custom_homework(uid, TITLE, "synthetic", HomeworkType.BEHAVIORAL, ["one step"])
        progress.record_score(uid, InstrumentType.PHQ9, 5)
        progress.record_score(uid, InstrumentType.PHQ9, 24)
        progress.check_deterioration(uid)
        progress.generate_outcome_report(uid)
    assert {"homework_assigned", "custom_homework_created", "score_recorded", "deterioration_detected",
            "outcome_report_generated"} <= {entry["event"] for entry in logs}
    _assert_phi_free(logs)


async def test_mvp_207_a_failed_event_handler_is_logged_by_type() -> None:
    async def broken(_event) -> None:
        raise ValueError(SECRET)

    bus = events.EventBus()
    bus.subscribe(events.EventType.SESSION_STARTED, broken)
    with structlog.testing.capture_logs() as logs:
        await bus.publish(events.SessionStartedEvent.create(
            session_id=uuid4(), user_id=UID, treatment_plan_id=uuid4(), session_number=1))
    [entry] = [entry for entry in logs if entry["event"] == "event_handler_error"]
    assert entry["error_type"] == "ValueError"
    _assert_phi_free(logs)


def _log_calls() -> list[tuple[str, int, set[str]]]:
    """File, line and keywords of every log call of the service."""
    return [(path.name, node.lineno, {word.arg for word in node.keywords})
            for path in sorted(SRC.rglob("*.py")) for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "logger"]


def test_mvp_207_no_log_call_of_the_service_takes_a_clinical_or_free_text_field() -> None:
    calls = _log_calls()
    assert len(calls) > 100
    refused = CLINICAL_KEYS | {"title", "message", "error", "exc_info", "locale"}
    bad = [call for call in calls if refused & call[2] or ("user_id" in call[2] and STATE_KEYS & call[2])]
    assert not bad


# ---- The audit row of a PHI route ----


class _Trail:
    """Records the rows; ``hang`` keeps every write waiting."""

    def __init__(self) -> None:
        self.rows: list[tuple[AuditEventType, dict]] = []
        self.order: list[str] = []
        self.hang = False

    async def __call__(self, event_type, **kwargs) -> None:
        self.rows.append((event_type, kwargs))
        self.order.append("row")
        if self.hang:
            await asyncio.sleep(30)


@pytest.fixture
def trail(monkeypatch) -> _Trail:
    trail = _Trail()
    monkeypatch.setattr(therapy_api, "audit", trail)
    return trail


def _user(user_id: UUID = UID, **fields) -> AuthenticatedUser:
    return AuthenticatedUser(user_id=str(user_id), token_type=TokenType.ACCESS, **{"roles": ["user"], **fields})


def _app(orch, principal: AuthenticatedUser | None = None):
    app = create_application()
    app.dependency_overrides[get_current_user] = lambda: principal or _user()
    if orch is not None:
        app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: orch
    return app


async def _call(orch, method: str, path: str, body: dict | None = None, principal=None, app=None) -> httpx.Response:
    transport = httpx.ASGITransport(app=app or _app(orch, principal), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, BASE + path, json=body)


class _Fails:
    """An orchestrator of which every call raises."""

    def __getattr__(self, name):
        async def call(*_args, **_kwargs):
            raise RuntimeError(SECRET)

        return call


class _Erases:
    async def erase_user_data(self, user_id):
        return ErasureReport(user_id=str(user_id), deleted={"therapy_sessions": 1}, complete=True)


def _start(uid: UUID = UID) -> dict:
    return {"user_id": str(uid), "treatment_plan_id": str(uuid4()), "context": {"diagnosis": DIAGNOSIS}}


def _message(sid, uid: UUID = UID, text: str = NORMAL) -> dict:
    return {"session_id": str(sid), "user_id": str(uid), "message": text, "conversation_history": []}


def _end(sid, uid: UUID = UID) -> dict:
    return {"session_id": str(sid), "user_id": str(uid)}


def _homework(_sid, _uid: UUID = UID) -> dict:
    return {"homework_id": str(uuid4()), "title": TITLE, "description": "synthetic", "technique_id": str(uuid4())}


READ, WRITE, DELETE = AuditEventType.PHI_READ, AuditEventType.PHI_WRITE, AuditEventType.PHI_DELETE
# route: event type, method, path template, body of a session and a user
SESSION_ROUTES = {
    "message": (WRITE, "POST", "/sessions/{session_id}/message", _message),
    "end": (WRITE, "POST", "/sessions/{session_id}/end", _end),
    "homework": (WRITE, "POST", "/sessions/{session_id}/homework", _homework),
    "state": (READ, "GET", "/sessions/{session_id}/state", None),
    "plan": (READ, "GET", "/sessions/{session_id}/treatment-plan", None),
    "delete": (DELETE, "DELETE", "/sessions/{session_id}", None),
}
USER_ROUTES = {
    "progress": (READ, "GET", "/users/{user_id}/progress", None),
    "erase": (DELETE, "DELETE", "/users/{user_id}", None),
}
NO_PHI = {("GET", "/techniques"), ("GET", "/status")}
each_session_route = pytest.mark.parametrize("route", list(SESSION_ROUTES))
each_user_route = pytest.mark.parametrize("route", list(USER_ROUTES))


async def _call_session_route(orch, route: str, sid, uid: UUID = UID, **kwargs) -> httpx.Response:
    _event, method, path, make = SESSION_ROUTES[route]
    body = make(sid, uid) if make else None
    return await _call(orch, method, path.replace("{session_id}", str(sid)), body, **kwargs)


async def _call_user_route(orch, route: str, uid, **kwargs) -> httpx.Response:
    _event, method, path, _make = USER_ROUTES[route]
    return await _call(orch, method, path.replace("{user_id}", str(uid)), **kwargs)


def _row(route: str, status_code: int, outcome: AuditOutcome, *, subject, session=None, actor=UID) -> tuple:
    event, method, path, _make = {**SESSION_ROUTES, **USER_ROUTES,
                                  "start": (WRITE, "POST", "/sessions/start", _start)}[route]
    return event, {
        "actor_id": str(actor), "actor_type": "user", "action": f"{method} {BASE}{path}", "outcome": outcome,
        "resource_type": "therapy_records" if route in USER_ROUTES else "therapy_session",
        "resource_id": session and str(session), "subject_user_id": subject and str(subject),
        "details": {"method": method, "route": BASE + path, "status_code": status_code},
    }


def test_mvp_091_the_cases_below_cover_every_route_of_the_service() -> None:
    routes = {(method, route.path) for route in therapy_api.router.routes for method in route.methods}
    covered = {(method, path) for _event, method, path, _make in (*SESSION_ROUTES.values(), *USER_ROUTES.values())}
    assert routes == covered | {("POST", "/sessions/start")} | NO_PHI


async def test_mvp_091_a_started_session_writes_one_row(trail) -> None:
    response = await _call(await _orch(), "POST", "/sessions/start", _start())
    assert response.status_code == 201
    assert trail.rows == [_row("start", 201, AuditOutcome.SUCCESS, subject=UID, session=response.json()["session_id"])]


@each_session_route
async def test_mvp_091_phi_routes_write_audit_rows(trail, route) -> None:
    orch = await _orch()
    sid = (await orch.start_session(UID, uuid4(), {"diagnosis": DIAGNOSIS})).session_id
    response = await _call_session_route(orch, route, sid)
    assert response.is_success, response.text
    assert trail.rows == [_row(route, response.status_code, AuditOutcome.SUCCESS, subject=UID, session=sid)]
    details = trail.rows[0][1]["details"]
    assert audit_runtime.sanitize_details(details) == details  # the writer keeps all of them


@each_user_route
async def test_mvp_091_routes_of_a_user_write_audit_rows(trail, route) -> None:
    orch = _Erases() if route == "erase" else await _orch()
    assert (await _call_user_route(orch, route, UID)).status_code == 200
    assert trail.rows == [_row(route, 200, AuditOutcome.SUCCESS, subject=UID)]


async def test_mvp_091_an_erasure_by_an_admin_names_the_erased_user(trail) -> None:
    admin = _user(OTHER, roles=["admin"], mfa=True)
    assert (await _call_user_route(_Erases(), "erase", UID, principal=admin)).status_code == 200
    assert trail.rows == [_row("erase", 200, AuditOutcome.SUCCESS, subject=UID, actor=OTHER)]


@pytest.mark.parametrize("path", sorted(path for _method, path in NO_PHI))
async def test_mvp_091_a_route_without_phi_writes_no_row(trail, path) -> None:
    await _call(await _orch(), "GET", path)
    assert trail.rows == []


# The status and the person of a request for the session of another user. The route knows the owner only where it reads
# the session. It never names the caller: the row would read as access to their own data. Homework answers 404 for any
# session that is not the caller's.
FOREIGN = {"message": (403, None), "end": (403, None), "homework": (404, None), "state": (403, OTHER),
           "plan": (403, OTHER), "delete": (403, OTHER)}


@each_session_route
async def test_mvp_091_a_request_for_a_foreign_session_writes_one_denied_row(trail, route) -> None:
    orch = await _orch()
    sid = (await orch.start_session(OTHER, uuid4(), {})).session_id
    status_code, subject = FOREIGN[route]
    assert (await _call_session_route(orch, route, sid)).status_code == status_code
    assert trail.rows == [_row(route, status_code, AuditOutcome.DENIED, subject=subject, session=sid)]


@pytest.mark.parametrize("route", ["start", "message", "end"])
async def test_mvp_091_a_body_that_names_another_user_writes_a_denied_row_with_that_user(trail, route) -> None:
    sid = None if route == "start" else uuid4()
    if route == "start":
        response = await _call(await _orch(), "POST", "/sessions/start", _start(OTHER))
    else:
        response = await _call_session_route(await _orch(), route, sid, OTHER)
    assert response.status_code == 403
    assert trail.rows == [_row(route, 403, AuditOutcome.DENIED, subject=OTHER, session=sid)]


@each_user_route
async def test_mvp_091_a_refused_request_for_another_user_writes_a_denied_row(trail, route) -> None:
    assert (await _call_user_route(await _orch(), route, OTHER)).status_code == 403
    assert trail.rows == [_row(route, 403, AuditOutcome.DENIED, subject=OTHER)]


@each_session_route
async def test_mvp_091_a_session_that_does_not_exist_names_no_owner(trail, route) -> None:
    sid = uuid4()
    assert (await _call_session_route(await _orch(), route, sid)).status_code == 404
    assert trail.rows == [_row(route, 404, AuditOutcome.DENIED, subject=None, session=sid)]


@pytest.mark.parametrize("named,subject", [(UID, None), (OTHER, OTHER)], ids=["caller", "another-user"])
@pytest.mark.parametrize("route", ["message", "end"])
async def test_mvp_091_a_body_for_another_session_than_the_path_does_not_name_the_caller(
    trail, route, named, subject,
) -> None:
    sid, make = uuid4(), SESSION_ROUTES[route][3]
    response = await _call(await _orch(), "POST", f"/sessions/{sid}/{route}", make(uuid4(), named))
    assert response.status_code == 400
    assert trail.rows == [_row(route, 400, AuditOutcome.FAILURE, subject=subject, session=sid)]


async def test_mvp_091_a_turn_that_fails_after_the_owner_check_names_the_owner(trail) -> None:
    """A session without its plan: the turn is refused, but it did read the session of this user."""
    orch, session = await _orch(), SessionState(user_id=UID)
    orch._session_manager.put_session(session)
    assert (await _call_session_route(orch, "message", session.session_id)).status_code == 409
    assert trail.rows == [_row("message", 409, AuditOutcome.FAILURE, subject=UID, session=session.session_id)]


@pytest.mark.parametrize("route", ["message", "end"])
async def test_mvp_091_a_service_without_a_session_store_names_no_owner(trail, route) -> None:
    orch, sid = await _orch(), uuid4()
    orch._session_manager = None
    assert (await _call_session_route(orch, route, sid)).status_code == 500
    assert trail.rows == [_row(route, 500, AuditOutcome.FAILURE, subject=None, session=sid)]


@each_session_route
async def test_mvp_091_a_failed_call_writes_a_failure_row_without_the_error(trail, route) -> None:
    sid = uuid4()
    assert (await _call_session_route(_Fails(), route, sid)).status_code == 500
    [(event, row)] = trail.rows
    assert (event, row["outcome"], row["resource_id"]) == (SESSION_ROUTES[route][0], AuditOutcome.FAILURE, str(sid))
    assert row["subject_user_id"] is None  # nobody knows whose session it is
    assert row["details"]["status_code"] == 500 and SECRET not in repr(row)


@each_user_route
async def test_mvp_091_a_failed_user_route_writes_a_failure_row(trail, route) -> None:
    response = await _call_user_route(_Fails(), route, UID)
    assert trail.rows == [_row(route, response.status_code, AuditOutcome.FAILURE, subject=UID)]
    assert response.status_code == {"progress": 500, "erase": 503}[route]


async def test_mvp_091_a_body_that_is_not_valid_writes_a_row_without_its_text(trail) -> None:
    sid = uuid4()
    response = await _call(await _orch(), "POST", f"/sessions/{sid}/message", {"message": CRITICAL_MESSAGE})
    assert response.status_code == 422
    assert trail.rows == [_row("message", 422, AuditOutcome.FAILURE, subject=None, session=sid)]


async def test_mvp_091_a_path_that_is_no_id_never_reaches_the_row(trail) -> None:
    assert (await _call(await _orch(), "GET", "/sessions/Synthetic-Sam/state")).status_code == 422
    assert (await _call(await _orch(), "GET", "/users/Synthetic-Sam/progress")).status_code == 422
    assert trail.rows == [_row("state", 422, AuditOutcome.FAILURE, subject=None),
                          _row("progress", 422, AuditOutcome.FAILURE, subject=None)]


async def test_mvp_091_every_spelling_of_an_id_that_a_route_takes_names_the_person(trail) -> None:
    assert (await _call_user_route(await _orch(), "progress", f"urn:uuid:{OTHER}")).status_code == 403
    assert trail.rows == [_row("progress", 403, AuditOutcome.DENIED, subject=OTHER)]


async def test_mvp_091_a_service_that_is_not_ready_still_leaves_a_row(trail) -> None:
    sid = uuid4()
    assert (await _call_session_route(None, "state", sid)).status_code == 503
    assert trail.rows == [_row("state", 503, AuditOutcome.FAILURE, subject=None, session=sid)]


@pytest.mark.parametrize("form", [{"via_service": "orchestrator-service"},
                                  {"metadata": {"via_service": "orchestrator-service"}}], ids=["field", "metadata"])
@pytest.mark.parametrize("route", ["message", "end", "state"])
async def test_mvp_091_an_on_behalf_of_call_names_the_service_and_the_user(trail, route, form) -> None:
    principal = AuthenticatedUser(user_id=str(UID), token_type=TokenType.SERVICE, roles=["user"], **form)
    orch = await _orch()
    sid = (await orch.start_session(UID, uuid4(), {})).session_id
    foreign = (await orch.start_session(OTHER, uuid4(), {})).session_id
    for session in (sid, foreign, uuid4()):
        await _call_session_route(orch, route, session, principal=principal)
    rows = [row for _event, row in trail.rows]
    assert {(row["actor_id"], row["actor_type"]) for row in rows} == {("orchestrator-service", "service")}
    assert [row["subject_user_id"] for row in rows] == [str(UID), str(OTHER) if route == "state" else None, None]
    assert {row["details"]["via_service"] for row in rows} == {"orchestrator-service"}
    # The user behind the service is named where the subject column does not name them.
    assert [row["details"].get("on_behalf_of") for row in rows] == [None, str(UID), str(UID)]


async def test_mvp_091_a_user_token_cannot_name_a_service_as_the_actor(trail) -> None:
    principal = _user(metadata={"via_service": "orchestrator-service"})
    await _call_user_route(await _orch(), "progress", UID, principal=principal)
    assert trail.rows == [_row("progress", 200, AuditOutcome.SUCCESS, subject=UID)]


async def test_mvp_091_the_real_trail_stores_ids_and_codes_of_a_crisis_turn_only(monkeypatch) -> None:
    """Through the shared writer, up to the insert: every column takes what the route gives it."""
    stored: list[dict] = []

    async def append(_writer, record) -> int:
        stored.append(dict(record))
        return 1

    monkeypatch.setenv("AUDIT_HMAC_KEY", "synthetic-" + "a" * 32)
    monkeypatch.setattr(audit_runtime.AuditWriter, "_append", append)
    orch = await _orch()
    sid = (await orch.start_session(UID, uuid4(), {})).session_id
    try:
        await audit_runtime.configure_service_audit("therapy-service", object())
        await _call_session_route(orch, "state", sid)
        await _call(orch, "POST", f"/sessions/{sid}/message", _message(sid, text=CRITICAL_MESSAGE))
    finally:
        audit_runtime.reset_audit_runtime()
    assert [row["event_type"] for row in stored] == ["phi_read", "phi_write"]
    assert {(row["subject_user_id"], row["resource_id"], row["outcome"]) for row in stored} == {
        (str(UID), str(sid), "success")}
    assert not any(text in str(stored) for text in FORBIDDEN_TEXT) and "REDACTED" not in str(stored)


async def test_mvp_091_a_hanging_trail_does_not_hold_back_a_crisis_reply(trail) -> None:
    """The reply goes out first. The row is written after it, and the request ends a second later at most."""
    trail.hang = True
    orch = await _orch()
    sid = (await orch.start_session(UID, uuid4(), {})).session_id
    app = _app(orch)

    async def watched(scope, receive, send):
        async def watched_send(message):
            if message["type"] == "http.response.body" and not message.get("more_body"):
                trail.order.append("reply")
            await send(message)

        await app(scope, receive, watched_send)

    began = time.perf_counter()
    response = await _call(None, "POST", f"/sessions/{sid}/message", _message(sid, text=CRITICAL_MESSAGE), app=watched)
    assert time.perf_counter() - began < 2
    assert response.status_code == 200 and trail.order == ["reply", "row"]
    assert all(resource["contact"] in response.json()["response_text"] for resource in crisis_resources())


async def test_mvp_091_a_hanging_trail_does_not_lose_the_help_of_a_failed_crisis_turn(trail) -> None:
    trail.hang = True
    orch, foreign = await _orch(), SessionState(user_id=OTHER)
    orch._session_manager.put_session(foreign)
    sid = foreign.session_id
    began = time.perf_counter()
    response = await _call(orch, "POST", f"/sessions/{sid}/message", _message(sid, text=CRITICAL_MESSAGE))
    assert time.perf_counter() - began < 2
    assert response.status_code == 403 and response.json()["detail"]["resources"] == crisis_resources()


async def test_mvp_207_a_crisis_turn_over_http_logs_no_text_category_or_user_with_the_level(trail) -> None:
    orch = await _orch()
    with structlog.testing.capture_logs() as logs:
        sid = (await _call(orch, "POST", "/sessions/start", _start())).json()["session_id"]
        response = await _call(orch, "POST", f"/sessions/{sid}/message", _message(sid, text=CRITICAL_MESSAGE))
        await _call(orch, "POST", f"/sessions/{sid}/end", _end(sid))
    entries = {entry["event"]: entry for entry in logs}
    _assert_phi_free(logs)
    assert "user_id" not in entries["message_received"]
    assert entries["safety_alerts_triggered"]["alert_count"] == len(response.json()["safety_alerts"]) >= 1
