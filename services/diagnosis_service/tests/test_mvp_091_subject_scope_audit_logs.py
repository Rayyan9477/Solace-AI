"""MVP-120/141/091 (supporting): diagnosis routes authorize the subject, audit PHI access and log nothing clinical.

Synthetic data only. The crisis message is one of the shared phrase set and is never written here."""
from __future__ import annotations

import ast
import asyncio
import functools
import json
import time
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
import structlog

from services.diagnosis_service.src import api as diagnosis_api
from services.diagnosis_service.src import events
from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.evidence import EvidenceEvaluator
from services.diagnosis_service.src.domain.models import AssessmentResult, SessionState
from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.main import create_application
from services.diagnosis_service.src.schemas import DiagnosisPhase, DifferentialDTO, HypothesisDTO
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import ShowingCalibrator
from services.diagnosis_service.tests.test_mvp_029_erasure_marker import _knows_nothing_of, _workers
from solace_clinical import CATEGORIES
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_common.request_context import get_current_user_id, set_current_user_id
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, authorize_subject, get_current_user

UID = UUID("00000000-0000-4000-a000-000000000001")
OTHER = UUID("00000000-0000-4000-a000-0000000000aa")
CLINICIAN = UUID("00000000-0000-4000-a000-0000000000cc")
CRISIS_TEXT = next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)
LOW = "I feel depressed and sad, I have no energy and I lost interest in everything"
SECRET = "secret detail"
HYPOTHESIS = "Synthetic Disorder"
BASE = "/api/v1/diagnosis"
SRC = Path(diagnosis_api.__file__).parent

FORBIDDEN_TEXT = (CRISIS_TEXT, LOW, SECRET, HYPOTHESIS, "Depress", "depress", *sorted(CATEGORIES))
CLINICAL_KEYS = {"safety_flags", "categories", "risk_type", "primary", "diagnosis", "hypothesis"}
# Attributes that say how a person is, or what they told: none of them stands next to the person's id.
STATE_KEYS = {"level", "phase", "severity", "crisis", "symptom_count", "limit", "session_type", "flag_count"}


# ---- The callers and the routes ----


class _Assignments:
    """The two facts of D-21. ``fails`` raises for both; ``asked`` counts the lookups."""

    def __init__(self, *, assigned: bool = False, acknowledged: bool = False, fails: bool = False) -> None:
        self._assigned, self._acknowledged, self._fails, self.asked = assigned, acknowledged, fails, 0

    async def _answer(self, value: bool) -> bool:
        self.asked += 1
        if self._fails:
            raise ConnectionError(SECRET)
        return value

    async def is_assigned(self, clinician_id, subject_user_id) -> bool:
        return await self._answer(self._assigned)

    async def acknowledged_recent_episode(self, clinician_id, subject_user_id, *, within_hours=72) -> bool:
        return await self._answer(self._acknowledged)


@pytest.fixture
def assignments(monkeypatch):
    """Sets what the lookup of the routes answers; nobody is assigned to anybody at first."""
    def use(**facts) -> _Assignments:
        checker = _Assignments(**facts)
        monkeypatch.setattr(diagnosis_api, "authorize_subject", functools.partial(authorize_subject, checker=checker),
                            raising=False)
        return checker

    use()
    return use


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


@pytest.fixture(autouse=True)
def trail(monkeypatch) -> _Trail:
    trail = _Trail()
    monkeypatch.setattr(diagnosis_api, "audit", trail, raising=False)
    return trail


def _user(user_id: UUID = UID, *roles: str, **fields) -> AuthenticatedUser:
    """Staff signed in with a second factor (D-08) unless ``mfa`` says otherwise; a caller without ``roles`` did not."""
    return AuthenticatedUser(user_id=str(user_id), roles=list(roles) or ["user"],
                             **{"token_type": TokenType.ACCESS, "mfa": bool(roles), **fields})


async def _service(**parts) -> DiagnosisService:
    parts.setdefault("repository", InMemoryDiagnosisRepository())  # without a store no erasure succeeds
    svc = DiagnosisService(symptom_extractor=SymptomExtractor(SymptomExtractorSettings()),
                           differential_generator=DifferentialGenerator(DifferentialSettings()), **parts)
    await svc.initialize()
    return svc


def _hypothesis() -> HypothesisDTO:
    return HypothesisDTO(hypothesis_id=uuid4(), name=HYPOTHESIS, confidence=0.5)


async def _session(svc: DiagnosisService, owner: UUID = UID) -> SessionState:
    """A session of ``owner`` that has a hypothesis to challenge."""
    session = svc._active_sessions[(await svc.start_session(owner, "assessment", {}, None)).session_id]
    session.differential = DifferentialDTO(primary=_hypothesis())
    return session


def _app(svc, principal: AuthenticatedUser):
    app = create_application()
    if svc is not None:
        app.state.diagnosis_service = svc

    async def current_user() -> AuthenticatedUser:
        set_current_user_id(principal.user_id)  # as the real dependency does
        return principal

    app.dependency_overrides[get_current_user] = current_user
    return app


async def _send(app, method: str, path: str, **request) -> httpx.Response:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, BASE + path, **request)


READ, WRITE, DELETE = AuditEventType.PHI_READ, AuditEventType.PHI_WRITE, AuditEventType.PHI_DELETE
# route: event type, method, path, status, resource type, the fields of the body besides the ids
ROUTES = {
    "assess": (WRITE, "POST", "/assess", 200, "diagnosis_session", {"message": LOW}),
    "extract": (WRITE, "POST", "/extract-symptoms", 200, "diagnosis_session", {"message": LOW}),
    "differential": (WRITE, "POST", "/differential", 200, "diagnosis_session", {"symptoms": []}),
    "start": (WRITE, "POST", "/session/start", 201, "diagnosis_session", {"session_type": SECRET}),
    "end": (WRITE, "POST", "/session/end", 200, "diagnosis_session", {}),
    "history": (READ, "POST", "/history", 200, "diagnosis_records", {}),
    "state": (READ, "GET", "/session/{session_id}/state", 200, "diagnosis_session", None),
    "challenge": (WRITE, "POST", "/challenge/{session_id}", 200, "diagnosis_session", None),
    "delete": (DELETE, "DELETE", "/user/{user_id}", 204, "diagnosis_records", None),
}
NO_PHI = {("GET", "/status")}
UNCHECKED_ROUTES = ["extract", "differential"]         # they never open the session that the body names
WITHOUT_SESSION = {"start", "history", "delete", *UNCHECKED_ROUTES}  # their row cannot take one from the request
BODY_ROUTES = [route for route, spec in ROUTES.items() if spec[5] is not None]
SESSION_ROUTES = ["state", "challenge"]                # the owner is known only after a lookup
CARE_ROUTES = [*BODY_ROUTES, *SESSION_ROUTES]          # a clinician may use them for a patient
METHOD_OF = {"assess": "assess", "extract": "extract_symptoms", "differential": "generate_differential",
             "start": "start_session", "end": "end_session", "history": "get_history",
             "challenge": "challenge_hypothesis"}
SUBJECT_FORBIDDEN, MISMATCH = "SUBJECT_FORBIDDEN", "USER_ID_MISMATCH"
each_route = pytest.mark.parametrize("route", list(ROUTES))
each_care_route = pytest.mark.parametrize("route", CARE_ROUTES)


async def _ask(svc, route: str, principal: AuthenticatedUser, session: SessionState | None = None, *,
               subject: UUID | None = None, app=None, **fields) -> httpx.Response:
    """Ask ``route`` for the data of ``subject`` (the owner of ``session``) as ``principal``."""
    _event, method, path, _status, _type, body = ROUTES[route]
    subject, sid = subject or session.user_id, session.session_id if session else uuid4()
    path = path.replace("{session_id}", str(sid)).replace("{user_id}", str(subject))
    request = {} if body is None else {"json": {"user_id": str(subject), "session_id": str(sid), **body, **fields}}
    if route == "challenge":
        target = session.differential.primary.hypothesis_id if session else uuid4()
        request["params"] = {"hypothesis_id": str(target)}
    return await _send(app or _app(svc, principal), method, path, **request)


def _row(route: str, status_code: int, outcome: AuditOutcome, *, subject, session=None, actor=UID) -> tuple:
    event, method, path, _status, resource_type, _body = ROUTES[route]
    return event, {
        "actor_id": str(actor), "actor_type": "user", "action": f"{method} {BASE}{path}", "outcome": outcome,
        "resource_type": resource_type, "resource_id": session and str(session),
        "subject_user_id": subject and str(subject),
        "details": {"method": method, "route": BASE + path, "status_code": status_code},
    }


def _trace(svc: DiagnosisService) -> tuple:
    """What a refused request may not change."""
    return dict(svc.stats), {sid: session.snapshot() for sid, session in svc._active_sessions.items()}


# ---- 1. who may reach whom (D-21) ----


@each_care_route
@pytest.mark.parametrize("role", ["clinician", "admin", "therapist", "user"])
async def test_mvp_120_unassigned_clinician_is_denied(assignments, route, role) -> None:
    """Nobody else gets in either, and only for a clinician is there anything to look up."""
    checker, svc = assignments(), await _service()
    session = await _session(svc)
    before = _trace(svc)
    response = await _ask(svc, route, _user(OTHER, role), session)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == (MISMATCH if route in SESSION_ROUTES else SUBJECT_FORBIDDEN)
    assert _trace(svc) == before and HYPOTHESIS not in response.text
    assert checker.asked == (2 if role == "clinician" else 0)


@each_care_route
@pytest.mark.parametrize("fact", ["assigned", "acknowledged"])
async def test_mvp_120_the_clinician_of_a_patient_reaches_their_data_as_the_patient(assignments, route, fact) -> None:
    assignments(**{fact: True})
    svc = await _service()
    session, seen = await _session(svc), []
    if route != "state":  # its one read comes before the check, and touches no table under row level security
        call = getattr(svc, METHOD_OF[route])

        async def watched(*args, **kwargs):
            seen.append(get_current_user_id())
            return await call(*args, **kwargs)

        setattr(svc, METHOD_OF[route], watched)
    response = await _ask(svc, route, _user(OTHER, "clinician"), session)
    assert response.status_code == ROUTES[route][3], response.text
    assert route == "state" or seen == [str(UID)]
    if route in ("state", "challenge"):
        assert response.json()["session_id"] == str(session.session_id)
    if route == "challenge":
        assert response.json()["challenges"]


@each_care_route
async def test_mvp_344_the_clinician_of_a_patient_needs_mfa(assignments, trail, route) -> None:
    checker, svc = assignments(assigned=True, acknowledged=True), await _service()
    session = await _session(svc)
    before = _trace(svc)
    response = await _ask(svc, route, _user(OTHER, "clinician", mfa=False), session)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == (MISMATCH if route in SESSION_ROUTES else SUBJECT_FORBIDDEN)
    assert _trace(svc) == before and HYPOTHESIS not in response.text and checker.asked == 0
    [(_event, row)] = trail.rows
    assert (row["outcome"], row["subject_user_id"]) == (AuditOutcome.DENIED, str(UID))


@each_care_route
async def test_mvp_120_a_lookup_that_fails_lets_nobody_in(assignments, trail, route) -> None:
    assignments(fails=True)
    svc = await _service()
    session = await _session(svc)
    before = _trace(svc)
    response = await _ask(svc, route, _user(OTHER, "clinician"), session)
    assert response.status_code == 500 and SECRET not in response.text and HYPOTHESIS not in response.text
    assert _trace(svc) == before
    [(_event, row)] = trail.rows
    assert (row["outcome"], row["subject_user_id"]) == (AuditOutcome.FAILURE, str(UID)) and SECRET not in repr(row)


@each_care_route
async def test_mvp_120_no_lookup_delays_a_user_who_asks_for_themself(assignments, route) -> None:
    checker, svc = assignments(fails=True), await _service()
    assert (await _ask(svc, route, _user(), await _session(svc))).status_code == ROUTES[route][3]
    assert checker.asked == 0


@pytest.mark.parametrize("role", ["clinician", "admin", "user"])
async def test_mvp_141_only_the_user_deletes_their_data(assignments, trail, role) -> None:
    """An assignment is for care, not for a deletion; an admin erases an account through the user service."""
    checker, svc = assignments(assigned=True, acknowledged=True), await _service()
    session = await _session(svc)
    response = await _ask(svc, "delete", _user(OTHER, role), session)
    assert response.status_code == 403 and response.json()["detail"]["code"] == SUBJECT_FORBIDDEN
    assert session.session_id in svc._active_sessions and checker.asked == 0
    assert trail.rows == [_row("delete", 403, AuditOutcome.DENIED, subject=UID, actor=OTHER)]
    assert (await _ask(svc, "delete", _user(UID, role), session)).status_code == 204
    assert session.session_id not in svc._active_sessions


async def test_mvp_141_a_token_id_in_another_spelling_is_still_the_user(assignments) -> None:
    svc = await _service()
    session = await _session(svc)
    spelled = _user().model_copy(update={"user_id": str(UID).upper()})
    assert (await _ask(svc, "state", spelled, session)).status_code == 200
    assert (await _ask(svc, "delete", spelled, session)).status_code == 204


# ---- 2. the audit row of a PHI route ----


def test_mvp_091_the_cases_here_cover_every_route_of_the_service() -> None:
    routes = {(method, route.path) for route in diagnosis_api.router.routes for method in route.methods}
    assert routes == {(spec[1], spec[2]) for spec in ROUTES.values()} | NO_PHI


@each_route
async def test_mvp_091_phi_routes_write_audit_rows(assignments, trail, route) -> None:
    svc = await _service()
    session = await _session(svc)
    response = await _ask(svc, route, _user(), session)
    assert response.status_code == ROUTES[route][3], response.text
    named = None if route in WITHOUT_SESSION else session.session_id
    if route == "start":
        named = response.json()["session_id"]
    assert trail.rows == [_row(route, response.status_code, AuditOutcome.SUCCESS, subject=UID, session=named)]
    details = trail.rows[0][1]["details"]
    assert audit_runtime.sanitize_details(details) == details  # the writer keeps all of them


@each_care_route
async def test_mvp_091_a_clinicians_access_names_both(assignments, trail, route) -> None:
    assignments(assigned=True)
    svc = await _service()
    response = await _ask(svc, route, _user(OTHER, "clinician"), await _session(svc))
    [(event, row)] = trail.rows
    assert (event, row["outcome"]) == (ROUTES[route][0], AuditOutcome.SUCCESS) and response.is_success
    assert (row["actor_id"], row["subject_user_id"]) == (str(OTHER), str(UID))


@each_care_route
async def test_mvp_091_a_refused_subject_writes_one_denied_row(assignments, trail, route) -> None:
    svc = await _service()
    session = await _session(svc)
    await _ask(svc, route, _user(OTHER, "clinician"), session)
    assert trail.rows == [_row(route, 403, AuditOutcome.DENIED, subject=UID, actor=OTHER,
                               session=None if route in WITHOUT_SESSION else session.session_id)]


@pytest.mark.parametrize("caller", [_user(), _user(CLINICIAN, "clinician")], ids=["user", "clinician"])
@pytest.mark.parametrize("route", ["assess", "end"])
@pytest.mark.parametrize("known", [True, False], ids=["foreign", "unknown"])
async def test_mvp_091_a_refused_session_is_not_recorded_as_the_users_own(
        assignments, trail, route, known, caller) -> None:
    """The caller may reach the user in the body, but the session is another person's or nobody's. The route does not
    learn whose."""
    assignments(assigned=True)
    svc = await _service()
    session = await _session(svc, OTHER)
    if not known:
        svc._active_sessions.clear()
    status_code = 403 if known else 404
    assert (await _ask(svc, route, caller, session, subject=UID)).status_code == status_code
    assert trail.rows == [_row(route, status_code, AuditOutcome.DENIED, subject=None, session=session.session_id,
                               actor=caller.user_id)]


@pytest.mark.parametrize("route", UNCHECKED_ROUTES)
@pytest.mark.parametrize("known", [True, False], ids=["foreign", "unknown"])
async def test_mvp_091_a_session_that_nobody_checked_is_not_in_the_row(assignments, trail, route, known) -> None:
    """The answer is about the user in the body. Any session id can stand next to it, also another person's."""
    svc = await _service()
    session = await _session(svc, OTHER)
    if not known:
        svc._active_sessions.clear()
    assert (await _ask(svc, route, _user(), session, subject=UID)).status_code == 200
    assert trail.rows == [_row(route, 200, AuditOutcome.SUCCESS, subject=UID)]


async def test_mvp_091_a_crisis_turn_that_could_not_read_its_session_does_not_name_it(assignments, trail) -> None:
    """Such a turn is answered all the same, and nobody knows whose the session is."""
    svc = await _service(session_store=_Fails())
    response = await _ask(svc, "assess", _user(), SessionState(user_id=OTHER), subject=UID, message=CRISIS_TEXT)
    assert response.status_code == 200 and "session_store_unavailable" in response.json()["degraded"]
    assert trail.rows == [_row("assess", 200, AuditOutcome.SUCCESS, subject=UID)]


@pytest.mark.parametrize("caller", [_user(), _user(CLINICIAN, "clinician")], ids=["user", "clinician"])
@pytest.mark.parametrize("owner", [UID, OTHER], ids=["own", "foreign"])
@pytest.mark.parametrize("route", ["assess", "end"])
async def test_mvp_091_a_failed_call_names_the_patient_and_no_unchecked_session(
        assignments, trail, route, owner, caller) -> None:
    """An access review of the patient finds the call. Whose the session is, the route has not learned."""
    assignments(assigned=True)
    response = await _ask(_Fails(), route, caller, SessionState(user_id=owner), subject=UID)
    assert response.status_code == 500
    assert trail.rows == [_row(route, 500, AuditOutcome.FAILURE, subject=UID, actor=caller.user_id)]


@pytest.mark.parametrize("route", ["assess", "end"])
@pytest.mark.parametrize("ending", ["fails", "is cancelled"])
async def test_mvp_091_a_call_that_ends_after_the_session_was_read_names_the_patient(
        assignments, trail, monkeypatch, route, ending) -> None:
    """The data of the patient was loaded and processed, so the row of their clinician says whose it was."""
    assignments(assigned=True)
    svc = await _service()
    session = await _session(svc)
    domain_call, processed = getattr(svc, METHOD_OF[route]), asyncio.Event()

    async def late(**kwargs):
        await domain_call(**kwargs)
        processed.set()
        if ending == "fails":
            raise RuntimeError(SECRET)
        await asyncio.sleep(30)

    monkeypatch.setattr(svc, METHOD_OF[route], late)
    call = asyncio.create_task(_ask(svc, route, _user(CLINICIAN, "clinician"), session))
    await processed.wait()
    if ending == "fails":
        assert (await call).status_code == 500
    else:
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
    [(_event, row)] = trail.rows
    assert (row["outcome"], row["actor_id"]) == (AuditOutcome.FAILURE, str(CLINICIAN))
    assert (row["subject_user_id"], row["resource_id"]) == (str(UID), None)


@pytest.mark.parametrize("route", ["assess", "end"])
async def test_mvp_091_a_failed_on_behalf_of_call_names_the_user_as_the_subject(assignments, trail, route) -> None:
    """The actor is the service, so without the subject a review of the user would not find the row."""
    principal = _user(token_type=TokenType.SERVICE, via_service="orchestrator-service")
    assert (await _ask(_Fails(), route, principal, SessionState(user_id=UID))).status_code == 500
    [(_event, row)] = trail.rows
    assert (row["actor_id"], row["subject_user_id"]) == ("orchestrator-service", str(UID))


@pytest.mark.parametrize("route", SESSION_ROUTES)
async def test_mvp_091_a_session_that_does_not_exist_names_no_owner(assignments, trail, route) -> None:
    session = SessionState(user_id=UID, differential=DifferentialDTO(primary=_hypothesis()))
    assert (await _ask(await _service(), route, _user(), session)).status_code == 404
    assert trail.rows == [_row(route, 404, AuditOutcome.DENIED, subject=None, session=session.session_id)]


class _Fails:
    """A service of which every call raises."""

    def __getattr__(self, name):
        async def call(*_args, **_kwargs):
            raise RuntimeError(SECRET)

        return call


@each_route
async def test_mvp_091_a_failed_call_writes_a_failure_row_without_the_error(assignments, trail, route) -> None:
    session = SessionState(user_id=UID, differential=DifferentialDTO(primary=_hypothesis()))
    assert (await _ask(_Fails(), route, _user(), session)).status_code == 500
    # A session in the path is what the request is about, and nobody knows whose it is. The others name a user.
    named = {"session": session.session_id, "subject": None} if route in SESSION_ROUTES else {"subject": UID}
    assert trail.rows == [_row(route, 500, AuditOutcome.FAILURE, **named)]


@pytest.mark.parametrize("route", BODY_ROUTES)
async def test_mvp_091_a_body_that_is_not_valid_writes_a_row_without_its_text(assignments, trail, route) -> None:
    response = await _send(_app(await _service(), _user()), "POST", ROUTES[route][2], json={"user_id": SECRET})
    assert response.status_code == 422
    assert trail.rows == [_row(route, 422, AuditOutcome.FAILURE, subject=None)]


async def test_mvp_091_a_path_that_is_no_id_never_reaches_the_row(assignments, trail) -> None:
    app = _app(await _service(), _user())
    assert (await _send(app, "GET", "/session/Synthetic-Sam/state")).status_code == 422
    assert (await _send(app, "DELETE", "/user/Synthetic-Sam")).status_code == 422
    assert trail.rows == [_row("state", 422, AuditOutcome.FAILURE, subject=None),
                          _row("delete", 422, AuditOutcome.FAILURE, subject=None)]


async def test_mvp_091_a_service_that_is_not_ready_still_leaves_a_row(assignments, trail) -> None:
    session = SessionState(user_id=UID)
    assert (await _ask(None, "state", _user(), session)).status_code == 503
    assert trail.rows == [_row("state", 503, AuditOutcome.FAILURE, subject=None, session=session.session_id)]


@pytest.mark.parametrize("route", ["assess", "end", "state"])
async def test_mvp_091_an_on_behalf_of_call_names_the_service_and_the_user(assignments, trail, route) -> None:
    principal = _user(token_type=TokenType.SERVICE, via_service="orchestrator-service")
    svc = await _service()
    for session in (await _session(svc), await _session(svc, OTHER), SessionState(user_id=UID)):
        await _ask(svc, route, principal, session, subject=UID)
    rows = [row for _event, row in trail.rows]
    assert {(row["actor_id"], row["actor_type"]) for row in rows} == {("orchestrator-service", "service")}
    assert {row["details"]["via_service"] for row in rows} == {"orchestrator-service"}
    assert [row["subject_user_id"] for row in rows] == [str(UID), str(OTHER) if route == "state" else None, None]
    # The user behind the service is named where the subject column does not name them.
    assert [row["details"].get("on_behalf_of") for row in rows] == [None, str(UID), str(UID)]


async def test_mvp_091_a_user_token_cannot_name_a_service_as_the_actor(assignments, trail) -> None:
    svc = await _service()
    await _ask(svc, "history", _user(metadata={"via_service": "orchestrator-service"}), subject=UID)
    assert trail.rows == [_row("history", 200, AuditOutcome.SUCCESS, subject=UID)]


@pytest.mark.parametrize("route", ["assess", "extract"])
async def test_mvp_091_a_hanging_trail_does_not_hold_back_a_crisis_reply(assignments, trail, route) -> None:
    """The reply goes out first. The row is written after it, and the request ends a second later at most."""
    trail.hang = True
    svc = await _service()
    session = await _session(svc)
    app = _app(svc, _user())

    async def watched(scope, receive, send):
        async def watched_send(message):
            if message["type"] == "http.response.body" and not message.get("more_body"):
                trail.order.append("reply")
            await send(message)

        await app(scope, receive, watched_send)

    began = time.perf_counter()
    response = await _ask(None, route, _user(), session, app=watched, message=CRISIS_TEXT)
    assert time.perf_counter() - began < 2
    assert response.status_code == 200 and response.json()["risk_level"] == "CRITICAL"
    assert trail.order == ["reply", "row"]


async def test_mvp_091_the_real_trail_stores_ids_and_codes_of_a_crisis_turn_only(assignments, monkeypatch) -> None:
    """Through the shared writer, up to the insert: every column takes what the route gives it."""
    stored: list[dict] = []

    async def append(_writer, record) -> int:
        stored.append(dict(record))
        return 1

    monkeypatch.setenv("AUDIT_HMAC_KEY", "synthetic-" + "a" * 32)
    monkeypatch.setattr(audit_runtime.AuditWriter, "_append", append)
    monkeypatch.setattr(diagnosis_api, "audit", audit_runtime.audit)
    svc = await _service()
    session = await _session(svc)
    try:
        await audit_runtime.configure_service_audit("diagnosis-service", object())
        await _ask(svc, "state", _user(), session)
        await _ask(svc, "assess", _user(), session, message=CRISIS_TEXT)
    finally:
        audit_runtime.reset_audit_runtime()
    assert [row["event_type"] for row in stored] == ["phi_read", "phi_write"]
    assert {(row["subject_user_id"], row["resource_id"], row["outcome"]) for row in stored} == {
        (str(UID), str(session.session_id), "success")}
    assert not any(text in str(stored) for text in FORBIDDEN_TEXT) and "REDACTED" not in str(stored)


# ---- 3. the logs ----


@pytest.fixture
def every_level():
    """An earlier test may have started a service, whose log settings drop the debug lines."""
    configured, config = structlog.is_configured(), structlog.get_config()
    structlog.reset_defaults()
    yield
    if configured:
        structlog.configure(**config)


def _assert_phi_free(logs: list[dict]) -> None:
    assert logs
    for entry in logs:
        blob = json.dumps(entry, default=str)
        assert not CLINICAL_KEYS & set(entry), entry["event"]
        assert not any(text in blob for text in FORBIDDEN_TEXT), entry["event"]
        if STATE_KEYS & set(entry):
            assert not {"user_id", "authenticated_user"} & set(entry), entry["event"]


async def test_mvp_091_no_clinical_attributes_in_logs(assignments, every_level) -> None:
    """Every route once, with an ordinary turn that finds a hypothesis and a crisis turn."""
    svc = await _service(calibrator=ShowingCalibrator())
    with structlog.testing.capture_logs() as logs:
        session = await _session(svc)
        for route in CARE_ROUTES:
            if route != "end":
                assert (await _ask(svc, route, _user(), session)).is_success
        await _ask(svc, "assess", _user(), session, message=CRISIS_TEXT)
        await _ask(svc, "assess", _user(), SessionState(user_id=UID), message=CRISIS_TEXT)
        for route in ("end", "delete"):
            assert (await _ask(svc, route, _user(), session)).is_success
    assert {"assessment_requested", "symptom_extraction_requested", "differential_requested", "session_start_requested",
            "history_requested", "session_started", "session_ended", "hypothesis_challenged", "user_data_deleted",
            "diagnosis_crisis_detected"} <= {entry["event"] for entry in logs}
    _assert_phi_free(logs)


async def test_mvp_091_a_crisis_without_its_session_is_logged_as_a_count(every_level) -> None:
    svc, flags = await _service(), sorted(CATEGORIES)[:2]
    with structlog.testing.capture_logs() as logs:
        svc._keep_unread_crisis(uuid4(), UID, flags)
        await svc._update_session(uuid4(), AssessmentResult(phase=DiagnosisPhase.CRISIS, safety_flags=flags),
                                  user_id=UID)
    kept, dropped = logs
    assert (kept["event"], kept["flag_count"]) == ("diagnosis_crisis_kept_until_session_is_read", 2)
    assert (dropped["event"], dropped["dropped_safety_flags"], dropped["log_level"]) == (
        "diagnosis_update_unknown_session", 2, "error")
    _assert_phi_free(logs)


async def test_mvp_091_a_hypothesis_is_logged_by_its_id(every_level) -> None:
    svc, hypothesis = await _service(), _hypothesis()
    with structlog.testing.capture_logs() as logs:
        await svc._advocate.challenge_hypothesis(hypothesis, [], {})
        await EvidenceEvaluator().evaluate(hypothesis, [], {})
    named = {entry["event"]: entry["hypothesis_id"] for entry in logs if "hypothesis_id" in entry}
    assert named == dict.fromkeys(["hypothesis_challenged", "evidence_evaluated"], str(hypothesis.hypothesis_id))
    _assert_phi_free(logs)


async def test_mvp_091_a_failed_event_handler_is_logged_by_type(every_level) -> None:
    async def broken(_event) -> None:
        raise ValueError(SECRET)

    dispatcher = events.EventDispatcher()
    dispatcher.subscribe_all(broken)
    with structlog.testing.capture_logs() as logs:
        await dispatcher.dispatch(events.EventFactory.safety_flag_raised(UID, uuid4(), "CRITICAL", (), 1, uuid4()))
    [entry] = [entry for entry in logs if entry["event"] == "handler_error"]
    assert entry["error_type"] == "ValueError"
    _assert_phi_free(logs)


def _log_calls() -> list[tuple[str, int, set[str]]]:
    """File, line and keywords of every log call of the service."""
    return [(path.name, node.lineno, {word.arg for word in node.keywords})
            for path in sorted(SRC.rglob("*.py")) for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call) and (
                (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                 and node.func.value.id == "logger") or (isinstance(node.func, ast.Name) and node.func.id == "log"))]


def test_mvp_091_no_log_call_of_the_service_takes_a_clinical_or_free_text_field() -> None:
    calls = _log_calls()
    assert len(calls) > 60
    refused = CLINICAL_KEYS | {"message", "error", "exc_info", "session_type"}
    bad = [call for call in calls if refused & call[2] or ("user_id" in call[2] and STATE_KEYS & call[2])]
    assert not bad


# ---- 5. the join with the erasure (WS-16.13): over the routes, on a worker that the erasure did not reach ----


async def _call(svc, route: str, principal: AuthenticatedUser, session_id: UUID) -> httpx.Response:
    """Ask for a session by its id alone; the body names the caller."""
    _event, method, path, _status, _type, body = ROUTES[route]
    request = {} if body is None else {"json": {"user_id": principal.user_id, "session_id": str(session_id), **body}}
    if route == "challenge":
        request["params"] = {"hypothesis_id": str(uuid4())}
    return await _send(_app(svc, principal), method, path.replace("{session_id}", str(session_id)), **request)


@pytest.mark.parametrize("which", ["foreign", "unknown"])
@pytest.mark.parametrize("route", ["assess", "end", *SESSION_ROUTES])
async def test_mvp_121_an_erased_caller_has_no_session_and_the_worker_forgets_them(assignments, trail, route, which) -> None:
    """A 403 would tell an erased user that somebody else's session exists (WS-16.13)."""
    here, there, _repo, _publisher, uid, _sid = await _workers()
    foreign = (await here.start_session(OTHER, "assessment", {}, None)).session_id
    await there.delete_user_data(uid)
    assert not _knows_nothing_of(here, uid)
    trail.rows.clear()
    reply = await _call(here, route, _user(uid), foreign if which == "foreign" else uuid4())
    assert (reply.status_code, reply.json()["error"]["code"] if "error" in reply.json() else reply.json()["detail"]["code"]) == (
        404, "SESSION_NOT_FOUND")
    assert _knows_nothing_of(here, uid)
    if route in SESSION_ROUTES:
        [(_, row)] = trail.rows
        assert row["subject_user_id"] is None and str(OTHER) not in str(row)


@pytest.mark.parametrize("erased_by", ["this worker", "another worker"])
@pytest.mark.parametrize("route", SESSION_ROUTES)
async def test_mvp_121_a_patient_erased_during_the_lookup_of_the_assignment_is_not_shown(
        monkeypatch, trail, route, erased_by) -> None:
    here, there, _repo, _publisher, uid, sid = await _workers()

    class _Erases(_Assignments):
        async def is_assigned(self, clinician_id, subject_user_id) -> bool:
            await (here if erased_by == "this worker" else there).delete_user_data(uid)
            return True

    monkeypatch.setattr(diagnosis_api, "authorize_subject", functools.partial(authorize_subject, checker=_Erases()))
    trail.rows.clear()
    reply = await _call(here, route, _user(CLINICIAN, "clinician"), sid)
    assert reply.status_code == 404 and "phase" not in reply.text
    [(_, row)] = trail.rows
    assert row["outcome"] is not AuditOutcome.SUCCESS and row["subject_user_id"] is None


@pytest.mark.parametrize("answer", ["raises", "hangs"])
@pytest.mark.parametrize("route", [*SESSION_ROUTES, "history"])
async def test_mvp_121_a_patient_is_not_shown_to_others_while_nobody_can_say_whether_they_were_erased(
        monkeypatch, trail, route, answer) -> None:
    """The store goes down during the lookup of the assignment (JOINFIX-2). The patient still reads their own session."""
    here, _there, _repo, _publisher, uid, sid = await _workers()

    async def _silent(_user_id):
        if answer == "hangs":
            await asyncio.sleep(30)
        raise ConnectionError(SECRET)

    class _StoreGoes(_Assignments):
        async def is_assigned(self, clinician_id, subject_user_id) -> bool:
            here._session_store.get_erasure = _silent
            return True

    monkeypatch.setattr(diagnosis_api, "authorize_subject", functools.partial(authorize_subject, checker=_StoreGoes()))
    trail.rows.clear()
    began = time.monotonic()
    if route == "history":  # its body names the patient
        reply = await _ask(here, route, _user(CLINICIAN, "clinician"), subject=uid)
    else:
        reply = await _call(here, route, _user(CLINICIAN, "clinician"), sid)
    assert reply.status_code == 503 and "phase" not in reply.text and SECRET not in reply.text
    assert time.monotonic() - began < 10
    [(_, row)] = trail.rows
    assert row["outcome"] is not AuditOutcome.SUCCESS
    if route == "state":
        assert (await _call(here, route, _user(uid), sid)).status_code == 200
    if route == "history":
        assert (await _ask(here, route, _user(uid), subject=uid)).status_code == 200


@pytest.mark.parametrize("which,status", [("foreign", 403), ("unknown", 404)])
@pytest.mark.parametrize("route", SESSION_ROUTES)
async def test_mvp_121_a_caller_whose_id_is_no_uuid_is_refused_like_any_other(assignments, route, which, status) -> None:
    svc = await _service()
    foreign = (await _session(svc, OTHER)).session_id
    caller = AuthenticatedUser(user_id="orchestrator-service", roles=["user"], token_type=TokenType.ACCESS)
    assert (await _call(svc, route, caller, foreign if which == "foreign" else uuid4())).status_code == status


@pytest.mark.parametrize("spelling", [lambda uid: str(uid).upper(), lambda uid: f"urn:uuid:{uid}"], ids=["upper", "urn"])
@pytest.mark.parametrize("route", SESSION_ROUTES)
async def test_mvp_121_an_erased_caller_is_known_in_every_spelling_of_the_id(assignments, route, spelling) -> None:
    here, there, _repo, _publisher, uid, _sid = await _workers()
    foreign = (await here.start_session(OTHER, "assessment", {}, None)).session_id
    await there.delete_user_data(uid)
    caller = AuthenticatedUser(user_id=spelling(uid), roles=["user"], token_type=TokenType.ACCESS)
    assert (await _call(here, route, caller, foreign)).status_code == 404 and _knows_nothing_of(here, uid)


async def test_mvp_121_a_living_user_who_reads_their_own_state_waits_for_no_second_look_at_the_marker(assignments) -> None:
    here, _there, _repo, _publisher, uid, sid = await _workers()
    asked, look = [], here._session_store.get_erasure

    async def counted(user_id):
        asked.append(user_id)
        return await look(user_id)

    here._session_store.get_erasure = counted
    assert (await _call(here, "state", _user(uid), sid)).status_code == 200
    assert len(asked) <= 1
