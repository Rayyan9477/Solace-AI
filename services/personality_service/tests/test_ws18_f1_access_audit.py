"""WS-18.F1: every route that touches a person's personality data writes exactly one access audit row."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import solace_security.audit_runtime as ar
from services.personality_service.src.api import router
from services.personality_service.src.domain.errors import (
    ProfileErasedError,
    ProfilePersistenceError,
)
from services.personality_service.src.domain.service import PersonalityOrchestrator
from services.personality_service.src.schemas import (
    AdaptResponseResponse,
    DetectPersonalityResponse,
    GetStyleResponse,
    OceanScoresDTO,
    ProfileSummaryDTO,
    StyleParametersDTO,
)
from solace_infrastructure.gdpr import ErasureIncomplete, ErasureReport
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)

PREFIX = "/api/v1/personality"
CALLER = "99999999-2222-4333-8444-555555555555"
PATIENT = "11111111-2222-4333-8444-555555555555"
OTHER = "22222222-2222-4333-8444-555555555555"
LETTERS = "abcdefab-2222-4333-8444-5555555abcde"
SERVICE = "orchestrator-service"
MARKER = "zzsyntheticmarker"
TEXT = f"I keep a careful plan for every week and I like to talk about new ideas {MARKER}"
TRAIT_VALUE = 0.8125
SCORES = {name: TRAIT_VALUE for name in
          ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")}


def _body(path: str, user_id: str) -> dict | None:
    return {
        "/detect": {"user_id": user_id, "text": TEXT},
        "/style": {"user_id": user_id},
        "/adapt": {"user_id": user_id, "base_response": TEXT},
        "/profile/update": {"user_id": user_id, "ocean_scores": SCORES},
    }.get(path)


# (method, route template below the prefix): kind of caller, event type, orchestrator method, success status.
AUDITED = {
    ("POST", "/detect"): ("service", AuditEventType.PHI_WRITE, "detect_personality", 200),
    ("POST", "/style"): ("service", AuditEventType.PHI_WRITE, "get_style", 200),
    ("POST", "/adapt"): ("service", AuditEventType.PHI_WRITE, "adapt_response", 200),
    ("GET", "/profile/{user_id}"): ("user", AuditEventType.PHI_READ, "get_profile", 200),
    ("POST", "/profile/update"): ("service", AuditEventType.PHI_WRITE, "get_profile", 200),
    ("DELETE", "/user/{user_id}"): ("user", AuditEventType.PHI_DELETE, "delete_user_data", 204),
}
NO_PERSONAL_DATA = {
    ("GET", "/status"): "operational counts of the service, no user",
    ("GET", "/traits"): "the fixed list of trait names",
    ("GET", "/styles"): "the fixed list of style names",
}
SERVICE_ROUTES = [route for route, spec in AUDITED.items() if spec[0] == "service"]
BODY_ROUTES = SERVICE_ROUTES  # each of them takes the person from its body
PATH_ROUTES = [route for route in AUDITED if "{user_id}" in route[1]]
# Every text that FastAPI takes for the same id.
SPELLINGS = [LETTERS, LETTERS.upper(), LETTERS.replace("-", ""), f"urn:uuid:{LETTERS}", f"{{{LETTERS}}}"]


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list:
    calls: list = []

    async def fake_audit(event_type, **kwargs):
        calls.append((event_type, kwargs))

    monkeypatch.setattr(ar, "audit", fake_audit)
    return calls


def _orchestrator() -> MagicMock:
    orchestrator = MagicMock(spec=PersonalityOrchestrator)
    scores = OceanScoresDTO(**SCORES)
    style = StyleParametersDTO()
    orchestrator.detect_personality = AsyncMock(return_value=DetectPersonalityResponse(
        user_id=PATIENT, ocean_scores=scores, assessment_source="ensemble", confidence=0.7,
        evidence=[MARKER], processing_time_ms=1.0))
    orchestrator.get_style = AsyncMock(return_value=GetStyleResponse(
        user_id=PATIENT, style_parameters=style, recommendations=[MARKER], profile_confidence=0.5))
    orchestrator.adapt_response = AsyncMock(return_value=AdaptResponseResponse(
        user_id=PATIENT, adapted_content=TEXT, applied_style=style, adaptation_confidence=0.5))
    orchestrator.get_profile = AsyncMock(return_value=ProfileSummaryDTO(
        user_id=PATIENT, ocean_scores=scores, style_parameters=style, dominant_traits=[], assessment_count=1,
        stability_score=0.5, last_updated=datetime.now(UTC), version=1))
    orchestrator.update_profile_from_scores = AsyncMock(return_value=orchestrator.get_profile.return_value)
    orchestrator.delete_user_data = AsyncMock(return_value=None)
    orchestrator.get_status = AsyncMock(return_value={"status": "ok"})
    return orchestrator


def _user(user_id: str = PATIENT, **fields) -> AuthenticatedUser:
    fields.setdefault("token_type", TokenType.ACCESS)
    fields.setdefault("roles", ["user"])
    return AuthenticatedUser(user_id=user_id, **fields)


def _service(on_behalf_of: str | None = None) -> AuthenticatedService:
    return AuthenticatedService(
        service_name=SERVICE, on_behalf_of=on_behalf_of,
        permissions=["service:read:personality", "service:write:personality"])


def _app(orchestrator=None, *, user: AuthenticatedUser | None = None,
         service: AuthenticatedService | None = None) -> FastAPI:
    app = FastAPI()
    app.include_router(router, prefix=PREFIX)
    app.state.personality_orchestrator = orchestrator or _orchestrator()
    app.dependency_overrides[get_current_user] = lambda: user or _user()
    app.dependency_overrides[get_current_service] = lambda: service or _service()
    return app


def _call(app: FastAPI, route: tuple[str, str], subject: str = PATIENT, **kwargs):
    method, path = route
    kwargs.setdefault("json", _body(path, subject))
    if kwargs["json"] is None:
        del kwargs["json"]
    client = TestClient(app, raise_server_exceptions=False)
    return client.request(method, PREFIX + path.replace("{user_id}", subject), **kwargs)


def _assert_row(recorded: list, route: tuple[str, str], *, actor: tuple[str, str], subject: str | None,
                outcome: AuditOutcome, status_code: int) -> dict:
    method, path = route
    [(event_type, row)] = recorded
    template = PREFIX + path
    assert event_type == AUDITED[route][1]
    assert (row["actor_type"], row["actor_id"]) == actor
    assert row["subject_user_id"] == subject
    assert (row["outcome"], row["resource_type"]) == (outcome, "personality")
    assert row["action"] == f"{method} {template}"
    assert (row["details"]["method"], row["details"]["route"], row["details"]["status_code"]) == (
        method, template, status_code)
    assert set(row["details"]) <= {"method", "route", "status_code", "via_service", "on_behalf_of"}
    assert ar.sanitize_details(row["details"]) == row["details"]
    assert MARKER not in repr(row) and str(TRAIT_VALUE) not in repr(row)
    return row


def _actor(route: tuple[str, str]) -> tuple[str, str]:
    return ("service", SERVICE) if AUDITED[route][0] == "service" else ("user", PATIENT)


def _stored_subject(recorded: list) -> tuple[str | None, str | None]:
    """The subject column and the reason code that the real writer stores for the one recorded row."""
    [(event_type, row)] = recorded
    writer = ar.AuditWriter("personality-service", MagicMock(), ar.AuditKeyring.from_keys("synthetic-key-" + "a" * 32))
    stored = writer._prepare(event_type, **row)
    return stored["subject_user_id"], json.loads(stored["details"]).get("reason_code")


def test_every_route_is_audited_or_listed_as_holding_no_personal_data(recorded: list) -> None:
    """A new route fails here until it is put in one of the two lists."""
    routes = {(method, route.path) for route in router.routes for method in route.methods}
    assert routes == set(AUDITED) | set(NO_PERSONAL_DATA)
    for route in NO_PERSONAL_DATA:
        assert _call(_app(), route).status_code == 200
    assert recorded == []


@pytest.mark.parametrize("route", AUDITED)
def test_an_allowed_request_writes_one_row(recorded: list, route) -> None:
    response = _call(_app(), route)
    assert response.status_code == AUDITED[route][3]
    row = _assert_row(recorded, route, actor=_actor(route), subject=PATIENT,
                      outcome=AuditOutcome.SUCCESS, status_code=AUDITED[route][3])
    assert "via_service" not in row["details"] and "on_behalf_of" not in row["details"]


@pytest.mark.parametrize("route", PATH_ROUTES)
def test_a_refusal_names_the_person_asked_for_not_the_caller(recorded: list, route) -> None:
    orchestrator = _orchestrator()
    assert _call(_app(orchestrator, user=_user(CALLER)), route).status_code == 403
    _assert_row(recorded, route, actor=("user", CALLER), subject=PATIENT,
                outcome=AuditOutcome.DENIED, status_code=403)
    assert not getattr(orchestrator, AUDITED[route][2]).called


@pytest.mark.parametrize("spelling", SPELLINGS)
@pytest.mark.parametrize("route", [*PATH_ROUTES, *BODY_ROUTES])
def test_the_spelling_of_an_id_does_not_take_the_person_out_of_the_row(recorded: list, route, spelling) -> None:
    status_code = AUDITED[route][3]
    assert _call(_app(user=_user(LETTERS)), route, spelling).status_code == status_code
    _assert_row(recorded, route, actor=("service", SERVICE) if route in SERVICE_ROUTES else ("user", LETTERS),
                subject=LETTERS, outcome=AuditOutcome.SUCCESS, status_code=status_code)
    assert _stored_subject(recorded) == (LETTERS, None)


@pytest.mark.parametrize("spelling", SPELLINGS)
@pytest.mark.parametrize("route", PATH_ROUTES)
def test_the_spelling_of_an_id_does_not_take_the_person_out_of_a_refusal(recorded: list, route, spelling) -> None:
    assert _call(_app(user=_user(CALLER)), route, spelling).status_code == 403
    _assert_row(recorded, route, actor=("user", CALLER), subject=LETTERS,
                outcome=AuditOutcome.DENIED, status_code=403)
    assert _stored_subject(recorded) == (LETTERS, None)


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_an_admin_deletion_names_the_target_in_every_spelling(recorded: list, spelling) -> None:
    route, orchestrator = ("DELETE", "/user/{user_id}"), _orchestrator()
    assert _call(_app(orchestrator, user=_user(CALLER, roles=["admin"], mfa=True)), route, spelling).status_code == 204
    [target] = orchestrator.delete_user_data.await_args.args
    _assert_row(recorded, route, actor=("user", CALLER), subject=str(target),
                outcome=AuditOutcome.SUCCESS, status_code=204)
    assert _stored_subject(recorded) == (LETTERS, None)


@pytest.mark.parametrize("not_an_id", [MARKER, f"{{{LETTERS}", f"uuid:{LETTERS}", LETTERS[:-2] + "_1"])
@pytest.mark.parametrize("route", PATH_ROUTES)
def test_a_path_that_is_not_an_id_names_nobody(recorded: list, route, not_an_id) -> None:
    """``UUID()`` reads a person into the last three, whom the route refuses to read."""
    assert _call(_app(), route, not_an_id).status_code == 422
    assert recorded[0][1]["details"]["status_code"] == 422
    assert _stored_subject(recorded) == (None, "subject_not_a_uuid")


@pytest.mark.parametrize("route", BODY_ROUTES)
def test_an_invalid_body_is_one_row_without_a_subject(recorded: list, route) -> None:
    response = _call(_app(), route, json={"user_id": MARKER, "text": TEXT})
    assert response.status_code == 422
    _assert_row(recorded, route, actor=_actor(route), subject=None,
                outcome=AuditOutcome.FAILURE, status_code=422)


@pytest.mark.parametrize("route", AUDITED)
def test_a_store_that_is_down_is_a_failure_row(recorded: list, route) -> None:
    orchestrator = _orchestrator()
    error, status_code = ProfilePersistenceError("synthetic"), 503
    if route[0] == "DELETE":  # a partial erasure: one store failed
        report = ErasureReport(user_id=PATIENT, deleted={"cache": 1}, failed={"profiles": MARKER})
        error, status_code = ErasureIncomplete(report), 500
    getattr(orchestrator, AUDITED[route][2]).side_effect = error
    assert _call(_app(orchestrator), route).status_code == status_code
    _assert_row(recorded, route, actor=_actor(route), subject=PATIENT,
                outcome=AuditOutcome.FAILURE, status_code=status_code)


@pytest.mark.parametrize("route", [("POST", "/detect"), ("POST", "/profile/update")])
def test_a_write_for_an_erased_user_is_a_failure_row(recorded: list, route) -> None:
    orchestrator = _orchestrator()
    getattr(orchestrator, AUDITED[route][2]).side_effect = ProfileErasedError("synthetic")
    assert _call(_app(orchestrator), route).status_code == 410
    _assert_row(recorded, route, actor=_actor(route), subject=PATIENT,
                outcome=AuditOutcome.FAILURE, status_code=410)


@pytest.mark.parametrize("route", SERVICE_ROUTES)
def test_a_service_acting_for_a_user_is_the_actor(recorded: list, route) -> None:
    assert _call(_app(service=_service(on_behalf_of=PATIENT)), route).status_code == 200
    row = _assert_row(recorded, route, actor=("service", SERVICE), subject=PATIENT,
                      outcome=AuditOutcome.SUCCESS, status_code=200)
    assert row["details"]["via_service"] == SERVICE
    assert "on_behalf_of" not in row["details"]


@pytest.mark.parametrize("spelling", SPELLINGS)
@pytest.mark.parametrize("route", SERVICE_ROUTES)
def test_a_refused_service_leaves_the_person_asked_for_and_the_user_it_acted_for(
    recorded: list, route, spelling
) -> None:
    orchestrator = _orchestrator()
    app = _app(orchestrator, service=_service(on_behalf_of=CALLER))
    assert _call(app, route, spelling).status_code == 403
    row = _assert_row(recorded, route, actor=("service", SERVICE), subject=LETTERS,
                      outcome=AuditOutcome.DENIED, status_code=403)
    assert (row["details"]["via_service"], row["details"]["on_behalf_of"]) == (SERVICE, CALLER)
    assert _stored_subject(recorded) == (LETTERS, None)
    assert orchestrator.mock_calls == []


@pytest.mark.parametrize("route", SERVICE_ROUTES)
def test_a_service_without_the_permission_is_one_denied_row(recorded: list, route) -> None:
    """The permission is checked before the body is looked at, so the row names the service and no person."""
    app = _app(service=AuthenticatedService(service_name=SERVICE))
    assert _call(app, route).status_code == 403
    _assert_row(recorded, route, actor=("service", SERVICE), subject=None,
                outcome=AuditOutcome.DENIED, status_code=403)


@pytest.mark.parametrize("route", PATH_ROUTES)
def test_a_service_acting_for_a_user_on_a_user_route_is_the_actor(recorded: list, route) -> None:
    principal = _user(token_type=TokenType.SERVICE, via_service=SERVICE)
    assert _call(_app(user=principal), route).status_code == AUDITED[route][3]
    row = _assert_row(recorded, route, actor=("service", SERVICE), subject=PATIENT,
                      outcome=AuditOutcome.SUCCESS, status_code=AUDITED[route][3])
    assert row["details"]["via_service"] == SERVICE


def test_an_admin_deletion_names_the_target(recorded: list) -> None:
    route = ("DELETE", "/user/{user_id}")
    assert _call(_app(user=_user(CALLER, roles=["admin"], mfa=True)), route).status_code == 204
    _assert_row(recorded, route, actor=("user", CALLER), subject=PATIENT,
                outcome=AuditOutcome.SUCCESS, status_code=204)


@pytest.mark.parametrize("route", AUDITED)
def test_without_a_token_there_is_no_row(recorded: list, route) -> None:
    app = _app()
    app.dependency_overrides.clear()
    assert _call(app, route).status_code == 401
    assert recorded == []


@pytest.mark.parametrize("route", AUDITED)
async def test_requests_at_the_same_time_keep_their_own_subject(recorded: list, route) -> None:
    """Each user asks for their own data, and neither request goes on before both are in the orchestrator."""
    orchestrator = _orchestrator()
    method = getattr(orchestrator, AUDITED[route][2])
    answer, both, running = method.return_value, asyncio.Event(), []

    async def wait_for_both(*_args):
        running.append(True)
        if len(running) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), 5)
        return answer

    def user_of_request(request: Request) -> AuthenticatedUser:
        return _user(request.headers["x-synthetic-user"])

    method.side_effect = wait_for_both
    app = _app(orchestrator)
    app.dependency_overrides[get_current_user] = user_of_request
    verb, path = route
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        answers = await asyncio.gather(*(
            client.request(verb, PREFIX + path.replace("{user_id}", subject), json=_body(path, subject),
                           headers={"x-synthetic-user": subject})
            for subject in (PATIENT, OTHER)))
    assert [response.status_code for response in answers] == [AUDITED[route][3]] * 2
    assert len(running) == 2
    actors = (SERVICE, SERVICE) if route in SERVICE_ROUTES else (PATIENT, OTHER)
    assert sorted(((row["actor_id"], row["subject_user_id"]) for _, row in recorded), key=str) == [
        (actors[0], PATIENT), (actors[1], OTHER)]


@pytest.mark.parametrize("route", BODY_ROUTES)
async def test_the_next_request_does_not_inherit_a_subject(recorded: list, route) -> None:
    """Over ASGITransport both requests run in one task, so a value that is not cleared would leak."""
    app = _app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await client.post(PREFIX + route[1], json=_body(route[1], PATIENT))
        await client.post(PREFIX + route[1], json={})
    assert [row["subject_user_id"] for _, row in recorded] == [PATIENT, None]


async def _asgi(app: FastAPI, route: tuple[str, str], sent: list) -> None:
    method, path = route
    body = _body(path, PATIENT)
    payload = b"" if body is None else json.dumps(body).encode()
    path = PREFIX + path.replace("{user_id}", PATIENT)
    messages = [{"type": "http.request", "body": payload, "more_body": False}]

    async def receive():
        if messages:
            return messages.pop()
        await asyncio.Event().wait()

    async def send(message):
        sent.append(message["type"])

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "path": path,
             "raw_path": path.encode(), "root_path": "", "scheme": "http", "query_string": b"",
             "headers": [(b"content-type", b"application/json")], "client": ("test", 1), "server": ("test", 80)}
    await app(scope, receive, send)


@pytest.mark.parametrize("route", AUDITED)
async def test_a_slow_audit_writer_does_not_delay_an_answer(monkeypatch: pytest.MonkeyPatch, route) -> None:
    """A normal reply is complete before the row is written (WS-09.12)."""
    sent, at_audit = [], []

    async def fake_audit(_event_type, **_kwargs):
        at_audit.append(list(sent))

    monkeypatch.setattr(ar, "audit", fake_audit)
    await asyncio.wait_for(_asgi(_app(), route, sent), 10)
    assert at_audit == [["http.response.start", "http.response.body"]]


async def test_a_hung_audit_writer_holds_a_refusal_for_a_second_at_most(monkeypatch: pytest.MonkeyPatch) -> None:
    finished, release = [], asyncio.Event()

    async def slow_audit(_event_type, **_kwargs):
        await release.wait()
        finished.append(True)

    monkeypatch.setattr(ar, "audit", slow_audit)
    orchestrator = _orchestrator()
    orchestrator.detect_personality.side_effect = ProfilePersistenceError("synthetic")
    sent: list = []
    await asyncio.wait_for(_asgi(_app(orchestrator), ("POST", "/detect"), sent), 4)
    assert sent == ["http.response.start", "http.response.body"]
    release.set()
    await asyncio.sleep(0.05)
    assert finished == [True]


@pytest.mark.parametrize("route", [("POST", "/detect"), ("GET", "/profile/{user_id}")])
async def test_an_audit_store_that_is_down_does_not_fail_the_answer(monkeypatch: pytest.MonkeyPatch, route) -> None:
    """The real ``audit()`` with a pool that cannot connect."""
    pool = MagicMock()
    pool.acquire.side_effect = ConnectionError("synthetic")
    monkeypatch.setenv("AUDIT_HMAC_KEY", "synthetic-audit-key-" + "a" * 32)
    monkeypatch.delenv("AUDIT_HMAC_RETIRED_KEYS_JSON", raising=False)
    ar.reset_audit_runtime()
    await ar.configure_service_audit("personality-service", pool)
    try:
        sent: list = []
        await asyncio.wait_for(_asgi(_app(), route, sent), 10)
        await asyncio.sleep(0.05)
    finally:
        ar.reset_audit_runtime()
    assert sent == ["http.response.start", "http.response.body"]
    assert pool.acquire.called


@pytest.mark.parametrize("route", [("POST", "/detect"), ("GET", "/profile/{user_id}")])
async def test_a_request_that_is_cut_off_is_still_audited(recorded: list, route) -> None:
    orchestrator = _orchestrator()
    running = asyncio.Event()

    async def hang(*_args):
        running.set()
        await asyncio.Event().wait()

    getattr(orchestrator, AUDITED[route][2]).side_effect = hang
    request = asyncio.create_task(_asgi(_app(orchestrator), route, []))
    await asyncio.wait_for(running.wait(), 5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    _assert_row(recorded, route, actor=_actor(route), subject=PATIENT,
                outcome=AuditOutcome.FAILURE, status_code=500)
