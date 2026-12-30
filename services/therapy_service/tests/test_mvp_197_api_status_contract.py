"""MVP-197 / MVP-322 / A-3: a failed domain result is not a 2xx, a summary-less end is a 200, and no answer or log
carries the text of an error. Synthetic data only."""
from __future__ import annotations

import json
from uuid import UUID, uuid4

import fakeredis
import fakeredis.aioredis
import httpx
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain.models import (
    SessionEndResult,
    SessionStartResult,
    SessionState,
    TherapyMessageResult,
)
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
    SessionPersistConflict,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import HomeworkDTO, RiskLevel
from services.therapy_service.tests.test_mvp_201_crisis_reply_integrity import CRITICAL_MESSAGE
from solace_clinical import crisis_resources, screen_text
from solace_infrastructure.gdpr.erasure import ErasureIncomplete, ErasureReport
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

UID = UUID("00000000-0000-4000-a000-000000000001")
SECRET = "secret detail"
SESSIONS = "/api/v1/therapy/sessions"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no turn below spends its time on it."""
    screen_text("warm up")


def _client(orch) -> httpx.AsyncClient:
    app = create_application()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(UID), token_type=TokenType.SERVICE, roles=["user"])
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: orch
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                             base_url="http://test")


async def _orch() -> TherapyOrchestrator:
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager())
    await orch.initialize()
    return orch


def _message(sid, text: str = "hello") -> dict:
    return {"session_id": str(sid), "user_id": str(UID), "message": text, "conversation_history": []}


def _end(sid, **more) -> dict:
    return {"session_id": str(sid), "user_id": str(UID), **more}


def _start() -> dict:
    return {"user_id": str(UID), "treatment_plan_id": str(uuid4()), "context": {}}


async def _post(orch, path: str, body: dict) -> httpx.Response:
    async with _client(orch) as client:
        return await client.post(f"{SESSIONS}{path}", json=body)


class _Answers:
    """An orchestrator whose three calls return the given result, or raise the given error."""

    def __init__(self, outcome) -> None:
        self._outcome = outcome

    async def _answer(self, *args, **kwargs):
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome

    start_session = process_message = end_session = _answer


class _Raises:
    """An orchestrator of which every call raises ``error``."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def __getattr__(self, name):
        async def call(*args, **kwargs):
            raise self._error

        return call


async def test_mvp_197_unknown_session_is_404() -> None:
    sid = uuid4()
    response = await _post(await _orch(), f"/{sid}/message", _message(sid))
    assert response.status_code == 404 and response.json()["detail"]["code"] == "SESSION_NOT_FOUND"
    assert response.json()["detail"] == {"code": "SESSION_NOT_FOUND", "message": "Session not found"}


async def test_mvp_197_foreign_session_is_403() -> None:
    orch = await _orch()
    foreign = SessionState(user_id=uuid4())
    orch._session_manager.put_session(foreign)
    response = await _post(orch, f"/{foreign.session_id}/message", _message(foreign.session_id))
    assert response.status_code == 403 and response.json()["detail"]["code"] == "USER_ID_MISMATCH"


async def test_mvp_197_missing_plan_is_409() -> None:
    orch = await _orch()
    start = await orch.start_session(UID, uuid4(), {})
    orch._treatment_plans.clear()
    response = await _post(orch, f"/{start.session_id}/message", _message(start.session_id))
    assert response.status_code == 409 and response.json()["detail"]["code"] == "TREATMENT_PLAN_NOT_FOUND"


@pytest.mark.parametrize("result", [
    TherapyMessageResult.failure(SECRET, "SESSION_MANAGER_NOT_INITIALIZED"),
    TherapyMessageResult.failure(SECRET, "A_CODE_OF_TOMORROW"),
    TherapyMessageResult(success=False),
], ids=["not-initialized", "unknown-code", "no-code"])
async def test_mvp_197_any_other_message_failure_is_500(result) -> None:
    sid = uuid4()
    response = await _post(_Answers(result), f"/{sid}/message", _message(sid))
    assert response.status_code == 500 and SECRET not in response.text
    assert response.json()["detail"]["message"] == "The therapy service could not complete the request"


async def test_mvp_197_failed_start_is_not_201() -> None:
    orch = _Answers(SessionStartResult.failure(SECRET, "SESSION_MANAGER_NOT_INITIALIZED"))
    response = await _post(orch, "/start", _start())
    assert response.status_code == 500 and SECRET not in response.text
    assert response.json()["detail"]["code"] == "SESSION_MANAGER_NOT_INITIALIZED"


@pytest.mark.parametrize(("code", "status"), [
    ("SESSION_NOT_FOUND", 404), ("USER_ID_MISMATCH", 403), ("SESSION_END_ERROR", 500)])
async def test_mvp_322_failed_end_has_the_status_of_its_code(code, status) -> None:
    sid = uuid4()
    response = await _post(_Answers(SessionEndResult.failure(SECRET, code)), f"/{sid}/end", _end(sid))
    assert response.status_code == status and response.json()["detail"]["code"] == code
    assert SECRET not in response.text


@pytest.mark.parametrize("level", [RiskLevel.ELEVATED, RiskLevel.HIGH, RiskLevel.CRITICAL])
async def test_mvp_197_failure_at_risk_still_carries_help(level) -> None:
    sid = uuid4()
    result = TherapyMessageResult.failure(SECRET, "SESSION_NOT_FOUND", risk_level=level,
                                          risk_categories=["self_harm"])
    detail = (await _post(_Answers(result), f"/{sid}/message", _message(sid))).json()["detail"]
    assert detail["risk_level"] == level.value and detail["risk_categories"] == ["self_harm"]
    assert detail["resources"] == crisis_resources("en-US")


async def test_mvp_197_crisis_message_to_a_foreign_session_carries_help() -> None:
    orch = await _orch()
    foreign = SessionState(user_id=uuid4())
    orch._session_manager.put_session(foreign)
    response = await _post(orch, f"/{foreign.session_id}/message", _message(foreign.session_id, CRITICAL_MESSAGE))
    detail = response.json()["detail"]
    assert response.status_code == 403 and detail["risk_level"] == "CRITICAL" and detail["risk_categories"]
    assert detail["resources"] == crisis_resources("en-US")


async def test_mvp_322_end_without_summary_is_200() -> None:
    orch = await _orch()
    await orch.start_session(UID, uuid4(), {})
    start = await orch.start_session(UID, uuid4(), {})
    response = await _post(orch, f"/{start.session_id}/end", _end(start.session_id, generate_summary=False))
    assert response.status_code == 200 and response.json()["session_id"] == str(start.session_id)
    assert response.json()["user_id"] == str(UID)
    assert response.json()["session_number"] == 2 and response.json()["duration_minutes"] == 0
    assert response.json()["summary_text"] == ""


async def test_mvp_322_end_unknown_session_is_404() -> None:
    sid = uuid4()
    response = await _post(await _orch(), f"/{sid}/end", _end(sid))
    assert response.status_code == 404 and response.json()["detail"]["code"] == "SESSION_NOT_FOUND"


@pytest.mark.parametrize("route", ["start", "message", "end"])
async def test_mvp_197_error_body_never_echoes_exception_text(route) -> None:
    sid = uuid4()
    path, body = {"start": ("/start", _start()), "message": (f"/{sid}/message", _message(sid)),
                  "end": (f"/{sid}/end", _end(sid))}[route]
    with capture_logs() as logs:
        response = await _post(_Answers(ValueError(SECRET)), path, body)
    assert response.status_code == 400 and response.json()["detail"] == "Invalid request"
    assert SECRET not in str(logs) and "ValueError" in {entry.get("error_type") for entry in logs}


ROUTES = {
    "start": ("POST", "/sessions/start", _start),
    "message": ("POST", "/sessions/{sid}/message", _message),
    "end": ("POST", "/sessions/{sid}/end", _end),
    "state": ("GET", "/sessions/{sid}/state", None),
    "plan": ("GET", "/sessions/{sid}/treatment-plan", None),
    "homework": ("POST", "/sessions/{sid}/homework",
                 lambda sid: {"homework_id": str(uuid4()), "title": "t", "description": "d",
                              "technique_id": str(uuid4())}),
    "techniques": ("GET", "/techniques", None),
    "delete": ("DELETE", "/sessions/{sid}", None),
    "erase": ("DELETE", "/users/{uid}", None),
    "progress": ("GET", "/users/{uid}/progress", None),
}


@pytest.mark.parametrize("error", [RuntimeError(SECRET), KeyError(SECRET)], ids=["runtime", "key"])
@pytest.mark.parametrize("route", list(ROUTES))
async def test_a3_no_route_answers_or_logs_the_text_of_an_error(route, error) -> None:
    method, path, make = ROUTES[route]
    sid = uuid4()
    body = None if make is None else make() if make is _start else make(sid)
    url = "/api/v1/therapy" + path.format(sid=sid, uid=UID)
    with capture_logs() as logs:
        async with _client(_Raises(error)) as client:
            response = await client.request(method, url, json=body)
    assert response.status_code >= 400 and SECRET not in response.text
    assert SECRET not in str(logs) and type(error).__name__ in {entry.get("error_type") for entry in logs}


async def test_a3_progress_query_failure_logs_no_error_text() -> None:
    class _Sessions:
        async def get_by_user(self, user_id):
            raise RuntimeError(SECRET)

    class _Unit:
        sessions = _Sessions()

    orch = await _orch()
    orch._unit_of_work = _Unit()
    with capture_logs() as logs:
        await orch.get_user_progress(UID)
    assert SECRET not in str(logs)
    assert "RuntimeError" in {entry.get("error_type") for entry in logs}


# ---- A failed result keeps its text out of the logs too ----

@pytest.mark.parametrize(("path", "result", "status"), [
    ("start", SessionStartResult.failure(SECRET, "SESSION_MANAGER_NOT_INITIALIZED"), 500),
    ("message", TherapyMessageResult.failure(SECRET, "SESSION_NOT_FOUND"), 404),
    ("message", TherapyMessageResult.failure(SECRET, "USER_ID_MISMATCH", risk_level=RiskLevel.CRITICAL,
                                             risk_categories=["self_harm"]), 403),
    ("end", SessionEndResult.failure(SECRET, "SESSION_END_ERROR"), 500),
], ids=["start", "message", "message-at-risk", "end"])
async def test_a3_a_failed_result_is_logged_by_its_code_only(path, result, status) -> None:
    sid = uuid4()
    body = {"start": _start(), "message": _message(sid), "end": _end(sid)}[path]
    with capture_logs() as logs:
        response = await _post(_Answers(result), "/start" if path == "start" else f"/{sid}/{path}", body)
    assert response.status_code == status and SECRET not in response.text and SECRET not in str(logs)
    [entry] = [entry for entry in logs if entry["event"] == "therapy_request_failed"]
    assert entry == {"event": "therapy_request_failed", "log_level": "warning",
                     "error_code": result.error_code, "status_code": status}


async def test_a3_a_partial_erasure_logs_the_failed_stores_and_no_error_text() -> None:
    report = ErasureReport(user_id=str(UID), deleted={"treatment_plans": 1},
                           failed={"therapy_sessions": SECRET, "outcome_measures": SECRET})
    with capture_logs() as logs:
        async with _client(_Raises(ErasureIncomplete(report))) as client:
            response = await client.delete(f"/api/v1/therapy/users/{UID}")
    assert response.status_code == 409 and SECRET not in response.text and SECRET not in str(logs)
    [entry] = [entry for entry in logs if entry["event"] == "user_data_erasure_incomplete"]
    assert entry["failed_stores"] == ["outcome_measures", "therapy_sessions"]
    assert entry["error_type"] == "ErasureIncomplete" and entry["user_id"] == str(UID)


# ---- A ValueError of the service's own data is a 500, never the caller's fault ----

def _validation_error() -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        HomeworkDTO(homework_id=SECRET)
    return caught.value


FIXED_500 = {"start": "Failed to start therapy session", "message": "Failed to process therapy message",
             "end": "Failed to end therapy session"}


@pytest.mark.parametrize("route", list(FIXED_500))
async def test_mvp_197_a_model_that_does_not_validate_is_500(route) -> None:
    sid = uuid4()
    body = {"start": _start(), "message": _message(sid), "end": _end(sid)}[route]
    with capture_logs() as logs:
        response = await _post(_Answers(_validation_error()), "/start" if route == "start" else f"/{sid}/{route}", body)
    assert response.status_code == 500 and response.json()["detail"] == FIXED_500[route]
    assert SECRET not in str(logs)
    assert ("error", "ValidationError") in {(entry["log_level"], entry.get("error_type")) for entry in logs}


async def _worker(uow=None, server=None, **kwargs) -> TherapyOrchestrator:
    """A worker with an empty cache on the given repositories and Redis."""
    if server is not None:
        kwargs["session_store"] = RedisSessionRepository(
            client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               treatment_planner=TreatmentPlanner(), unit_of_work=uow, **kwargs)
    await orch.initialize()
    return orch


async def _assert_server_fault(orch, route: str, sid=None) -> None:
    body = {"start": _start(), "message": _message(sid), "end": _end(sid)}[route]
    with capture_logs() as logs:
        response = await _post(orch, "/start" if route == "start" else f"/{sid}/{route}", body)
    assert response.status_code == 500 and response.json()["detail"] == FIXED_500[route]
    assert SECRET not in str(logs)
    assert "StoreValueError" in {entry.get("error_type") for entry in logs}  # and not a timeout, say


@pytest.mark.parametrize("route", ["message", "end"])
@pytest.mark.parametrize("change", [
    None, {"current_phase": SECRET}, {"techniques_used": [{"name": SECRET}]}, {"started_at": SECRET},
], ids=["not-json", "unknown-phase", "invalid-technique", "no-date"])
async def test_mvp_197_a_stored_session_that_cannot_be_read_is_a_fault_of_the_server(route, change) -> None:
    """An end is a 500. A message gets the 404 that makes the caller start another session (WS-15.F7): with a 500 every
    later message of the chat would fail as well. The fault is logged in both cases, and what is stored stays."""
    server = fakeredis.FakeServer()
    start = await (await _worker(server=server)).start_session(UID, uuid4(), {})
    worker = await _worker(server=server)
    store = worker._session_store
    key = store._session_key(start.session_id)
    stored = json.loads(await store._client.get(key))
    spoiled = SECRET if change is None else json.dumps({**stored, **change})
    await store._client.set(key, spoiled)
    if route == "end":
        await _assert_server_fault(worker, route, start.session_id)
    else:
        with capture_logs() as logs:
            response = await _post(worker, f"/{start.session_id}/message", _message(start.session_id))
        assert response.status_code == 404 and response.json()["detail"]["code"] == "SESSION_NOT_FOUND"
        assert SECRET not in str(logs) + response.text
        assert ("error", "StoreValueError") in {(entry["log_level"], entry.get("error_type")) for entry in logs}
    assert await store._client.get(key) == spoiled


def _fail(repository, method: str) -> None:
    async def _raise(*args, **kwargs):
        raise ValueError(SECRET)
    setattr(repository, method, _raise)


@pytest.mark.parametrize(("route", "repository", "method"), [
    ("start", "treatment_plans", "get"), ("start", "treatment_plans", "save"), ("message", "treatment_plans", "get"),
    ("end", "treatment_plans", "get"), ("end", "sessions", "save"),
])
async def test_mvp_197_a_value_error_of_a_repository_is_500(route, repository, method) -> None:
    """A row with an unknown enum value, or an argument that the driver refuses, is a ValueError as well."""
    uow = create_unit_of_work("memory")
    orch = await _worker(uow)
    start = await orch.start_session(UID, uuid4(), {})
    if route == "message":
        orch._treatment_plans.clear()  # so that the turn reads the row
    _fail(getattr(uow, repository), method)
    await _assert_server_fault(orch, route, start.session_id)


async def test_mvp_197_a_missing_plan_row_that_cannot_be_stored_at_the_end_is_500() -> None:
    uow = create_unit_of_work("memory")
    orch = await _worker(uow)
    start = await orch.start_session(UID, uuid4(), {})
    uow.treatment_plans._storage.clear()
    _fail(uow.treatment_plans, "save")
    await _assert_server_fault(orch, "end", start.session_id)


async def test_mvp_197_a_record_that_cannot_be_corrected_at_the_end_is_500() -> None:
    uow = create_unit_of_work("memory")
    orch = await _worker(uow)
    start = await orch.start_session(UID, uuid4(), {})

    async def _save(entity):
        orch._session_manager.get_session(start.session_id).current_risk = RiskLevel.HIGH  # a turn during the write
        _fail(uow.sessions, "save")
        return entity

    uow.sessions.save = _save
    await _assert_server_fault(orch, "end", start.session_id)


async def test_mvp_197_a_context_with_an_unknown_severity_is_still_400() -> None:
    body = {**_start(), "context": {"severity": SECRET}}
    with capture_logs() as logs:
        response = await _post(await _worker(create_unit_of_work("memory")), "/start", body)
    assert response.status_code == 400 and response.json()["detail"] == "Invalid request"
    assert SECRET not in str(logs)


@pytest.mark.parametrize("route", ["end", "delete"])
async def test_mvp_197_a_session_whose_turns_overtake_its_removal_can_be_removed_later(route) -> None:
    """The session is live, so the caller is told to try again: it is no fault of the service (WS-15.9)."""
    orch = await _worker(create_unit_of_work("memory"))
    start = await orch.start_session(UID, uuid4(), {})

    async def _overtaken(*args, **kwargs):
        raise SessionPersistConflict(start.session_id)
    setattr(orch, f"{route}_session", _overtaken)
    async with _client(orch) as client:
        path = f"{SESSIONS}/{start.session_id}"
        response = await (client.post(f"{path}/end", json=_end(start.session_id)) if route == "end" else client.delete(path))
    assert response.status_code == 409 and response.json()["detail"]["code"] == "SESSION_BUSY"
