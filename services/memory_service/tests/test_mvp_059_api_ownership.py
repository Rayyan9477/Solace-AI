"""MVP-059: a user's own token reaches their own memory (WS-17.4)."""
from __future__ import annotations

from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.memory_service.src import api as api_module
from services.memory_service.src.api import router
from services.memory_service.src.domain import service as service_module
from services.memory_service.src.domain.consolidation import ConsolidationPipeline
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.main import app as service_app
from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.middleware import find_unguarded_service_routes
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager

SECRET = "test-secret-key-32-bytes-long!!!"

OWN_ROUTES = [
    ("/api/v1/memory/context", lambda u: {"user_id": u, "current_message": "synthetic hello"}),
    ("/api/v1/memory/store", lambda u: {"user_id": u, "content": "synthetic note"}),
    ("/api/v1/memory/retrieve", lambda u: {"user_id": u}),
    ("/api/v1/memory/session/start", lambda u: {"user_id": u}),
    ("/api/v1/memory/session/end", lambda u: {"user_id": u, "session_id": str(uuid4())}),
    ("/api/v1/memory/session/message",
     lambda u: {"user_id": u, "session_id": str(uuid4()), "role": "user", "content": "synthetic"}),
    ("/api/v1/memory/consolidate", lambda u: {"user_id": u, "session_id": str(uuid4())}),
]

# Every route that names a subject, as (method, path of that subject, body for that subject).
SUBJECT_ROUTES = [
    *(("POST", lambda _u, path=path: path, body) for path, body in OWN_ROUTES),
    ("GET", lambda u: f"/api/v1/memory/profile/{u}", lambda _u: None),
    ("DELETE", lambda u: f"/api/v1/memory/user/{u}", lambda _u: None),
]
SUBJECT_IDS = ["context", "store", "retrieve", "session-start", "session-end", "session-message",
               "consolidate", "profile", "delete"]
STAFF_ROUTES = SUBJECT_ROUTES[:-1]
STAFF_IDS = SUBJECT_IDS[:-1]
MESSAGE_PATH = "/api/v1/memory/session/message"


def _call(client: TestClient, route, subject: str, **kwargs):
    method, path, body = route
    return client.request(method, path(subject), json=body(subject), **kwargs)


def _assert_refused_before_the_service(client: TestClient, route, **kwargs) -> None:
    """The call is a 403 and the memory service is never reached."""
    service = MagicMock(spec=MemoryService)
    client.app.state.memory_service = service
    response = _call(client, route, str(uuid4()), **kwargs)
    assert response.status_code == 403, response.text
    assert service.mock_calls == []


@pytest.mark.parametrize("path,body", OWN_ROUTES)
def test_mvp_059_own_user_token_is_not_forbidden(memory_api, path, body) -> None:
    user_id = str(uuid4())
    response = memory_api(user_id).post(path, json=body(user_id))
    assert response.status_code in (200, 201), response.text


def test_mvp_059_own_profile_and_self_delete(memory_api) -> None:
    user_id = str(uuid4())
    client = memory_api(user_id)
    assert client.get(f"/api/v1/memory/profile/{user_id}").status_code == 200
    assert client.delete(f"/api/v1/memory/user/{user_id}").status_code == 204


def test_mvp_059_another_users_memory_is_still_forbidden(memory_api) -> None:
    client = memory_api(str(uuid4()))
    assert client.post("/api/v1/memory/context", json={"user_id": str(uuid4())}).status_code == 403


# --- Beyond the brief's block: the W2 readiness addenda ---


def test_mvp_059_every_route_with_a_subject_is_listed_here() -> None:
    """A new memory route must join SUBJECT_ROUTES, or be /status."""
    placeholder = "{user_id}"
    listed = {(method, path(placeholder)) for method, path, _body in SUBJECT_ROUTES}
    served = {(method, f"/api/v1/memory{route.path}") for route in router.routes for method in route.methods}
    assert served == listed | {("GET", "/api/v1/memory/status")}


@pytest.mark.parametrize("roles", [["user"], ["therapist"]], ids=lambda r: r[0])
@pytest.mark.parametrize("route", SUBJECT_ROUTES, ids=SUBJECT_IDS)
def test_mvp_059_a_non_owner_is_refused_on_every_route(memory_api, route, roles) -> None:
    _assert_refused_before_the_service(memory_api(str(uuid4()), roles), route)


def test_mvp_059_a_principal_that_is_not_a_uuid_is_refused(memory_api) -> None:
    for route in SUBJECT_ROUTES:
        _assert_refused_before_the_service(memory_api("not-a-uuid"), route)


class _Roster:
    """Who is assigned to whom, in place of the access checker's tables."""

    def __init__(self) -> None:
        self.assigned: set[tuple[str, str]] = set()

    async def is_assigned(self, clinician_id: str, subject_user_id: str) -> bool:
        return (clinician_id, subject_user_id) in self.assigned

    async def acknowledged_recent_episode(self, *_args, **_kwargs) -> bool:
        return False


@pytest.fixture
def roster(monkeypatch) -> _Roster:
    roster = _Roster()
    monkeypatch.setattr(mw, "PostgresSubjectAccessChecker", lambda: roster)
    return roster


@pytest.mark.parametrize("route", STAFF_ROUTES, ids=STAFF_IDS)
def test_mvp_120_an_admin_reaches_nobodys_memory(memory_api, roster, route) -> None:
    """Every route but DELETE; an assignment does not help an admin either (D-21)."""
    admin, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((admin, patient))
    client = memory_api(admin, ["admin"])
    client.app.state.memory_service = service = MagicMock(spec=MemoryService)
    assert _call(client, route, patient).status_code == 403
    assert service.mock_calls == []


@pytest.mark.parametrize("route", SUBJECT_ROUTES, ids=SUBJECT_IDS)
def test_mvp_120_an_unassigned_clinician_is_refused_on_every_route(memory_api, roster, route) -> None:
    clinician = str(uuid4())
    roster.assigned.add((clinician, str(uuid4())))  # a patient, but another one
    _assert_refused_before_the_service(memory_api(clinician, ["clinician"]), route)


@pytest.mark.parametrize("route", STAFF_ROUTES, ids=STAFF_IDS)
def test_mvp_120_an_assigned_clinician_is_served(memory_api, roster, route) -> None:
    """Except on /session/message: what is sent there reads as the patient's own words (WS-17.14)."""
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    client = memory_api(clinician, ["clinician"])
    if route[1](patient) == MESSAGE_PATH:
        client.app.state.memory_service = service = MagicMock(spec=MemoryService)
        assert _call(client, route, patient).status_code == 403
        assert service.mock_calls == []
        return
    response = _call(client, route, patient)
    assert response.status_code in (200, 201), response.text


def test_mvp_059_a_clinician_cannot_delete_another_user_but_an_admin_can(memory_api, memory_service_inmem) -> None:
    patient = str(uuid4())
    stored = _call(memory_api(patient), SUBJECT_ROUTES[1], patient)
    assert stored.status_code == 201, stored.text
    path = f"/api/v1/memory/user/{patient}"
    assert memory_api(str(uuid4()), ["clinician"]).delete(path).status_code == 403
    assert UUID(patient) in memory_service_inmem._tier_3_session
    assert memory_api(str(uuid4()), ["admin"]).delete(path).status_code == 204
    assert UUID(patient) not in memory_service_inmem._tier_3_session


# --- Real tokens through the real get_current_user and get_current_service ---


@pytest.fixture
def token_client(memory_service_inmem, monkeypatch) -> TestClient:
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/memory")
    app.state.memory_service = memory_service_inmem
    return TestClient(app)


def _service_headers(service: str, on_behalf_of: str | None = None) -> dict[str, str]:
    tokens = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=service))
    return {"Authorization": f"Bearer {tokens.create_service_token(service, on_behalf_of=on_behalf_of).token}"}


@pytest.mark.parametrize("route", SUBJECT_ROUTES, ids=SUBJECT_IDS)
def test_mvp_059_an_obo_call_reaches_the_user_it_acts_for(token_client, route) -> None:
    user_id = str(uuid4())
    response = _call(token_client, route, user_id, headers=_service_headers("orchestrator-service", user_id))
    assert response.status_code in (200, 201, 204), response.text


@pytest.mark.parametrize("route", SUBJECT_ROUTES, ids=SUBJECT_IDS)
def test_mvp_059_an_obo_call_reaches_no_other_user(token_client, route) -> None:
    _assert_refused_before_the_service(
        token_client, route, headers=_service_headers("orchestrator-service", str(uuid4())))


def test_ws_17_4_status_needs_the_read_memory_permission(token_client) -> None:
    for reader in ("orchestrator-service", "therapy-service"):
        allowed = token_client.get("/api/v1/memory/status", headers=_service_headers(reader))
        assert allowed.status_code == 200, f"{reader}: {allowed.text}"
    # diagnosis-service may write memory but not read it, so it pins which permission is asked for.
    for other in ("diagnosis-service", "notification-service"):
        refused = token_client.get("/api/v1/memory/status", headers=_service_headers(other))
        assert refused.status_code == 403, other
        assert "statistics" not in refused.text


def test_ws_17_4_no_service_route_is_unguarded() -> None:
    assert find_unguarded_service_routes(service_app) == []


# --- Fix round 1: a session id in the body is a second reference to somebody's data ---

A_TEXT = "SYNTHETIC I feel anxious about work since the move"
B_TEXT = "SYNTHETIC text that belongs to the other user"
SESSION_ROUTES = [
    ("/api/v1/memory/session/end", {}),
    ("/api/v1/memory/session/message", {"role": "user", "content": B_TEXT}),
    ("/api/v1/memory/consolidate", {}),
]
SESSION_IDS = ["session-end", "session-message", "consolidate"]


@pytest.fixture
def live_session(memory_api, memory_service_inmem, monkeypatch) -> tuple[str, str]:
    """User A and their active session with one message, on a service that writes summaries."""
    monkeypatch.setattr(memory_service_inmem, "_consolidation_pipeline", ConsolidationPipeline())
    owner = str(uuid4())
    client = memory_api(owner)
    session_id = client.post("/api/v1/memory/session/start", json={"user_id": owner}).json()["session_id"]
    added = client.post("/api/v1/memory/session/message",
                        json={"user_id": owner, "session_id": session_id, "role": "user", "content": A_TEXT})
    assert added.status_code == 201, added.text
    return owner, session_id


@pytest.mark.parametrize("roles", [["user"], ["clinician"], ["admin"]], ids=lambda r: r[0])
@pytest.mark.parametrize("path,extra", SESSION_ROUTES, ids=SESSION_IDS)
def test_ws_17_4_another_users_session_is_not_found(
    memory_api, memory_service_inmem, live_session, path, extra, roles
) -> None:
    owner, session_id = live_session
    other = str(uuid4())
    stats = dict(memory_service_inmem._stats)
    response = memory_api(other, roles).post(path, json={"user_id": other, "session_id": session_id, **extra})
    assert response.status_code == 404, response.text
    assert response.json() == {"detail": "Session not found"}
    # Nothing was read, written or counted, and A's session is as A left it.
    assert memory_service_inmem._stats == stats
    assert UUID(other) not in memory_service_inmem._tier_3_session
    session = memory_service_inmem._active_sessions[UUID(session_id)]
    assert [m.content for m in session.messages] == [A_TEXT]
    ended = memory_api(owner).post("/api/v1/memory/session/end", json={"user_id": owner, "session_id": session_id})
    assert ended.status_code == 200, ended.text
    assert ended.json()["message_count"] == 1
    assert "anxiety" in ended.json()["key_topics"]


def test_ws_17_4_an_obo_call_cannot_use_another_users_session(token_client, live_session) -> None:
    _owner, session_id = live_session
    other = str(uuid4())
    for path, extra in SESSION_ROUTES:
        response = token_client.post(path, json={"user_id": other, "session_id": session_id, **extra},
                                     headers=_service_headers("orchestrator-service", other))
        assert response.status_code == 404, f"{path}: {response.text}"


@pytest.mark.parametrize("path,extra", SESSION_ROUTES, ids=SESSION_IDS)
def test_ws_17_4_the_session_owner_and_staff_acting_for_them_are_served(
    memory_api, live_session, roster, path, extra
) -> None:
    owner, session_id = live_session
    clinician = str(uuid4())
    roster.assigned.add((clinician, owner))
    body = {"user_id": owner, "session_id": session_id, **extra}
    # /session/end removes the session, and the second call then meets an id nobody holds: also served.
    by_clinician = memory_api(clinician, ["clinician"]).post(path, json=body)
    if path == MESSAGE_PATH:  # only the patient, or a service acting for them, adds a message (WS-17.14)
        assert by_clinician.status_code == 403, by_clinician.text
    else:
        assert by_clinician.status_code in (200, 201), by_clinician.text
    by_owner = memory_api(owner).post(path, json=body)
    assert by_owner.status_code in (200, 201), by_owner.text


@pytest.mark.parametrize("path,extra", [
    ("/api/v1/memory/retrieve", {}),
    ("/api/v1/memory/context", {"current_message": "synthetic hello"}),
    ("/api/v1/memory/store", {"content": B_TEXT}),
], ids=["retrieve", "context", "store"])
def test_ws_17_4_a_session_filter_never_leaves_the_callers_own_records(
    memory_api, memory_service_inmem, live_session, path, extra
) -> None:
    """These routes look records up by user first, so a foreign session id finds nothing of A's."""
    owner, session_id = live_session
    other = str(uuid4())
    response = memory_api(other).post(path, json={"user_id": other, "session_id": session_id, **extra})
    assert response.status_code in (200, 201), response.text
    assert A_TEXT not in response.text
    assert [r.content for r in memory_service_inmem._tier_3_session[UUID(owner)]] == [A_TEXT]
    assert len(memory_service_inmem._active_sessions[UUID(session_id)].messages) == 1


# --- Fix round 1: no route logs the caller's free text ---


class _RecordingLogger:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def __getattr__(self, _level):
        return lambda event, **fields: self.calls.append((event, fields))


FREE_TEXT = "SYNTHETIC-FREE-TEXT"
TEXT_ROUTES = [
    ("/api/v1/memory/retrieve", {"query": FREE_TEXT}),
    ("/api/v1/memory/context", {"current_message": FREE_TEXT, "retrieval_query": FREE_TEXT,
                                "priority_topics": [FREE_TEXT]}),
    ("/api/v1/memory/store", {"content": FREE_TEXT, "content_type": FREE_TEXT, "metadata": {"note": FREE_TEXT}}),
    ("/api/v1/memory/session/start", {"session_type": FREE_TEXT, "initial_context": {"note": FREE_TEXT}}),
    ("/api/v1/memory/session/message",
     {"session_id": str(uuid4()), "role": "user", "content": FREE_TEXT, "emotion_detected": FREE_TEXT,
      "metadata": {"note": FREE_TEXT}}),
]


@pytest.mark.parametrize("path,extra", TEXT_ROUTES, ids=["retrieve", "context", "store", "session-start",
                                                         "session-message"])
def test_ws_17_4_no_route_logs_the_callers_free_text(memory_api, monkeypatch, path, extra) -> None:
    log = _RecordingLogger()
    monkeypatch.setattr(api_module, "logger", log)
    monkeypatch.setattr(service_module, "logger", log)
    user_id = str(uuid4())
    response = memory_api(user_id).post(path, json={"user_id": user_id, **extra})
    assert response.status_code in (200, 201), response.text
    assert log.calls
    assert FREE_TEXT not in repr(log.calls)


@pytest.mark.parametrize("query,present,length", [(None, False, 0), ("", True, 0), ("synthetic", True, 9)])
def test_ws_17_4_retrieve_logs_only_the_shape_of_the_query(memory_api, monkeypatch, query, present, length) -> None:
    log = _RecordingLogger()
    monkeypatch.setattr(api_module, "logger", log)
    user_id = str(uuid4())
    assert memory_api(user_id).post("/api/v1/memory/retrieve",
                                    json={"user_id": user_id, "query": query}).status_code == 200
    [(event, fields)] = log.calls
    assert event == "retrieve_memories_requested"
    assert fields == {"user_id": user_id, "authenticated_user": user_id,
                      "query_present": present, "query_length": length}
