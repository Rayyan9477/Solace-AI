"""Supports MVP-091: memory PHI reads and writes are audited (WS-17.14)."""
from __future__ import annotations

from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.memory_service.src.api import router
from services.memory_service.src.domain import service as service_module
from services.memory_service.src.domain.models import MemoryPersistenceError
from services.memory_service.tests.test_mvp_059_api_ownership import (
    FREE_TEXT,
    SESSION_IDS,
    SESSION_ROUTES,
    STAFF_IDS,
    STAFF_ROUTES,
    SUBJECT_IDS,
    SUBJECT_ROUTES,
    TEXT_ROUTES,
)
from solace_clinical import LEXICON_VERSION, ScreenResult
from solace_common.enums import CrisisLevel
from solace_security import middleware as mw
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import AuditKeyring, AuditWriter
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager

SECRET = "test-secret-key-32-bytes-long!!!"
BASE = "/api/v1/memory"
EVENTS = {"GET": AuditEventType.PHI_READ, "POST": AuditEventType.PHI_WRITE, "DELETE": AuditEventType.PHI_DELETE}
READS_BY_POST = {f"{BASE}/context", f"{BASE}/retrieve"}  # WS-09.F4


def test_supports_mvp_091_context_read_writes_one_audit_row(memory_api, monkeypatch) -> None:
    captured = []

    async def _audit(event_type, **kwargs):
        captured.append((event_type, kwargs))

    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    user_id = str(uuid4())
    response = memory_api(user_id).post("/api/v1/memory/context",
                                        json={"user_id": user_id, "current_message": "synthetic private text"})
    assert response.status_code == 200
    assert len(captured) == 1
    _, kwargs = captured[0]
    assert kwargs["resource_type"] == "memory"
    assert kwargs["subject_user_id"] == user_id
    assert "synthetic private text" not in repr(kwargs)


# --- Beyond the brief's block: the W3 readiness addenda ---


@pytest.fixture(autouse=True)
def _ordinary_text(monkeypatch) -> None:
    """The lexicon takes long to load, and no case here is about it."""
    ordinary = ScreenResult(CrisisLevel.NONE, frozenset(), (), (), LEXICON_VERSION)
    monkeypatch.setattr(service_module, "screen_text", lambda _text: ordinary)


@pytest.fixture
def rows(monkeypatch) -> list[tuple[AuditEventType, dict]]:
    """What the routes hand to the audit trail."""
    rows: list[tuple[AuditEventType, dict]] = []

    async def _audit(event_type, **kwargs) -> None:
        rows.append((event_type, kwargs))

    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    return rows


class _Roster:
    """Who is assigned to whom, in place of the access checker's tables."""

    def __init__(self) -> None:
        self.assigned: set[tuple[str, str]] = set()
        self.down = False

    async def is_assigned(self, clinician_id: str, subject_user_id: str) -> bool:
        if self.down:
            raise ConnectionError("synthetic: the database is down")
        return (clinician_id, subject_user_id) in self.assigned

    async def acknowledged_recent_episode(self, *_args, **_kwargs) -> bool:
        return False


@pytest.fixture
def roster(monkeypatch) -> _Roster:
    roster = _Roster()
    monkeypatch.setattr(mw, "PostgresSubjectAccessChecker", lambda: roster)
    return roster


@pytest.fixture
def token_client(memory_service_inmem, monkeypatch) -> TestClient:
    """Real tokens through the real ``get_current_user``."""
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.memory_service = memory_service_inmem
    return TestClient(app)


def _user_headers(user_id: str, *roles: str) -> dict[str, str]:
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    return {"Authorization": f"Bearer {manager.create_access_token(user_id, roles=list(roles) or ['user'])}"}


def _service_headers(service: str, on_behalf_of: str | None = None) -> dict[str, str]:
    tokens = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=service))
    return {"Authorization": f"Bearer {tokens.create_service_token(service, on_behalf_of=on_behalf_of).token}"}


def _call(client: TestClient, route, subject: str, **kwargs):
    method, path, body = route
    return client.request(method, path(subject), json=body(subject), **kwargs)


def _who_whose_how(rows) -> tuple[str, str, str | None, AuditOutcome]:
    """Actor type, actor, subject and outcome of the only row."""
    [(_event, kwargs)] = rows
    return kwargs["actor_type"], kwargs["actor_id"], kwargs["subject_user_id"], kwargs["outcome"]


@pytest.mark.parametrize("route", SUBJECT_ROUTES, ids=SUBJECT_IDS)
def test_supports_mvp_091_every_route_with_a_subject_writes_one_row(memory_api, rows, route) -> None:
    """``SUBJECT_ROUTES`` is every route of the router but /status: a test of that file holds it to that."""
    user_id = str(uuid4())
    response = _call(memory_api(user_id), route, user_id)
    method, path, _body = route
    template = path("{user_id}")
    [(event, kwargs)] = rows
    assert event == (AuditEventType.PHI_READ if template in READS_BY_POST else EVENTS[method])
    assert kwargs == {
        "actor_id": user_id, "actor_type": "user", "action": f"{method} {template}",
        "outcome": AuditOutcome.SUCCESS, "resource_type": "memory", "subject_user_id": user_id,
        "details": {"method": method, "route": template, "status_code": response.status_code},
    }


def test_supports_mvp_091_the_status_route_reads_nobodys_data(token_client, rows) -> None:
    assert token_client.get(f"{BASE}/status", headers=_service_headers("orchestrator-service")).status_code == 200
    assert rows == []


@pytest.mark.parametrize("route", STAFF_ROUTES, ids=STAFF_IDS)
def test_supports_mvp_091_the_row_of_a_clinician_names_the_patient(memory_api, roster, rows, route) -> None:
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    status = _call(memory_api(clinician, ["clinician"]), route, patient).status_code
    # An assigned clinician reaches every route but the one for the patient's own messages
    refused = route[1](patient).endswith("/session/message")
    assert status == 403 if refused else status in (200, 201)
    outcome = AuditOutcome.DENIED if refused else AuditOutcome.SUCCESS
    assert _who_whose_how(rows) == ("user", clinician, patient, outcome)


@pytest.mark.parametrize("role", ["user", "clinician"])
@pytest.mark.parametrize("route", SUBJECT_ROUTES, ids=SUBJECT_IDS)
def test_supports_mvp_091_a_refusal_names_whose_data_was_refused(memory_api, roster, rows, route, role) -> None:
    caller, patient = str(uuid4()), str(uuid4())
    assert _call(memory_api(caller, [role]), route, patient).status_code == 403
    assert _who_whose_how(rows) == ("user", caller, patient, AuditOutcome.DENIED)


@pytest.mark.parametrize("route", SUBJECT_ROUTES, ids=SUBJECT_IDS)
def test_supports_mvp_091_a_service_acting_for_a_user_is_the_actor(token_client, rows, route) -> None:
    user_id = str(uuid4())
    _call(token_client, route, user_id, headers=_service_headers("orchestrator-service", user_id))
    assert _who_whose_how(rows) == ("service", "orchestrator-service", user_id, AuditOutcome.SUCCESS)
    assert rows[0][1]["details"]["via_service"] == "orchestrator-service"


def test_supports_mvp_091_a_refused_service_names_both_users(token_client, rows) -> None:
    acting_for, patient = str(uuid4()), str(uuid4())
    response = token_client.post(f"{BASE}/context", json={"user_id": patient},
                                 headers=_service_headers("orchestrator-service", acting_for))
    assert response.status_code == 403
    assert _who_whose_how(rows) == ("service", "orchestrator-service", patient, AuditOutcome.DENIED)
    assert rows[0][1]["details"]["on_behalf_of"] == acting_for


def test_supports_mvp_091_an_admin_deletion_names_the_erased_user(memory_api, rows) -> None:
    admin, patient = str(uuid4()), str(uuid4())
    assert memory_api(admin, ["admin"]).delete(f"{BASE}/user/{patient}").status_code == 204
    assert rows[0][0] == AuditEventType.PHI_DELETE
    assert _who_whose_how(rows) == ("user", admin, patient, AuditOutcome.SUCCESS)


@pytest.mark.parametrize("path,extra", SESSION_ROUTES, ids=SESSION_IDS)
def test_supports_mvp_091_another_users_session_is_a_denied_row(memory_api, rows, path, extra) -> None:
    owner, other = str(uuid4()), str(uuid4())
    session_id = memory_api(owner).post(f"{BASE}/session/start", json={"user_id": owner}).json()["session_id"]
    rows.clear()
    response = memory_api(other).post(path, json={"user_id": other, "session_id": session_id, **extra})
    assert response.status_code == 404
    assert _who_whose_how(rows) == ("user", other, other, AuditOutcome.DENIED)
    assert session_id not in repr(rows) and owner not in repr(rows)


def test_supports_mvp_091_a_failed_access_check_is_a_row_about_the_patient(memory_api, roster, rows) -> None:
    roster.down = True
    clinician, patient = str(uuid4()), str(uuid4())
    with pytest.raises(ConnectionError):
        memory_api(clinician, ["clinician"]).post(f"{BASE}/context", json={"user_id": patient})
    assert _who_whose_how(rows) == ("user", clinician, patient, AuditOutcome.FAILURE)


def test_supports_mvp_091_a_store_that_is_down_is_a_failed_row(
    memory_api, memory_service_inmem, rows, monkeypatch
) -> None:
    async def _down(*_args, **_kwargs):
        raise MemoryPersistenceError

    monkeypatch.setattr(memory_service_inmem, "retrieve_memories", _down)
    user_id = str(uuid4())
    assert memory_api(user_id).post(f"{BASE}/retrieve", json={"user_id": user_id}).status_code == 503
    assert _who_whose_how(rows) == ("user", user_id, user_id, AuditOutcome.FAILURE)


def test_supports_mvp_091_a_path_names_the_patient_before_the_handler_runs(memory_api, rows) -> None:
    caller, patient = str(uuid4()), str(uuid4())
    response = memory_api(caller).get(f"{BASE}/profile/{patient}", params={"session_limit": 0})
    assert response.status_code == 422
    assert _who_whose_how(rows) == ("user", caller, patient, AuditOutcome.FAILURE)


# Every spelling of an id that a route takes; the audit writer stores the row without a subject for the last two
SPELLINGS = {"canonical": str, "upper": lambda u: str(u).upper(), "hex": lambda u: u.hex,
             "urn": lambda u: u.urn, "braces": lambda u: f"{{{u}}}"}


@pytest.mark.parametrize("spelling", SPELLINGS.values(), ids=SPELLINGS)
@pytest.mark.parametrize("route", SUBJECT_ROUTES, ids=SUBJECT_IDS)
def test_supports_mvp_091_the_caller_cannot_spell_the_patient_out_of_the_row(
    memory_api, roster, rows, route, spelling
) -> None:
    """A clinician reads or an admin erases a patient; a refusal names the patient as well."""
    caller, patient = str(uuid4()), uuid4()
    roster.assigned.add((caller, str(patient)))
    role = "admin" if route[0] == "DELETE" else "clinician"
    served = _call(memory_api(caller, [role]), route, spelling(patient)).status_code
    message = route[1]("x").endswith("/session/message")
    assert served == 403 if message else served in (200, 201, 204)
    assert _call(memory_api(str(uuid4())), route, spelling(patient)).status_code == 403
    assert [kwargs["subject_user_id"] for _event, kwargs in rows] == [str(patient)] * 2


@pytest.mark.parametrize("spelling", SPELLINGS.values(), ids=SPELLINGS)
def test_supports_mvp_091_a_path_is_canonical_before_the_handler_runs(memory_api, rows, spelling) -> None:
    caller, patient = str(uuid4()), uuid4()
    response = memory_api(caller).get(f"{BASE}/profile/{spelling(patient)}", params={"session_limit": 0})
    assert response.status_code == 422
    assert _who_whose_how(rows) == ("user", caller, str(patient), AuditOutcome.FAILURE)


def test_supports_mvp_091_a_path_that_is_no_id_names_nobody(memory_api, rows) -> None:
    caller = str(uuid4())
    assert memory_api(caller).get(f"{BASE}/profile/{FREE_TEXT}").status_code == 422
    assert _who_whose_how(rows) == ("user", caller, None, AuditOutcome.FAILURE)
    assert FREE_TEXT not in repr(rows)


async def test_supports_mvp_091_no_row_takes_the_subject_of_an_earlier_request(token_client, rows) -> None:
    """All requests of this client run in one task, so what one leaves behind the next one would see."""
    first, second, third = str(uuid4()), str(uuid4()), str(uuid4())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=token_client.app), base_url="http://memory") as http:
        async def _context(user_id: str, body: dict) -> int:
            return (await http.post(f"{BASE}/context", json=body, headers=_user_headers(user_id))).status_code

        assert await _context(first, {"user_id": first}) == 200
        assert await _context(second, {"user_id": second}) == 200
        assert await _context(third, {"user_id": third, "token_budget": "synthetic"}) == 422
        assert (await http.get(f"{BASE}/profile/{first}", headers=_user_headers(first))).status_code == 200
        assert await _context(third, {}) == 422
    assert [(kwargs["actor_id"], kwargs["subject_user_id"]) for _event, kwargs in rows] == [
        (first, first), (second, second), (third, None), (first, first), (third, None)]


@pytest.mark.parametrize("path,extra", TEXT_ROUTES, ids=["retrieve", "context", "store", "session-start",
                                                         "session-message"])
def test_supports_mvp_091_no_row_holds_the_text_of_a_request(memory_api, rows, path, extra) -> None:
    user_id = str(uuid4())
    response = memory_api(user_id).post(path, params={"note": FREE_TEXT}, json={"user_id": user_id, **extra})
    assert response.status_code in (200, 201), response.text
    assert len(rows) == 1
    assert FREE_TEXT not in repr(rows)
    if "session_id" in extra:
        assert extra["session_id"] not in repr(rows)


# --- WS-09.F4 ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(READS_BY_POST))
def test_ws09_f4_a_refused_and_an_invalid_read_by_post_are_reads(memory_api, roster, rows, path) -> None:
    caller, patient = str(uuid4()), str(uuid4())
    client = memory_api(caller)
    assert client.post(path, json={"user_id": patient, "current_message": "synthetic"}).status_code == 403
    assert client.post(path, json={"user_id": FREE_TEXT}).status_code == 422
    assert [(event, kwargs["outcome"]) for event, kwargs in rows] == [
        (AuditEventType.PHI_READ, AuditOutcome.DENIED), (AuditEventType.PHI_READ, AuditOutcome.FAILURE)]
    assert FREE_TEXT not in repr(rows)


@pytest.mark.parametrize("not_an_id", ["{%s", "uuid:%s", "%s}"], ids=["one-brace", "prefix", "tail"])
def test_ws09_f4_a_path_the_route_refuses_names_nobody(memory_api, rows, not_an_id) -> None:
    """``UUID()`` reads a person into such a text; the route's parser does not."""
    caller, patient = str(uuid4()), uuid4()
    text = not_an_id % patient
    assert UUID(text) == patient  # else the case would pass with UUID() as the reader too
    assert memory_api(caller).get(f"{BASE}/profile/{text}").status_code == 422
    [(_event, kwargs)] = rows
    writer = AuditWriter("memory-service", None, AuditKeyring.from_keys("synthetic-key-" + "a" * 32))
    stored = writer._prepare(_event, **kwargs)
    assert stored["subject_user_id"] is None
