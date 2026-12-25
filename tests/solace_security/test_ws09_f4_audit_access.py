"""WS-09.F4: the shared PHI audit dependency takes an event type, serves service routes and reads a path id as the
route does."""
from __future__ import annotations

import asyncio
import json
from uuid import UUID

import pytest
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel
from structlog.testing import capture_logs

import solace_security.audit_runtime as ar
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)

CALLER = "99999999-2222-4333-8444-555555555555"
LETTERS = "abcdefab-2222-4333-8444-5555555abcde"
SERVICE = "orchestrator-service"
TEXT = "zzsynthetic private words"
SPELLINGS = {"canonical": LETTERS, "upper": LETTERS.upper(), "hex": LETTERS.replace("-", ""),
             "urn": f"urn:uuid:{LETTERS}", "braces": f"{{{LETTERS}}}"}
NOT_IDS = [TEXT, f"{{{LETTERS}", f"uuid:{LETTERS}", LETTERS[:-2] + "_1", ""]


class _Note(BaseModel):
    text: str


@pytest.fixture
def recorded(monkeypatch) -> list:
    calls: list = []

    async def fake_audit(event_type, **kwargs):
        calls.append((event_type, kwargs))

    monkeypatch.setattr(ar, "audit", fake_audit)
    return calls


def _stored(recorded: list) -> tuple[str | None, str | None]:
    """The subject column and the reason code that the real writer stores for the one recorded row."""
    [(event_type, row)] = recorded
    writer = ar.AuditWriter("synthetic-service", None, ar.AuditKeyring.from_keys("synthetic-key-" + "a" * 32))
    stored = writer._prepare(event_type, **row)
    return stored["subject_user_id"], json.loads(stored["details"]).get("reason_code")


def _app(dependency, handler, *, path="/x", method="POST", service: AuthenticatedService | None = None) -> FastAPI:
    app = FastAPI()
    app.add_api_route(path, handler, methods=[method], dependencies=[Depends(dependency)])
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=CALLER, token_type=TokenType.ACCESS)
    app.dependency_overrides[get_current_service] = lambda: service or AuthenticatedService(service_name=SERVICE)
    return app


def _client(app: FastAPI) -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


def _by_path(request: Request) -> str:
    return request.path_params["user_id"]


def _ok(note: _Note):
    return {}


def _refused(note: _Note):
    raise HTTPException(status_code=403)


def _crashing(note: _Note):
    raise RuntimeError(note.text)


# (handler, body, status, outcome) of a request that is served, refused, invalid and crashing
ENDINGS = {
    "served": (_ok, {"text": TEXT}, 200, AuditOutcome.SUCCESS),
    "refused": (_refused, {"text": TEXT}, 403, AuditOutcome.DENIED),
    "invalid": (_ok, {"text": {TEXT: 1}}, 422, AuditOutcome.FAILURE),
    "crashing": (_crashing, {"text": TEXT}, 500, AuditOutcome.FAILURE),
}


# --- the event type ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ending", ENDINGS.values(), ids=ENDINGS)
def test_a_read_by_post_is_recorded_as_a_read(recorded, ending) -> None:
    handler, body, status_code, outcome = ending
    phi = ar.audit_phi_access("memory", event_type=AuditEventType.PHI_READ)
    with capture_logs() as logs:
        assert _client(_app(phi, handler)).post("/x", json=body).status_code == status_code
    [(event_type, row)] = recorded
    assert (event_type, row["outcome"], row["details"]["status_code"]) == (
        AuditEventType.PHI_READ, outcome, status_code)
    assert row["action"] == "POST /x"
    assert TEXT not in repr(recorded) and TEXT not in repr(logs)


@pytest.mark.parametrize("event_type", [AuditEventType.PHI_READ, AuditEventType.PHI_WRITE, AuditEventType.PHI_DELETE])
def test_each_phi_event_type_is_taken(recorded, event_type) -> None:
    phi = ar.audit_phi_access("memory", event_type=event_type)
    assert _client(_app(phi, lambda: None, method="GET")).get("/x").status_code == 200
    assert [call[0] for call in recorded] == [event_type]


@pytest.mark.parametrize("build", [ar.audit_phi_access, "service"], ids=["user", "service"])
@pytest.mark.parametrize("event_type", [AuditEventType.CONSENT_CHANGED, "phi_read"], ids=["other-event", "text"])
def test_another_event_type_is_refused_when_the_route_is_built(build, event_type) -> None:
    if build == "service":
        build = ar.audit_phi_service_access
    with pytest.raises(ValueError, match="event_type"):
        build("memory", subject=_by_path, event_type=event_type)


# --- the path subject ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("spelling", SPELLINGS.values(), ids=SPELLINGS)
def test_every_spelling_the_route_accepts_gives_the_same_subject(recorded, spelling) -> None:
    def handler(user_id: UUID):
        return {}

    phi = ar.audit_phi_access("memory", subject=_by_path)
    app = _app(phi, handler, path="/p/{user_id}", method="GET")
    assert _client(app).get(f"/p/{spelling}").status_code == 200
    assert _stored(recorded) == (LETTERS, None)


@pytest.mark.parametrize("not_an_id", NOT_IDS)
def test_a_subject_that_is_no_id_names_nobody_and_is_never_stored_or_logged(recorded, not_an_id) -> None:
    phi = ar.audit_phi_access("memory", subject=lambda _request: not_an_id)
    with capture_logs() as logs:
        _client(_app(phi, lambda: None, method="GET")).get("/x")
    assert _stored(recorded) == (None, "subject_not_a_uuid")
    if not_an_id:
        assert not_an_id not in repr(logs)


# --- a service principal -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ending", ENDINGS.values(), ids=ENDINGS)
@pytest.mark.parametrize("acting_for", [None, CALLER, LETTERS], ids=["own-call", "for-another", "for-the-subject"])
def test_a_service_route_writes_the_row_of_the_service(recorded, ending, acting_for) -> None:
    handler, body, status_code, outcome = ending
    phi = ar.audit_phi_service_access(
        "personality", subject=lambda _request: f"urn:uuid:{LETTERS}", event_type=AuditEventType.PHI_READ)
    app = _app(phi, handler, service=AuthenticatedService(service_name=SERVICE, on_behalf_of=acting_for))
    assert _client(app).post("/x", json=body).status_code == status_code
    details: dict = {"method": "POST", "route": "/x", "status_code": status_code}
    if acting_for:
        details["via_service"] = SERVICE
    if acting_for == CALLER:
        details["on_behalf_of"] = CALLER
    assert recorded == [(AuditEventType.PHI_READ, {
        "actor_id": SERVICE, "actor_type": "service", "action": "POST /x", "outcome": outcome,
        "resource_type": "personality", "subject_user_id": LETTERS, "details": details,
    })]


def test_a_service_route_without_an_event_type_takes_it_from_the_method(recorded) -> None:
    phi = ar.audit_phi_service_access("personality", subject=lambda _request: None)
    assert _client(_app(phi, lambda: None)).post("/x").status_code == 200
    [(event_type, row)] = recorded
    assert (event_type, row["subject_user_id"]) == (AuditEventType.PHI_WRITE, None)


def test_a_service_route_without_a_token_writes_no_row(recorded) -> None:
    app = _app(ar.audit_phi_service_access("personality", subject=_by_path), lambda: None)
    app.dependency_overrides.clear()
    assert _client(app).post("/x").status_code == 401
    assert recorded == []


async def test_a_service_request_that_is_cut_off_is_still_audited(recorded) -> None:
    running = asyncio.Event()

    async def handler():
        running.set()
        await asyncio.Event().wait()

    app = _app(ar.audit_phi_service_access("personality", subject=lambda _request: LETTERS), handler)
    messages = [{"type": "http.request", "body": b"", "more_body": False}]

    async def receive():
        if messages:
            return messages.pop()
        await asyncio.Event().wait()

    async def send(_message):
        return None

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": "/x",
             "raw_path": b"/x", "root_path": "", "scheme": "http", "query_string": b"", "headers": [],
             "client": ("test", 1), "server": ("test", 80)}
    request = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(running.wait(), 5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    [(_, row)] = recorded
    assert (row["outcome"], row["details"]["status_code"]) == (AuditOutcome.FAILURE, 500)
