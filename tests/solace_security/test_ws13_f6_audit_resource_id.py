"""WS-13.F6: the shared PHI audit dependency can name the record that a request asked for."""
from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

import solace_security.audit_runtime as ar
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

CALLER = "99999999-2222-4333-8444-555555555555"
SESSION = "abcdefab-2222-4333-8444-5555555abcde"
TEXT = "zzsynthetic private words"


@pytest.fixture
def recorded(monkeypatch) -> list:
    calls: list = []

    async def fake_audit(event_type, **kwargs):
        calls.append((event_type, kwargs))

    monkeypatch.setattr(ar, "audit", fake_audit)
    return calls


def _call(handler, **options) -> int:
    app = FastAPI()
    app.add_api_route("/x", handler, methods=["POST"], dependencies=[Depends(ar.audit_phi_access("memory", **options))])
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=CALLER, token_type=TokenType.ACCESS)
    return TestClient(app, raise_server_exceptions=False).post("/x").status_code


def _row(outcome: AuditOutcome, status_code: int, **more) -> tuple:
    return AuditEventType.PHI_WRITE, {
        "actor_id": CALLER, "actor_type": "user", "action": "POST /x", "outcome": outcome, "resource_type": "memory",
        "subject_user_id": CALLER, "details": {"method": "POST", "route": "/x", "status_code": status_code}} | more


@pytest.mark.parametrize("options", [{}, {"resource_id": lambda _request: None}], ids=["not-given", "names-nothing"])
def test_a_route_that_names_no_record_has_the_row_it_always_had(recorded, options) -> None:
    assert _call(lambda: None, **options) == 200
    assert recorded == [_row(AuditOutcome.SUCCESS, 200)]


@pytest.mark.parametrize("spelling", [SESSION, SESSION.upper(), f"urn:uuid:{SESSION}"])
def test_the_record_is_read_after_the_handler_and_is_canonical(recorded, spelling) -> None:
    found: dict[str, str] = {}

    def refuses():
        found["session"] = spelling
        raise HTTPException(404)

    assert _call(refuses, resource_id=lambda _request: found.get("session")) == 404
    assert recorded == [_row(AuditOutcome.DENIED, 404, resource_id=SESSION)]


def test_a_record_that_is_no_id_is_neither_stored_nor_logged(recorded) -> None:
    with capture_logs() as logs:
        assert _call(lambda: None, resource_id=lambda _request: TEXT) == 200
    assert recorded == [_row(AuditOutcome.SUCCESS, 200)] and TEXT not in repr(logs)


def test_a_record_that_cannot_be_read_costs_neither_the_row_nor_the_reply(recorded) -> None:
    def fails(_request):
        raise KeyError(TEXT)

    with capture_logs() as logs:
        assert _call(lambda: None, resource_id=fails) == 200
    assert recorded == [_row(AuditOutcome.SUCCESS, 200)] and TEXT not in repr(logs)
    assert [entry["error_type"] for entry in logs if entry["event"] == "audit_resource_unknown"] == ["KeyError"]
