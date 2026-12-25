"""WS-13.F5: every reading of a person's crisis risk, and every escalation, leaves one access audit row.

The answers and errors of the domain service are stand-ins; the routes, the tokens and the permissions are real.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import services.safety_service.src.main as service_main
from services.safety_service.src.api import router
from services.safety_service.src.domain.escalation import EscalationNotRecordedError, EscalationResult
from services.safety_service.src.domain.service import (
    CrisisDetectionResult,
    SafetyAssessmentResult,
    SafetyCheckResult,
    SafetyService,
)
from solace_common.enums import CrisisLevel
from solace_infrastructure.runtime import create_service_app
from solace_security import audit_runtime as ar
from solace_security import middleware
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceTokenManager

SETTINGS = AuthSettings(secret_key="test-secret-key-for-ws13-f5-at-least-32-chars")
PREFIX = "/api/v1/safety"
PATIENT, OTHER = "abcdefab-2222-4333-8444-5555555abcde", "22222222-2222-4333-8444-555555555555"
MARKER = "zzsyntheticmarker"
ORCHESTRATOR, SAFETY = "orchestrator-service", "safety-service"

# (method, path below the prefix): the caller, the event type, the method of the domain service, the success status.
AUDITED = {
    ("POST", "/check"): (ORCHESTRATOR, AuditEventType.PHI_WRITE, "check_safety", 200),
    ("POST", "/escalate"): (SAFETY, AuditEventType.PHI_WRITE, "escalate", 201),
    ("POST", "/assess"): (ORCHESTRATOR, AuditEventType.PHI_READ, "assess_safety", 200),
    ("POST", "/detect-crisis"): (ORCHESTRATOR, AuditEventType.PHI_READ, "detect_crisis", 200),
}
NO_ROW = {
    ("POST", "/filter-output"): "gives the caller's own reply back, with fixed resources; reads nothing about the person",
    ("GET", "/resources"): "the fixed crisis resources",
    ("GET", "/status"): "operational counts of the service, no user",
}
PROBES = {"/live", "/ready", "/health", "/metrics", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
every_audited_route = pytest.mark.parametrize("route", AUDITED, ids=lambda route: route[1].strip("/"))


def _body(path: str, user_id: str = PATIENT) -> dict:
    return {"user_id": user_id, **{
        "/check": {"content": MARKER},
        "/escalate": {"crisis_level": "HIGH", "reason": MARKER},
        "/assess": {"messages": [MARKER]},
        "/detect-crisis": {"content": MARKER},
    }[path]}


def _domain_service() -> MagicMock:
    service = MagicMock(spec=SafetyService)
    service.check_safety = AsyncMock(return_value=SafetyCheckResult(
        is_safe=False, crisis_level=CrisisLevel.CRITICAL, risk_score=Decimal("0.9"), categories=[MARKER],
        recommended_action="escalate", detection_time_ms=1, detection_layer=1))
    service.detect_crisis = AsyncMock(return_value=CrisisDetectionResult(
        crisis_detected=True, crisis_level=CrisisLevel.CRITICAL, trigger_indicators=[MARKER], confidence=Decimal("0.9"),
        detection_layers_triggered=[1], detection_time_ms=1))
    service.assess_safety = AsyncMock(return_value=SafetyAssessmentResult(
        assessment_id=uuid4(), overall_risk_level=CrisisLevel.CRITICAL, overall_risk_score=Decimal("0.9"),
        message_assessments=[], recommendations=[MARKER], requires_intervention=True))
    service.escalate = AsyncMock(return_value=EscalationResult(
        escalation_id=uuid4(), status="PENDING", priority="HIGH", notification_sent=False, actions_taken=[],
        resources_provided=True))
    return service


@pytest.fixture
def world(monkeypatch):
    jwt_manager, rows = JWTManager(SETTINGS, token_blacklist=InMemoryTokenBlacklist()), []
    monkeypatch.setattr(middleware, "_get_jwt_manager", lambda: jwt_manager)

    async def record(event_type, **kwargs):
        rows.append((event_type, kwargs))

    monkeypatch.setattr(ar, "audit", record)
    app = FastAPI()
    app.include_router(router, prefix=PREFIX)
    app.state.safety_service = service = _domain_service()
    client, tokens = TestClient(app, raise_server_exceptions=False), ServiceTokenManager(auth_settings=SETTINGS)

    def headers(name: str, **kwargs) -> dict[str, str]:
        return {"Authorization": f"Bearer {tokens.create_service_token(name, **kwargs).token}"}

    def call(route, *, caller: str | None = None, body: dict | None = None, **token):
        method, path = route
        return client.request(method, PREFIX + path, json=_body(path) if body is None else body,
                              headers=headers(caller or AUDITED[route][0], **token))

    return SimpleNamespace(app=app, client=client, service=service, rows=rows, call=call, headers=headers)


def _row(world, route, *, actor: str, subject: str | None, outcome: AuditOutcome, status_code: int) -> dict:
    method, path = route
    [(event_type, row)] = world.rows
    assert event_type is AUDITED[route][1]
    assert (row["actor_type"], row["actor_id"], row["subject_user_id"]) == ("service", actor, subject)
    assert (row["outcome"], row["resource_type"], row["action"]) == (outcome, "safety", f"{method} {PREFIX}{path}")
    assert row["details"]["status_code"] == status_code
    assert ar.sanitize_details(row["details"]) == row["details"]
    assert MARKER not in repr(row) and "CRITICAL" not in repr(row)
    return row


def test_every_route_of_the_running_service_is_audited_or_says_why_not() -> None:
    routes = {(method, route.path) for route in service_main.app.routes if route.path not in PROBES
              for method in route.methods}
    assert routes == {(method, PREFIX + path) for method, path in (*AUDITED, *NO_ROW)}
    assert not set(AUDITED) & set(NO_ROW)


@every_audited_route
def test_a_request_leaves_one_row_that_names_the_patient_and_the_calling_service(world, route) -> None:
    caller, _, _, status_code = AUDITED[route]
    assert world.call(route).status_code == status_code
    row = _row(world, route, actor=caller, subject=PATIENT, outcome=AuditOutcome.SUCCESS, status_code=status_code)
    assert not {"via_service", "on_behalf_of"} & set(row["details"])


def test_a_repeated_turn_leaves_a_row_each_time(world) -> None:
    for _ in range(2):
        assert world.call(("POST", "/check"), body={**_body("/check"), "turn_id": "1"}).status_code == 200
    assert [row["subject_user_id"] for _, row in world.rows] == [PATIENT, PATIENT]


@every_audited_route
def test_a_service_without_the_permission_leaves_one_denied_row(world, route) -> None:
    """The permission is checked before the handler reads the body, so the row names the service and no person."""
    caller = "therapy-service"
    assert world.call(route, caller=caller).status_code == 403
    _row(world, route, actor=caller, subject=None, outcome=AuditOutcome.DENIED, status_code=403)


@every_audited_route
def test_without_a_token_there_is_no_row(world, route) -> None:
    assert world.client.request(route[0], PREFIX + route[1], json=_body(route[1])).status_code == 401
    assert world.rows == []


@every_audited_route
def test_an_invalid_body_is_one_failure_row_without_a_person(world, route) -> None:
    assert world.call(route, body=_body(route[1], MARKER)).status_code == 422
    _row(world, route, actor=AUDITED[route][0], subject=None, outcome=AuditOutcome.FAILURE, status_code=422)


@every_audited_route
def test_an_error_is_one_failure_row_that_names_the_patient(world, route) -> None:
    getattr(world.service, AUDITED[route][2]).side_effect = RuntimeError(MARKER)
    assert world.call(route).status_code == 500
    _row(world, route, actor=AUDITED[route][0], subject=PATIENT, outcome=AuditOutcome.FAILURE, status_code=500)


def test_an_escalation_that_may_not_have_been_stored_is_a_failure_row_that_names_the_patient(world) -> None:
    route = ("POST", "/escalate")
    world.service.escalate.side_effect = EscalationNotRecordedError()
    assert world.call(route).status_code == 503
    _row(world, route, actor=SAFETY, subject=PATIENT, outcome=AuditOutcome.FAILURE, status_code=503)


def test_a_check_for_the_user_of_the_token_says_through_whom_and_another_user_is_named(world) -> None:
    route = ("POST", "/check")
    assert world.call(route, on_behalf_of=PATIENT).status_code == 200
    row = _row(world, route, actor=ORCHESTRATOR, subject=PATIENT, outcome=AuditOutcome.SUCCESS, status_code=200)
    assert row["details"]["via_service"] == ORCHESTRATOR and "on_behalf_of" not in row["details"]
    world.rows.clear()
    assert world.call(route, on_behalf_of=OTHER).status_code == 200
    row = _row(world, route, actor=ORCHESTRATOR, subject=PATIENT, outcome=AuditOutcome.SUCCESS, status_code=200)
    assert row["details"]["on_behalf_of"] == OTHER


@every_audited_route
async def test_requests_at_the_same_time_keep_their_own_patient(world, route) -> None:
    caller, _, method, status_code = AUDITED[route]
    answer, both = getattr(world.service, method).return_value, asyncio.Barrier(2)

    async def wait_for_the_other(**_kwargs):
        await both.wait()
        return answer

    getattr(world.service, method).side_effect = wait_for_the_other
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=world.app), base_url="http://test") as client:
        async with asyncio.timeout(20):
            answers = await asyncio.gather(*(
                client.request(route[0], PREFIX + route[1], json=_body(route[1], user), headers=world.headers(caller))
                for user in (PATIENT, OTHER)))
    assert {response.status_code for response in answers} == {status_code}
    assert {row["subject_user_id"] for _, row in world.rows} == {PATIENT, OTHER}


async def test_a_hanging_audit_trail_never_holds_back_a_crisis_answer(world, monkeypatch) -> None:
    """Behind the middleware of the running service. The trail never answers, so a slow machine proves the same."""
    @asynccontextmanager
    async def no_lifespan(_app):
        yield

    release, writing, answered, sent = asyncio.Event(), asyncio.Event(), asyncio.Event(), []
    begun_before_the_answer = []

    async def hangs(event_type, **kwargs):
        writing.set()
        await release.wait()

    monkeypatch.setattr(ar, "audit", hangs)
    app = create_service_app(service_main.SPEC, lifespan=no_lifespan, routers=[(router, PREFIX)], title="probe")
    app.state.safety_service = world.service
    path, body = f"{PREFIX}/check", json.dumps(_body("/check")).encode()

    async def receive():
        if not sent:
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.Event().wait()

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            begun_before_the_answer.append(writing.is_set())
            answered.set()

    headers = {**world.headers(ORCHESTRATOR), "content-type": "application/json", "content-length": str(len(body))}
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
             "client": ("127.0.0.1", 1), "server": ("test", 80)}
    request = asyncio.create_task(app(scope, receive, send))
    try:
        async with asyncio.timeout(20):
            await answered.wait()
            await writing.wait()
        assert begun_before_the_answer == [False]
        assert sent[0]["status"] == 200 and not release.is_set()
        assert json.loads(b"".join(m.get("body", b"") for m in sent))["crisis_level"] == "CRITICAL"
    finally:
        release.set()
        await asyncio.wait_for(request, 5)
