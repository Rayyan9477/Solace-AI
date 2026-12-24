"""MVP-091: PHI access is audited per request (actor, subject, route template, status) and the chain is verified."""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
import time

import pytest
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Response, status
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from pydantic import BaseModel
from structlog.contextvars import get_contextvars
from structlog.testing import capture_logs

import solace_security.audit_runtime as ar
from solace_infrastructure.runtime.http import RequestContextMiddleware
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

PATIENT = "11111111-2222-4333-8444-555555555555"
CLINICIAN = "99999999-2222-4333-8444-555555555555"


class _Note(BaseModel):
    text: str


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    async def fake_audit(event_type, **kwargs):
        calls.append((event_type, kwargs))

    monkeypatch.setattr(ar, "audit", fake_audit)
    return calls


def _app(principal):
    app = FastAPI()
    phi = ar.audit_phi_access("therapy_notes", subject=lambda request: request.path_params["user_id"])

    @app.get("/patients/{user_id}/notes")
    async def read_notes(user_id: str, _audit: None = Depends(phi)):
        return {"notes": "PHI BODY"}

    @app.delete("/patients/{user_id}/notes")
    async def delete_notes(user_id: str, _audit: None = Depends(phi)):
        raise HTTPException(status_code=403, detail="not assigned")

    app.dependency_overrides[get_current_user] = lambda: principal
    return app


def _user(user_id=CLINICIAN, **fields):
    return AuthenticatedUser(user_id=user_id, token_type=TokenType.ACCESS, **fields)


def _one_route(handler, *, principal=None, method="GET", dependency=None, **route):
    """An app whose single route ``/x`` runs ``handler`` behind the audit dependency, placed first."""
    app = FastAPI()
    phi = dependency or ar.audit_phi_access("therapy_notes")
    after = route.pop("after", [])
    app.add_api_route("/x", handler, methods=[method], dependencies=[Depends(phi), *after], **route)
    app.dependency_overrides[get_current_user] = lambda: principal or _user()
    return app


def _call(app, method="GET", **kwargs):
    return TestClient(app, raise_server_exceptions=False).request(method, "/x", **kwargs)


# --- the row -------------------------------------------------------------------------------------------------------


def test_mvp_091_phi_read_is_audited_with_route_template(recorded):
    principal = AuthenticatedUser(user_id="clin-1", token_type=TokenType.ACCESS, roles=["clinician"])
    response = TestClient(_app(principal)).get(f"/patients/{PATIENT}/notes")
    assert response.status_code == 200
    [(event_type, kwargs)] = recorded
    assert event_type == AuditEventType.PHI_READ
    assert (kwargs["actor_id"], kwargs["actor_type"], kwargs["subject_user_id"]) == ("clin-1", "user", PATIENT)
    assert (kwargs["outcome"], kwargs["resource_type"]) == (AuditOutcome.SUCCESS, "therapy_notes")
    assert kwargs["action"] == "GET /patients/{user_id}/notes"
    assert kwargs["details"] == {"method": "GET", "route": "/patients/{user_id}/notes", "status_code": 200}
    assert "PHI BODY" not in repr(kwargs)


def test_mvp_091_denied_access_is_audited_as_denied(recorded):
    principal = AuthenticatedUser(user_id="clin-2", token_type=TokenType.ACCESS, roles=["clinician"])
    response = TestClient(_app(principal)).delete(f"/patients/{PATIENT}/notes")
    assert response.status_code == 403
    [(event_type, kwargs)] = recorded
    assert (event_type, kwargs["outcome"], kwargs["details"]["status_code"]) == (
        AuditEventType.PHI_DELETE, AuditOutcome.DENIED, 403,
    )
    assert "not assigned" not in repr(kwargs)


def test_mvp_091_on_behalf_of_service_is_the_actor(recorded):
    principal = AuthenticatedUser(user_id=PATIENT, token_type=TokenType.SERVICE, roles=["user"],
                                  metadata={"via_service": "orchestrator-service"})
    TestClient(_app(principal)).get(f"/patients/{PATIENT}/notes")
    [(_, kwargs)] = recorded
    assert (kwargs["actor_type"], kwargs["actor_id"]) == ("service", "orchestrator-service")
    assert kwargs["details"]["via_service"] == "orchestrator-service"


def test_mvp_091_the_via_service_field_names_the_actor_and_the_user_stays_the_subject(recorded):
    principal = AuthenticatedUser(user_id=PATIENT, token_type=TokenType.SERVICE, via_service="memory-service")
    _call(_one_route(lambda: None, principal=principal))
    [(_, kwargs)] = recorded
    assert (kwargs["actor_type"], kwargs["actor_id"], kwargs["subject_user_id"]) == ("service", "memory-service", PATIENT)


def test_mvp_091_a_user_token_cannot_put_a_service_in_its_place(recorded):
    """The metadata of a user token comes from its claims; only a service token names a calling service."""
    principal = _user(metadata={"via_service": "orchestrator-service"})
    _call(_one_route(lambda: None, principal=principal))
    [(_, kwargs)] = recorded
    assert (kwargs["actor_type"], kwargs["actor_id"]) == ("user", CLINICIAN)
    assert "via_service" not in kwargs["details"]


@pytest.mark.parametrize("refused", [True, False])
@pytest.mark.parametrize(("subject", "named"), [
    pytest.param(PATIENT, CLINICIAN, id="another-person"),
    pytest.param(None, CLINICIAN, id="no-subject"),
    pytest.param("not-a-uuid", CLINICIAN, id="a-subject-the-row-cannot-hold"),
    pytest.param(CLINICIAN, None, id="the-same-user"),
    pytest.param(CLINICIAN.replace("-", "").upper(), None, id="the-same-user-in-another-form"),
])
def test_mvp_091_a_service_call_names_the_user_behind_it(recorded, subject, named, refused):
    """The actor is the service, so the row must say who asked when its subject column does not."""
    def handler():
        if refused:
            raise HTTPException(status_code=403)

    # The two forms of a service principal: via_service as a field and in the metadata.
    for form in ({"via_service": "orchestrator-service"}, {"metadata": {"via_service": "orchestrator-service"}}):
        recorded.clear()
        principal = AuthenticatedUser(user_id=CLINICIAN, token_type=TokenType.SERVICE, **form)
        _call(_one_route(handler, principal=principal,
                         dependency=ar.audit_phi_access("therapy_notes", subject=lambda _request: subject)))
        [(_, kwargs)] = recorded
        assert (kwargs["actor_id"], kwargs["actor_type"]) == ("orchestrator-service", "service")
        assert kwargs["subject_user_id"] == subject
        assert kwargs["outcome"] == (AuditOutcome.DENIED if refused else AuditOutcome.SUCCESS)
        assert kwargs["details"].get("on_behalf_of") == named
        assert ar.sanitize_details(kwargs["details"]) == kwargs["details"]  # the key and the id reach the row


def test_mvp_091_a_service_call_with_a_failing_subject_names_the_user(recorded):
    def subject(_request):
        raise KeyError("Jane Roe")

    principal = AuthenticatedUser(user_id=CLINICIAN, token_type=TokenType.SERVICE, via_service="orchestrator-service")
    _call(_one_route(lambda: None, principal=principal, dependency=ar.audit_phi_access("memory", subject=subject)))
    [(_, kwargs)] = recorded
    assert (kwargs["subject_user_id"], kwargs["details"].get("on_behalf_of")) == (None, CLINICIAN)


def test_mvp_091_a_user_token_has_no_user_behind_it(recorded):
    """The actor is the user already."""
    _call(_one_route(lambda: None, principal=_user(),
                     dependency=ar.audit_phi_access("therapy_notes", subject=lambda _request: PATIENT)))
    [(_, kwargs)] = recorded
    assert (kwargs["actor_id"], kwargs["subject_user_id"]) == (CLINICIAN, PATIENT)
    assert "on_behalf_of" not in kwargs["details"]


@pytest.mark.parametrize(("method", "event_type"), [
    ("GET", AuditEventType.PHI_READ), ("HEAD", AuditEventType.PHI_READ), ("DELETE", AuditEventType.PHI_DELETE),
    ("POST", AuditEventType.PHI_WRITE), ("PUT", AuditEventType.PHI_WRITE), ("PATCH", AuditEventType.PHI_WRITE),
])
def test_mvp_091_the_method_gives_the_event_type(recorded, method, event_type):
    _call(_one_route(lambda: None, method=method), method)
    assert [(call[0], call[1]["action"]) for call in recorded] == [(event_type, f"{method} /x")]


@pytest.mark.parametrize(("code", "outcome"), [
    (400, AuditOutcome.FAILURE), (401, AuditOutcome.DENIED), (403, AuditOutcome.DENIED), (404, AuditOutcome.DENIED),
    (409, AuditOutcome.FAILURE), (503, AuditOutcome.FAILURE), (304, AuditOutcome.SUCCESS),
])
def test_mvp_091_a_raised_status_gives_the_outcome_and_reaches_the_client(recorded, code, outcome):
    def handler():
        raise HTTPException(status_code=code)

    assert _call(_one_route(handler)).status_code == code
    [(_, kwargs)] = recorded
    assert (kwargs["outcome"], kwargs["details"]["status_code"]) == (outcome, code)


def test_mvp_091_an_unexpected_error_is_a_failure_and_is_raised_unchanged(recorded):
    error = RuntimeError("patient Jane Roe")

    def handler():
        raise error

    with pytest.raises(RuntimeError) as raised:
        TestClient(_one_route(handler)).get("/x")
    assert raised.value is error
    [(_, kwargs)] = recorded
    assert (kwargs["outcome"], kwargs["details"]["status_code"]) == (AuditOutcome.FAILURE, 500)
    assert "Jane" not in repr(kwargs)


def test_mvp_091_an_invalid_body_is_recorded_as_422(recorded):
    def handler(note: _Note):
        return None

    assert _call(_one_route(handler, method="POST"), "POST", json={"text": {"PHI": 1}}).status_code == 422
    [(event_type, kwargs)] = recorded
    assert (event_type, kwargs["outcome"], kwargs["details"]["status_code"]) == (
        AuditEventType.PHI_WRITE, AuditOutcome.FAILURE, 422)
    assert "PHI" not in repr(kwargs["details"])


def test_mvp_091_a_refusal_by_a_later_dependency_is_recorded(recorded):
    def refuse():
        raise HTTPException(status_code=403)

    assert _call(_one_route(lambda: None, after=[Depends(refuse)])).status_code == 403
    [(_, kwargs)] = recorded
    assert (kwargs["outcome"], kwargs["details"]["status_code"]) == (AuditOutcome.DENIED, 403)


def test_mvp_091_the_declared_status_of_the_route_is_recorded(recorded):
    assert _call(_one_route(lambda: None, method="POST", status_code=status.HTTP_201_CREATED), "POST").status_code == 201
    assert recorded[0][1]["details"]["status_code"] == 201


@pytest.mark.parametrize(("code", "outcome"), [
    (202, AuditOutcome.SUCCESS), (403, AuditOutcome.DENIED), (404, AuditOutcome.DENIED), (503, AuditOutcome.FAILURE),
])
@pytest.mark.parametrize("declared", [None, 201])
def test_mvp_091_a_status_set_on_the_injected_response_is_recorded(recorded, declared, code, outcome):
    """The client gets that status, not the declared one of the route."""
    def handler(response: Response):
        response.status_code = code

    assert _call(_one_route(handler, status_code=declared)).status_code == code
    [(_, kwargs)] = recorded
    assert (kwargs["outcome"], kwargs["details"]["status_code"]) == (outcome, code)


def test_mvp_091_a_status_set_by_a_later_dependency_is_recorded(recorded):
    def gone(response: Response):
        response.status_code = 404

    assert _call(_one_route(lambda: None, after=[Depends(gone)])).status_code == 404
    assert recorded[0][1]["details"]["status_code"] == 404


def test_mvp_091_a_raised_status_wins_over_the_injected_response(recorded):
    def handler(response: Response):
        response.status_code = 202
        raise HTTPException(status_code=403)

    assert _call(_one_route(handler)).status_code == 403
    [(_, kwargs)] = recorded
    assert (kwargs["outcome"], kwargs["details"]["status_code"]) == (AuditOutcome.DENIED, 403)


def test_mvp_091_without_a_caller_there_is_no_row(recorded):
    app = _one_route(lambda: None)
    app.dependency_overrides.clear()
    assert _call(app).status_code == 401
    assert recorded == []


def test_mvp_091_one_dependency_on_router_and_route_writes_one_row(recorded):
    phi = ar.audit_phi_access("therapy_notes")
    router = APIRouter(prefix="/api/v1", dependencies=[Depends(phi)])
    router.add_api_route("/x/{item_id}", lambda: None, dependencies=[Depends(phi)])
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: _user()
    assert TestClient(app).get("/api/v1/x/7").status_code == 200
    assert [call[1]["details"]["route"] for call in recorded] == ["/api/v1/x/{item_id}"]


async def test_mvp_091_without_a_route_the_raw_path_is_not_recorded(recorded):
    """A raw path holds ids, and the trail is never erased."""
    request = ar.Request({"type": "http", "method": "GET", "path": "/patients/jane.roe@example.com", "headers": [],
                          "query_string": b"", "path_params": {}})
    access = contextlib.asynccontextmanager(ar.audit_phi_access("therapy_notes"))
    async with access(request, Response(), _user()):
        pass
    [(_, kwargs)] = recorded
    assert (kwargs["action"], kwargs["details"]["route"]) == ("GET __unmatched__", "__unmatched__")
    assert "jane" not in repr(kwargs)


# --- the subject ---------------------------------------------------------------------------------------------------


def test_mvp_091_the_caller_is_the_subject_by_default(recorded):
    _call(_one_route(lambda: None, principal=_user(PATIENT)))
    assert recorded[0][1]["subject_user_id"] == PATIENT


@pytest.mark.parametrize("refused", [False, True])
def test_mvp_091_the_subject_is_read_after_the_handler(recorded, refused):
    """A route that takes the patient from its body can only name them while it runs (WS-17.14)."""
    found = {}

    async def handler():
        found["subject"] = PATIENT
        if refused:
            raise HTTPException(status_code=403)

    _call(_one_route(handler, dependency=ar.audit_phi_access("memory", subject=lambda _request: found.get("subject"))))
    [(_, kwargs)] = recorded
    assert (kwargs["actor_id"], kwargs["subject_user_id"]) == (CLINICIAN, PATIENT)


def test_mvp_091_a_failing_subject_does_not_lose_the_row_or_the_reply(recorded):
    def subject(_request):
        raise KeyError("Jane Roe")

    with capture_logs() as logs:
        response = _call(_one_route(lambda: None, dependency=ar.audit_phi_access("memory", subject=subject)))
    assert response.status_code == 200
    [(_, kwargs)] = recorded
    assert (kwargs["subject_user_id"], kwargs["outcome"]) == (None, AuditOutcome.SUCCESS)
    [line] = [entry for entry in logs if entry["event"] == "audit_subject_unknown"]
    assert (line["log_level"], line["error_type"]) == ("warning", "KeyError")
    assert "Jane" not in repr(logs)


# --- the reply never depends on the audit --------------------------------------------------------------------------


async def _asgi(app, sent, receive=None):
    async def wait_for_disconnect():
        await asyncio.Event().wait()

    async def send(message):
        sent.append(message["type"])

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "path": "/x",
             "raw_path": b"/x", "root_path": "", "scheme": "http", "query_string": b"", "headers": [],
             "client": ("test", 1), "server": ("test", 80)}
    await app(scope, receive or wait_for_disconnect, send)


async def test_mvp_091_the_reply_is_sent_before_the_row_is_written(monkeypatch):
    sent, at_audit = [], []

    async def fake_audit(_event_type, **_kwargs):
        at_audit.extend(sent)

    monkeypatch.setattr(ar, "audit", fake_audit)
    await _asgi(_one_route(lambda: None), sent)
    assert at_audit == ["http.response.start", "http.response.body"]


async def test_mvp_091_a_hung_audit_holds_a_refusal_for_a_second_at_most(monkeypatch):
    """An error reply is sent after the dependency has ended, so its audit has a limit; the write goes on."""
    finished, release = [], asyncio.Event()

    async def slow_audit(_event_type, **_kwargs):
        await release.wait()
        finished.append(True)

    def refuse():
        raise HTTPException(status_code=403)

    monkeypatch.setattr(ar, "audit", slow_audit)
    sent = []
    started = time.monotonic()
    await asyncio.wait_for(_asgi(_one_route(refuse), sent), 10)
    assert time.monotonic() - started < 3
    assert sent == ["http.response.start", "http.response.body"]
    release.set()
    await asyncio.sleep(0.05)
    assert finished == [True]


async def test_mvp_091_a_request_that_is_cut_off_is_still_audited(recorded):
    running = asyncio.Event()

    async def handler():
        running.set()
        await asyncio.Event().wait()

    request = asyncio.create_task(_asgi(_one_route(handler), []))
    await asyncio.wait_for(running.wait(), 5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    [(_, kwargs)] = recorded
    assert (kwargs["outcome"], kwargs["details"]["status_code"]) == (AuditOutcome.FAILURE, 500)


async def test_mvp_091_the_row_keeps_the_request_id(monkeypatch):
    """The row is written after the reply; the log context must still hold the ids then."""
    seen = []

    async def fake_audit(_event_type, **_kwargs):
        seen.append(get_contextvars().get("request_id"))

    monkeypatch.setattr(ar, "audit", fake_audit)
    app = _one_route(lambda: None)
    app.add_middleware(RequestContextMiddleware, service_name="memory-service")
    response = TestClient(app).get("/x")
    assert seen == [response.headers["x-request-id"]]


# --- the verifier --------------------------------------------------------------------------------------------------


def _gauge(name):
    return REGISTRY.get_sample_value(f"solace_audit_chain_{name}")


class _Chain:
    """verify_chain over a table of (chain_seq, event_hash).

    ``fault`` makes the full check fail, or raise; ``lookup_error`` makes the lookup of the last tip raise.
    """

    def __init__(self, *rows):
        self.rows = list(rows)
        self.fault = None
        self.lookup_error = None
        self.full_checks = 0

    async def verify(self, start_seq=None, end_seq=None):
        full = start_seq is None and end_seq is None
        self.full_checks += full
        if full and isinstance(self.fault, Exception):
            raise self.fault
        if not full and self.lookup_error is not None:
            raise self.lookup_error
        in_range = [row for row in self.rows if end_seq is None or row[0] <= end_seq]
        tip_seq, tip_hash = in_range[-1] if in_range else (None, None)
        if full and self.fault:
            return ar.ChainVerification(False, 1, self.fault, "hash_mismatch", tip_seq, tip_hash)
        return ar.ChainVerification(True, len(in_range), None, "ok", tip_seq, tip_hash)


@contextlib.asynccontextmanager
async def _verifier(monkeypatch, chain, **kwargs):
    monkeypatch.setattr(ar, "verify_chain", chain.verify)
    stop = asyncio.Event()
    task = asyncio.create_task(ar.audit_chain_verifier(stop_event=stop, **{"interval_seconds": 0.01, **kwargs}))
    try:
        yield task
    finally:
        stop.set()
        await asyncio.wait_for(task, 5)


async def _more_checks(chain, count=2):
    """``count`` more full checks have begun, so at least one more has ended and set the gauges."""
    wanted = chain.full_checks + count
    async with asyncio.timeout(5):
        while chain.full_checks < wanted:
            await asyncio.sleep(0.001)


def test_mvp_091_the_chain_is_checked_nightly_by_default():
    """D-10. A short default would hash the whole trail again and again."""
    parameters = inspect.signature(ar.audit_chain_verifier).parameters
    assert {name: value.default for name, value in parameters.items()} == {
        "interval_seconds": 86400.0, "stop_event": None}


async def test_mvp_091_chain_verifier_sets_gauges(monkeypatch):
    bad = ar.ChainVerification(ok=False, checked=3, first_bad_seq=2, reason="hash_mismatch", tip_seq=3, tip_hash="a" * 64)

    async def fake_verify(start_seq=None, end_seq=None):
        return bad

    monkeypatch.setattr(ar, "verify_chain", fake_verify)
    stop = asyncio.Event()
    with capture_logs() as logs:
        task = asyncio.create_task(ar.audit_chain_verifier(interval_seconds=0.01, stop_event=stop))
        await asyncio.sleep(0.05)
        stop.set()
        await task
    assert REGISTRY.get_sample_value("solace_audit_chain_verify_ok") == 0.0
    assert REGISTRY.get_sample_value("solace_audit_chain_tip_seq") == 3.0
    line = next(entry for entry in logs if entry["event"] == "audit_chain_verify_failed")
    assert (line["log_level"], line["first_bad_seq"], line["reason"]) == ("critical", 2, "hash_mismatch")


async def test_mvp_091_an_intact_growing_chain_stays_ok(monkeypatch):
    chain = _Chain((1, "h1"))
    with capture_logs() as logs:
        async with _verifier(monkeypatch, chain):
            await _more_checks(chain)
            chain.rows.append((3, "h3"))  # a failed write leaves a gap
            await _more_checks(chain, 3)
    assert (_gauge("verify_ok"), _gauge("tip_seq")) == (1.0, 3.0)
    assert not [entry for entry in logs if entry["log_level"] in ("critical", "error")]


async def test_mvp_091_an_empty_trail_is_ok_with_tip_zero(monkeypatch):
    chain = _Chain()
    async with _verifier(monkeypatch, chain):
        await _more_checks(chain)
    assert (_gauge("verify_ok"), _gauge("tip_seq")) == (1.0, 0.0)


@pytest.mark.parametrize(("after", "tip"), [
    ([(1, "h1")], 1.0),  # the last rows deleted
    ([], 0.0),  # all rows deleted
    ([(1, "h1"), (3, "h3x")], 3.0),  # the last row signed again
    ([(1, "h1"), (4, "h4")], 4.0),  # the last row deleted, and a new one added since
])
async def test_mvp_091_a_tip_that_is_gone_or_changed_is_reported(monkeypatch, after, tip):
    """The rows left verify, so only the memory of the last tip shows it."""
    chain = _Chain((1, "h1"), (3, "h3"))
    seen = []
    real_set = ar.AUDIT_CHAIN_VERIFY_OK.set
    monkeypatch.setattr(ar.AUDIT_CHAIN_VERIFY_OK, "set", lambda value: (seen.append(value), real_set(value)))
    with capture_logs() as logs:
        async with _verifier(monkeypatch, chain):
            await _more_checks(chain)
            assert _gauge("verify_ok") == 1.0
            seen.clear()
            chain.rows[:] = after
            await _more_checks(chain, 3)
    assert 0.0 in seen
    assert _gauge("tip_seq") == tip
    failures = [entry for entry in logs if entry["event"] == "audit_chain_verify_failed"]
    assert [(entry["reason"], entry["first_bad_seq"], entry["log_level"]) for entry in failures] == [
        ("tip_regressed", 3, "critical")]  # once: a restore is one alert, then the new tip counts


async def test_mvp_091_a_broken_chain_also_says_that_its_tip_is_gone(monkeypatch):
    chain = _Chain((1, "h1"), (3, "h3"))
    with capture_logs() as logs:
        async with _verifier(monkeypatch, chain):
            await _more_checks(chain)
            chain.rows.pop()
            chain.fault = 1
            await _more_checks(chain)
    first = next(entry for entry in logs if entry["event"] == "audit_chain_verify_failed")
    assert (first["reason"], first["first_bad_seq"], first["tip_regressed"]) == ("hash_mismatch", 1, True)


async def test_mvp_091_a_broken_chain_is_reported_when_the_tip_lookup_fails(monkeypatch):
    """The break is proven; a database error in the second query must not turn it into "unknown"."""
    monkeypatch.setattr(ar, "_VERIFY_RETRY_S", 0.01)
    chain = _Chain((1, "h1"), (3, "h3"))
    with capture_logs() as logs:
        async with _verifier(monkeypatch, chain):
            await _more_checks(chain)
            chain.rows[:] = [(1, "h1"), (4, "h4")]
            chain.fault = 1
            chain.lookup_error = ConnectionError("password=secret db down")
            await _more_checks(chain)
            assert (_gauge("verify_ok"), _gauge("tip_seq")) == (0.0, 4.0)
            chain.fault = chain.lookup_error = None  # the old tip is not forgotten
            await _more_checks(chain)
    failures = [entry for entry in logs if entry["event"] == "audit_chain_verify_failed"]
    assert (failures[0]["log_level"], failures[0]["reason"], failures[0]["first_bad_seq"]) == (
        "critical", "hash_mismatch", 1)
    assert failures[0]["tip_regressed"] is None  # not known
    assert (failures[-1]["reason"], failures[-1]["first_bad_seq"]) == ("tip_regressed", 3)
    errors = [entry for entry in logs if entry["event"] == "audit_chain_verify_error"]
    assert (errors[0]["log_level"], errors[0]["error_type"]) == ("error", "ConnectionError")
    assert "secret" not in repr(logs)


async def test_mvp_091_a_failed_tip_lookup_is_tried_again_soon(monkeypatch):
    """Broken or not: whether the tail was cut is still open, so the next check does not wait for a day."""
    monkeypatch.setattr(ar, "_VERIFY_RETRY_S", 0.01)
    chain = _Chain((1, "h1"))

    async def first_check_then_slow_interval(start_seq=None, end_seq=None):
        result = await chain.verify(start_seq, end_seq)
        if chain.full_checks == 1:
            chain.rows.append((2, "h2"))
            chain.fault, chain.lookup_error = 1, ConnectionError()
        return result

    pauses = []
    real_wait_for = asyncio.wait_for

    async def wait_for(awaitable, timeout):
        pauses.append(timeout)
        return await real_wait_for(awaitable, min(timeout, 0.01))

    monkeypatch.setattr(ar, "verify_chain", first_check_then_slow_interval)
    stop = asyncio.Event()
    with monkeypatch.context() as patched:
        patched.setattr(ar.asyncio, "wait_for", wait_for)
        task = asyncio.create_task(ar.audit_chain_verifier(interval_seconds=3600, stop_event=stop))
        await _more_checks(chain, 3)
    stop.set()
    await asyncio.wait_for(task, 5)
    assert pauses[:2] == [3600, 0.01]


async def test_mvp_091_a_good_chain_with_a_failed_tip_lookup_is_unknown(monkeypatch):
    monkeypatch.setattr(ar, "_VERIFY_RETRY_S", 0.01)
    chain = _Chain((1, "h1"), (3, "h3"))
    with capture_logs() as logs:
        async with _verifier(monkeypatch, chain):
            await _more_checks(chain)
            chain.rows[:] = [(1, "h1"), (4, "h4")]
            chain.lookup_error = ConnectionError()
            await _more_checks(chain)
            assert math.isnan(_gauge("verify_ok")) and math.isnan(_gauge("tip_seq"))
            assert not [entry for entry in logs if entry["event"] == "audit_chain_verify_failed"]
            chain.lookup_error = None
            await _more_checks(chain)
    assert [entry["reason"] for entry in logs if entry["event"] == "audit_chain_verify_failed"] == ["tip_regressed"]


async def test_mvp_091_a_check_that_cannot_run_is_unknown_and_is_tried_again_soon(monkeypatch):
    assert ar._VERIFY_RETRY_S == 300
    monkeypatch.setattr(ar, "_VERIFY_RETRY_S", 0.01)
    chain = _Chain((3, "h3"))
    chain.fault = ConnectionError("password=secret db down")
    with capture_logs() as logs:
        async with _verifier(monkeypatch, chain, interval_seconds=3600):
            await _more_checks(chain, 3)
            assert math.isnan(_gauge("verify_ok")) and math.isnan(_gauge("tip_seq"))
            chain.fault = None
            async with asyncio.timeout(5):
                while _gauge("verify_ok") != 1.0:
                    await asyncio.sleep(0.001)
    errors = [entry for entry in logs if entry["event"] == "audit_chain_verify_error"]
    assert (errors[0]["log_level"], errors[0]["error_type"]) == ("error", "ConnectionError")
    assert "secret" not in repr(logs)


async def test_mvp_091_a_check_that_cannot_run_does_not_forget_the_tip(monkeypatch):
    chain = _Chain((1, "h1"), (3, "h3"))
    with capture_logs() as logs:
        async with _verifier(monkeypatch, chain):
            await _more_checks(chain)
            chain.fault = ConnectionError()
            await _more_checks(chain)
            chain.rows.pop()
            chain.fault = None
            await _more_checks(chain)
    assert [entry["reason"] for entry in logs if entry["event"] == "audit_chain_verify_failed"] == ["tip_regressed"]


async def test_mvp_091_an_unconfigured_trail_is_not_ok_and_is_tried_again_soon(monkeypatch):
    monkeypatch.setattr(ar, "_VERIFY_RETRY_S", 0.01)
    ar.reset_audit_runtime()
    stop = asyncio.Event()
    with capture_logs() as logs:
        task = asyncio.create_task(ar.audit_chain_verifier(interval_seconds=3600, stop_event=stop))
        async with asyncio.timeout(5):
            while len([entry for entry in logs if entry["event"] == "audit_chain_verify_failed"]) < 2:
                await asyncio.sleep(0.001)
        stop.set()
        await task
    assert _gauge("verify_ok") == 0.0
    assert math.isnan(_gauge("tip_seq"))
    assert {entry.get("reason") for entry in logs if entry["event"] == "audit_chain_verify_failed"} == {"not_configured"}


async def test_mvp_091_a_good_check_waits_the_interval_and_a_stop_does_not(monkeypatch):
    monkeypatch.setattr(ar, "_VERIFY_RETRY_S", 0.01)  # only for a check that could not run
    chain = _Chain((1, "h1"))
    started = time.monotonic()
    async with _verifier(monkeypatch, chain, interval_seconds=3600) as task:
        await _more_checks(chain, 1)
        await asyncio.sleep(0.05)
        assert not task.done()
    assert (chain.full_checks, time.monotonic() - started < 2) == (1, True)


async def test_mvp_091_without_a_stop_event_a_cancel_ends_it(monkeypatch):
    chain = _Chain((1, "h1"))
    monkeypatch.setattr(ar, "verify_chain", chain.verify)
    task = asyncio.create_task(ar.audit_chain_verifier(interval_seconds=0.01))
    await _more_checks(chain)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
