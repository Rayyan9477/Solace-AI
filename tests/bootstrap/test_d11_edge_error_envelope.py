"""D-11: edge HTTP errors use {error:{code,message,request_id}}; internal services keep {detail}."""
from contextlib import asynccontextmanager

import pytest
from fastapi import APIRouter, HTTPException, WebSocket
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse

from solace_infrastructure.runtime import ServiceRuntimeSpec, create_service_app
from solace_infrastructure.runtime.bootstrap import ServiceRuntime

router = APIRouter()

# Synthetic marker: a value that must never reach a response body.
UNSHOWN = "synthetic-unshown-value"
CRISIS = {"level": "HIGH", "resources": [{"name": "synthetic line", "contact": "000"}]}
DETAILS = {
    "list": [{"input": UNSHOWN}],
    "number": 7,
    "no-code": {"message": "Consent required", "internal": UNSHOWN},
    "non-string-code": {"code": 5, "message": UNSHOWN},
    "empty-code": {"code": "", "message": UNSHOWN},
}


@router.get("/missing")
async def missing():
    raise HTTPException(404, "Thread not found")


@router.get("/consent")
async def consent():
    raise HTTPException(403, detail={"code": "CONSENT_REQUIRED", "message": "Consent required"})


@router.get("/consent-crisis")
async def consent_crisis():
    detail = {"code": "CONSENT_REQUIRED", "message": "Consent required", "internal": UNSHOWN, "crisis": CRISIS}
    raise HTTPException(403, detail=detail)


@router.get("/codeless-crisis")
async def codeless_crisis():
    raise HTTPException(503, detail={"crisis": CRISIS})


@router.get("/code-only")
async def code_only():
    raise HTTPException(403, detail={"code": "CONSENT_REQUIRED", "message": [UNSHOWN]})


@router.get("/auth")
async def auth():
    raise HTTPException(401, "Not authenticated", headers={"WWW-Authenticate": "Bearer"})


@router.get("/status/{status}")
async def with_status(status: int):
    raise HTTPException(status, "Refused", headers={"Retry-After": "30"})


@router.get("/shape/{shape}")
async def shape(shape: str):
    raise HTTPException(400, detail=DETAILS[shape])


@router.websocket("/ws")
async def ws(websocket: WebSocket):
    raise HTTPException(403, "Not authorized")


def _client(edge):
    spec = ServiceRuntimeSpec(service_name="orchestrator-service", environment="development", edge=edge)

    @asynccontextmanager
    async def lifespan(app):
        app.state.runtime = ServiceRuntime(spec)
        yield

    return TestClient(create_service_app(spec, lifespan=lifespan, routers=[(router, "")], title="t"))


def _error(code, message, request_id="r-1"):
    return {"error": {"code": code, "message": message, "request_id": request_id}}


def _get(path, edge=True):
    with _client(edge) as c:
        return c.get(path, headers={"X-Request-ID": "r-1"})


def test_edge_404_uses_the_envelope():
    r = _get("/missing")
    assert r.status_code == 404
    assert r.json() == _error("NOT_FOUND", "Thread not found")


def test_edge_dict_detail_keeps_its_code():
    assert _get("/consent").json() == _error("CONSENT_REQUIRED", "Consent required")


def test_edge_401_keeps_www_authenticate():
    r = _get("/auth")
    assert r.status_code == 401 and r.headers["WWW-Authenticate"] == "Bearer"
    assert r.json() == _error("UNAUTHORIZED", "Not authenticated")


@pytest.mark.parametrize(("status", "code"), [
    (400, "BAD_REQUEST"), (401, "UNAUTHORIZED"), (403, "FORBIDDEN"), (404, "NOT_FOUND"), (409, "CONFLICT"),
    (429, "RATE_LIMITED"), (418, "HTTP_418"), (503, "HTTP_503"), (599, "HTTP_599")])
def test_edge_status_codes_and_headers(status, code):
    r = _get(f"/status/{status}")
    assert (r.status_code, r.headers["Retry-After"]) == (status, "30")
    assert r.json() == _error(code, "Refused")


def test_edge_crisis_resources_survive_the_envelope_and_other_keys_do_not():
    r = _get("/consent-crisis")
    assert r.status_code == 403
    assert r.json() == {**_error("CONSENT_REQUIRED", "Consent required"), "crisis": CRISIS}


def test_edge_crisis_survives_a_detail_without_a_code():
    assert _get("/codeless-crisis").json() == {**_error("HTTP_503", "Service Unavailable"), "crisis": CRISIS}


def test_edge_non_string_message_becomes_the_status_phrase():
    assert _get("/code-only").json() == _error("CONSENT_REQUIRED", "Forbidden")


@pytest.mark.parametrize("name", sorted(DETAILS))
def test_edge_other_detail_shapes_are_never_stringified(name):
    r = _get(f"/shape/{name}")
    assert r.json() == _error("BAD_REQUEST", "Bad Request")
    assert UNSHOWN not in r.text


@pytest.mark.parametrize("status", [204, 304])
def test_edge_bodyless_statuses_stay_without_a_body(status):
    r = _get(f"/status/{status}")
    assert (r.status_code, r.content, r.headers["Retry-After"]) == (status, b"", "30")


def test_edge_routing_errors_use_the_envelope():
    with _client(True) as c:
        unknown = c.get("/no-such-route", headers={"X-Request-ID": "r-1"})
        wrong = c.post("/missing", headers={"X-Request-ID": "r-1"})
    assert (unknown.status_code, unknown.json()) == (404, _error("NOT_FOUND", "Not Found"))
    assert (wrong.status_code, wrong.json()) == (405, _error("HTTP_405", "Method Not Allowed"))
    assert wrong.headers["Allow"] == "GET"


def test_edge_websocket_handshake_refusal_uses_the_envelope():
    with _client(True) as c:
        with pytest.raises(WebSocketDenialResponse) as refused:
            with c.websocket_connect("/ws", headers={"X-Request-ID": "r-1"}):
                pass
    assert refused.value.status_code == 403
    assert refused.value.json() == _error("FORBIDDEN", "Not authorized")


def test_internal_service_keeps_detail():
    assert _get("/missing", edge=False).json() == {"detail": "Thread not found"}
    assert _get("/consent-crisis", edge=False).json()["detail"]["internal"] == UNSHOWN
