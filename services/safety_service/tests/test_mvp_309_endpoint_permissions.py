"""WS-12.11: every safety endpoint asks for a service permission (MVP-309, D-03).

The callers use real service tokens, so the permissions are the ones that the receiver grants (IF-04).
"""
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.safety_service.src.api import router
from services.safety_service.src.domain.escalation import EscalationResult
from services.safety_service.src.domain.service import (
    CrisisDetectionResult,
    OutputFilterResult,
    SafetyAssessmentResult,
    SafetyCheckResult,
    SafetyService,
)
from solace_common.enums import CrisisLevel
from solace_security import middleware
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceIdentity, ServiceTokenManager

SETTINGS = AuthSettings(secret_key="test-secret-key-for-mvp-309-at-least-32-chars")
PREFIX = "/api/v1/safety"
USER = "00000000-0000-0000-0000-000000000001"
READ, ESCALATE = "service:read:safety", "service:escalate"

# Every endpoint: the permission it asks for, the method of the domain service it calls, and a body that is valid.
ENDPOINTS = {
    ("POST", "/check"): (READ, "check_safety", {"user_id": USER, "content": "synthetic"}),
    ("POST", "/detect-crisis"): (READ, "detect_crisis", {"user_id": USER, "content": "synthetic"}),
    ("POST", "/assess"): (READ, "assess_safety", {"user_id": USER, "messages": ["synthetic"]}),
    ("POST", "/filter-output"): (READ, "filter_output", {"user_id": USER, "original_response": "synthetic"}),
    ("GET", "/resources"): (READ, None, None),
    ("GET", "/status"): (READ, "get_status", None),
    ("POST", "/escalate"): (ESCALATE, "escalate", {"user_id": USER, "crisis_level": "HIGH", "reason": "synthetic"}),
}
# The only holder of each permission. Written out, so that a wider grant has to be made on purpose here too.
HOLDER = {READ: ServiceIdentity.ORCHESTRATOR, ESCALATE: ServiceIdentity.SAFETY}
# What the shared runtime serves without a token: probes, metrics and the API docs, which strict switches off.
OPEN_PATHS = {"/live", "/ready", "/health", "/metrics", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}

every_endpoint = pytest.mark.parametrize("endpoint", ENDPOINTS, ids=lambda e: e[1].strip("/"))


def _domain_service() -> MagicMock:
    service = MagicMock(spec=SafetyService)
    service.check_safety = AsyncMock(return_value=SafetyCheckResult(
        is_safe=True, crisis_level=CrisisLevel.NONE, risk_score=Decimal("0.1"), recommended_action="continue",
        detection_time_ms=1, detection_layer=1))
    service.detect_crisis = AsyncMock(return_value=CrisisDetectionResult(
        crisis_detected=False, crisis_level=CrisisLevel.NONE, trigger_indicators=[], confidence=Decimal("0.9"),
        detection_layers_triggered=[], detection_time_ms=1))
    service.assess_safety = AsyncMock(return_value=SafetyAssessmentResult(
        assessment_id=uuid4(), overall_risk_level=CrisisLevel.NONE, overall_risk_score=Decimal("0.1"),
        message_assessments=[], recommendations=[], requires_intervention=False))
    service.filter_output = AsyncMock(return_value=OutputFilterResult(
        filter_id=uuid4(), filtered_response="synthetic", modifications_made=[], resources_appended=False,
        is_safe=True, filter_time_ms=1))
    service.get_status = AsyncMock(return_value={"status": "operational"})
    service.escalate = AsyncMock(return_value=EscalationResult(
        escalation_id=uuid4(), status="PENDING", priority="HIGH", notification_sent=False, actions_taken=[],
        resources_provided=True))
    return service


@pytest.fixture
def world(monkeypatch):
    jwt_manager = JWTManager(SETTINGS, token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(middleware, "_get_jwt_manager", lambda: jwt_manager)
    app = FastAPI()
    app.include_router(router, prefix=PREFIX)
    app.state.safety_service = service = _domain_service()
    client, tokens = TestClient(app), ServiceTokenManager(auth_settings=SETTINGS)

    def call(endpoint, token=None):
        method, path = endpoint
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return client.request(method, PREFIX + path, json=ENDPOINTS[endpoint][2], headers=headers)

    def reached(endpoint) -> bool:
        name = ENDPOINTS[endpoint][1]
        return name is not None and getattr(service, name).await_count > 0

    return SimpleNamespace(call=call, reached=reached, jwt=jwt_manager,
                           token=lambda name, **kwargs: tokens.create_service_token(name, **kwargs).token)


def _routes(routes, prefix=""):
    """Every route of the app, with those of mounted apps, whatever its kind."""
    for route in routes:
        path = prefix + getattr(route, "path", "")
        if getattr(route, "routes", None):
            yield from _routes(route.routes, path)
        else:
            yield path, route


def _permissions(dependant) -> set[str]:
    """The permissions that the dependencies of a route ask for."""
    found: set[str] = set()
    for sub in dependant.dependencies if dependant else ():
        found |= set(getattr(sub.call, "__solace_service_permissions__", ())) | _permissions(sub)
    return found


def test_mvp_309_every_route_of_the_real_app_asks_for_its_permission():
    """C-3. The app itself is walked, so a route that is added later without a permission fails here."""
    from services.safety_service.src.main import app

    asked = {
        (method, path): _permissions(getattr(route, "dependant", None))
        for path, route in _routes(app.routes) if path not in OPEN_PATHS
        for method in sorted(getattr(route, "methods", None) or {type(route).__name__}) if method != "HEAD"
    }
    assert asked == {(method, PREFIX + path): {ENDPOINTS[method, path][0]} for method, path in ENDPOINTS}


@every_endpoint
def test_mvp_309_a_caller_without_a_token_is_refused(world, endpoint):
    assert world.call(endpoint).status_code == 401
    assert not world.reached(endpoint)


@every_endpoint
def test_mvp_309_the_token_of_a_user_is_refused(world, endpoint):
    token = world.jwt.create_access_token(user_id=USER, roles=["superadmin"], permissions=[READ, ESCALATE])
    assert world.call(endpoint, token).status_code == 401
    assert not world.reached(endpoint)


@every_endpoint
@pytest.mark.parametrize("caller", list(ServiceIdentity), ids=lambda c: c.value)
def test_mvp_309_only_the_holder_of_the_permission_gets_in(world, caller, endpoint):
    permission, method, _ = ENDPOINTS[endpoint]
    response = world.call(endpoint, world.token(caller.value))
    if caller is HOLDER[permission]:
        assert response.status_code == (201 if permission == ESCALATE else 200), response.text
        assert world.reached(endpoint) or method is None
    else:
        assert response.status_code == 403 and permission in response.text
        assert not world.reached(endpoint)


def test_mvp_309_the_orchestrator_may_check_on_behalf_of_a_user(world):
    """The orchestrator sends this token with every chat turn (WS-10.4). A 403 here is a message that is not screened."""
    assert world.call(("POST", "/check"), world.token("orchestrator-service", on_behalf_of=USER)).status_code == 200
    assert world.reached(("POST", "/check"))


def test_mvp_309_a_permission_that_the_token_claims_for_itself_does_not_count(world):
    """D-03: the orchestrator may not escalate, whatever its token says."""
    token = world.token("orchestrator-service", additional_permissions=[ESCALATE])
    assert world.call(("POST", "/escalate"), token).status_code == 403
    assert not world.reached(("POST", "/escalate"))
