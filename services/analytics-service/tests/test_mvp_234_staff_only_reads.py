"""MVP-234: analytics read endpoints require a staff role (WS-18.14)."""
from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import api as api_module
from api import router, set_dependencies

from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

READS = [
    ("GET", "/api/v1/analytics/dashboard", None),
    ("POST", "/api/v1/analytics/metrics/query", {"metric_name": "safety.assessments"}),
    ("GET", "/api/v1/analytics/metrics/names", None),
    ("GET", "/api/v1/analytics/reports/types", None),
    ("POST", "/api/v1/analytics/reports/generate?report_type=safety_overview", None),
    ("GET", "/api/v1/analytics/reports/safety_overview", None),
    ("GET", "/api/v1/analytics/consumer/stats", None),
    ("GET", "/api/v1/analytics/stats", None),
]
INGEST = "/api/v1/analytics/events/ingest"
EVERY_OTHER_ROUTE = [
    (method, route.path.replace("{report_type}", "safety_overview"))
    for route in router.routes if isinstance(route, APIRoute) and route.path != INGEST
    for method in sorted(route.methods)
]


def _app(aggregator, reports, consumer, **principal) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    set_dependencies(aggregator, reports, consumer)
    if principal:
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=str(uuid4()), **principal)
    return app


def _client(roles, aggregator, reports, consumer, mfa=True) -> TestClient:
    return TestClient(_app(aggregator, reports, consumer, token_type=TokenType.ACCESS, roles=roles, mfa=mfa))


@pytest.mark.parametrize("method,path,body", READS)
@pytest.mark.parametrize("roles,expected", [(["user"], 403), (["clinician"], 403), (["admin"], 200), (["superadmin"], 200)])
def test_mvp_234_reads_are_staff_only(method, path, body, roles, expected, analytics_aggregator, report_service,
                                      analytics_consumer) -> None:
    client = _client(roles, analytics_aggregator, report_service, analytics_consumer)
    response = client.request(method, path, json=body)
    assert response.status_code == expected


def test_mvp_234_staff_means_admin_and_superadmin() -> None:
    assert api_module.ANALYTICS_READ_ROLES == ("admin", "superadmin")


@pytest.mark.parametrize("method,path,body", READS)
def test_mvp_234_an_on_behalf_of_principal_is_refused(method, path, body, analytics_aggregator, report_service,
                                                      analytics_consumer) -> None:
    client = TestClient(_app(analytics_aggregator, report_service, analytics_consumer,
                             token_type=TokenType.SERVICE, roles=["user"], via_service="orchestrator-service"))
    assert client.request(method, path, json=body).status_code == 403


@pytest.mark.parametrize("method,path,body", READS)
def test_mvp_234_no_token_is_401(method, path, body, analytics_aggregator, report_service,
                                 analytics_consumer) -> None:
    client = TestClient(_app(analytics_aggregator, report_service, analytics_consumer))
    assert client.request(method, path, json=body).status_code == 401


@pytest.mark.parametrize("method,path", EVERY_OTHER_ROUTE)
def test_mvp_234_every_route_but_ingest_refuses_a_user_before_anything_else(method, path) -> None:
    """Taken from the router, so a new route cannot be missed. No services are set: the role check runs before the 503."""
    client = TestClient(_app(None, None, None, token_type=TokenType.ACCESS, roles=["user"]))
    assert client.request(method, path).status_code == 403


def test_mvp_234_staff_reach_the_503_of_an_uninitialised_service() -> None:
    client = TestClient(_app(None, None, None, token_type=TokenType.ACCESS, roles=["admin"], mfa=True))
    assert client.get("/api/v1/analytics/dashboard").status_code == 503


@pytest.mark.parametrize("roles", [["admin"], ["superadmin"], ["user", "admin"]], ids="+".join)
@pytest.mark.parametrize("method,path", EVERY_OTHER_ROUTE)
def test_mvp_344_staff_without_mfa_are_refused_on_every_route_but_ingest(method, path, roles) -> None:
    """Taken from the router, so a new route cannot be missed (R-18-06). No services are set: the check runs first."""
    client = TestClient(_app(None, None, None, token_type=TokenType.ACCESS, roles=roles, mfa=False))
    response = client.request(method, path)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "MFA_REQUIRED"


@pytest.mark.parametrize("route", [r for r in router.routes if isinstance(r, APIRoute) and r.path != INGEST],
                         ids=lambda r: r.path)
def test_mvp_344_the_mfa_guard_covers_the_roles_of_the_role_guard(route) -> None:
    calls, open_ = [], list(route.dependant.dependencies)
    while open_:
        dependant = open_.pop()
        calls.append(dependant.call)
        open_ += dependant.dependencies
    asked, covered = ({role for call in calls for role in getattr(call, marker, ())}
                      for marker in ("__solace_roles__", "__solace_mfa_roles__"))
    assert asked == {"admin", "superadmin"} and asked <= covered
