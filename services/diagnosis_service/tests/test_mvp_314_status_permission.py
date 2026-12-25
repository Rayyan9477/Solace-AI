"""MVP-314 (supporting): every service-token route in diagnosis checks a permission."""
from __future__ import annotations

import httpx
import pytest

from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.main import create_application
from solace_security.middleware import AuthenticatedService, find_unguarded_service_routes, get_current_service
from solace_security.service_auth import resolve_service_permissions


def test_mvp_314_no_unguarded_service_route() -> None:
    assert find_unguarded_service_routes(create_application()) == []


@pytest.mark.parametrize("service, status_code", [
    ("orchestrator-service", 200), ("therapy-service", 200), ("personality-service", 403), ("analytics-service", 403)])
async def test_mvp_314_only_a_service_that_may_read_diagnosis_gets_the_status(service, status_code) -> None:
    app = create_application()
    app.state.diagnosis_service = DiagnosisService()
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name=service, permissions=resolve_service_permissions(service))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/diagnosis/status")
    assert response.status_code == status_code
    assert ("statistics" in response.json()) is (status_code == 200)
