"""MVP-314: therapy GET /status asks a service for ``service:read:therapy``, not only for a service token."""
from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from services.therapy_service.src import api as therapy_api
from solace_security.middleware import AuthenticatedService, get_current_service
from solace_security.service_auth import ServiceIdentity, resolve_service_permissions


class _Status:
    async def get_status(self) -> dict:
        return {"status": "operational"}


async def _get_status(service: ServiceIdentity) -> httpx.Response:
    app = FastAPI()
    app.include_router(therapy_api.router)
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = _Status
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name=service.value, permissions=resolve_service_permissions(service.value))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.get("/status")


async def test_mvp_314_the_orchestrator_reads_the_status() -> None:
    response = await _get_status(ServiceIdentity.ORCHESTRATOR)
    assert (response.status_code, response.json()) == (200, {"status": "operational"})


@pytest.mark.parametrize("service", [s for s in ServiceIdentity if s is not ServiceIdentity.ORCHESTRATOR],
                         ids=lambda s: s.value)
async def test_mvp_314_a_service_without_the_grant_is_refused(service) -> None:
    assert (await _get_status(service)).status_code == 403
