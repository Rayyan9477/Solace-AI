"""REV-31: downstream agent HTTP paths must include the service router prefix.

therapy_agent and diagnosis_agent built bare paths (``/sessions/.../message``,
``/assess``, ``/extract-symptoms``, ``/techniques``) while the services mount their
routers under ``/api/v1/therapy`` and ``/api/v1/diagnosis`` — so those calls 404'd
in production and the orchestrator silently degraded to a canned fallback. These
tests pin the corrected, prefixed URLs so the regression can't reappear.
"""
from __future__ import annotations

import httpx
import pytest

from services.orchestrator_service.src.agents.diagnosis_agent import DiagnosisServiceClient
from services.orchestrator_service.src.agents.therapy_agent import TherapyServiceClient
from services.orchestrator_service.src.infrastructure import clients


class _StopAfterRecord(Exception):
    """Raised by the transport once it has the request, before any response parsing."""


@pytest.fixture
def record_urls(monkeypatch):
    """The URLs that are asked for, on the hosts of the compose variables."""
    monkeypatch.setenv("SERVICE_THERAPY_SERVICE_URL", "http://therapy:8006")
    monkeypatch.setenv("SERVICE_DIAGNOSIS_SERVICE_URL", "http://diag:8004")
    urls: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        raise _StopAfterRecord

    async def token(target, *, on_behalf_of=None):  # noqa: ANN001
        return {"Authorization": "Bearer test"}

    monkeypatch.setattr(clients, "service_auth_headers", token)
    clients.set_agent_runtime(clients.ServiceClientFactory(transport=httpx.MockTransport(record)))
    return urls


@pytest.mark.asyncio
async def test_therapy_process_message_uses_api_v1_prefix(record_urls) -> None:
    client = TherapyServiceClient()
    with pytest.raises(_StopAfterRecord):
        await client.process_message("s1", "u1", "hi", [])
    assert record_urls == ["http://therapy:8006/api/v1/therapy/sessions/s1/message"]


@pytest.mark.asyncio
async def test_therapy_get_techniques_uses_api_v1_prefix(record_urls) -> None:
    client = TherapyServiceClient()
    with pytest.raises(_StopAfterRecord):
        await client.get_techniques()
    assert record_urls == ["http://therapy:8006/api/v1/therapy/techniques"]


@pytest.mark.asyncio
async def test_diagnosis_assess_uses_api_v1_prefix(record_urls) -> None:
    client = DiagnosisServiceClient()
    with pytest.raises(_StopAfterRecord):
        await client.assess("u1", "s1", "hi", [])
    assert record_urls == ["http://diag:8004/api/v1/diagnosis/assess"]


@pytest.mark.asyncio
async def test_diagnosis_extract_symptoms_uses_api_v1_prefix(record_urls) -> None:
    client = DiagnosisServiceClient()
    with pytest.raises(_StopAfterRecord):
        await client.extract_symptoms("hi", [])
    assert record_urls == ["http://diag:8004/api/v1/diagnosis/extract-symptoms"]
