"""
Unit tests for Orchestrator Service - Personality Agent Endpoints.
Verifies that PersonalityServiceClient asks for the right URLs, with the /api/v1/personality/ prefix.
"""
from __future__ import annotations

import json

import httpx
import pytest

from services.orchestrator_service.src.agents.personality_agent import (
    PersonalityAgentSettings,
    PersonalityServiceClient,
)
from services.orchestrator_service.src.infrastructure import clients

USER = "8a3f0d4e-0000-4000-8000-000000000001"


@pytest.fixture
def asked(monkeypatch):
    """The requests to the personality service; each gets an empty 200."""
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={})

    async def token(target, *, on_behalf_of=None):  # noqa: ANN001
        return {"Authorization": "Bearer test"}

    monkeypatch.setattr(clients, "service_auth_headers", token)
    monkeypatch.setattr(clients, "ServiceClientFactory", lambda make=clients.ServiceClientFactory: make(httpx.MockTransport(answer)))
    return seen


class TestPersonalityAgentEndpoints:
    """Verify personality service URLs have correct /api/v1/personality/ prefix."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("base", ["http://personality:8007", "http://personality:8007/"])
    async def test_urls_have_the_host_and_the_prefix(self, asked, monkeypatch, base) -> None:
        """The host is the compose variable's; its trailing slash is not doubled."""
        monkeypatch.setenv("SERVICE_PERSONALITY_SERVICE_URL", base)
        client = PersonalityServiceClient()
        await client.detect_personality(USER, "a synthetic text")
        await client.get_style(USER)
        assert [str(request.url) for request in asked] == [
            "http://personality:8007/api/v1/personality/detect",
            "http://personality:8007/api/v1/personality/style",
        ]
        assert [json.loads(request.content)["user_id"] for request in asked] == [USER, USER]

    @pytest.mark.asyncio
    async def test_default_host(self, asked, monkeypatch) -> None:
        """Default personality service URL should be http://localhost:8007."""
        monkeypatch.delenv("SERVICE_PERSONALITY_SERVICE_URL", raising=False)
        await PersonalityServiceClient().get_style(USER)
        assert str(asked[0].url).startswith("http://localhost:8007/")
        assert PersonalityAgentSettings().service_url == "http://localhost:8007"
