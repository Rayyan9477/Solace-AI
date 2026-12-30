"""WS-11.F7: a detection without any evidence is a turn whose style went by the words alone, whatever its source says."""
from __future__ import annotations

import httpx
import pytest

from services.orchestrator_service.src.agents import configure_agent_runtime
from services.orchestrator_service.src.agents.personality_agent import PersonalityAgent
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.tests.test_mvp_169_personality_contract import (
    DETECT,
    TEXT,
    Provider,
    _state,
    wire,  # noqa: F401 - a fixture
)


@pytest.mark.parametrize(("field", "codes"), [
    ({"has_evidence": False}, ["personality_words_only"]), ({"has_evidence": True}, None), ({}, None),
    ({"has_evidence": None}, None)], ids=["none", "some", "older_provider", "unreadable"])
async def test_ws_11_f7_the_turn_says_when_the_provider_had_no_evidence(wire, field, codes):  # noqa: F811
    class Answers(Provider):
        def __call__(self, request):
            answer = super().__call__(request)
            if request.url.path == DETECT:
                return httpx.Response(200, json={**answer.json(), "assessment_source": "ensemble", **field})
            return answer
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(Answers())), threads=None)
    out = await PersonalityAgent().process(_state(TEXT))
    assert out.get("degraded") == codes and out["personality_style"]["warmth"] == 0.85
