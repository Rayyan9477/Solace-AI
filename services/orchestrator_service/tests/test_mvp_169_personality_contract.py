"""MVP-169 / MVP-022 (personality): provider schema in, provider style out, no local inverse mapping."""
from __future__ import annotations

import json
import pathlib

import httpx
import pytest
from structlog.testing import capture_logs

from services.orchestrator_service.src.agents import configure_agent_runtime
from services.orchestrator_service.src.agents.personality_agent import (
    AssessmentSource,
    CommunicationStyleType,
    PersonalityAgent,
    PersonalityDetectionResult,
    PersonalityTrait,
)
from services.orchestrator_service.src.events import session_uuid
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state
from solace_testing.contracts import ContractFile, assert_request_matches

USER = "8a3f0d4e-0000-4000-8000-000000000001"
TEXT = "I worry about everything all the time and I get upset really easily when plans change"
QUOTE = "synthetic-quote-of-the-user"
CONTRACTS = pathlib.Path(__file__).resolve().parents[3] / "tests/contracts/orchestrator__personality"
DETECT, STYLE = "/api/v1/personality/detect", "/api/v1/personality/style"
KNOWN_STYLE = {"warmth": 0.95, "style_type": "driver", "custom_params": {"confidence": 0.7}}


class Provider:
    """The personality service on the wire. ``statuses`` and ``style_type`` change what it answers."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.statuses: dict[str, int] = {}
        self.style_type = "amiable"

    @property
    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status = self.statuses.get(request.url.path, 200)
        if status != 200:
            return httpx.Response(status, json={"detail": "unavailable"})
        if request.url.path == DETECT:
            return httpx.Response(200, json={
                "user_id": USER,
                "ocean_scores": {"openness": 0.5, "conscientiousness": 0.5, "extraversion": 0.4,
                                 "agreeableness": 0.4, "neuroticism": 0.9},
                "assessment_source": "ensemble", "confidence": 0.7, "evidence": [QUOTE], "processing_time_ms": 3})
        return httpx.Response(200, json={
            "user_id": USER,
            "style_parameters": {"warmth": 0.85, "validation_level": 0.9, "structure": 0.5, "complexity": 0.5,
                                 "directness": 0.4, "energy": 0.4, "style_type": self.style_type,
                                 "custom_params": {"confidence": 0.8}},
            "recommendations": [], "profile_confidence": 0.8})


@pytest.fixture
def wire(monkeypatch):
    async def headers(target, *, on_behalf_of=None):
        return {"Authorization": "Bearer obo", "X-Request-ID": "r", "X-Correlation-ID": "c", "X-Turn-ID": "t"}
    monkeypatch.setattr(cl, "service_auth_headers", headers, raising=False)
    provider = Provider()
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(provider)), threads=None)
    return provider


def _state(message: str = TEXT, style: dict | None = None):
    state = create_initial_state(USER, "s1", message)
    if style is not None:
        state["personality_style"] = dict(style)
    return state


def _contract(name: str) -> ContractFile:
    return ContractFile.model_validate(json.loads((CONTRACTS / f"{name}.json").read_text(encoding="utf-8")))


@pytest.mark.asyncio
async def test_mvp_022_detect_request_uses_provider_enums(wire):
    await PersonalityAgent().process(_state())
    body = json.loads(wire.requests[0].content)
    assert body["sources"] == ["ensemble"]
    assert body["session_id"] == str(session_uuid("s1"))
    assert_request_matches(_contract("detect"), wire.requests[0])
    assert_request_matches(_contract("style"), wire.requests[1])


def test_mvp_022_the_provider_enums_are_lower_case():
    for enum in (PersonalityTrait, CommunicationStyleType, AssessmentSource):
        assert [member.value for member in enum] == [member.name.lower() for member in enum]


@pytest.mark.parametrize("source", ["liwc_features", "llm_zero_shot", "a_source_of_tomorrow"])
def test_mvp_022_any_assessment_source_is_read(source):
    assert PersonalityDetectionResult.from_dict({"assessment_source": source}).assessment_source == source


@pytest.mark.asyncio
async def test_mvp_169_style_is_the_providers_not_an_inverse_local_mapping(wire):
    out = await PersonalityAgent().process(_state())
    assert wire.paths == [DETECT, STYLE]
    assert out["personality_style"]["warmth"] == 0.85 and out["personality_style"]["style_type"] == "amiable"
    assert not hasattr(PersonalityAgent, "_scores_to_style")
    assert not hasattr(PersonalityAgent, "_determine_style_type")


@pytest.mark.asyncio
async def test_mvp_169_an_unknown_style_type_is_read_as_balanced(wire):
    wire.style_type = "a_style_of_tomorrow"
    out = await PersonalityAgent().process(_state())
    assert out["personality_style"]["style_type"] == "balanced"
    assert out["personality_style"]["warmth"] == 0.85
    assert "fallback_mode" not in out["agent_results"][0]["metadata"]


@pytest.mark.asyncio
async def test_mvp_169_confident_cached_style_skips_the_network(wire):
    cached = {"warmth": 0.85, "style_type": "amiable", "custom_params": {"confidence": 0.8}}
    out = await PersonalityAgent().process(_state(style=cached))
    assert wire.requests == []
    assert out["personality_style"]["warmth"] == 0.85 and out["personality_style"]["style_type"] == "amiable"


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [
    KNOWN_STYLE,
    {"warmth": 0.95, "confidence": 0.9},
    {"warmth": 0.95, "custom_params": {"confidence": "high"}},
], ids=["at_the_threshold", "top_level_confidence", "not_a_number"])
async def test_mvp_169_an_unconfident_cached_style_is_asked_for_again(wire, cached):
    out = await PersonalityAgent().process(_state(style=cached))
    assert wire.paths == [DETECT, STYLE]
    assert out["personality_style"]["warmth"] == 0.85


@pytest.mark.asyncio
async def test_mvp_169_a_failed_detection_still_asks_for_the_style(wire):
    wire.statuses[DETECT] = 503
    out = await PersonalityAgent().process(_state(style=KNOWN_STYLE))
    assert wire.paths == [DETECT, STYLE]
    assert out["personality_style"]["warmth"] == 0.85
    assert "fallback_mode" not in out["agent_results"][0]["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [TEXT, "hello"], ids=["long", "short"])
async def test_mvp_169_a_failed_style_request_keeps_the_known_style(wire, message):
    wire.statuses[STYLE] = 503
    out = await PersonalityAgent().process(_state(message, style=KNOWN_STYLE))
    assert out["personality_style"]["warmth"] == 0.95 and out["personality_style"]["style_type"] == "driver"
    assert out["agent_results"][0]["metadata"]["fallback_mode"] is True


@pytest.mark.asyncio
async def test_mvp_169_a_failed_style_request_without_a_known_style_gets_the_default(wire):
    wire.statuses[STYLE] = 503
    out = await PersonalityAgent().process(_state("hello"))
    assert wire.paths == [STYLE]
    assert out["personality_style"]["style_type"] == "balanced"
    assert out["agent_results"][0]["metadata"]["fallback_mode"] is True


@pytest.mark.asyncio
async def test_mvp_169_no_evidence_is_asked_for_logged_or_kept(wire):
    with capture_logs() as logs:
        out = await PersonalityAgent().process(_state())
    assert json.loads(wire.requests[0].content)["include_evidence"] is False
    assert QUOTE not in f"{out}{logs}"


@pytest.mark.asyncio
async def test_mvp_169_a_log_line_does_not_say_what_the_person_is_like(wire):
    """The style comes from the person's traits: its class and its values stay out of the logs."""
    with capture_logs() as logs:
        await PersonalityAgent().process(_state())
    [done] = [line for line in logs if line["event"] == "personality_agent_complete"]
    assert set(done) == {"event", "log_level"}
