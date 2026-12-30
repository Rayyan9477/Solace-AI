"""WS-11.F6: a kept style is taken again after a while (AUD-H7-5), and a turn says when only words were read (AUD-WS-18-5)."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from services.orchestrator_service.src.agents import configure_agent_runtime, personality_agent
from services.orchestrator_service.src.agents.personality_agent import PersonalityAgent
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.langgraph.state_schema import merge_personality_style
from services.orchestrator_service.tests.test_mvp_169_personality_contract import (
    DETECT,
    STYLE,
    TEXT,
    Provider,
    _state,
    wire,  # noqa: F401 - a fixture
)

START = datetime(2026, 10, 18, 12, 0, tzinfo=UTC)


class Thread:
    """The style of one thread, kept from turn to turn as the graph keeps it."""

    def __init__(self, monkeypatch, provider):
        self.now, self.style, self.provider = START, {}, provider
        monkeypatch.setattr(personality_agent, "_now", lambda: self.now, raising=False)

    async def turn(self, message="hello"):
        asked = len(self.provider.requests)
        update = await PersonalityAgent().process(_state(message, self.style))
        self.style = merge_personality_style(self.style, update["personality_style"])
        return self.provider.paths[asked:], update


@pytest.fixture
def thread(monkeypatch, wire):  # noqa: F811 - the fixture
    return Thread(monkeypatch, wire)


async def test_ws_11_f6_a_confident_style_is_used_for_twenty_turns(thread):
    asked = [(await thread.turn())[0] for _ in range(42)]
    assert [turn for turn, paths in enumerate(asked, start=1) if paths] == [1, 21, 41]


async def test_ws_11_f6_a_confident_style_is_used_for_seven_days(thread):
    await thread.turn()
    thread.now = START + timedelta(days=7) - timedelta(seconds=1)
    assert (await thread.turn())[0] == []
    thread.now = START + timedelta(days=7)
    assert (await thread.turn(TEXT))[0] == [DETECT, STYLE]
    assert (await thread.turn())[0] == []  # counted from the new one


async def test_ws_11_f6_an_old_style_stays_when_the_provider_is_down_and_is_asked_for_again(thread):
    await thread.turn()
    thread.now += timedelta(days=8)
    thread.provider.statuses[STYLE] = 503
    paths, update = await thread.turn()
    assert paths == [STYLE] and update["degraded"] == ["personality_unavailable"] and thread.style["warmth"] == 0.85
    thread.provider.statuses.clear()
    assert (await thread.turn())[0] == [STYLE]


@pytest.mark.parametrize("mark", [{"taken_at": "no time"}, {"used": "many"}, {"taken_at": "2026-10-18T12:00:00"}])
async def test_ws_11_f6_a_style_whose_age_cannot_be_read_is_asked_for_again(thread, mark):
    await thread.turn()
    thread.style.update(mark)
    assert (await thread.turn())[0] == [STYLE]


async def test_ws_11_f6_a_style_from_before_this_version_is_counted_from_now_on(thread):
    thread.style = {"warmth": 0.95, "style_type": "driver", "custom_params": {"confidence": 0.9}}
    assert (await thread.turn())[0] == [] and thread.style["taken_at"] == START.isoformat()
    thread.now += timedelta(days=7)
    assert (await thread.turn())[0] == [STYLE]


@pytest.mark.parametrize(("source", "codes"), [("liwc_features", ["personality_words_only"]), ("ensemble", None),
                                               ("llm_zero_shot", None)])
async def test_ws_11_f6_the_turn_says_when_the_provider_read_words_only(monkeypatch, wire, source, codes):  # noqa: F811
    class WordsOnly(Provider):
        def __call__(self, request):
            answer = super().__call__(request)
            if request.url.path == DETECT:
                return httpx.Response(200, json={**answer.json(), "assessment_source": source})
            return answer
    provider = WordsOnly()
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(provider)), threads=None)
    out = await PersonalityAgent().process(_state(TEXT))
    assert out.get("degraded") == codes and out["personality_style"]["warmth"] == 0.85
