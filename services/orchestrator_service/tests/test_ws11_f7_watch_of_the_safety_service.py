"""WS-11.F7: the watch that the safety service knows is one more reason to show the resources, and never one to stop."""
from __future__ import annotations

import asyncio
from uuid import uuid4

import httpx
import pytest

from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.response.safety_copy import safety_footer
from services.orchestrator_service.tests.test_mvp_019_crisis_watch import (
    CRISIS_TEXT,
    FOOTER,
    Chat,
    FakeSafety,
    _stub_nodes,
    warm_lexicon,  # noqa: F401 - used by pytest
)
from solace_clinical import crisis_resources

OTHER = "t-other"
ANSWER = {"level": "NONE", "risk_score": "0", "categories": [], "requires_escalation": False, "detection_layer": 1}


class Safety(FakeSafety):
    """The safety service, which stores its watch: a restart of the orchestrator does not end it."""

    def __init__(self, watched=True):
        super().__init__()
        self.watched = watched

    async def check(self, **kw):
        check = await super().check(**kw)
        return cs.RemoteCheck(**{**check.__dict__, "in_crisis_watch": self.watched and self.status == "ok"})


@pytest.fixture(autouse=True)
def agents(monkeypatch):
    _stub_nodes(monkeypatch)


def _process(safety, **more):
    chat = Chat(**more)
    chat.safety = chat.b._safety_client = safety
    return chat


async def test_ws_11_f7_after_a_restart_every_chat_of_the_person_shows_the_resources():
    chat = _process(Safety())
    shown = await chat.turn(thread=OTHER)
    assert shown.response_text == f"Tell me more.\n\n{FOOTER}"
    assert shown.crisis is None and chat.plane.events == []  # it raises no level and pages nobody
    if chat.b._reply_saves:
        await asyncio.wait(set(chat.b._reply_saves))
    history = (await chat.stored(OTHER))["messages"]
    assert history[-1]["content"] == shown.response_text  # the history has what the person was shown


async def test_ws_11_f7_the_resources_are_those_of_the_locale():
    shown = await _process(Safety()).turn(locale="fr-FR")
    assert shown.response_text.endswith(safety_footer(crisis_resources("fr-FR"))) and "988" not in shown.response_text


@pytest.mark.parametrize("status", ["ok", "timeout", "error"])
async def test_ws_11_f7_no_watch_and_no_answer_change_nothing(status):
    safety = Safety(watched=False)
    chat = _process(safety)
    safety.status = status
    assert FOOTER not in (await chat.turn()).response_text
    safety.status = "ok"
    await chat.turn(CRISIS_TEXT)
    safety.status = status
    assert (await chat.turn()).response_text.count(FOOTER) == 1  # the own watch goes on without that of the service


async def test_ws_11_f7_both_watches_show_the_resources_once():
    chat = _process(Safety())
    await chat.turn(CRISIS_TEXT)
    assert (await chat.turn()).response_text.count("988") == FOOTER.count("988")


@pytest.mark.parametrize(("field", "expected"), [
    ({"in_crisis_watch": True}, True), ({"in_crisis_watch": False}, False), ({}, False),
    ({"in_crisis_watch": None}, False), ({"in_crisis_watch": "true"}, False), ({"in_crisis_watch": 1}, False)])
async def test_ws_11_f7_only_a_plain_yes_of_the_service_counts(monkeypatch, field, expected):
    async def no_token(*a, **k):
        return {}
    monkeypatch.setattr(cs, "service_auth_headers", no_token)
    client = cs.SafetyCheckClient("http://safety.invalid", transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={**ANSWER, **field})))
    check = await client.check(user_id=str(uuid4()), session_id="s", turn_id=uuid4(), content="synthetic", channel="rest")
    assert check.status == "ok" and check.in_crisis_watch is expected
