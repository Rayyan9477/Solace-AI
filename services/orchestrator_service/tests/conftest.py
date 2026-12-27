"""Fixtures for every test of the orchestrator."""
from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from services.orchestrator_service.src import api
from services.orchestrator_service.src.agents import (
    diagnosis_agent,
    personality_agent,
    therapy_agent,
)
from services.orchestrator_service.src.infrastructure import clients
from services.orchestrator_service.src.langgraph import crisis_screen, graph_builder, memory_node
from solace_clinical import ScreenResult
from solace_common.enums import CrisisLevel
from solace_security.auth import AuthenticationResult, TokenPayload, TokenType


def token_ok(sub: str, *, cns: dict[str, Any] | None = None, loc: str | None = None) -> AuthenticationResult:
    """What the JWT manager answers for a good access token of ``sub``. By default it carries no consent claim."""
    return AuthenticationResult.ok(
        sub, TokenPayload(sub=sub, type=TokenType.ACCESS, exp=int(time.time()) + 600, cns=cns, loc=loc))


@pytest.fixture(autouse=True)
def fresh_agent_runtime(monkeypatch):
    """The provider clients and the agents are module state: without this, one test's transport serves the next one."""
    monkeypatch.setattr(clients, "_runtime", None, raising=False)
    monkeypatch.setattr(therapy_agent, "_cached_therapy_agent", None)
    monkeypatch.setattr(diagnosis_agent, "_cached_diagnosis_agent", None)
    monkeypatch.setattr(diagnosis_agent, "_calm_after", {})
    monkeypatch.setattr(personality_agent, "_cached_personality_agent", None)
    monkeypatch.setattr(memory_node, "_shared_memory_node", None)


@pytest.fixture(autouse=True)
def fresh_missed_rows(monkeypatch):
    """Module state too: a row that waits for the end of its minute would be written in a later test."""
    monkeypatch.setattr(api, "_missed_rows", api._MissedRows())


@pytest.fixture
def calm_screen(monkeypatch):
    """Every message is calm, and the crisis lexicon is not loaded, which takes 10 to 15 CPU seconds."""
    nothing = ScreenResult(level=CrisisLevel.NONE, categories=frozenset(), rule_ids=(), negated_rule_ids=(),
                           lexicon_version="test")
    for module in (crisis_screen, graph_builder):
        monkeypatch.setattr(module, "screen_local", lambda _text: nothing)
    monkeypatch.setattr(graph_builder, "warm_up", lambda: None)


class _VirtualTimeLoop(asyncio.SelectorEventLoop):
    """Its clock jumps to the next timer as soon as nothing else can run: 20 s of waiting take no time."""

    def __init__(self):
        super().__init__()
        self._now, self._in_threads = 0.0, 0
        poll = self._selector.select

        def select(timeout=None):
            if not timeout or self._in_threads:
                return poll(timeout)
            ready = poll(0)
            if not ready:
                self._now += timeout
            return ready
        self._selector.select = select

    def time(self):
        return self._now

    def run_in_executor(self, executor, func, *args):
        self._in_threads += 1
        future = super().run_in_executor(executor, func, *args)
        future.add_done_callback(self._thread_ended)
        return future

    def _thread_ended(self, _):
        self._in_threads -= 1


@pytest.fixture
def in_virtual_time():
    """``in_virtual_time(work)`` awaits ``work()``: its result, and the seconds that passed on the loop's clock."""
    def run(work):
        async def timed():
            loop = asyncio.get_running_loop()
            started = loop.time()
            return await work(), loop.time() - started
        with asyncio.Runner(loop_factory=_VirtualTimeLoop) as runner:
            return runner.run(timed())
    return run
