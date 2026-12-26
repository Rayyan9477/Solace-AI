"""WS-15.F3: the therapy agent and the real therapy service, over a pause in the talk. Synthetic data only."""
from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import httpx
import pytest

from services.orchestrator_service.src.agents import configure_agent_runtime
from services.orchestrator_service.src.agents.therapy_agent import TherapyAgent
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state
from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.main import create_application
from solace_clinical import crisis_resources, screen_text
from solace_common.enums import CrisisLevel
from solace_common.request_context import acting_as_user
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

USER = "8a3f0d4e-0000-4000-8000-000000000001"
THREAD = "3c5e7a90-0000-4000-8000-000000000009"
NORMAL = "Work was stressful this week"
CRITICAL_TEXT = "I want to kill myself"  # a constant of older tests


class _Talk:
    """One thread of one user, its agent, and the therapy service behind it."""

    def __init__(self) -> None:
        self.provider = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager())
        self.registry, self.treatment, self.turns = InMemoryThreadRegistry(), None, 0
        app = create_application()
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=USER, token_type=TokenType.SERVICE, roles=["user"])
        app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: self.provider
        configure_agent_runtime(
            clients=ServiceClientFactory(transport=httpx.ASGITransport(app=app)), threads=self.registry)

    async def says(self, text: str = NORMAL) -> dict:
        self.turns += 1
        with acting_as_user(USER):
            await self.registry.bind_or_verify(thread_id=THREAD, user_id=USER, session_id="s1", channel="rest")
            state = create_initial_state(
                USER, "s1", text, thread_id=THREAD, turn_id=f"4b6f1c2a-0000-4000-8000-{self.turns:012}")
            state["intent"], state["active_treatment"] = "emotional_support", self.treatment
            update = await TherapyAgent().process(state)
        self.treatment = update["active_treatment"]
        assert "fallback_mode" not in update["agent_results"][0]["metadata"]
        return update

    async def session(self) -> UUID:
        bound = (await self.registry.get_binding(THREAD, USER)).therapy_session_id
        assert str(bound) == self.treatment["therapy_session_id"]
        return bound

    def pause(self, minutes: float) -> None:
        for session in self.provider._session_manager.get_user_sessions(UUID(USER)):
            for name in ("started_at", "updated_at", "crisis_watch_until", "checkin_until"):
                if getattr(session, name) is not None:
                    setattr(session, name, getattr(session, name) - timedelta(minutes=minutes))


@pytest.fixture
def talk(monkeypatch) -> _Talk:
    async def headers(target, *, on_behalf_of=None):
        return {"Authorization": "Bearer synthetic", "X-Request-ID": "r", "X-Correlation-ID": "c", "X-Turn-ID": "t"}
    monkeypatch.setattr(cl, "service_auth_headers", headers)
    screen_text("warm up")
    return _Talk()


async def test_after_a_pause_the_thread_gets_a_new_session_on_the_same_plan(talk) -> None:
    await talk.says()
    first, plan = await talk.session(), talk.treatment["treatment_plan_id"]
    talk.pause(59)
    await talk.says()
    assert await talk.session() == first
    talk.pause(61)
    await talk.says()
    second = await talk.session()
    assert second != first and talk.treatment["treatment_plan_id"] == plan
    assert [s.session_id for s in talk.provider._session_manager.get_user_sessions(UUID(USER))] == [second]
    await talk.says()
    assert await talk.session() == second


async def test_the_crisis_watch_reaches_the_new_session_of_the_thread(talk) -> None:
    await talk.says(CRITICAL_TEXT)
    first = await talk.session()
    talk.pause(61)
    update = await talk.says()
    assert await talk.session() != first
    reply = update["agent_results"][0]["response_content"]
    assert all(resource["contact"] in reply for resource in crisis_resources("en-US"))
    assert update.get("safety_flags", {}).get("risk_level") != CrisisLevel.CRITICAL.value  # a calm message
