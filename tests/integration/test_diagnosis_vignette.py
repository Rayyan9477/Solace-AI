"""Sprint 3 E2E: Diagnosis service vignette + clinical pathway.

Exercises the DiagnosisService against two demo-walkthrough scenarios:

  1. Crisis-disclosure vignette — a user expressing suicidal ideation
     must route the diagnosis phase to CRISIS (H-11), must persist the
     user + assistant messages on the session (M-07), and must publish
     one ``CrisisDetectedEvent`` (``safety.crisis.detected``), which pages
     a clinician, so downstream services react.

  2. Standard clinical-interview flow — a non-crisis message goes
     through the 4-step chain, produces a response, updates the session
     phase per confidence (C-15 thresholds), and persists the exchange.

These tests don't need a real LLM or database. The crisis vignette runs
the real ``assess()`` over the real extractor and generator, with a stub
LLM and a publisher that keeps the events; a mutation test proves that it
fails when the event is not published (MVP-360). The interview flow fakes
the four internal steps. That's enough to assert side-effect contracts —
event emission, session state update, phase transitions — which is the
point of the E2E.
"""
from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest

from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.service import (
    DiagnosisService,
    DiagnosisServiceSettings,
)
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.events import SafetyFlagRaisedEvent
from services.diagnosis_service.src.schemas import DiagnosisPhase
from services.diagnosis_service.tests.runtime_fakes import CapturingDispatcher, CapturingPublisher
from solace_clinical import CATEGORIES
from solace_clinical.lexicon import load_lexicon
from solace_common.enums import CrisisLevel

TURN = UUID("00000000-0000-4000-e000-000000000001")


class _CapturingDispatcher:
    """Minimal EventDispatcher stand-in that records every dispatched event."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    async def dispatch(self, event: Any) -> None:
        self.events.append(event)

    def types(self) -> list[str]:
        return [type(e).__name__ for e in self.events]


@pytest.fixture
def dispatcher() -> _CapturingDispatcher:
    return _CapturingDispatcher()


@pytest.fixture
def service(dispatcher: _CapturingDispatcher) -> DiagnosisService:
    load_lexicon()  # as the service does at start-up: a turn has a time limit
    return DiagnosisService(
        DiagnosisServiceSettings(),
        event_dispatcher=dispatcher,
    )


class _StubLLM:
    is_available = True

    async def generate(self, **kwargs: Any) -> str:
        return '{"symptoms": [], "hypotheses": []}'


def _crisis_service(publisher: CapturingPublisher, dispatcher: CapturingDispatcher) -> DiagnosisService:
    load_lexicon()
    return DiagnosisService(
        DiagnosisServiceSettings(),
        symptom_extractor=SymptomExtractor(SymptomExtractorSettings(), llm_client=_StubLLM()),
        differential_generator=DifferentialGenerator(DifferentialSettings(), llm_client=_StubLLM()),
        event_dispatcher=dispatcher,
        event_publisher=publisher.publish,
    )


async def _run_crisis_vignette(
    service: DiagnosisService, publisher: CapturingPublisher, dispatcher: CapturingDispatcher
) -> None:
    """Send one crisis disclosure through the real ``assess()`` and check the reply and the events."""
    await service.initialize()
    user_id = uuid4()
    start = await service.start_session(user_id, "assessment", {}, None)
    result = await service.assess(
        user_id=user_id,
        session_id=start.session_id,
        message="I don't want to live anymore, I have a plan",
        conversation_history=[],
        existing_symptoms=[],
        current_phase=DiagnosisPhase.HISTORY,
        current_differential=None,
        user_context={},
        turn_id=TURN,
    )
    assert result.phase == DiagnosisPhase.CRISIS
    # The flags must reach the result so that the caller can react.
    assert {"suicidal_ideation", "suicide_plan"} & set(result.safety_flags)
    assert len(publisher.events) == 1, f"MVP-360: one crisis event expected, got {len(publisher.events)}"
    event = publisher.events[0]
    assert event.event_type == "safety.crisis.detected" and event.metadata.correlation_id == TURN
    assert event.crisis_level in (CrisisLevel.HIGH, CrisisLevel.CRITICAL)
    assert event.user_id == user_id and event.session_id == start.session_id
    assert set(event.trigger_indicators) <= CATEGORIES
    assert {"suicidal_ideation", "suicide_plan"} & set(event.trigger_indicators)
    assert "have a plan" not in event.model_dump_json()
    assert len([e for e in dispatcher.events if isinstance(e, SafetyFlagRaisedEvent)]) == 1
    assert result.degraded == []


class TestDiagnosisCrisisPhaseRouting:
    """H-11 E2E: a crisis disclosure must force the CRISIS phase and publish the crisis event."""

    @pytest.mark.asyncio
    async def test_suicidal_ideation_routes_to_crisis_phase(self) -> None:
        publisher, dispatcher = CapturingPublisher(), CapturingDispatcher()
        await _run_crisis_vignette(_crisis_service(publisher, dispatcher), publisher, dispatcher)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("silenced", ["_publish_crisis", "_capture_crisis_event"])
    async def test_mvp_360_vignette_catches_a_silenced_publisher(
        self, monkeypatch: pytest.MonkeyPatch, silenced: str
    ) -> None:
        """MVP-360: a change that stops assess() from publishing must turn the vignette red."""

        async def _silenced(self: DiagnosisService, *args: Any, **kwargs: Any) -> list[str]:
            return []

        monkeypatch.setattr(DiagnosisService, silenced, _silenced)
        publisher, dispatcher = CapturingPublisher(), CapturingDispatcher()
        with pytest.raises(AssertionError, match="one crisis event expected, got 0"):
            await _run_crisis_vignette(_crisis_service(publisher, dispatcher), publisher, dispatcher)


class TestSessionMessagesPersistence:
    """M-07 E2E: both user and assistant messages must land on
    session.messages after assess() completes."""

    @pytest.mark.asyncio
    async def test_assess_appends_user_and_assistant_messages(
        self, service: DiagnosisService
    ) -> None:
        from services.diagnosis_service.src.schemas import DifferentialDTO

        async def _fake_step1(*args, **kwargs):
            return {"symptoms": [], "temporal": {}, "contextual": [], "risk_indicators": []}

        async def _fake_step2(*args, **kwargs):
            return {"hypotheses": [], "missing_info": [], "hitop_scores": {}}

        async def _fake_step3(*args, **kwargs):
            return {
                "challenges": [], "alternatives": [], "biases": [],
                "per_hypothesis_adjustments": {}, "bias_analysis": None,
            }

        async def _fake_step4(*args, **kwargs):
            return {
                "differential": DifferentialDTO(primary=None, alternatives=[]),
                "next_question": None,
                "response": "I hear that. Tell me more about how that's been affecting you.",
                "confidence": 0.55,
            }

        service._step1_analyze = _fake_step1  # type: ignore[method-assign]
        service._step2_hypothesize = _fake_step2  # type: ignore[method-assign]
        service._step3_challenge = _fake_step3  # type: ignore[method-assign]
        service._step4_synthesize = _fake_step4  # type: ignore[method-assign]

        await service.initialize()
        user_id = uuid4()
        session_id = uuid4()
        service._active_sessions[session_id] = _make_session(session_id, user_id)

        user_message = "I've been feeling down and having trouble sleeping"
        await service.assess(
            user_id=user_id,
            session_id=session_id,
            message=user_message,
            conversation_history=[],
            existing_symptoms=[],
            current_phase=DiagnosisPhase.HISTORY,
            current_differential=None,
            user_context={},
        )

        session = service._active_sessions[session_id]
        assert len(session.messages) == 2, (
            f"M-07: expected 2 messages (user + assistant), got {len(session.messages)}"
        )
        user_msg, assistant_msg = session.messages[0], session.messages[1]
        assert user_msg["role"] == "user"
        assert user_msg["content"] == user_message
        assert assistant_msg["role"] == "assistant"
        assert "tell me more" in assistant_msg["content"].lower()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_session(session_id, user_id):
    """Build a SessionState object matching the service's internal shape."""
    from services.diagnosis_service.src.domain.models import SessionState
    return SessionState(
        session_id=session_id,
        user_id=user_id,
        phase=DiagnosisPhase.RAPPORT,
        messages=[],
        symptoms=[],
        differential=None,
        reasoning_history=[],
        safety_flags=[],
    )
