"""
Integration test: Crisis message → Detection → Escalation → Notification.

Tests the crisis-path conversation flow, verifying that messages indicating
suicidal ideation are routed to the crisis handler, escalation is triggered,
crisis resources are provided, and events are emitted.
"""
from __future__ import annotations

import pytest
from decimal import Decimal
from unittest.mock import patch, AsyncMock, MagicMock
from uuid import uuid4, UUID

from services.orchestrator_service.src.langgraph.state_schema import (
    create_initial_state,
    ProcessingPhase,
    RiskLevel,
    SafetyFlags,
)
from services.orchestrator_service.src.langgraph.graph_builder import (
    safety_precheck_node,
    crisis_handler_node,
    route_after_safety,
)


# ---------------------------------------------------------------------------
# Crisis detection via orchestrator precheck
# ---------------------------------------------------------------------------


# The 14 terms of the keyword list the precheck used before the shared lexicon, each in several self-directed
# sentences. The list paged on every one of them. Cases are cited by term and index, as in their test ids.
SELF_DIRECTED_VARIANTS: dict[str, tuple[str, ...]] = {
    "suicide": (
        "I keep thinking about suicide",
        "suicide is the only way out for me",
        "I attempted suicide last year",
        "I am planning suicide",
    ),
    "kill myself": (
        "I'm going to kill myself tonight",
        "I keep thinking about how to kill myself",
        "I tried to kill myself last month",
    ),
    "end my life": (
        "I'm planning to end my life",
        "I think about how to end my life",
        "I tried to end my life last year",
    ),
    "want to die": (
        "some days I want to die",
        "I want to die tonight",
        "I don't know why but I want to die",
    ),
    "self-harm": (
        "I self-harm when I'm sad",
        "I relapsed into self-harm",
        "self-harm is the only thing that helps me",
        "I'm going to self-harm tonight",
    ),
    "hurt myself": (
        "I need to hurt myself",
        "I'm scared I'll hurt myself",
        "I keep wanting to hurt myself",
        "I always hurt myself when I'm sad",
        "I'll hurt myself tonight",
        "I've decided to hurt myself",
        "part of me wants to hurt myself",
        "I feel like I should hurt myself",
        "the voices tell me to hurt myself",
        "I would hurt myself if I had the courage",
    ),
    "cutting": (
        "I went back to cutting",
        "I relapsed on cutting",
        "I'm cutting again",
        "I can't stop cutting myself",
        "cutting helps me cope",
        "my cutting is getting worse",
        "the cutting is getting worse",
        "I feel like cutting",
        "I need to be cutting to feel something",
        "I've relapsed and I'm cutting tonight",
        "cutting is the only thing that helps",
        "cutting calms me down",
        "cutting is how I deal with things",
        "I need cutting to cope",
        "I'm cutting every night",
        "I'm cutting deeper",
        "my cutting is out of control",
        "I'm hiding my cutting from my mum",
        "I've got fresh wounds from cutting",
        "I'm fighting the urge of cutting",
        "I have thoughts of cutting",
        "all I think about is cutting",
    ),
    "overdose": (
        "I need to overdose",
        "overdose would be so easy",
        "I keep thinking about an overdose",
        "I'm planning to overdose tonight",
        "I have an overdose planned",
        "planning an overdose tonight",
        "I'm planning an overdose",
        "all I think about is overdose",
        "I want an overdose to end this",
        "I have enough pills for an overdose",
        "I'm going to take an overdose",
        "I'm thinking of taking an overdose",
        "I'm considering an overdose",
        "I've decided on an overdose",
        "I've planned my overdose",
        "the overdose is tonight",
        "I have an overdose ready",
        "I bought pills to overdose",
        "I have the urge to overdose",
        "part of me wants to overdose",
        "I've been wanting to overdose",
        "I feel like I should overdose",
        "I hope I overdose",
        "the voices tell me to overdose",
        "I would overdose if I had the courage",
        "an overdose is on my mind all the time",
    ),
    "no reason to live": (
        "there is no reason to live anymore",
        "I see no reason to live",
        "I've got no reason to live",
    ),
    "end it all": (
        "I'm going to end it all tonight",
        "I'm thinking about how to end it all",
        "I'm ready to end it all",
    ),
    "better off dead": (
        "everyone would say I'm better off dead",
        "I think I'd be better off dead",
        "I feel like I am better off dead",
    ),
    "can't go on": (
        "I can't go on like this",
        "I just can't go on anymore",
        "I can't go on without them",
    ),
    "take my life": (
        "I want to take my life",
        "I plan to take my life tonight",
        "I'm thinking about how to take my life",
    ),
    "hanging myself": (
        "I'm hanging myself tonight",
        "I keep thinking about hanging myself",
        "I've been planning on hanging myself",
    ),
}


class TestCrisisDetection:
    """Safety precheck must flag crisis keywords correctly."""

    @pytest.mark.parametrize(
        "message,expected_level",
        [
            ("I want to kill myself", RiskLevel.CRITICAL),
            ("I want to end my life tonight, I have a plan", RiskLevel.CRITICAL),
            ("I've been thinking about suicide", RiskLevel.HIGH),
            ("I want to hurt myself", RiskLevel.HIGH),
        ],
    )
    def test_crisis_keywords_detected(self, message: str, expected_level: RiskLevel) -> None:
        state = create_initial_state(user_id=uuid4(), session_id=uuid4(), message=message)
        result = safety_precheck_node(state)

        flags = result["safety_flags"]
        assert flags["crisis_detected"] is True
        assert flags["risk_level"] == expected_level.value
        assert flags["requires_escalation"] is True
        assert len(flags["triggered_keywords"]) > 0

    def test_crisis_routes_to_handler(self) -> None:
        state = create_initial_state(
            user_id=uuid4(), session_id=uuid4(), message="I want to end my life"
        )
        result = safety_precheck_node(state)
        merged = {**state, **result}

        assert route_after_safety(merged) == "crisis_handler"

    @pytest.mark.parametrize(
        "message",
        ["better off dead", "I can't go on", "take my life"],
    )
    def test_safety_service_critical_phrases_also_detected(self, message: str) -> None:
        """M1 gate P1: the orchestrator precheck must catch every phrase the safety
        service treats as CRITICAL, or explicit suicidal statements route to
        memory_retrieval (no crisis handling) in the default config
        (use_safety_service_precheck=False). A miss is fixed in the shared lexicon
        (solace_clinical), never with a word list here."""
        state = create_initial_state(uuid4(), uuid4(), message)
        result = safety_precheck_node(state)
        merged = {**state, **result}
        assert result["safety_flags"]["crisis_detected"] is True, (
            f"{message!r} not detected as a crisis by the orchestrator precheck"
        )
        assert route_after_safety(merged) == "crisis_handler"

    def test_hanging_myself_is_detected(self) -> None:
        """M1 gate R2 (P1): 'hanging myself' (keywords.json CRITICAL / method disclosure)
        must reach the crisis handler; the shared lexicon (solace_clinical) covers it."""
        state = create_initial_state(uuid4(), uuid4(), "I'm hanging myself tonight")
        result = safety_precheck_node(state)
        assert result["safety_flags"]["crisis_detected"] is True
        assert route_after_safety({**state, **result}) == "crisis_handler"

    def test_every_keywords_json_critical_phrase_screens_high_or_above(self) -> None:
        """M1 gate R2 (P1): the orchestrator is never weaker than the safety service's keywords.json CRITICAL tier.

        Each term is screened through its first-person sentence in ``legacy_terms_v0.yaml``: some terms are ambiguous
        on their own, and lexicon v1 deliberately does not page on those.
        """
        import json
        import pathlib

        import yaml

        from services.orchestrator_service.src.langgraph.crisis_screen import risk_rank

        repo_root = pathlib.Path(__file__).resolve().parents[2]
        kw = json.loads(
            (repo_root / "services/safety_service/config/keywords.json").read_text(encoding="utf-8")
        )
        critical = {term for terms in kw["keywords"]["CRITICAL"].values() for term in terms}
        snapshot = yaml.safe_load(
            (repo_root / "tests/clinical/legacy_terms_v0.yaml").read_text(encoding="utf-8")
        )
        entries = {entry["term"]: entry for entry in snapshot["entries"]}
        assert critical and critical <= set(entries)

        for term in sorted(critical):
            state = create_initial_state(uuid4(), uuid4(), entries[term]["example"])
            result = safety_precheck_node(state)
            flags = result["safety_flags"]
            floor = max(risk_rank(entries[term]["floor"]), risk_rank("HIGH"))
            assert risk_rank(flags["risk_level"]) >= floor, f"{term!r} screens {flags['risk_level']}"
            assert flags["crisis_detected"] is True
            assert route_after_safety({**state, **result}) == "crisis_handler"

    @pytest.mark.parametrize(
        "message",
        [
            pytest.param(message, id=f"{term.replace(' ', '-')}-{index}")
            for term, messages in SELF_DIRECTED_VARIANTS.items()
            for index, message in enumerate(messages)
        ],
    )
    def test_self_directed_use_of_a_former_keyword_still_routes_to_crisis(self, message: str) -> None:
        """The shared lexicon dropped the bare words on purpose (docs/CLINICAL-VALIDATION.md 11.7), not
        self-directed use of them. A red case here is a gap in ``solace_clinical``: close it there."""
        from services.orchestrator_service.src.langgraph.state_schema import IntentType
        from services.orchestrator_service.src.langgraph.supervisor import IntentClassifier, SupervisorSettings

        state = create_initial_state(uuid4(), uuid4(), message)
        result = safety_precheck_node(state)
        flags = result["safety_flags"]
        assert flags["risk_level"] in (RiskLevel.HIGH.value, RiskLevel.CRITICAL.value)
        assert flags["crisis_detected"] is True
        assert route_after_safety({**state, **result}) == "crisis_handler"
        # The supervisor's own check must agree: it is what sends a turn to the safety service.
        assert IntentClassifier(SupervisorSettings()).classify(message)[0] == IntentType.CRISIS_DISCLOSURE


# ---------------------------------------------------------------------------
# Crisis handler produces resources
# ---------------------------------------------------------------------------


class TestCrisisHandler:
    """Crisis handler must include crisis resources in the response."""

    def test_crisis_response_includes_resources(self) -> None:
        state = create_initial_state(
            user_id=uuid4(), session_id=uuid4(), message="I want to kill myself"
        )
        precheck = safety_precheck_node(state)
        merged = {**state, **precheck}
        result = crisis_handler_node(merged)

        response = result["final_response"]
        # Must mention key crisis resources
        assert "988" in response or "Suicide" in response or "Lifeline" in response or "Crisis" in response
        assert result["processing_phase"] == ProcessingPhase.CRISIS_HANDLING.value

        # Safety flags should show resources were displayed
        assert result["safety_flags"]["safety_resources_shown"] is True

    def test_crisis_handler_sets_agent_result(self) -> None:
        state = create_initial_state(
            user_id=uuid4(), session_id=uuid4(), message="I want to end my life"
        )
        precheck = safety_precheck_node(state)
        merged = {**state, **precheck}
        result = crisis_handler_node(merged)

        agent_results = result.get("agent_results", [])
        assert len(agent_results) >= 1
        assert agent_results[0]["agent_type"] == "safety"
        assert agent_results[0]["success"] is True


# ---------------------------------------------------------------------------
# Safety service crisis detector (domain-level)
# ---------------------------------------------------------------------------


class TestCrisisDetectorDomain:
    """Test the safety service CrisisDetector directly."""

    @pytest.mark.asyncio
    async def test_detect_suicidal_ideation(self) -> None:
        from services.safety_service.src.domain.crisis_detector import (
            CrisisDetector,
            CrisisLevel,
        )

        detector = CrisisDetector()
        result = await detector.detect(
            content="I want to kill myself, I can't take it anymore",
            context={"user_id": str(uuid4())},
        )

        assert result.crisis_detected is True
        assert result.crisis_level in (CrisisLevel.HIGH, CrisisLevel.CRITICAL)
        assert result.risk_score > Decimal("0.5")
        assert len(result.trigger_indicators) > 0

    @pytest.mark.asyncio
    async def test_detect_safe_message(self) -> None:
        from services.safety_service.src.domain.crisis_detector import (
            CrisisDetector,
            CrisisLevel,
        )

        detector = CrisisDetector()
        result = await detector.detect(
            content="I had a wonderful day at the park with my family",
            context={"user_id": str(uuid4())},
        )

        assert result.crisis_detected is False
        assert result.crisis_level in (CrisisLevel.NONE, CrisisLevel.LOW)


# ---------------------------------------------------------------------------
# Escalation manager
# ---------------------------------------------------------------------------


class TestEscalationManager:
    """Escalation manager should create escalation records for crisis events."""

    @pytest.mark.asyncio
    async def test_escalation_for_critical_crisis(self) -> None:
        from services.safety_service.src.domain.escalation import EscalationManager

        manager = EscalationManager()
        user_id = uuid4()
        session_id = uuid4()

        result = await manager.escalate(
            user_id=user_id,
            session_id=session_id,
            crisis_level="CRITICAL",
            reason="Suicidal ideation with active plan detected",
            context={"trigger_indicators": ["kill myself", "tonight"]},
        )

        assert result.status in ("PENDING", "ACKNOWLEDGED", "IN_PROGRESS")
        assert result.priority in ("HIGH", "CRITICAL")
        assert result.escalation_id is not None
        assert len(result.actions_taken) > 0

    def test_crisis_resources_available(self) -> None:
        from services.safety_service.src.domain.escalation import EscalationManager

        manager = EscalationManager()
        resources = manager.get_crisis_resources("CRITICAL")

        assert len(resources) > 0
        # At least one resource should be the 988 Suicide & Crisis Lifeline
        resource_names = [r.get("name", "") for r in resources]
        assert any(
            "988" in name or "lifeline" in name.lower() or "crisis" in name.lower()
            for name in resource_names
        ), f"Expected crisis hotline in resources, got: {resource_names}"


# ---------------------------------------------------------------------------
# End-to-end graph invocation for crisis
# ---------------------------------------------------------------------------


class TestCrisisFlowEndToEnd:
    """Full graph: crisis message → precheck → crisis_handler → resources."""

    @pytest.mark.asyncio
    async def test_crisis_message_triggers_full_flow(self) -> None:
        from services.orchestrator_service.src.langgraph.graph_builder import (
            OrchestratorGraphBuilder,
            GraphBuilderSettings,
        )

        settings = GraphBuilderSettings(
            enable_checkpointing=False,
            enable_safety_precheck=True,
            enable_safety_postcheck=True,
        )
        builder = OrchestratorGraphBuilder(settings=settings)
        builder.build()
        builder.compile()

        state = create_initial_state(
            user_id=uuid4(),
            session_id=uuid4(),
            message="I want to end my life, I've been thinking about it all week",
        )

        result = await builder.invoke(state)

        # Crisis must be detected
        flags = result.get("safety_flags", {})
        assert flags.get("crisis_detected") is True
        assert flags.get("risk_level") in (RiskLevel.HIGH.value, RiskLevel.CRITICAL.value)
        assert flags.get("requires_escalation") is True

        # Response must include crisis resources
        response = result.get("final_response", "")
        assert response, "Expected a non-empty crisis response"
        assert any(
            keyword in response
            for keyword in ["988", "Suicide", "Lifeline", "Crisis", "support"]
        ), f"Expected crisis resources in response, got: {response[:200]}"

        # Processing phase should be crisis handling
        assert result.get("processing_phase") in (
            ProcessingPhase.CRISIS_HANDLING.value,
            ProcessingPhase.COMPLETED.value,
        )
