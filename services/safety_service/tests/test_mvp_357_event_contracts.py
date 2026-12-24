"""MVP-357: the producer half of the IF-20 event contracts for safety-service. WS-13.13 verifies the consumer half."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest

from services.safety_service.src.events import (
    CrisisDetectedEvent,
    EscalationTriggeredEvent,
    SafetyCheckCompletedEvent,
    to_kafka_event,
)
from solace_testing.contracts import load_event_contracts, verify_event_producer

pytestmark = pytest.mark.contract
CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events" / "safety__notification"
FREE_TEXT = "synthetic free text"
REAL_EVENTS = {
    "safety.crisis.detected": lambda: CrisisDetectedEvent(
        user_id=uuid4(), crisis_level="CRITICAL", risk_score=Decimal("0.85"),
        trigger_indicators=["suicidal_ideation", FREE_TEXT], detection_layers=[1],
        requires_escalation=True, requires_human_review=True, correlation_id=uuid4()),
    "safety.escalation.triggered": lambda: EscalationTriggeredEvent(
        user_id=uuid4(), escalation_id=uuid4(), priority="CRITICAL", crisis_level="CRITICAL",
        reason="auto:CRITICAL:suicidal_ideation", correlation_id=uuid4()),
    "safety.assessment.completed": lambda: SafetyCheckCompletedEvent(
        user_id=uuid4(), check_type="pre_check", is_safe=False, crisis_level="HIGH",
        risk_score=Decimal("0.7"), detection_layer=1, categories=["suicidal_ideation", FREE_TEXT],
        correlation_id=uuid4()),
}


def test_mvp_357_safety_contracts_cover_every_event_safety_publishes():
    assert {c.event_type for c in load_event_contracts(CONTRACTS)} == set(REAL_EVENTS)


@pytest.mark.parametrize("contract", load_event_contracts(CONTRACTS), ids=lambda c: c.event_type)
def test_mvp_357_safety_producer_matches_the_safety__notification_contract(contract):
    assert verify_event_producer(contract, to_kafka_event(REAL_EVENTS[contract.event_type]())) == []


@pytest.mark.parametrize("event_type, codes", [
    ("safety.crisis.detected", lambda kafka: kafka.trigger_indicators),
    ("safety.assessment.completed", lambda kafka: [factor.evidence for factor in kafka.risk_factors]),
])
def test_mvp_357_the_category_codes_reach_the_consumer(event_type, codes):
    """An empty list satisfies the contract's ``categories`` rule, so the rule cannot see codes that were dropped."""
    assert codes(to_kafka_event(REAL_EVENTS[event_type]())) == ["suicidal_ideation"]
