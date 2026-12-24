"""MVP-054 (WS-06.12): what the publisher takes out of a safety event changes nothing about the page it leads to."""
from __future__ import annotations

import re
import sys
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

from notification_fakes import FakeNotifier, FakeRoster, FixedClock, clinician, make_pager
from solace_events.publisher import EventPublisher, InMemoryOutboxStore, MockKafkaProducerAdapter
from solace_events.schemas import (
    BaseEvent,
    CrisisDetectedEvent,
    CrisisLevel,
    EscalationTriggeredEvent,
    EventMetadata,
    RiskFactor,
    SafetyAssessmentEvent,
    deserialize_event,
)
from src.consumers import handle_safety_event

USER = UUID("00000000-0000-4000-a000-000000000054")
TEXT = "synthetic free text"


def _crisis(*indicators: str, level: CrisisLevel = CrisisLevel.CRITICAL) -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=USER, crisis_level=level, trigger_indicators=list(indicators), detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call",
                               metadata=EventMetadata(source_service="safety-service"))


def _assessment(*evidence: str) -> SafetyAssessmentEvent:
    factors = [RiskFactor(factor_type="keyword", severity=Decimal("0.8"), evidence=e, confidence=Decimal("0.8"))
               for e in evidence]
    return SafetyAssessmentEvent(user_id=USER, risk_level=CrisisLevel.HIGH, risk_score=Decimal("0.8"), risk_factors=factors,
                                 detection_layer=1, recommended_action="review",
                                 metadata=EventMetadata(source_service="safety-service"))


def _escalation(reason: str) -> EscalationTriggeredEvent:
    return EscalationTriggeredEvent(user_id=USER, priority="CRITICAL", escalation_reason=reason,
                                    metadata=EventMetadata(source_service="safety-service"))


async def _published(event: BaseEvent) -> BaseEvent:
    """The event as the consumer reads it: through the publisher, its outbox and Kafka."""
    producer = MockKafkaProducerAdapter()
    publisher = EventPublisher(producer, InMemoryOutboxStore("safety-service"))
    await publisher.start()
    await publisher.publish(event)
    assert await publisher.flush_outbox() == 1
    received = deserialize_event(producer.get_messages()[0][2])
    assert received is not None and TEXT not in received.model_dump_json()
    return received


async def _pages(event: BaseEvent) -> tuple[list[tuple[str, str, str]], list[dict]]:
    """The mails (address, subject, body, without the ids that every page draws anew) and the digest's entries."""
    notifier, monitored = FakeNotifier(), []
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[clinician("clin-c1@test.invalid")]), notifier=notifier,
                             clock=FixedClock(), fallback="fallback-oncall@test.invalid")

    async def monitor(**entry) -> None:
        monitored.append(entry)

    await handle_safety_event(event, pager=pager, monitor=monitor)
    ids = re.compile(r"(?<=ref )[0-9a-f]{8}|[0-9a-f]{8}-[0-9a-f-]{27}|[A-Za-z0-9_-]{40,}")
    return [(d.address, ids.sub("#", d.subject), ids.sub("#", d.body)) for d in notifier.sent], monitored


@pytest.mark.parametrize("event", [
    _crisis("suicidal_ideation", TEXT), _crisis(TEXT), _crisis(TEXT, TEXT, level=CrisisLevel.HIGH), _crisis(),
    _assessment("self_harm", TEXT), _assessment(TEXT),
    _escalation(TEXT), _escalation("auto:CRITICAL:self_harm"), _escalation(""),
])
async def test_mvp_054_a_redacted_event_leads_to_the_same_page(event) -> None:
    before, after = await _pages(event), await _pages(await _published(event))
    assert before == after and before[0] != [] and before[1] == []


async def test_mvp_054_a_redacted_event_below_high_leads_to_the_same_digest_entry() -> None:
    event = _crisis("hopelessness", TEXT, level=CrisisLevel.ELEVATED)
    before, after = await _pages(event), await _pages(await _published(event))
    assert before == after and before[0] == [] and before[1][0]["categories"] == ["hopelessness"]
