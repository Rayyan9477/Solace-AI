"""WS-10.F2: the orchestrator's notice of an ELEVATED turn that the safety service did not answer reaches the digest."""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

from notification_fakes import FakeNotifier, FakeRoster, FixedClock, clinician, make_pager
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel, EventMetadata
from src.consumers import handle_safety_event
from src.domain.monitoring import RiskDigest


@pytest.mark.parametrize("indicators", [["hopelessness"], []])
async def test_the_notice_pages_nobody_and_gives_one_monitoring_summary(indicators) -> None:
    notifier, clock, roster = FakeNotifier(), FixedClock(), FakeRoster(on_call=[clinician("clin@test.invalid")])
    pager, episodes, deliveries = make_pager(roster=roster, notifier=notifier, clock=clock, fallback="")
    digest = RiskDigest(episodes=episodes, deliveries=deliveries, roster=roster, notifier=notifier,
                        settings=pager.settings, clock=clock, monotonic=clock.monotonic)
    # As ``OrchestratorGraphBuilder._note_unanswered`` builds it.
    event = CrisisDetectedEvent(
        user_id=uuid4(), crisis_level=CrisisLevel.ELEVATED, trigger_indicators=indicators, detection_layer=1,
        confidence=Decimal("1.0"), escalation_action="monitoring_digest", requires_human_review=False,
        metadata=EventMetadata(correlation_id=uuid4(), source_service="orchestrator-service"))
    await handle_safety_event(event, pager=pager, monitor=digest.record)
    assert notifier.sent == [] and await episodes.count_open() == 0
    clock.advance(pager.settings.alert_coalesce_seconds)
    assert await digest.send_due() == 1
    assert [sent.subject for sent in notifier.sent] == ["[Solace RISK ELEVATED] monitoring summary - 1 assessment(s)"]
