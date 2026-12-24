"""MVP-357 (supporting, WS-05.10): the therapy crisis event satisfies the therapy__notification event contract (IF-20)."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from services.therapy_service.src.events import build_crisis_detected_event
from solace_common.enums import CrisisLevel
from solace_testing.contracts import load_event_contracts, verify_event_producer

CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events" / "therapy__notification"


@pytest.mark.contract
@pytest.mark.parametrize("level", [CrisisLevel.HIGH, CrisisLevel.CRITICAL])
def test_mvp_357_therapy_crisis_event_matches_notification_contract(level: CrisisLevel) -> None:
    contract = next(c for c in load_event_contracts(CONTRACTS) if c.event_type == "safety.crisis.detected")
    event = build_crisis_detected_event(user_id=uuid4(), session_id=uuid4(), level=level,
                                        categories=["self_harm"], turn_id=uuid4())
    assert verify_event_producer(contract, event) == []
