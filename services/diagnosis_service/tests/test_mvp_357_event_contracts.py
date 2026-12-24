"""MVP-357 (supporting, WS-05.10): the diagnosis crisis event satisfies the diagnosis__notification event contract (IF-20)."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from services.diagnosis_service.src.events import build_crisis_detected_event
from solace_clinical import CATEGORIES
from solace_common.enums import CrisisLevel
from solace_events.schemas import EVENT_REGISTRY
from solace_testing.contracts import load_event_contracts, verify_event_producer

CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events" / "diagnosis__notification"
TURN = UUID("3d1849be-86fd-4ccc-b5f2-3c6ae65f87ab")


def _event(level: CrisisLevel = CrisisLevel.HIGH, categories=("self_harm",), layer: int = 1):
    return build_crisis_detected_event(user_id=uuid4(), session_id=uuid4(), level=level, categories=categories,
                                       turn_id=TURN, detection_layer=layer)


@pytest.mark.contract
@pytest.mark.parametrize("level", [CrisisLevel.HIGH, CrisisLevel.CRITICAL])
@pytest.mark.parametrize("categories", [*([code] for code in sorted(CATEGORIES)), []],
                         ids=[*sorted(CATEGORIES), "no-category"])
@pytest.mark.parametrize("layer", [1, 3])
def test_mvp_357_diagnosis_crisis_event_matches_the_notification_contract(level, categories, layer) -> None:
    (contract,) = load_event_contracts(CONTRACTS)
    event = _event(level, categories, layer)
    assert verify_event_producer(contract, event) == []
    parsed = EVENT_REGISTRY[contract.event_type].model_validate(json.loads(json.dumps(event.to_dict())))
    assert parsed.to_dict() == event.to_dict()
    assert parsed.trigger_indicators == (categories or ["imminent_danger"])


@pytest.mark.parametrize("level", [CrisisLevel.NONE, CrisisLevel.LOW, CrisisLevel.ELEVATED])
def test_mvp_357_a_level_that_pages_no_one_has_no_event(level) -> None:
    with pytest.raises(ValueError):
        _event(level)
