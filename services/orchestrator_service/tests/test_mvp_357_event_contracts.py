"""Supports MVP-357 (WS-05): the orchestrator's real crisis event satisfies its notification event contract and carries no message text."""
from __future__ import annotations

import json
import pathlib
from uuid import UUID

import pytest

from services.orchestrator_service.src.events import build_crisis_detected_event
from solace_testing.contracts import load_event_contracts, verify_event_producer

REPO = pathlib.Path(__file__).resolve().parents[3]
PAIR_DIR = REPO / "tests/contracts/events/orchestrator__notification"
TEXT = "synthetic message text that must not leave the service"


def _event():
    return build_crisis_detected_event(user_id="8a3f0d4e-0000-4000-8000-000000000001", session_id="client-session-7",
                                       turn_id=UUID("4b6f1c2a-0000-4000-8000-000000000002"), level="HIGH",
                                       categories=["suicidal_ideation", TEXT], detection_layer=1, confidence=1.0)


@pytest.mark.contract
def test_mvp_357_orchestrator_crisis_event_matches_the_notification_contract():
    contracts = [c for c in load_event_contracts(REPO / "tests/contracts/events")
                 if c.producer.removesuffix("-service") == "orchestrator" and c.consumer == "notification-service"]
    assert PAIR_DIR.is_dir() and [c.event_type for c in contracts] == ["safety.crisis.detected"]
    assert verify_event_producer(contracts[0], _event()) == []


@pytest.mark.contract
def test_mvp_357_crisis_event_payload_carries_no_message_text_or_raw_session_id():
    payload = json.dumps(_event().to_dict())
    assert TEXT not in payload and "client-session-7" not in payload
