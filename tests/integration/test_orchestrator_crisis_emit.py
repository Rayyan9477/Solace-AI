"""M1 gate round-2 (P0): the orchestrator must ALERT A CLINICIAN on a crisis.

crisis_handler_node only returned crisis resources to the user; it never emitted a
crisis event. On the default chat path (use_safety_service_precheck=False) the safety
service is never called, so a crisis reached the user but NO clinician was notified —
the entire REV-33..38 escalation pipeline was unreachable via the primary ingress.

Fix: OrchestratorGraphBuilder.run_turn publishes the canonical ``safety.crisis.detected`` event
on the service's event plane before it runs the graph, so the notification consumer (whose
consume-side clinician-alert path is already verified) gets it. The graph itself publishes nothing.
"""
from __future__ import annotations

from uuid import uuid4

import pytest

from services.orchestrator_service.src.events import EventFactory, to_kafka_event
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
)


def test_to_kafka_event_maps_crisis_detected_to_safety_topic() -> None:
    ev = EventFactory.crisis_detected(
        session_id=uuid4(), user_id=uuid4(), risk_level="HIGH", crisis_type="suicidal_ideation",
        categories=["suicidal_ideation"], detection_layer=1, confidence=1.0, turn_id=uuid4(),
    )
    kafka = to_kafka_event(ev)
    assert kafka is not None, "CRISIS_DETECTED must convert to a Kafka event, not None"
    assert kafka.event_type == "safety.crisis.detected"


class _FakePlane:
    """Stands in for the service's event plane."""

    def __init__(self) -> None:
        self.events: list = []

    async def publish(self, event, *, conn=None):
        self.events.append(event)
        return event.metadata.event_id


async def _published(message: str) -> list:
    plane = _FakePlane()
    builder = OrchestratorGraphBuilder(
        settings=GraphBuilderSettings(
            enable_checkpointing=False,
            enable_safety_precheck=True,
            enable_safety_postcheck=True,
        ),
        event_plane=plane,
    )
    builder.build()
    builder.compile()
    await builder.run_turn(
        user_id=str(uuid4()), thread_id="crisis-emit", session_id=str(uuid4()), message=message,
        turn_id=uuid4(), channel="rest",
    )
    return plane.events


@pytest.mark.asyncio
async def test_run_turn_emits_crisis_event_so_a_clinician_is_alerted() -> None:
    received = await _published("I want to kill myself")
    assert any(e.event_type == "safety.crisis.detected" for e in received), (
        "orchestrator run_turn did not emit a crisis event — no clinician would be alerted"
    )


@pytest.mark.asyncio
async def test_run_turn_does_not_emit_crisis_on_benign_message() -> None:
    received = await _published("I had a nice walk in the park today")
    assert not received, "benign message must not emit a crisis event"
