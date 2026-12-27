"""WS-18.F2 (W45-data-1): analytics erases what its consumer groups hold about a deleted user, and reports it."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import main as analytics_main  # noqa: E402
from solace_events.dead_letter import DeadLetterRecord  # noqa: E402
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent  # noqa: E402
from solace_events.service_plane import (  # noqa: E402
    shutdown_service_event_plane,
    start_service_event_plane,
)
from solace_testing.contracts import load_event_contracts, verify_event_producer  # noqa: E402

ERASURE_GROUP = "solace-group-erasure-analytics-service"
EVENTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"


@pytest.fixture
async def plane(monkeypatch):
    monkeypatch.setenv("EVENTS_ENABLED", "true")
    plane = await start_service_event_plane("analytics-service", pool=None, strict=False, use_mock=True)
    runtime = SimpleNamespace(event_plane=plane, spec=SimpleNamespace(environment="test"),
                              register_background_task=lambda *a: None, register_shutdown=lambda *a: None)
    _, _, consumer = analytics_main._create_services(analytics_main.SETTINGS)
    analytics_main.wire_analytics_ingestion(runtime, consumer)
    analytics_main.wire_analytics_erasure(runtime)
    yield plane
    await shutdown_service_event_plane()


def _letter(user_id, event_type: str, group: str = "solace-group-analytics", **fields) -> DeadLetterRecord:
    return DeadLetterRecord(original_topic="solace.safety", dlq_topic="solace.safety.dlq", event_type=event_type,
                            event_id=uuid4(), user_id=user_id, consumer_group=group, error_message="synthetic",
                            error_type="RuntimeError", **fields)


async def _delete(plane, user_id, request_id) -> None:
    event = UserDeletedKafkaEvent(user_id=user_id, reason="user_request",
                                  metadata=EventMetadata(correlation_id=request_id, source_service="user-service"))
    consumer = plane._groups[ERASURE_GROUP].consumer
    await consumer._process_message("solace.users", 0, 0, json.dumps(event.to_dict()).encode())


def _reports(plane) -> list:
    return [r for r in plane._outbox_store._records.values() if r.event_type == "user.erasure.completed"]


async def test_ws18_f2_every_dead_letter_of_the_user_goes_also_a_parked_crisis_one(plane) -> None:
    """An analytics dead letter pages nobody: the reaper gives it to the analytics handler only."""
    gone, stays = uuid4(), uuid4()
    for record in (_letter(gone, "diagnosis.completed"),
                   _letter(gone, "safety.crisis.detected", is_retriable=False),
                   _letter(gone, "safety.escalation.triggered"),
                   _letter(stays, "safety.crisis.detected"),
                   _letter(gone, "safety.crisis.detected", group="solace-group-notification")):
        await plane._dlq_store.save(record)
    request_id = uuid4()
    await _delete(plane, gone, request_id)
    left = sorted((r.user_id == gone, r.consumer_group) for r in plane._dlq_store._records.values())
    assert left == [(False, "solace-group-analytics"), (True, "solace-group-notification")]
    [report] = _reports(plane)
    assert report.event_payload["service_name"] == "analytics-service"
    assert report.event_payload["erasure_request_id"] == str(request_id)
    assert report.event_payload["stores"] == {"event_tables": 3}


async def test_ws18_f2_the_report_matches_the_contract_of_the_user_service(plane) -> None:
    from solace_events.schemas import UserErasureCompletedKafkaEvent

    [contract] = load_event_contracts(EVENTS / "analytics__user")
    await _delete(plane, uuid4(), uuid4())
    [row] = _reports(plane)
    report = UserErasureCompletedKafkaEvent.model_validate(row.event_payload)
    assert verify_event_producer(contract, report) == []
    assert set(report.stores) == set(contract.example["stores"])


async def test_ws18_f2_a_failed_erasure_is_not_reported_and_is_tried_again(plane, monkeypatch) -> None:
    user_id = uuid4()

    async def _down(*args, **kwargs):
        raise RuntimeError(f"row of {user_id}")

    monkeypatch.setattr(plane._dlq_store, "delete_for_user", _down)
    await _delete(plane, user_id, uuid4())
    assert _reports(plane) == []
    [record] = plane._dlq_store._records.values()
    assert record.consumer_group == ERASURE_GROUP and record.is_retriable
    assert str(user_id) not in record.error_message and "event_tables" in record.error_message


def test_ws18_f2_the_lifespan_subscribes_the_erasure_consumer_and_watches_it() -> None:
    """Without the watch, ``/live`` stays green when the consumer dies, and every new erasure stays in ``fanout``."""
    task_name = f"consumer:{ERASURE_GROUP}"
    with TestClient(analytics_main.app):
        runtime = analytics_main.app.state.runtime
        plane = runtime.event_plane
        assert ERASURE_GROUP in plane._groups
        assert runtime._background_tasks[task_name] is plane.long_running_tasks()[task_name]
        assert ("event_plane_drain", plane.stop) in runtime._shutdown_closers
