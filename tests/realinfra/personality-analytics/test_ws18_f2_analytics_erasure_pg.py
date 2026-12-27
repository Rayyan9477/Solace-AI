"""WS-18.F2 (W45-data-1) on real Postgres: analytics' dead letters of a deleted user go, and it reports."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "services" / "analytics-service" / "src"))
import main as analytics_main  # noqa: E402
from solace_events.dead_letter import DeadLetterRecord  # noqa: E402
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent  # noqa: E402
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane  # noqa: E402

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def _letter(user_id, event_type: str, group: str, **fields) -> DeadLetterRecord:
    return DeadLetterRecord(original_topic="solace.safety", dlq_topic="solace.safety.dlq", event_type=event_type,
                            event_id=uuid4(), user_id=user_id, consumer_group=group, error_message="synthetic",
                            error_type="RuntimeError", **fields)


async def test_ws18_f2_the_erasure_deletes_the_rows_of_analytics_and_of_nobody_else(pg_migrated, superuser_conn) -> None:
    gone, stays, request_id = uuid4(), uuid4(), uuid4()
    plane = await start_service_event_plane("analytics-service", pool=pg_migrated.app_pool, strict=False, use_mock=True)
    try:
        runtime = SimpleNamespace(event_plane=plane, spec=SimpleNamespace(environment="test"),
                                  register_background_task=lambda *a: None, register_shutdown=lambda *a: None)
        _, _, consumer = analytics_main._create_services(analytics_main.SETTINGS)
        analytics_main.wire_analytics_ingestion(runtime, consumer)
        analytics_main.wire_analytics_erasure(runtime)
        for record in (_letter(gone, "diagnosis.completed", "solace-group-analytics"),
                       _letter(gone, "safety.crisis.detected", "solace-group-analytics", is_retriable=False),
                       _letter(stays, "safety.crisis.detected", "solace-group-analytics"),
                       _letter(gone, "safety.crisis.detected", "solace-group-notification")):
            await plane._dlq_store.save(record)
        event = UserDeletedKafkaEvent(user_id=gone, reason="user_request",
                                      metadata=EventMetadata(correlation_id=request_id, source_service="user-service"))
        group = plane._groups["solace-group-erasure-analytics-service"]
        await group.consumer._process_message("solace.users", 0, 0, json.dumps(event.to_dict()).encode())

        rows = await superuser_conn.fetch(
            "SELECT user_id, consumer_group FROM event_dead_letter WHERE user_id = ANY($1::uuid[])", [gone, stays])
        assert sorted((r["user_id"] == gone, r["consumer_group"]) for r in rows) == [
            (False, "solace-group-analytics"), (True, "solace-group-notification")]
        report = await superuser_conn.fetchval(
            "SELECT event_payload FROM event_outbox WHERE source_service = 'analytics-service' "
            "AND event_type = 'user.erasure.completed' AND aggregate_id = $1", gone)
        report = json.loads(report) if isinstance(report, str) else report
        assert (report["erasure_request_id"], report["stores"]) == (str(request_id), {"event_tables": 2})
    finally:
        await superuser_conn.execute("DELETE FROM event_dead_letter WHERE user_id = ANY($1::uuid[])", [gone, stays])
        await shutdown_service_event_plane("analytics-service")
