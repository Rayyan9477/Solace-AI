"""WS-11.F7: the session, reply and intervention figures have publishers, and no ratio is called an adherence."""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "services" / "analytics-service" / "src"))
import main as analytics_main  # noqa: E402
from reports import ReportTimeRange, ReportType  # noqa: E402

from services.orchestrator_service.src.events import EventFactory, to_kafka_event  # noqa: E402
from services.therapy_service.src.events import InterventionCompletedEvent  # noqa: E402
from services.therapy_service.src.events import to_kafka_event as therapy_kafka_event  # noqa: E402
from solace_events.schemas import CrisisDetectedEvent, EscalationTriggeredEvent  # noqa: E402

INGESTION = "consumer:solace-group-analytics"


async def _report(report_service, report_type):
    return await report_service.generate_report(report_type, ReportTimeRange.for_last_day(), use_cache=False)


def _data(report, title):
    return next(section for section in report.sections if section.title == title).data


async def _escalated(consumer, *, crises, escalations):
    for _ in range(crises):
        await consumer.handle_event(CrisisDetectedEvent(
            user_id=uuid4(), crisis_level="HIGH", trigger_indicators=["self_harm"], detection_layer=1, confidence="0.9",
            escalation_action="page_on_call"))
    for _ in range(escalations):
        await consumer.handle_event(EscalationTriggeredEvent(user_id=uuid4(), escalation_reason="", priority="HIGH"))


@pytest.mark.parametrize(("crises", "escalations"), [(0, 0), (1, 2), (2, 1)])
async def test_ws_11_f7_no_adherence_is_claimed_that_nobody_has_measured(
    analytics_consumer, report_service, crises, escalations
) -> None:
    """An escalation is not matched with its crisis, so 2 for 1 crisis is no 200% of a protocol."""
    await _escalated(analytics_consumer, crises=crises, escalations=escalations)
    report = await _report(report_service, ReportType.COMPLIANCE_AUDIT)
    status = _data(report, "Regulatory Compliance Status")
    assert status["escalation_protocol_adherence"] == "not_assessed"
    assert "escalation_protocol_adherence" in status["_note"]
    counts = _data(report, "Safety Compliance")
    assert (counts["total_crisis_detections"], counts["total_escalations_triggered"]) == (crises, escalations)


async def test_ws_11_f7_what_the_producers_send_fills_the_session_reply_and_intervention_figures(
    analytics_consumer, report_service
) -> None:
    user, session, turn = uuid4(), uuid4(), uuid4()
    for event in (
        EventFactory.session_started(session, user, turn, session_number=2, channel="ws"),
        EventFactory.message_processed(session, user, 1500.0, response_length=20, correlation_id=turn),
        EventFactory.session_ended(session, user, duration_seconds=600),
    ):
        await analytics_consumer.handle_event(to_kafka_event(event))
    await analytics_consumer.handle_event(therapy_kafka_event(
        InterventionCompletedEvent.create(uuid4(), session, user, "a name", 0.6, modality="dbt")))
    session_data = _data(await _report(report_service, ReportType.SESSION_SUMMARY), "Session Overview")
    assert session_data == {"total_sessions_started": 1, "total_sessions_completed": 1, "completion_rate": "100.0%",
                            "average_duration_minutes": 10.0}
    health = _data(await _report(report_service, ReportType.OPERATIONAL_HEALTH), "System Performance")
    assert (health["total_responses_generated"], health["average_response_time_ms"]) == (1, 1500.0)
    clinical = await _report(report_service, ReportType.CLINICAL_OUTCOMES)
    assert clinical.summary["total_interventions"] == 1 and clinical.summary["modality_distribution"] == {"DBT": 1}


def _calls(root: Path) -> set[str]:
    """The names that the code below ``root`` calls, as ``name(`` or ``something.name(``."""
    found = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                found |= {node.func.attr, f"{owner}.{node.func.attr}"}
    return found


@pytest.mark.parametrize(("service", "call"), [
    ("orchestrator_service", "EventFactory.session_started"), ("orchestrator_service", "EventFactory.session_ended"),
    ("orchestrator_service", "EventFactory.message_processed"), ("therapy_service", "InterventionCompletedEvent.create"),
])
def test_ws_11_f7_every_event_of_a_reported_figure_is_made_by_the_running_code(service, call) -> None:
    """The factories were there, and nothing called them: the reports showed 0 sessions while people chatted."""
    assert call in _calls(REPO / "services" / service / "src")


def test_ws_11_f7_live_says_when_the_ingestion_has_ended() -> None:
    """Without it the container is not restarted, and nothing is counted any more."""
    with TestClient(analytics_main.app) as client:
        plane = analytics_main.app.state.runtime.event_plane
        assert client.get("/live").status_code == 200
        task = plane.long_running_tasks()[INGESTION]
        client.portal.call(task.cancel)
        until = time.monotonic() + 5
        while client.get("/live").status_code == 200 and time.monotonic() < until:
            time.sleep(0.05)
        assert client.get("/live").status_code == 503
