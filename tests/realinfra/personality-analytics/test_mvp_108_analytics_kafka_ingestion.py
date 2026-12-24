"""MVP-108 on a real broker: a crisis event on solace.safety reaches the analytics counters (WS-18.9)."""
from __future__ import annotations

import asyncio
import sys
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "services" / "analytics-service" / "src"))
import main as analytics_main  # noqa: E402
from aggregations import AnalyticsAggregator, MetricsStore  # noqa: E402
from consumer import AnalyticsConsumer, AnalyticsEvent, EventFilter  # noqa: E402
from solace_events.config import KafkaSettings  # noqa: E402
from solace_events.schemas import CrisisDetectedEvent  # noqa: E402
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane  # noqa: E402

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def _crisis(level: str) -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), crisis_level=level, trigger_indicators=["category:self_harm"],
                               detection_layer=1, confidence=Decimal("0.8"), escalation_action="page")


class _OnlyEvent(EventFilter):
    """Counts one event: the topic's history belongs to other tests."""

    def __init__(self, event_id: UUID) -> None:
        super().__init__()
        self._event_id = event_id

    def should_process(self, event: AnalyticsEvent) -> bool:
        return event.event_id == self._event_id


async def test_mvp_108_crisis_event_on_kafka_is_counted(pg_migrated, kafka_bootstrap) -> None:
    event, key = _crisis("HIGH"), str(uuid4())
    # The broker lives for the session and the group reads from the earliest offset, so events of other tests arrive
    # too. This one stands for them: with the same key it is always delivered first.
    await kafka_bootstrap.produce("solace.safety", _crisis("CRITICAL"), key=key)
    store = MetricsStore()
    consumer = AnalyticsConsumer(aggregator=AnalyticsAggregator(store=store),
                                 event_filter=_OnlyEvent(event.metadata.event_id))
    plane = await start_service_event_plane(
        "analytics-service", pool=pg_migrated.app_pool,
        kafka_settings=KafkaSettings(bootstrap_servers=kafka_bootstrap.bootstrap), strict=False)
    try:
        analytics_main.register_analytics_ingestion(plane, consumer)
        await kafka_bootstrap.produce("solace.safety", event, key=key)
        for _ in range(120):
            if "safety.crisis_events" in store._buckets:
                break
            await asyncio.sleep(0.5)
        counted = [(b.labels, b.count) for b in store._buckets.get("safety.crisis_events", {}).values()]
        assert counted == [({"risk_level": "HIGH", "detection_layer": "1"}, 1)]
        assert consumer.metrics.events_skipped >= 1  # the earlier event was delivered, and not counted here
        assert consumer.metrics.events_failed == 0
    finally:
        await shutdown_service_event_plane("analytics-service")
