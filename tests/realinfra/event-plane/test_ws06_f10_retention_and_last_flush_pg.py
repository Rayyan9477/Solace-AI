"""WS-06.F10 on real Kafka and PostgreSQL: an old topic gets the 7 days, and a stop sends what was stored last."""
from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from solace_events import service_plane, topics
from solace_events.config import KafkaSettings, TopicConfig
from solace_events.publisher import OutboxPoller
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_events.service_plane import ServiceEventPlane
from solace_events.topics import ensure_topics

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

SEVEN_DAYS_MS, SEGMENT_MS = 604800000, 21600000
NINETY_DAYS = str(90 * 24 * 3600 * 1000)


async def _configs(bootstrap: str, name: str) -> dict[str, str]:
    from aiokafka.admin import AIOKafkaAdminClient
    from aiokafka.admin.config_resource import ConfigResource, ConfigResourceType

    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
    try:
        await admin.start()
        (answer,) = await admin.describe_configs([ConfigResource(ConfigResourceType.TOPIC, name)])
        ((code, _, _, _, entries),) = answer.resources
        assert code == 0
        return {entry[0]: entry[1] for entry in entries}
    finally:
        await admin.close()


async def _create(bootstrap: str, name: str, **configs: str) -> None:
    from aiokafka.admin import AIOKafkaAdminClient, NewTopic

    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
    try:
        await admin.start()
        await admin.create_topics([NewTopic(name, 1, 1, topic_configs={k.replace("_", "."): v for k, v in configs.items()})])
    finally:
        await admin.close()


async def test_an_existing_topic_gets_the_seven_days_and_keeps_its_other_settings(kafka_bootstrap):
    bootstrap, long, short = kafka_bootstrap.bootstrap, f"test.f10.{uuid4().hex[:8]}", f"test.f10.{uuid4().hex[:8]}"
    await _create(bootstrap, long, retention_ms=NINETY_DAYS, max_message_bytes="2000000")
    await _create(bootstrap, short, retention_ms="86400000", segment_ms="3600000")
    settings = KafkaSettings(bootstrap_servers=bootstrap)
    wanted = [TopicConfig(name=long, partitions=1), TopicConfig(name=short, partitions=1)]
    before = await _configs(bootstrap, short)
    with capture_logs() as logs:
        assert await ensure_topics(settings, wanted) == []
    assert [(e["event"], e["topic"], e["before_ms"]) for e in logs] == [
        ("kafka_topic_retention_shortened", long, int(NINETY_DAYS))]
    now = await _configs(bootstrap, long)
    assert (now["retention.ms"], now["segment.ms"], now["max.message.bytes"]) == (
        str(SEVEN_DAYS_MS), str(SEGMENT_MS), "2000000")
    assert await _configs(bootstrap, short) == before
    with capture_logs() as logs:
        await ensure_topics(settings, wanted)
    assert logs == []


async def test_a_topic_whose_first_attempt_broke_off_gets_the_seven_days_all_the_same(kafka_bootstrap, monkeypatch):
    from aiokafka.admin import AIOKafkaAdminClient

    class _BreaksOffOnce(AIOKafkaAdminClient):
        broke_off = False

        async def describe_configs(self, *args, **kwargs):
            if not _BreaksOffOnce.broke_off:
                _BreaksOffOnce.broke_off = True
                raise ConnectionError("synthetic")
            return await super().describe_configs(*args, **kwargs)

    monkeypatch.setattr(topics, "RETENTION_RETRY_BASE_SECONDS", 0.1)
    bootstrap, name = kafka_bootstrap.bootstrap, f"test.f10.{uuid4().hex[:8]}"
    await _create(bootstrap, name, retention_ms=NINETY_DAYS)
    await ensure_topics(KafkaSettings(bootstrap_servers=bootstrap), [TopicConfig(name=name, partitions=1)],
                        admin_factory=_BreaksOffOnce)
    assert (await _configs(bootstrap, name))["retention.ms"] == NINETY_DAYS
    (retry,) = topics._retention_retries
    await asyncio.wait_for(retry, 60)
    assert (await _configs(bootstrap, name))["retention.ms"] == str(SEVEN_DAYS_MS) and not topics._retention_retries


class _PollsOnce(OutboxPoller):
    """Polls at its start and then not again, so only the stop can send what is stored after that poll."""

    def __init__(self, publisher, **kwargs) -> None:
        super().__init__(publisher, poll_interval_ms=60_000, **kwargs)
        self.polled = asyncio.Event()

    async def _flush(self) -> int:
        try:
            return await super()._flush()
        finally:
            self.polled.set()


async def test_a_stop_right_after_the_last_publish_sends_the_event(kafka_bootstrap, pg_migrated, monkeypatch):
    """The shutdown closers of a service write their last pages just before the plane stops."""
    monkeypatch.setattr(service_plane, "OutboxPoller", _PollsOnce)
    service = f"svc-f10-{uuid4().hex[:6]}"
    plane = ServiceEventPlane(service, pool=pg_migrated.app_pool, strict=False, watch_lag=(),
                              kafka_settings=KafkaSettings(bootstrap_servers=kafka_bootstrap.bootstrap))
    await plane.start()
    try:
        async with asyncio.timeout(30):
            while plane.readiness() != (True, "ok"):
                await asyncio.sleep(0.05)
            await plane._poller.polled.wait()  # on a busy machine that poll could still be in hand, and take the events
        for _ in range(3):
            await plane.publish(CrisisDetectedEvent(
                user_id=uuid4(), crisis_level=CrisisLevel.CRITICAL, trigger_indicators=["suicidal_ideation"],
                detection_layer=1, confidence=Decimal("0.9"), escalation_action="page_on_call"))
    finally:
        began = time.monotonic()
        await plane.stop()
    assert time.monotonic() - began < 5
    async with pg_migrated.app_pool.acquire() as conn:
        rows = await conn.fetch("SELECT status FROM event_outbox WHERE source_service = $1", service)
    assert [row["status"] for row in rows] == ["PUBLISHED"] * 3
