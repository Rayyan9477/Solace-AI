"""MVP-269 (WS-06.14) on real Kafka and PostgreSQL: the topics of the registry are created, with their settings, when an
event plane starts.

The planes run with ``strict=False`` because the test broker is published on localhost, which a strict plane refuses.
"""
from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from solace_events.config import TOPIC_CONFIGS, KafkaSettings, TopicConfig
from solace_events.service_plane import ServiceEventPlane
from solace_events.topics import ensure_topics

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

SEVEN_DAYS_MS = 7 * 24 * 3600 * 1000


async def _describe(bootstrap: str, *names: str) -> dict[str, tuple[int, int, dict[str, str]]]:
    """Per existing topic of ``names``: its partitions, its replication and its configuration."""
    from aiokafka.admin import AIOKafkaAdminClient
    from aiokafka.admin.config_resource import ConfigResource, ConfigResourceType

    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
    try:
        await admin.start()
        topics = {topic["topic"]: topic["partitions"] for topic in await admin.describe_topics()}
        found = {}
        for name in set(names) & topics.keys():
            (answer,) = await admin.describe_configs([ConfigResource(ConfigResourceType.TOPIC, name)])
            ((_, _, _, _, entries),) = answer.resources
            found[name] = (len(topics[name]), len(topics[name][0]["replicas"]), {e[0]: e[1] for e in entries})
        return found
    finally:
        await admin.close()


def _settings(kafka: Any) -> KafkaSettings:
    return KafkaSettings(bootstrap_servers=kafka.bootstrap)


async def test_mvp_269_ensure_topics_applies_the_registry_settings(kafka_bootstrap):
    name = f"test.mvp269.{uuid4().hex[:8]}"
    settings, cfg = _settings(kafka_bootstrap), TopicConfig(name=name, partitions=2, retention_ms=SEVEN_DAYS_MS)
    before = asyncio.all_tasks()
    assert await ensure_topics(settings, [cfg]) == [name]
    assert await ensure_topics(settings, [cfg]) == []
    assert asyncio.all_tasks() == before  # neither client left a task behind
    partitions, replication, configs = (await _describe(kafka_bootstrap.bootstrap, name))[name]
    assert (partitions, replication, configs["retention.ms"]) == (2, 1, "604800000")
    assert (configs["cleanup.policy"], configs["min.insync.replicas"]) == ("delete", "1")
    with capture_logs() as logs:  # an existing topic is never altered
        assert await ensure_topics(settings, [cfg.model_copy(update={"partitions": 4, "retention_ms": -1})]) == []
    assert [(e["topic"], e["partitions"], e["expected_partitions"]) for e in logs] == [(name, 2, 4)]
    assert (await _describe(kafka_bootstrap.bootstrap, name))[name] == (partitions, replication, configs)


async def test_mvp_269_two_services_that_start_together_both_succeed(kafka_bootstrap):
    names = {f"test.mvp269.{uuid4().hex[:8]}" for _ in range(6)}
    configs = [TopicConfig(name=name, partitions=2) for name in names]
    created = await asyncio.gather(*(ensure_topics(_settings(kafka_bootstrap), configs) for _ in range(4)))
    assert sorted(name for part in created for name in part) == sorted(names)  # each by one of them


async def test_mvp_269_a_topic_the_broker_refuses_is_an_error(kafka_bootstrap):
    good, bad = (f"test.mvp269.{uuid4().hex[:8]}" for _ in range(2))
    configs = [TopicConfig(name=good), TopicConfig(name=bad, cleanup_policy="no-such-policy")]
    with pytest.raises(Exception, match=bad):
        await ensure_topics(_settings(kafka_bootstrap), configs)
    assert set(await _describe(kafka_bootstrap.bootstrap, good, bad)) == {good}


async def test_mvp_269_plane_start_creates_the_crisis_topics(kafka_bootstrap, pg_migrated):
    plane = ServiceEventPlane(f"svc-269-{uuid4().hex[:6]}", pool=pg_migrated.app_pool,
                              kafka_settings=_settings(kafka_bootstrap), strict=False)
    await plane.start()
    try:
        async with asyncio.timeout(30):
            while plane.readiness() != (True, "ok"):
                await asyncio.sleep(0.05)
        topics = await _describe(kafka_bootstrap.bootstrap, *(c.name for c in TOPIC_CONFIGS.values()))
        assert {"solace.safety", "solace.users"} <= topics.keys() == {c.name for c in TOPIC_CONFIGS.values()}
        assert "topics" not in plane.background_tasks()
    finally:
        await plane.stop()
