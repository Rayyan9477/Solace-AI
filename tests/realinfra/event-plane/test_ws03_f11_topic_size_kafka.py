"""WS-03.F11 on real Kafka: a new topic gets its cap, and the crisis topic none."""
from __future__ import annotations

import pytest
from aiokafka.admin import AIOKafkaAdminClient
from aiokafka.admin.config_resource import ConfigResource, ConfigResourceType

from solace_events.config import TOPIC_CONFIGS, KafkaSettings, SolaceTopic
from solace_events.topics import ensure_topics

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def test_the_broker_takes_the_caps_and_gives_the_crisis_topic_none(kafka_bootstrap):
    bootstrap = kafka_bootstrap.bootstrap
    await ensure_topics(KafkaSettings(bootstrap_servers=bootstrap))
    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
    await admin.start()
    try:
        answers = await admin.describe_configs([ConfigResource(ConfigResourceType.TOPIC, topic.value) for topic in TOPIC_CONFIGS])
    finally:
        await admin.close()
    sizes = {name: {entry[0]: entry[1] for entry in entries}["retention.bytes"]
             for answer in answers for _, _, _, name, entries in answer.resources}
    # -1: no limit. The time of its seven days is all that ends an event about a crisis or an erasure
    assert sizes == {topic.value: str(config.retention_bytes or -1) for topic, config in TOPIC_CONFIGS.items()}
    assert sizes[SolaceTopic.SAFETY.value] == sizes[SolaceTopic.USERS.value] == "-1"
