"""MVP-269 (Kafka part): there is one topic registry, it carries the D-24 retention, and no broker creates topics itself."""
from __future__ import annotations

import pytest

from solace_events.config import TOPIC_CONFIGS, SolaceTopic
from solace_infrastructure.kafka.topics import TopicManager
from tests.deploy.conftest import registry, render  # noqa: F401  # the merged compose files, as compose reads them

SEVEN_DAYS_MS = 7 * 24 * 3600 * 1000


def test_mvp_269_registry_carries_d24_retention() -> None:
    assert set(TOPIC_CONFIGS) == set(SolaceTopic)
    assert TOPIC_CONFIGS[SolaceTopic.SAFETY].retention_ms == SEVEN_DAYS_MS
    assert TOPIC_CONFIGS[SolaceTopic.USERS].retention_ms == SEVEN_DAYS_MS


def test_mvp_269_the_older_registry_holds_the_same_topics() -> None:
    manager = TopicManager()
    manager.register_solace_topics()
    older = {name: (topic.partitions, topic.retention_ms) for name, topic in manager.get_registered_topics().items()}
    assert older == {topic.name: (topic.partitions, topic.retention_ms) for topic in TOPIC_CONFIGS.values()}


@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_mvp_269_the_broker_creates_no_topic_itself(render, profile) -> None:  # noqa: F811
    broker = render(profile).services["kafka"]["environment"]
    assert broker["KAFKA_AUTO_CREATE_TOPICS_ENABLE"] == "false"
