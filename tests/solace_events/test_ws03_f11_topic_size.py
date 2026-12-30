"""WS-03.F11: a topic of the registry can have a cap on its size, and the crisis topic keeps all of its seven days."""
from __future__ import annotations

from solace_events.config import TOPIC_CONFIGS, SolaceTopic, TopicConfig
from solace_events.topics import plan_topics

SIZES = ("retention.bytes", "segment.bytes")


def _configs(config: TopicConfig) -> dict[str, str]:
    [spec] = plan_topics([config], broker_count=1)
    return {key: spec.configs[key] for key in SIZES if key in spec.configs}


def test_a_topic_with_a_cap_is_asked_for_with_it_and_with_segments_that_can_go():
    """Kafka deletes whole segments only. With its default of 1 GB for one, a cap of 128 MB would delete nothing."""
    config = TOPIC_CONFIGS[SolaceTopic.MESSAGES]
    assert _configs(config) == {"retention.bytes": str(config.retention_bytes), "segment.bytes": str(config.segment_bytes)}
    assert 0 < config.segment_bytes <= config.retention_bytes / 4


def test_the_crisis_topic_is_asked_for_as_before():
    """A cap deletes the oldest events, also when nobody has read them: a page that waits in Kafka would be gone."""
    assert _configs(TOPIC_CONFIGS[SolaceTopic.SAFETY]) == {}


def test_a_new_topic_has_no_cap_until_somebody_gives_it_one():
    assert _configs(TopicConfig(name="solace.next")) == {}
