"""Creates the topics of the registry (``TOPIC_CONFIGS``) that the broker does not have yet (MVP-269).

A strict broker creates no topic by itself, so without this crisis events would have none. A broker that does create
them gives a topic one partition and its own retention, whatever the registry says.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import structlog

from .config import TOPIC_CONFIGS, KafkaSettings, TopicConfig
from .consumer import _KafkaClientTasks

logger = structlog.get_logger(__name__)

# Bound on closing the admin client, which a silent broker can hold up.
_ADMIN_CLOSE_TIMEOUT_SECONDS = 1.0


@dataclass(frozen=True)
class TopicSpec:
    """A topic as it is asked for on one cluster."""

    name: str
    partitions: int
    replication_factor: int
    configs: dict[str, str]


def plan_topics(configs: Iterable[TopicConfig], *, broker_count: int) -> list[TopicSpec]:
    """What to ask a cluster of ``broker_count`` brokers for: no more replicas than there are brokers.

    Raises:
        ValueError: there is no broker.
    """
    if broker_count < 1:
        raise ValueError("topics need at least one broker")
    specs = []
    for config in configs:
        replication = min(config.replication_factor, broker_count)
        specs.append(TopicSpec(config.name, config.partitions, replication, {
            "retention.ms": str(config.retention_ms),
            "cleanup.policy": config.cleanup_policy,
            "min.insync.replicas": str(min(config.min_insync_replicas, replication)),
        }))
    return specs


async def ensure_topics(
    kafka_settings: KafkaSettings,
    configs: Iterable[TopicConfig] | None = None,
    *,
    admin_factory: Callable[..., Any] | None = None,
) -> list[str]:
    """Create the topics of ``configs`` (default: the whole registry) that are missing; returns the created names.

    A topic that somebody else creates meanwhile is fine. An existing topic is never altered, but one with fewer
    partitions than configured is logged. The caller bounds the time.

    Raises:
        KafkaError: the broker could not be asked, or it refused a topic. The other topics are created all the same.
    """
    from aiokafka.admin import AIOKafkaAdminClient, NewTopic
    from aiokafka.errors import NoError, TopicAlreadyExistsError, for_code

    wanted = {config.name: config for config in (TOPIC_CONFIGS.values() if configs is None else configs)}
    client = _KafkaClientTasks()
    admin = (admin_factory or AIOKafkaAdminClient)(**kafka_settings.get_connection_params())

    async def partitions() -> dict[str, int]:
        # All topics, never one by name: a broker with auto-creation makes a topic it is asked about.
        return {topic["topic"]: len(topic["partitions"]) for topic in await client.run(admin.describe_topics())}

    try:
        await client.run(admin.start())
        existing = await partitions()
        missing = [config for name, config in wanted.items() if name not in existing]
        created: list[str] = []
        errors: list[Exception] = []
        if missing:
            brokers = (await client.run(admin.describe_cluster()))["brokers"]
            specs = plan_topics(missing, broker_count=len(brokers))
            try:
                answer = await client.run(admin.create_topics([
                    NewTopic(spec.name, spec.partitions, spec.replication_factor, topic_configs=spec.configs)
                    for spec in specs]))
                codes = {name: code for name, code, *_ in answer.topic_errors}
            except TopicAlreadyExistsError as e:
                codes = dict.fromkeys((spec.name for spec in specs), e.errno)
            for spec in specs:
                # aiokafka raises nothing for a topic that was refused; one without an answer is an unknown error.
                code = codes.get(spec.name, -1)
                if code == NoError.errno:
                    created.append(spec.name)
                elif code != TopicAlreadyExistsError.errno:
                    error = for_code(code)
                    logger.error("kafka_topic_not_created", topic=spec.name, error_type=error.__name__)
                    errors.append(error(f"topic {spec.name}"))
            if len(created) + len(errors) < len(specs):  # somebody else was faster, perhaps the broker by itself
                existing = await partitions()
    finally:
        with contextlib.suppress(Exception):  # the topics are there, or the first error is on its way up
            await client.stop(admin.close(), admin.close, _ADMIN_CLOSE_TIMEOUT_SECONDS)
    for name, config in wanted.items():
        if name in existing and existing[name] < config.partitions:
            logger.warning("kafka_topic_has_too_few_partitions", topic=name, partitions=existing[name],
                           expected_partitions=config.partitions)
    if created:
        logger.info("kafka_topics_created", topics=created)
    if errors:
        raise errors[0]
    return created
