"""Creates the topics of the registry (``TOPIC_CONFIGS``) that the broker does not have yet (MVP-269), and shortens the
retention of those that keep the events of users for longer than the registry says (WS-06.F10).

A strict broker creates no topic by itself, so without this crisis events would have none. A broker that does create
them gives a topic one partition and its own retention, whatever the registry says.
"""
from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass
from typing import Any

import structlog

from .config import TOPIC_CONFIGS, KafkaSettings, TopicConfig
from .consumer import _cancel_requested, _KafkaClientTasks

logger = structlog.get_logger(__name__)

# Bound on closing the admin client, which a silent broker can hold up.
_ADMIN_CLOSE_TIMEOUT_SECONDS = 1.0
RETENTION_ATTEMPT_SECONDS = 5.0  # for the retentions; the caller of ``ensure_topics`` is not ready before that
RETENTION_CONNECT_SECONDS = 60.0  # for a later attempt with its own connection
# The pause doubles up to the maximum. That is below the 5 minutes of the short part of a log alert, which would otherwise
# end and mail again for every attempt.
RETENTION_RETRY_BASE_SECONDS = 5.0
RETENTION_RETRY_MAX_SECONDS = 240.0
_RETENTION, _SEGMENT = "retention.ms", "segment.ms"
_SET_ON_THE_TOPIC = 1  # where a value of ``describe_configs`` comes from; any other source is a default of the broker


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
        size = {} if config.retention_bytes is None else {
            "retention.bytes": str(config.retention_bytes), "segment.bytes": str(config.segment_bytes)}
        specs.append(TopicSpec(config.name, config.partitions, replication, size | {
            _RETENTION: str(config.retention_ms),
            _SEGMENT: str(config.segment_ms),
            "cleanup.policy": config.cleanup_policy,
            "min.insync.replicas": str(min(config.min_insync_replicas, replication)),
        }))
    return specs


@contextlib.asynccontextmanager
async def _admin_client(
    kafka_settings: KafkaSettings, admin_factory: Callable[..., Any] | None
) -> AsyncIterator[tuple[_KafkaClientTasks, Any]]:
    """A connected admin client with the runner of its calls; it is closed at the end."""
    from aiokafka.admin import AIOKafkaAdminClient

    client = _KafkaClientTasks()
    admin = (admin_factory or AIOKafkaAdminClient)(**kafka_settings.get_connection_params())
    try:
        await client.run(admin.start())
        yield client, admin
    finally:
        with contextlib.suppress(Exception):  # the work is done, or the first error is on its way up
            await client.stop(admin.close(), admin.close, _ADMIN_CLOSE_TIMEOUT_SECONDS)


async def ensure_topics(
    kafka_settings: KafkaSettings,
    configs: Iterable[TopicConfig] | None = None,
    *,
    admin_factory: Callable[..., Any] | None = None,
) -> list[str]:
    """Create the topics of ``configs`` (default: the whole registry) that are missing; returns the created names.

    A topic that somebody else creates meanwhile is fine. An existing topic with fewer partitions than configured is only
    logged. One that keeps events for longer than configured gets the configured retention, and a shorter one stays. When
    this fails there is an error line and not an exception, because the caller would hold up its crisis events for it; a
    task goes on trying until ``cancel_retention_retries``. The caller bounds the time.

    Raises:
        KafkaError: the broker could not be asked, or it refused a topic. The other topics are created all the same.
    """
    from aiokafka.admin import NewTopic
    from aiokafka.errors import NoError, TopicAlreadyExistsError, for_code

    wanted = {config.name: config for config in (TOPIC_CONFIGS.values() if configs is None else configs)}
    async with _admin_client(kafka_settings, admin_factory) as (client, admin):
        async def partitions() -> dict[str, int]:
            # All topics, never one by name: a broker with auto-creation makes a topic it is asked about.
            return {topic["topic"]: len(topic["partitions"]) for topic in await client.run(admin.describe_topics())}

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
        too_long = await _shorten_retention(client, admin, [
            config for name, config in wanted.items() if name in existing and name not in created])
    for name, config in wanted.items():
        if name in existing and existing[name] < config.partitions:
            logger.warning("kafka_topic_has_too_few_partitions", topic=name, partitions=existing[name],
                           expected_partitions=config.partitions)
    if created:
        logger.info("kafka_topics_created", topics=created)
    if errors:
        raise errors[0]  # the caller tries all of it again, the retentions too
    if too_long:
        retry = asyncio.create_task(_go_on_shortening(kafka_settings, too_long, admin_factory))
        _retention_retries.add(retry)
        retry.add_done_callback(_retention_retries.discard)
    return created


_retention_retries: set[asyncio.Task[None]] = set()


def cancel_retention_retries() -> set[asyncio.Task[None]]:
    """Stop the tasks that still try to shorten a retention; return them, so that the caller can await their end."""
    loop = asyncio.get_running_loop()
    retries = {task for task in _retention_retries if task.get_loop() is loop}
    for task in retries:
        task.cancel()
    return retries


async def _go_on_shortening(
    kafka_settings: KafkaSettings, configs: list[TopicConfig], admin_factory: Callable[..., Any] | None
) -> None:
    """Try the retentions of ``configs`` until the broker has taken them all. Every failure is an error line again."""
    pause = RETENTION_RETRY_BASE_SECONDS
    while configs:
        await asyncio.sleep(pause)
        pause = min(pause * 2, RETENTION_RETRY_MAX_SECONDS)
        try:
            async with (asyncio.timeout(RETENTION_CONNECT_SECONDS),
                        _admin_client(kafka_settings, admin_factory) as (client, admin)):
                configs = await _shorten_retention(client, admin, configs)
        except (Exception, asyncio.CancelledError) as e:
            if _cancel_requested():  # the service stops, and not a client that raised it by itself
                raise asyncio.CancelledError from e
            _not_shortened(configs, type(e).__name__)


def _not_shortened(configs: Iterable[TopicConfig], error_type: str) -> None:
    logger.error("kafka_topic_retention_not_shortened", topics=sorted(config.name for config in configs), error_type=error_type)


async def _shorten_retention(client: _KafkaClientTasks, admin: Any, configs: Iterable[TopicConfig]) -> list[TopicConfig]:
    """Give the topics of ``configs`` that keep their events for longer the configured retention and segments.

    Returns those where that failed, or where nobody knows, after an error line about them.
    """
    from aiokafka.admin.config_resource import ConfigResource, ConfigResourceType
    from aiokafka.errors import NoError, for_code

    open_topics = {config.name: config for config in configs if config.retention_ms >= 0}  # not settled yet
    if not open_topics:
        return []
    error_type = "NoAnswer"
    try:
        async with asyncio.timeout(RETENTION_ATTEMPT_SECONDS):
            too_long: dict[str, tuple[int, dict[str, str]]] = {}  # the retention of now, and what the topic shall have
            for answer in await client.run(admin.describe_configs(
                    [ConfigResource(ConfigResourceType.TOPIC, name) for name in open_topics])):
                for code, _, _, name, entries in answer.resources:
                    if code != NoError.errno:
                        error_type = for_code(code).__name__
                        continue
                    values = {entry[0]: entry[1] for entry in entries}
                    most = {_RETENTION: open_topics[name].retention_ms, _SEGMENT: open_topics[name].segment_ms}
                    shorter = {key: str(limit) for key, limit in most.items() if not 0 <= int(values[key]) <= limit}
                    if not shorter:
                        del open_topics[name]
                        continue
                    # The request replaces all that is set on the topic, so that goes along. The first version of the answer
                    # says "is a default" where the later ones name the source.
                    own = {entry[0]: entry[1] for entry in entries
                           if (entry[3] == _SET_ON_THE_TOPIC if answer.API_VERSION else not entry[3])}
                    too_long[name] = int(values[_RETENTION]), own | shorter
            if too_long:
                for answer in await client.run(admin.alter_configs(
                        [ConfigResource(ConfigResourceType.TOPIC, name, wanted) for name, (_, wanted) in too_long.items()])):
                    for code, _, _, name in answer.resources:
                        if code != NoError.errno:
                            error_type = for_code(code).__name__
                            continue
                        config, (before_ms, wanted) = open_topics.pop(name), too_long[name]
                        if int(wanted.get(_RETENTION, before_ms)) != before_ms:
                            logger.warning("kafka_topic_retention_shortened", topic=name, before_ms=before_ms,
                                           retention_ms=config.retention_ms)
                        else:
                            logger.info("kafka_topic_segments_shortened", topic=name, segment_ms=config.segment_ms)
    except (Exception, asyncio.CancelledError) as e:
        if _cancel_requested():
            raise
        error_type = type(e).__name__  # type only: the message can quote the address of the broker
    if open_topics:
        _not_shortened(open_topics.values(), error_type)
    return list(open_topics.values())
