"""WS-06.F9 on a real broker: consumers that start while it boots, and the same ones after ``docker restart``.

The broker of the session cannot do this: Docker gives it another port when it starts again. So this module has its own,
on a fixed port. For a moment after its port is open, Kafka answers a metadata request without naming a broker, and that
is when the consumer of the live run of 2026-12-26 died. That moment is too short to be met for certain, so a stand-in on
the same port gives this answer until every consumer has had it, and then the real broker takes over.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import struct
from collections.abc import AsyncIterator, Callable, Iterator
from decimal import Decimal
from typing import Any
from uuid import uuid4

import docker
import pytest
from aiokafka import AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import KafkaError, TopicAlreadyExistsError
from aiokafka.protocol.admin import ApiVersionRequest, ApiVersionResponse_v0
from aiokafka.protocol.metadata import MetadataRequest, MetadataResponse_v0, MetadataResponse_v1
from structlog.testing import capture_logs

from solace_events import service_plane
from solace_events.config import KafkaSettings, ProducerSettings
from solace_events.consumer import create_consumer
from solace_events.publisher import (
    AIOKafkaProducerAdapter,
    EventPublisher,
    InMemoryOutboxStore,
    OutboxPoller,
)
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_events.service_plane import _ConsumerGroup
from solace_testing.realinfra import IMAGE_REFS

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

# Kafka with its ZooKeeper beside it, as in the compose files: with KRaft there is no such moment. Both keep their data over
# a restart, and the short ticks end the session of the broker before it comes back.
_START = """printf 'clientPort=2181\\ndataDir=/tmp/zookeeper\\ntickTime=1000\\nadmin.enableServer=false\\n' > /tmp/zk.properties
KAFKA_HEAP_OPTS=-Xmx128m zookeeper-server-start /tmp/zk.properties >/tmp/zk.log 2>&1 &
exec /etc/confluent/docker/run"""
TOPIC, CRISIS, GROUPS = "solace.safety", "safety.crisis.detected", 8


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _wait_until(condition: Callable[[], Any], timeout: float) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.05)


@pytest.fixture
def broker() -> Iterator[tuple[Any, str]]:
    """A container that was created and not started, and the address it will have."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client = docker.from_env()
    container = client.containers.create(
        IMAGE_REFS["kafka"], ["bash", "-c", _START], name=f"solace-ws06-f9-{uuid4().hex[:8]}",
        ports={"9092/tcp": ("127.0.0.1", port)},
        environment={
            "KAFKA_BROKER_ID": "1", "KAFKA_ZOOKEEPER_CONNECT": "localhost:2181",
            "KAFKA_ZOOKEEPER_SESSION_TIMEOUT_MS": "4000",
            "KAFKA_LISTENERS": "PLAINTEXT://0.0.0.0:9092,INTERNAL://localhost:9093",
            "KAFKA_ADVERTISED_LISTENERS": f"PLAINTEXT://127.0.0.1:{port},INTERNAL://localhost:9093",
            "KAFKA_LISTENER_SECURITY_PROTOCOL_MAP": "PLAINTEXT:PLAINTEXT,INTERNAL:PLAINTEXT",
            "KAFKA_INTER_BROKER_LISTENER_NAME": "INTERNAL",
            "KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR": "1", "KAFKA_AUTO_CREATE_TOPICS_ENABLE": "false",
            "KAFKA_GROUP_INITIAL_REBALANCE_DELAY_MS": "0", "KAFKA_HEAP_OPTS": "-Xms256m -Xmx512m"})
    try:
        yield container, f"127.0.0.1:{port}"
    finally:
        container.remove(force=True, v=True)
        client.close()


@contextlib.asynccontextmanager
async def _broker_that_names_none(bootstrap: str) -> AsyncIterator[None]:
    """What a real broker says while it boots: which requests it knows, and metadata with no broker in it."""
    api_versions, metadata = ApiVersionRequest[0].API_KEY, MetadataRequest[0].API_KEY
    answers = {(api_versions, 0): ApiVersionResponse_v0(error_code=0, api_versions=[(metadata, 0, 1), (api_versions, 0, 0)]),
               (metadata, 0): MetadataResponse_v0(brokers=[], topics=[]),
               (metadata, 1): MetadataResponse_v1(brokers=[], controller_id=-1, topics=[])}
    writers = []

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writers.append(writer)
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionError, KeyError):  # KeyError: hang up, as Kafka does
            while True:
                request = await reader.readexactly(int.from_bytes(await reader.readexactly(4)))
                key, version, correlation = struct.unpack(">hhi", request[:8])
                body = struct.pack(">i", correlation) + answers[key, version].encode()
                writer.write(struct.pack(">i", len(body)) + body)
        writer.close()

    host, _, port = bootstrap.partition(":")
    server = await asyncio.start_server(answer, host, int(port))
    try:
        yield
    finally:
        server.close()
        for writer in writers:
            writer.close()
        await server.wait_closed()


async def _create_topic(bootstrap: str) -> None:
    async with asyncio.timeout(120):
        while True:
            admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
            try:
                await admin.start()
                with contextlib.suppress(TopicAlreadyExistsError):
                    await admin.create_topics([NewTopic(TOPIC, num_partitions=2, replication_factor=1)])
                return
            except (KafkaError, OSError, AssertionError, IndexError):  # it is still booting
                await asyncio.sleep(0.5)
            finally:
                await admin.close()


async def _produce(bootstrap: str, event: CrisisDetectedEvent) -> Any:
    async with AIOKafkaProducer(bootstrap_servers=bootstrap) as producer:
        await producer.send_and_wait(TOPIC, json.dumps(event.to_dict()).encode())
    return event.metadata.event_id


async def test_ws06_f9_consumers_that_meet_a_booting_broker_read_afterwards_and_after_its_restart(broker, monkeypatch):
    container, bootstrap = broker
    monkeypatch.setattr(service_plane, "CONNECT_BACKOFF_BASE_SECONDS", 0.01)
    monkeypatch.setattr(service_plane, "CONNECT_BACKOFF_MAX_SECONDS", 0.05)
    settings = KafkaSettings(_env_file=None, bootstrap_servers=bootstrap)
    handled: dict[str, list[Any]] = {f"g-06-f9-{n}": [] for n in range(GROUPS)}
    groups = []
    for name, seen in handled.items():
        async def note(event: Any, seen: list[Any] = seen) -> None:
            seen.append(event.metadata.event_id)

        group = _ConsumerGroup(name, 5, create_consumer(name, kafka_settings=settings))
        group.add(TOPIC, [CRISIS], note)
        groups.append(group)
    publisher = EventPublisher(AIOKafkaProducerAdapter(settings, ProducerSettings()), InMemoryOutboxStore())
    publisher._connect_backoff_base = 0.01
    monkeypatch.setattr("solace_events.publisher.CONNECT_BACKOFF_MAX_SECONDS", 0.05)
    poller = OutboxPoller(publisher)
    before = asyncio.all_tasks()
    with capture_logs() as logs:
        def met() -> set[str]:
            return {entry["consumer_group"] for entry in logs
                    if entry["event"] == "event_consumer_down" and entry["error_type"] == "NoBrokerKnownError"}

        try:
            async with _broker_that_names_none(bootstrap):
                for group in groups:
                    group.start()
                await publisher.start()
                await poller.start()
                await _wait_until(lambda: met() == set(handled), timeout=60)
            await asyncio.to_thread(container.start)
            await _create_topic(bootstrap)
            first = await _produce(bootstrap, _crisis())
            second = await publisher.publish(_crisis())
            await _wait_until(lambda: all({first, second} <= set(seen) for seen in handled.values()), timeout=60)
            await _wait_until(lambda: all(group.problem() is None for group in groups), timeout=30)

            restarted_at = len(logs)
            await asyncio.to_thread(container.restart, timeout=30)
            third = await publisher.publish(_crisis())
            await _wait_until(lambda: all(third in seen for seen in handled.values()), timeout=90)
            assert all(seen.count(event) == 1 for seen in handled.values() for event in (first, second, third))
            await _wait_until(lambda: all(group.problem() is None for group in groups), timeout=60)
            downs = [entry for entry in logs[restarted_at:] if entry["event"] == "event_consumer_down"]
            assert downs == []  # aiokafka rides out an outage of this length
        finally:
            await poller.stop()
            await asyncio.gather(*(group.stop() for group in groups))
            await publisher.stop()
    with contextlib.suppress(TimeoutError):
        await _wait_until(lambda: not asyncio.all_tasks() - before, timeout=2.0)
    assert {task.get_coro().__qualname__ for task in asyncio.all_tasks() - before} == set()
