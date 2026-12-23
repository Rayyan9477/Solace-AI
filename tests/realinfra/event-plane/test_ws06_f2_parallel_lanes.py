"""WS-06.F2 on real Kafka and PostgreSQL: the leader of one partition of the crisis topic is frozen. Its sends time out,
one new event per second, and new crisis events of the other partition go out at once all the same.

The cluster has two brokers. The test owns it, because the session's broker is one node: a frozen one stops everything.
The plane runs with ``strict=False`` because the brokers are published on localhost, which a strict plane refuses.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import docker.errors
import pytest
import pytest_asyncio
from aiokafka import AIOKafkaConsumer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import KafkaError
from aiokafka.partitioner import DefaultPartitioner

from solace_events.config import KafkaSettings, ProducerSettings
from solace_events.postgres_stores import PostgresOutboxStore
from solace_events.publisher import (
    SEND_TIMEOUT_SECONDS,
    AIOKafkaProducerAdapter,
    EventPublisher,
    MockKafkaProducerAdapter,
    OutboxPoller,
)
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_events.service_plane import ServiceEventPlane
from solace_testing.realinfra import (
    IMAGE_REFS,
    STARTUP_TIMEOUT_S,
    _codec_init,
    _start,
    _stop,
    require_docker,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

SAFETY = "solace.safety"
WORKING, FROZEN = 0, 1  # the partitions of the crisis topic, one on each broker
TRIED_WITHIN = 15.0  # the requirement


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def cluster() -> AsyncIterator[Any]:
    """Two KRaft brokers. The second one only holds data, so freezing it leaves the cluster itself alone."""
    require_docker()
    from testcontainers.core.container import DockerContainer
    from testcontainers.core.network import Network

    ports = {1: _free_port(), 2: _free_port()}
    network = await asyncio.to_thread(Network().create)
    nodes: dict[int, Any] = {}
    try:
        for node, port in ports.items():
            container = (DockerContainer(IMAGE_REFS["kafka"]).with_network(network)
                         .with_network_aliases(f"ws06f2-{node}").with_bind_ports(port, port))
            listeners = f"BROKER://0.0.0.0:9092,OUTSIDE://0.0.0.0:{port}"
            for name, value in {
                "CLUSTER_ID": "MkU3OEVBNTcwNTJENDM2Qk", "KAFKA_NODE_ID": node,
                "KAFKA_PROCESS_ROLES": "broker,controller" if node == 1 else "broker",
                "KAFKA_CONTROLLER_QUORUM_VOTERS": "1@ws06f2-1:9094",
                "KAFKA_LISTENERS": f"{listeners},CONTROLLER://0.0.0.0:9094" if node == 1 else listeners,
                "KAFKA_ADVERTISED_LISTENERS": f"BROKER://ws06f2-{node}:9092,OUTSIDE://localhost:{port}",
                "KAFKA_LISTENER_SECURITY_PROTOCOL_MAP": "BROKER:PLAINTEXT,OUTSIDE:PLAINTEXT,CONTROLLER:PLAINTEXT",
                "KAFKA_INTER_BROKER_LISTENER_NAME": "BROKER", "KAFKA_CONTROLLER_LISTENER_NAMES": "CONTROLLER",
                "KAFKA_AUTO_CREATE_TOPICS_ENABLE": "false", "KAFKA_HEAP_OPTS": "-Xms256m -Xmx256m",
            }.items():
                container.with_env(name, str(value))
            await asyncio.to_thread(_start, container, f"kafka-{node}")
            nodes[node] = container
        bootstrap = ",".join(f"localhost:{port}" for port in ports.values())
        await _create_topic(bootstrap)
        yield SimpleNamespace(bootstrap=bootstrap, second=nodes[2].get_wrapped_container())
    finally:
        for node, container in nodes.items():
            await asyncio.to_thread(_stop, container, f"kafka-{node}")
        await asyncio.to_thread(network.remove)


async def _create_topic(bootstrap: str) -> None:
    """Once both brokers are there. Two Java machines can take minutes to start on a loaded machine."""
    async with asyncio.timeout(STARTUP_TIMEOUT_S * 2):
        while True:
            admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
            try:
                await admin.start()
                if len((await admin.describe_cluster())["brokers"]) == 2:
                    await admin.create_topics([NewTopic(SAFETY, -1, -1, replica_assignments={WORKING: [1], FROZEN: [2]})])
                    return
            except (KafkaError, OSError):
                pass
            finally:
                await admin.close()
            await asyncio.sleep(0.5)


@contextlib.asynccontextmanager
async def _frozen(container: Any) -> AsyncIterator[None]:
    """On a loaded machine runc may need several tries ("unable to freeze")."""
    for tries_left in reversed(range(20)):
        try:
            await asyncio.to_thread(container.pause)
            break
        except docker.errors.APIError as e:
            if "unable to freeze" not in str(e) or not tries_left:
                raise
        await asyncio.sleep(0.5)
    try:
        yield
    finally:
        await asyncio.to_thread(container.unpause)


def _user_of(partition: int) -> UUID:
    """A user whose events go to ``partition``."""
    while True:
        user = uuid4()
        if DefaultPartitioner()(str(user).encode(), [0, 1], [0, 1]) == partition:
            return user


def _crisis(user: UUID) -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=user, session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _wait_until(condition: Callable[[], Any], timeout: float) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.05)


class _Plane:
    """A running event plane, with the time of the first send of each event."""

    def __init__(self, cluster: Any, pg: Any) -> None:
        self.pg = pg
        self.service = f"svc-f2-{uuid4().hex[:6]}"
        self.plane = ServiceEventPlane(self.service, pool=pg.app_pool, strict=False,
                                       kafka_settings=KafkaSettings(bootstrap_servers=cluster.bootstrap))
        self.first_try: dict[str, float] = {}
        self.in_flight = self.most_in_flight = 0
        producer = self.plane.publisher._producer
        send = producer.send

        async def noted(topic: str, key: str, value: dict[str, Any]) -> None:
            self.first_try.setdefault(value["metadata"]["event_id"], time.monotonic())
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
            try:
                await send(topic, key, value)
            finally:
                self.in_flight -= 1

        producer.send = noted

    async def __aenter__(self) -> _Plane:
        await self.plane.start()
        await _wait_until(lambda: self.plane.readiness()[0], 60)
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.plane.stop()

    async def rows(self) -> dict[str, Any]:
        rows = await self.pg.superuser_fetch(
            "SELECT event_id, status, retry_count, claim_token, "
            "EXTRACT(EPOCH FROM published_at - created_at)::float8 AS seconds "
            "FROM event_outbox WHERE source_service = $1", self.service)
        return {str(row["event_id"]): row for row in rows}


async def test_ws06_f2_a_frozen_partition_leader_does_not_hold_up_new_crisis_events(cluster, pg_migrated):
    dead, users = _user_of(FROZEN), [_user_of(WORKING) for _ in range(2)]
    stored: dict[str, float] = {}
    delivered_to: dict[str, UUID] = {}
    async with _Plane(cluster, pg_migrated) as service:
        async with _frozen(cluster.second):
            began = time.monotonic()
            for second in range(45):
                for user in [dead, *([users[second // 3 % 2]] if second % 3 == 0 else [])]:
                    event = _crisis(user)
                    stored[str(event.metadata.event_id)] = time.monotonic()
                    delivered_to[str(event.metadata.event_id)] = user
                    await service.plane.publish(event)
                await asyncio.sleep(max(began + second + 1 - time.monotonic(), 0))
            await asyncio.sleep(3)
            rows = await service.rows()
            waits = [service.first_try.get(event, float("inf")) - at for event, at in stored.items()]
            assert max(waits) <= TRIED_WITHIN
            alive = [event for event, user in delivered_to.items() if user != dead]
            assert {rows[event]["status"] for event in alive} == {"PUBLISHED"}
            # When the broker freezes, the client can hold a send for 10 s, because it asks that broker for metadata.
            assert max(rows[event]["seconds"] for event in alive) <= SEND_TIMEOUT_SECONDS + 10
            assert not any(row["status"] == "PUBLISHED" for event, row in rows.items() if event not in alive)
            # A delivery to the other partition ends this state, and the next send that times out starts it again.
            await _wait_until(lambda: service.plane.readiness() == (False, f"kafka sends failing: {SAFETY}"), 15)
            assert 10 <= service.most_in_flight <= 37
        await _wait_until(lambda: service.plane.readiness()[0], 60)
        async with asyncio.timeout(90):
            while {row["status"] for row in (await service.rows()).values()} != {"PUBLISHED"}:
                await asyncio.sleep(0.5)
    received = await _received(cluster, stored)
    assert set(received) == set(stored)  # nothing was lost; what timed out may be there twice
    for user in users:  # and without a failure in between, in the order of their storing
        ours = [event for event, whose in delivered_to.items() if whose == user]
        assert [event for event in received if event in ours] == ours
    # An event is there twice only if a send of it was given up on.
    assert all(received[event] <= 1 + rows[event]["retry_count"] for event in alive)


async def _received(cluster: Any, wanted: dict[str, float]) -> Counter[str]:
    """How often each of the ``wanted`` events is on the crisis topic, in the order of the first copies."""
    found: Counter[str] = Counter()
    consumer = AIOKafkaConsumer(SAFETY, bootstrap_servers=cluster.bootstrap, auto_offset_reset="earliest")
    await consumer.start()
    try:
        ends = await consumer.end_offsets(consumer.assignment())
        async with asyncio.timeout(60):
            while any([await consumer.position(partition) < end for partition, end in ends.items()]):
                for records in (await consumer.getmany(timeout_ms=500)).values():
                    for record in records:
                        event = json.loads(record.value)["metadata"]["event_id"]
                        if event in wanted:
                            found[event] += 1
    finally:
        await consumer.stop()
    return found


async def test_ws06_f2_stop_during_the_outage_ends_in_time_and_hands_every_claim_back(cluster, pg_migrated):
    dead = _user_of(FROZEN)
    before = asyncio.all_tasks()
    async with _Plane(cluster, pg_migrated) as service:
        async with _frozen(cluster.second):
            for _ in range(30):
                await service.plane.publish(_crisis(dead))
            await _wait_until(lambda: service.in_flight >= 16, 10)
            stop_poller, when_stopped = service.plane.poller.stop, []

            async def noted_stop() -> None:
                await stop_poller()
                when_stopped.extend((await service.rows()).values())

            service.plane.poller.stop = noted_stop
            began = time.monotonic()
            await service.plane.stop()
            assert time.monotonic() - began < 5.0
            for rows in (when_stopped, (await service.rows()).values()):  # already when the producer is stopped next
                assert {(row["status"], row["retry_count"], row["claim_token"]) for row in rows} == {("PENDING", 0, None)}
            with contextlib.suppress(TimeoutError):
                await _wait_until(lambda: not asyncio.all_tasks() - before, 1.0)
            assert {task.get_coro().__qualname__ for task in asyncio.all_tasks() - before} == set()


@pytest.mark.parametrize("connections", [1, 3, 5])
async def test_ws06_f2_no_claim_is_left_when_the_poller_has_stopped(connections, pg_migrated):
    """The database pool is closed right after it. A claim that is lost there keeps its event back for two minutes."""
    class _Silent(MockKafkaProducerAdapter):
        in_flight = 0

        async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
            self.in_flight += 1
            await asyncio.Event().wait()

    service, producer = f"svc-f2-{uuid4().hex[:6]}", _Silent()
    pool = await asyncpg.create_pool(pg_migrated.dsn_app, min_size=1, max_size=connections,
                                     command_timeout=60, init=_codec_init())  # as PostgresClient
    try:
        publisher = EventPublisher(producer, PostgresOutboxStore(pool, source_service=service))
        poller = OutboxPoller(publisher, stop_timeout_seconds=3.0)
        await publisher.start()
        for _ in range(30):
            await publisher.publish(_crisis(uuid4()))
        await poller.start()
        await _wait_until(lambda: producer.in_flight >= 17, 20)
        await poller.stop()
        rows = await pg_migrated.superuser_fetch(
            "SELECT status, claim_token FROM event_outbox WHERE source_service = $1", service)
        assert Counter((row["status"], row["claim_token"]) for row in rows) == {("PENDING", None): 30}
        await publisher.stop()
    finally:
        pool.terminate()


async def test_ws06_f2_a_partition_whose_leader_was_gone_takes_events_again(cluster):
    """The idempotent client of aiokafka counts a batch that it gives up while there is no leader. The broker then
    refused every later one of that partition, until the service was restarted."""
    adapter = AIOKafkaProducerAdapter(KafkaSettings(bootstrap_servers=cluster.bootstrap), ProducerSettings())
    dead = str(_user_of(FROZEN))

    async def failure() -> str | None:
        try:
            async with asyncio.timeout(SEND_TIMEOUT_SECONDS):
                await adapter.send(SAFETY, dead, {"metadata": {"event_id": str(uuid4())}})
        except (KafkaError, TimeoutError) as e:
            return type(e).__name__
        return None

    await adapter.start()
    try:
        assert await failure() is None
        async with _frozen(cluster.second), asyncio.timeout(60):
            while await failure() != "LeaderNotAvailableError":
                pass
        failures = []
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(30):
                while error := await failure():
                    failures.append(error)
                    await asyncio.sleep(1)
                return
        pytest.fail(f"no event of the partition went out in 30 s: {Counter(failures)}")
    finally:
        await adapter.stop()
