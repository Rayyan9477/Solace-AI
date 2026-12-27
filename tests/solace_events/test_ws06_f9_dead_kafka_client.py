"""WS-06.F9: a consumer or producer whose aiokafka client died inside starts over with a new one.

``_Broker`` speaks the few requests that the real aiokafka classes of the lock need, as Kafka 0.10.0 does, so the clients
here are the real ones and die by themselves, at the places where they died in the live run. The same on a real broker is in
``tests/realinfra/event-plane/test_ws06_f9_consumer_restarts.py``.
"""
from __future__ import annotations

import asyncio
import json
import struct
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from decimal import Decimal
from io import BytesIO
from typing import Any
from uuid import uuid4

import pytest
from aiokafka.coordinator.protocol import ConsumerProtocolMemberAssignment
from aiokafka.errors import KafkaError
from aiokafka.protocol.admin import ApiVersionRequest_v0
from aiokafka.protocol.commit import (
    GroupCoordinatorRequest_v0,
    OffsetCommitRequest_v2,
    OffsetFetchRequest_v1,
)
from aiokafka.protocol.fetch import FetchRequest_v2
from aiokafka.protocol.group import (
    HeartbeatRequest_v0,
    JoinGroupRequest_v0,
    LeaveGroupRequest_v0,
    SyncGroupRequest_v0,
)
from aiokafka.protocol.metadata import MetadataRequest_v0, MetadataRequest_v1
from aiokafka.protocol.offset import OffsetRequest_v0
from aiokafka.protocol.produce import ProduceRequest_v2
from aiokafka.record.legacy_records import LegacyRecordBatchBuilder
from structlog.testing import capture_logs

from solace_events import consumer as consumer_module
from solace_events import service_plane
from solace_events.config import ConsumerSettings, KafkaSettings, ProducerSettings
from solace_events.consumer import EventConsumer, MockKafkaConsumerAdapter, create_consumer
from solace_events.errors import EventPublishError
from solace_events.publisher import (
    AIOKafkaProducerAdapter,
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxPoller,
    OutboxStatus,
)
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_events.service_plane import _ConsumerGroup
from solace_security.phi_protection import phi_sanitizer_processor

TOPIC, CRISIS, GROUP = "solace.safety", "safety.crisis.detected", "g-06-f9"
_REQUESTS = {(cls.API_KEY, cls.API_VERSION): cls for cls in (
    ApiVersionRequest_v0, MetadataRequest_v0, MetadataRequest_v1, GroupCoordinatorRequest_v0, JoinGroupRequest_v0,
    SyncGroupRequest_v0, HeartbeatRequest_v0, LeaveGroupRequest_v0, OffsetFetchRequest_v1, OffsetCommitRequest_v2,
    OffsetRequest_v0, FetchRequest_v2, ProduceRequest_v2)}


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _wait_until(condition: Callable[[], Any], timeout: float = 10.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


class _Broker:
    """One broker with one topic of one partition, and one group with one member at a time."""

    def __init__(self) -> None:
        self.log: list[bytes] = []
        self.committed = -1
        self.booting = False  # answers, but with no broker in its metadata, as Kafka does for a moment
        self.errors: dict[type, int] = {}  # the error code of each answer to a request of this class
        self.metadata_takes = 0.0  # seconds
        self.fetch_answers_wrong_partition = False
        self.produced = 0
        self.joins = 0
        self.port = 0
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()

    @property
    def connections(self) -> int:
        return len(self._writers)

    async def up(self) -> None:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", self.port)
        self.port = self._server.sockets[0].getsockname()[1]

    async def down(self) -> None:
        assert self._server is not None
        self._server.close()
        for writer in list(self._writers):
            writer.transport.abort()
        await _wait_until(lambda: not self._writers)

    def settings(self) -> KafkaSettings:
        return KafkaSettings(_env_file=None, bootstrap_servers=f"127.0.0.1:{self.port}")

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writers.add(writer)
        try:
            while True:
                (size,) = struct.unpack(">i", await reader.readexactly(4))
                data = BytesIO(await reader.readexactly(size))
                key, version, correlation_id, client_id = struct.unpack(">hhih", data.read(10))
                data.read(client_id)  # its length
                request = _REQUESTS[key, version].decode(data)
                answer = (await self._answer(request)).encode()
                writer.write(struct.pack(">ii", len(answer) + 4, correlation_id) + answer)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            self._writers.discard(writer)
            writer.close()

    async def _answer(self, request: Any) -> Any:
        kind, reply = type(request), type(request).RESPONSE_TYPE
        error = self.errors.get(kind, 0)
        if kind is ApiVersionRequest_v0:
            return reply(0, [(18, 0, 0)])
        if kind in (MetadataRequest_v0, MetadataRequest_v1):
            await asyncio.sleep(self.metadata_takes)
        if kind is MetadataRequest_v0:
            return reply([] if self.booting else [(1, "127.0.0.1", self.port)], [])
        if kind is MetadataRequest_v1:
            if self.booting:
                return reply([], -1, [])
            return reply([(1, "127.0.0.1", self.port, None)], 1, [(0, TOPIC, False, [(0, 0, 1, [1], [1])])])
        if kind is GroupCoordinatorRequest_v0:
            return reply(error, 1, "127.0.0.1", self.port)
        if kind is JoinGroupRequest_v0:
            self.joins += 1
            name, metadata = request.group_protocols[0]
            return reply(error, self.joins, name, "member", "member", [("member", metadata)])
        if kind is SyncGroupRequest_v0:
            return reply(error, request.group_assignment[0][1] if request.group_assignment
                         else ConsumerProtocolMemberAssignment(0, [(TOPIC, [0])], b"").encode())
        if kind in (HeartbeatRequest_v0, LeaveGroupRequest_v0):
            return reply(error)
        if kind is OffsetFetchRequest_v1:
            return reply([(TOPIC, [(0, self.committed, "", error)])])
        if kind is OffsetCommitRequest_v2:
            if not error:
                self.committed = request.topics[0][1][0][1]
            return reply([(TOPIC, [(0, error)])])
        if kind is OffsetRequest_v0:
            return reply([(TOPIC, [(0, error, [0])])])
        if kind is FetchRequest_v2:
            return await self._fetch(request, reply)
        assert kind is ProduceRequest_v2
        self.produced += 1
        return reply([(TOPIC, [(0, error, self.produced, -1)])], 0)

    async def _fetch(self, request: Any, reply: Any) -> Any:
        offset = request.topics[0][1][0][1]
        if self.fetch_answers_wrong_partition:
            return reply(0, [(TOPIC, [(7, 0, 0, b"")])])
        if offset >= len(self.log):
            await asyncio.sleep(0.05)
        batch = LegacyRecordBatchBuilder(magic=1, compression_type=0, batch_size=1 << 20)
        for value in self.log[offset:offset + 1]:
            batch.append(offset, timestamp=1, key=None, value=value)
        records = bytes(batch.build()) if offset < len(self.log) else b""
        return reply(0, [(TOPIC, [(0, 0, len(self.log), records)])])

    def write(self, event: CrisisDetectedEvent) -> Any:
        self.log.append(json.dumps(event.to_dict()).encode())
        return event.metadata.event_id


@pytest.fixture
async def broker() -> AsyncIterator[_Broker]:
    broker = _Broker()
    await broker.up()
    yield broker
    await broker.down()


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_plane, "CONNECT_BACKOFF_BASE_SECONDS", 0.02)
    monkeypatch.setattr(consumer_module, "_POLL_ERROR_PAUSE_SECONDS", 0.05)
    monkeypatch.setattr(consumer_module, "_POLL_ERRORS_GIVE_UP_SECONDS", 0.5, raising=False)
    monkeypatch.setattr(service_plane, "CONSUMER_PROVEN_SECONDS", 0.4, raising=False)


class _Clock:
    """The clock of the consumer and the plane, for the adapters without a broker. Only their polls move it: however long
    the process is held up, a client polls well for exactly as long as its test says."""

    now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(consumer_module, "time", clock)
    monkeypatch.setattr(service_plane, "time", clock)
    return clock


class _Reader:
    """A consumer group of the plane, and what its handler has seen."""

    def __init__(self, broker: _Broker, handler: Callable[[Any], Awaitable[None]] | None = None,
                 **settings: Any) -> None:
        self.handled: list[Any] = []
        self._handler = handler
        self.group = _ConsumerGroup(GROUP, 5, create_consumer(
            GROUP, kafka_settings=broker.settings(), consumer_settings=ConsumerSettings(group_id=GROUP, **settings)))
        self.group.add(TOPIC, [CRISIS], self._handle)

    async def _handle(self, event: Any) -> None:
        if self._handler is not None:
            await self._handler(event)
        self.handled.append(event.metadata.event_id)

    @property
    def client(self) -> Any:
        """The real ``AIOKafkaConsumer`` of the moment."""
        return self.group.consumer._consumer._consumer

    def coordinator_task(self, name: str) -> Any:
        """None until there is one: the adapter holds its client before aiokafka has made the coordinator."""
        coordinator = self.client and self.client._coordinator
        return coordinator and getattr(coordinator, name)

    async def __aenter__(self) -> _Reader:
        self._before = asyncio.all_tasks()
        self.group.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        began = time.monotonic()
        await self.group.stop()
        assert time.monotonic() - began < 4.0


def _downs(logs: list[Any]) -> list[Any]:
    return [entry for entry in logs if entry["event"] == "event_consumer_down"]


# --- The consumer ---------------------------------------------------------------------------------------------------


async def test_ws06_f9_a_consumer_that_starts_while_the_broker_boots_reads_afterwards(broker):
    """The live run of 2026-12-26: the first metadata answer had no broker in it, and nothing was read ever after."""
    broker.booting = True
    with capture_logs() as logs:
        async with _Reader(broker) as reader:
            await _wait_until(lambda: _downs(logs))
            broker.booting = False
            event_id = broker.write(_crisis())
            await _wait_until(lambda: reader.handled == [event_id])
            await _wait_until(lambda: broker.committed == 1)
            assert reader.group.problem() is None
    # the client is not used at all, or its group task would end
    assert {down["error_type"] for down in _downs(logs)} == {"NoBrokerKnownError"}


async def _kill_group_task(broker: _Broker, client: Any) -> None:
    client._client.cluster._brokers = {}
    client._coordinator.coordinator_dead()


async def _kill_fetcher(broker: _Broker, client: Any) -> None:
    broker.fetch_answers_wrong_partition = True
    await _wait_until(client._fetcher._fetch_task.done)
    broker.fetch_answers_wrong_partition = False


async def _kill_metadata_task(broker: _Broker, client: Any) -> None:
    async def fails(*_: Any) -> bool:
        raise RuntimeError("synthetic")

    client._client._metadata_update = fails
    client._client.force_metadata_update()


@pytest.mark.parametrize("part,kill", [("group", _kill_group_task), ("fetch", _kill_fetcher),
                                       ("metadata", _kill_metadata_task)])
async def test_ws06_f9_a_client_with_a_dead_task_is_replaced(broker, part, kill):
    with capture_logs() as logs:
        async with _Reader(broker) as reader:
            first = broker.write(_crisis())
            await _wait_until(lambda: reader.handled == [first] and broker.committed == 1)
            old = reader.client
            await kill(broker, old)
            second = broker.write(_crisis())
            await _wait_until(lambda: reader.handled == [first, second])
            assert reader.client is not old and old._closed
            await _wait_until(lambda: broker.connections <= 3)  # those of one client
        left = asyncio.all_tasks() - reader._before
        assert {t.get_coro().__qualname__ for t in left if "aiokafka" in repr(t.get_coro())} == set()
        await _wait_until(lambda: broker.connections == 0)
    (down,) = _downs(logs)  # once per restart
    assert (down["client_part"], down["attempt"]) == (part, 1)
    assert "127.0.0.1" not in repr(down) and "synthetic" not in repr(down)
    assert phi_sanitizer_processor(None, "error", dict(down)) == down  # the log policy hides nothing of it


async def test_ws06_f9_a_client_that_dies_while_the_poll_waits_for_its_partitions_is_replaced(broker):
    """Such a poll has no limit, and without its metadata task the client can wait in it for ever."""
    broker.errors[JoinGroupRequest_v0] = 14  # the group is loading
    with capture_logs() as logs:
        async with _Reader(broker) as reader:
            await _wait_until(lambda: broker.joins > 2)
            await _kill_metadata_task(broker, reader.client)
            await _wait_until(lambda: _downs(logs))
            broker.errors.clear()
            event_id = broker.write(_crisis())
            await _wait_until(lambda: reader.handled == [event_id])


@pytest.mark.parametrize("request_class,task", [(HeartbeatRequest_v0, "_heartbeat_task"),
                                                (OffsetFetchRequest_v1, "_commit_refresh_task")])
async def test_ws06_f9_a_task_that_aiokafka_only_reports_by_poll_errors_ends_the_loop_too(broker, request_class, task):
    """One answer with an unknown error ends the task for good. The group task goes on, and every poll raises."""
    broker.errors[request_class] = -1
    broker.metadata_takes = 0.05  # so that the test always sees a client that has not started yet
    with capture_logs() as logs:
        async with _Reader(broker) as reader:
            await _wait_until(lambda: (t := reader.coordinator_task(task)) and t.done())
            broker.errors.clear()
            assert not reader.client._coordinator._coordination_task.done()
            event_id = broker.write(_crisis())
            await _wait_until(lambda: reader.handled == [event_id])
    assert [down["client_part"] for down in _downs(logs)] == ["poll"]


async def test_ws06_f9_a_short_outage_does_not_replace_the_client(broker):
    """aiokafka rides it out: starting over would cost a rebalance, and a second delivery of what a long handler has."""
    with capture_logs() as logs:
        async with _Reader(broker) as reader:
            first = broker.write(_crisis())
            await _wait_until(lambda: reader.handled == [first] and broker.committed == 1)
            client = reader.client
            await broker.down()
            await asyncio.sleep(1.5)  # three times the limit for poll errors here
            await broker.up()
            second = broker.write(_crisis())
            await _wait_until(lambda: reader.handled == [first, second])
            assert reader.client is client
    assert _downs(logs) == []


async def test_ws06_f9_the_tasks_that_the_adapters_watch_are_the_ones_of_the_library(broker):
    """An upgrade of aiokafka that renames one of them, or ends it while the client works, has to be noticed."""
    async with _Reader(broker) as reader:
        event_id = broker.write(_crisis())
        await _wait_until(lambda: reader.handled == [event_id])
        client, watched = reader.client, reader.group.consumer._consumer._background
        assert watched == {"group": client._coordinator._coordination_task, "fetch": client._fetcher._fetch_task,
                           "metadata": client._client._sync_task}
        assert not any(task.done() for task in watched.values())
    adapter = AIOKafkaProducerAdapter(broker.settings(), ProducerSettings())
    await adapter.start()
    producer = adapter._producer
    assert adapter._background == {"sender": producer._sender._sender_task, "metadata": producer.client._sync_task}
    assert adapter.dead_client() is None
    await adapter.stop()


async def test_ws06_f9_a_message_in_hand_is_finished_and_committed_before_the_restart(broker):
    entered, go_on = asyncio.Event(), asyncio.Event()

    async def slow(event: Any) -> None:
        entered.set()
        await go_on.wait()

    async with _Reader(broker, slow) as reader:
        first = broker.write(_crisis())
        await entered.wait()
        await _kill_metadata_task(broker, old := reader.client)
        await asyncio.sleep(0.2)
        assert reader.client is old
        go_on.set()
        await _wait_until(lambda: reader.client not in (old, None))
        second = broker.write(_crisis())
        await _wait_until(lambda: len(reader.handled) >= 2)
        assert reader.handled == [first, second] and broker.joins == 2


async def test_ws06_f9_a_message_whose_handler_takes_too_long_is_delivered_again(broker, monkeypatch):
    monkeypatch.setattr(consumer_module, "_STOP_DRAIN_SECONDS", 0.2)
    entered, calls = asyncio.Event(), 0

    async def slow_once(event: Any) -> None:
        nonlocal calls
        calls += 1
        entered.set()
        if calls == 1:
            await asyncio.Event().wait()

    async with _Reader(broker, slow_once) as reader:
        event_id = broker.write(_crisis())
        await entered.wait()
        await _kill_metadata_task(broker, reader.client)
        await _wait_until(lambda: reader.handled == [event_id])
        assert calls == 2 and broker.committed <= 1
        await _wait_until(lambda: broker.committed == 1)


class _Dying(MockKafkaConsumerAdapter):
    """Each client says nothing for a while, then polls well for a while, and then it is dead. ``None`` does not start.

    After the last of ``lives`` the clients stay well.
    """

    def __init__(self, clock: _Clock, *lives: tuple[float, float] | None) -> None:
        super().__init__()
        self.clock = clock
        self.lives, self.silent, self.good_for = list(lives), 0.0, 0.0
        self.good_since: float | None = None

    async def start(self) -> None:
        life = self.lives.pop(0) if self.lives else (0.0, float("inf"))
        if life is None:
            raise ConnectionError
        (self.silent, self.good_for), self.good_since = life, None
        await super().start()

    async def poll(self, timeout_ms: int = 1000) -> list[Any]:
        if self.good_since is None:
            self.clock.now += self.silent
            self.good_since = self.clock.now
        if self.clock.now - self.good_since >= self.good_for:
            raise consumer_module.KafkaClientDeadError("group", "KafkaError")
        await asyncio.sleep(0.01)
        self.clock.now += 0.01
        return []


def _dying_group(clock: _Clock, *lives: tuple[float, float] | None) -> _ConsumerGroup:
    group = _ConsumerGroup(GROUP, 5, EventConsumer(_Dying(clock, *lives), consumer_group=GROUP))
    group.add(TOPIC, [CRISIS], _Reader._handle)
    return group


async def _problems(group: _ConsumerGroup, until: Callable[[], Any]) -> list[str | None]:
    """What readiness said of the group until the condition held."""
    problems = []
    async with asyncio.timeout(30.0):
        while not until():
            problems.append(group.problem())
            await asyncio.sleep(0.01)
    return problems


@pytest.mark.parametrize("lives,delays", [
    pytest.param([(0, 0), (0, 0.1), (0, 0.1), (0, 0.1), (0, 0.6), (0, 0.1)], [0.02, 0.04, 0.08, 0.16, 0.02, 0.04],
                 id="only a client that polled well for long resets it"),
    pytest.param([(0, 0.1), (0.6, 0.1), (0.6, 0.1)], [0.02, 0.04, 0.08], id="a long wait for the first poll is not that"),
    pytest.param([None, None, None, (0, 0.1), None, (0, 0.1)], [0.02, 0.04, 0.08, 0.02, 0.04, 0.04],
                 id="a client that connected ends the row of failed attempts, not the one of lost clients"),
])
async def test_ws06_f9_the_backoff_grows_until_a_client_has_proven_itself(clock, lives, delays):
    """Every new client can poll well for some seconds before it dies: one good poll must not reset the backoff."""
    group = _dying_group(clock, *lives)
    with capture_logs() as logs:
        group.start()
        await _wait_until(lambda: len(_downs(logs)) >= len(delays))
        await group.stop()
    assert [down["retry_in_seconds"] for down in _downs(logs)] == delays
    connected = [entry["attempts"] for entry in logs if entry["event"] == "event_consumer_connected"]
    # The log says so once for each client that took over.
    assert connected == [down["attempt"] + 1 for down, life in zip(_downs(logs), lives[1:], strict=False) if life]


async def test_ws06_f9_a_consumer_that_starts_over_again_and_again_is_not_ready(clock):
    """``ServiceNotReady`` needs two minutes without one good sample, also while the client of the moment polls well."""
    group = _dying_group(clock, None, None, (0, 0.2), (0, 0.2), (0, 0.2))
    with capture_logs() as logs:
        group.start()
        await _wait_until(lambda: len(_downs(logs)) == 3 and group._consuming and group.consumer.metrics.last_poll_at)
        # Neither a broker that was away at boot nor one lost client keeps a consumer that reads from being ready.
        assert group.problem() is None
        await _wait_until(lambda: len(_downs(logs)) == 4)
        again = await _problems(group, lambda: len(_downs(logs)) == 5)
        assert set(again) == {"not connected", "starting over again and again"}
        began = clock.now
        last = await _problems(group, lambda: group.problem() is None)
        assert set(last) == {"not connected", "starting over again and again"} and clock.now - began >= 0.4
        assert set(await _problems(group, lambda: clock.now - began >= 1.2)) == {None}
        await group.stop()


async def test_ws06_f9_a_heartbeat_refused_to_every_client_backs_off_and_is_not_ready(broker, monkeypatch):
    """Each client polls well until its first heartbeat, and then every poll raises: nothing else says so."""
    monkeypatch.setattr(service_plane, "CONSUMER_PROVEN_SECONDS", 2.5, raising=False)  # the heartbeat comes after 1 s
    broker.errors[HeartbeatRequest_v0] = -1
    with capture_logs() as logs:
        async with _Reader(broker, heartbeat_interval_ms=1000) as reader:
            await _wait_until(lambda: len(_downs(logs)) == 2)
            assert None not in await _problems(reader.group, lambda: len(_downs(logs)) == 4)
            assert [down["retry_in_seconds"] for down in _downs(logs)] == [0.02, 0.04, 0.08, 0.16]
            broker.errors.clear()
            await _wait_until(lambda: reader.group.problem() is None)
            event_id = broker.write(_crisis())
            await _wait_until(lambda: reader.handled == [event_id])


def test_ws06_f9_a_client_is_proven_after_its_errors_could_have_ended_it_and_before_the_alert(request):
    request.getfixturevalue("monkeypatch").undo()
    # ``ServiceNotReady`` fires after 120 s: a consumer that recovered at its third client must not page anybody.
    recovered = service_plane.CONSUMER_PROVEN_SECONDS + service_plane.CONNECT_BACKOFF_BASE_SECONDS * 2
    assert consumer_module._POLL_ERRORS_GIVE_UP_SECONDS < service_plane.CONSUMER_PROVEN_SECONDS and recovered < 90


class _HangingCommit(MockKafkaConsumerAdapter):
    """Its first client dies while a commit has no answer, as through a dead coordinator."""

    def __init__(self) -> None:
        super().__init__()
        self.starts, self.commits, self.committing = 0, [], asyncio.Event()

    async def start(self) -> None:
        self.starts += 1
        self._next_index.clear()  # a new client begins at the committed offset
        self._paused.clear()
        await super().start()

    async def poll(self, timeout_ms: int = 1000) -> list[Any]:
        if self.starts == 1 and self.committing.is_set():
            raise consumer_module.KafkaClientDeadError("group", "KafkaError")
        return await super().poll(10)

    async def commit(self, offsets: dict[tuple[str, int], int]) -> None:
        self.commits.append((self.starts, offsets))
        if self.starts == 1:
            self.committing.set()
            await asyncio.Event().wait()
        await super().commit(offsets)


async def test_ws06_f9_a_commit_that_was_cut_off_is_not_tried_again_through_the_dead_client(monkeypatch):
    """It would hold up the new client for as long as a commit may take, which is 30 s."""
    monkeypatch.setattr(consumer_module, "_STOP_DRAIN_SECONDS", 0.2)
    adapter, handled = _HangingCommit(), []

    async def handle(event: Any) -> None:
        handled.append(event.metadata.event_id)

    group = _ConsumerGroup(GROUP, 5, EventConsumer(adapter, consumer_group=GROUP))
    group.add(TOPIC, [CRISIS], handle)
    event = _crisis()
    adapter.add_message(TOPIC, 0, 0, event.to_dict())
    group.start()
    await adapter.committing.wait()
    await _wait_until(lambda: adapter.starts == 2, timeout=2.0)
    await _wait_until(lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 1})
    await group.stop()
    assert adapter.commits == [(1, {(TOPIC, 0): 1}), (2, {(TOPIC, 0): 1})]
    assert handled == [event.metadata.event_id] * 2  # delivered again, never lost


@pytest.mark.parametrize("after", [0.0, 0.01, 0.1, 1.05])
async def test_ws06_f9_stop_during_a_restart_ends_in_time_and_leaves_nothing(broker, monkeypatch, after):
    before = asyncio.all_tasks()
    reader = _Reader(broker)
    async with reader:
        await _wait_until(lambda: reader.group.problem() is None and reader.client.assignment())

        async def hangs() -> None:
            await asyncio.Event().wait()

        monkeypatch.setattr(reader.client._coordinator, "close", hangs)  # so that closing the old client takes long
        await _kill_group_task(broker, reader.client)
        await asyncio.sleep(after)
        began = time.monotonic()
        await reader.group.stop()
        assert time.monotonic() - began < service_plane._STOP_HANDLERS_BY_SECONDS
    await _wait_until(lambda: broker.connections == 0)
    await _wait_until(lambda: {t for t in asyncio.all_tasks() - before if "_serve" not in repr(t)} == set())


class _Failing(MockKafkaConsumerAdapter):
    """Its polls raise, except those that ``good`` says. Each takes 0.06 s of the clock, with the pause after it."""

    def __init__(self, clock: _Clock, good: Callable[[int], bool]) -> None:
        super().__init__()
        self.clock, self.good, self.polls = clock, good, 0

    async def poll(self, timeout_ms: int = 1000) -> list[Any]:
        self.polls += 1
        await asyncio.sleep(0.01)
        self.clock.now += 0.06
        if not self.good(self.polls):
            raise KafkaError("127.0.0.1")
        return []


async def test_ws06_f9_poll_errors_end_the_loop_only_without_a_good_poll_in_between(clock):
    consumer = EventConsumer(_Failing(clock, lambda n: n % 5 == 0), consumer_group=GROUP)
    await consumer.start([TOPIC])
    loop, began = asyncio.create_task(consumer.consume_loop()), clock.now
    await _wait_until(lambda: loop.done() or clock.now - began >= 1.2)  # more than twice the limit
    assert not loop.done()
    consumer._consumer.good = lambda n: False
    with pytest.raises(consumer_module.KafkaClientDeadError) as raised:
        await asyncio.wait_for(loop, 10.0)
    assert (raised.value.part, raised.value.error_type) == ("poll", "KafkaError")
    assert "127.0.0.1" not in str(raised.value)
    await consumer.stop()


async def test_ws06_f9_a_restarted_consumer_gets_the_whole_time_for_poll_errors_again(clock):
    consumer = EventConsumer(_Failing(clock, lambda n: False), consumer_group=GROUP)
    for _ in range(2):
        await consumer.start([TOPIC])
        began = clock.now
        with pytest.raises(consumer_module.KafkaClientDeadError):
            await asyncio.wait_for(asyncio.create_task(consumer.consume_loop()), 10.0)
        assert clock.now - began >= 0.5
        await consumer.stop()


async def test_ws06_f9_the_time_that_a_client_polled_well_does_not_grow_with_its_errors(clock):
    consumer = EventConsumer(_Failing(clock, lambda n: n <= 4), consumer_group=GROUP)
    await consumer.start([TOPIC])
    assert consumer.polled_well_seconds() == 0.0
    began = clock.now
    with pytest.raises(consumer_module.KafkaClientDeadError):
        await asyncio.wait_for(asyncio.create_task(consumer.consume_loop()), 10.0)
    assert consumer.polled_well_seconds() == pytest.approx(3 * 0.06)
    assert clock.now - began >= 4 * 0.06 + 0.5  # the errors went on for the whole limit
    await consumer.stop()


def test_ws06_f9_the_limit_for_poll_errors_is_below_the_one_of_readiness(request):
    request.getfixturevalue("monkeypatch").undo()
    limit = consumer_module._POLL_ERRORS_GIVE_UP_SECONDS + consumer_module._STOP_DRAIN_SECONDS
    assert 10 <= limit < service_plane.CONSUMER_POLL_MAX_AGE_SECONDS


# --- The producer ---------------------------------------------------------------------------------------------------


async def _publisher(broker: _Broker) -> tuple[EventPublisher, OutboxPoller]:
    publisher = EventPublisher(AIOKafkaProducerAdapter(broker.settings(), ProducerSettings()), InMemoryOutboxStore(),
                               retry_base_seconds=0.05)
    publisher._connect_backoff_base = 0.02
    await publisher.start()
    poller = OutboxPoller(publisher, poll_interval_ms=20)
    await poller.start()
    return publisher, poller


def _rows(publisher: EventPublisher) -> list[tuple[OutboxStatus, int]]:
    return [(row.status, row.retry_count) for row in publisher._outbox_store._records.values()]


async def test_ws06_f9_a_producer_that_starts_while_the_broker_boots_sends_afterwards(broker):
    """With no broker in its metadata, a producer knows only the connection it asked on. When that one breaks, it has
    nobody left to ask, and never sends again."""
    broker.booting = True
    publisher, poller = await _publisher(broker)
    try:
        await publisher.publish(_crisis())
        await asyncio.sleep(0.1)
        await broker.down()
        broker.booting = False
        await broker.up()
        await _wait_until(lambda: _rows(publisher) == [(OutboxStatus.PUBLISHED, 0)])
    finally:
        await poller.stop()
        await publisher.stop()


async def _kill_sender(producer: Any) -> None:
    async def fails(*_: Any, **__: Any) -> Any:
        raise RuntimeError("synthetic")

    producer.client.send = fails


async def _kill_producer_metadata(producer: Any) -> None:
    async def fails(*_: Any) -> bool:
        raise RuntimeError("synthetic")

    producer.client._metadata_update = fails
    producer.client.force_metadata_update()


@pytest.mark.parametrize("part,kill", [("sender", _kill_sender), ("metadata", _kill_producer_metadata)])
async def test_ws06_f9_a_producer_with_a_dead_task_is_replaced(broker, part, kill):
    with capture_logs() as logs:
        publisher, poller = await _publisher(broker)
        try:
            await publisher.publish(_crisis())
            await _wait_until(lambda: broker.produced == 1)
            old = publisher._producer._producer
            await kill(old)
            await publisher.publish(_crisis())
            await _wait_until(lambda: [status for status, _ in _rows(publisher)] == [OutboxStatus.PUBLISHED] * 2)
            assert max(retries for _, retries in _rows(publisher)) <= 1
            await _wait_until(lambda: publisher._producer._producer not in (old, None) and publisher.is_connected)
            assert old._closed
            await publisher.publish(_crisis())
            await _wait_until(lambda: [status for status, _ in _rows(publisher)] == [OutboxStatus.PUBLISHED] * 3)
        finally:
            await poller.stop()
            await publisher.stop()
    (down,) = (entry for entry in logs if entry["event"] == "kafka_producer_down")
    assert (down["client_part"], down["attempt"]) == (part, 1)
    assert "127.0.0.1" not in repr(down) and "synthetic" not in repr(down)
    await _wait_until(lambda: broker.connections == 0)


async def test_ws06_f9_a_publisher_without_an_outbox_replaces_a_dead_client_too():
    class _Producer(MockKafkaProducerAdapter):
        starts, dead = 0, False

        async def start(self) -> None:
            self.starts, self.dead = self.starts + 1, False
            await super().start()

        def dead_client(self) -> Any:
            return consumer_module.KafkaClientDeadError("sender", "KafkaError") if self.dead else None

    producer = _Producer()
    publisher = EventPublisher(producer, use_outbox=False)
    publisher._connect_backoff_base = 0.02
    await publisher.start()
    producer.dead = True
    with pytest.raises(EventPublishError, match="not connected"):
        await publisher.publish(_crisis())
    await _wait_until(lambda: publisher.is_connected)
    await publisher.publish(_crisis())
    assert producer.starts == 2 and len(producer.get_messages()) == 1
    await publisher.stop()


async def test_ws06_f9_a_producer_that_dies_again_and_again_is_replaced_ever_more_slowly(broker):
    with capture_logs() as logs:
        publisher, poller = await _publisher(broker)
        try:
            for deaths in (1, 2, 3):
                await _wait_until(lambda: publisher.is_connected)
                await _kill_producer_metadata(publisher._producer._producer)
                await _wait_until(lambda n=deaths: len(_producer_downs(logs)) == n)
            await publisher.publish(_crisis())  # a send that worked ends the row
            await _wait_until(lambda: broker.produced == 1)
            await _kill_producer_metadata(publisher._producer._producer)
            await _wait_until(lambda: len(_producer_downs(logs)) == 4)
        finally:
            await poller.stop()
            await publisher.stop()
    assert [entry["retry_in_seconds"] for entry in _producer_downs(logs)] == [0.02, 0.04, 0.08, 0.02]


def _producer_downs(logs: list[Any]) -> list[Any]:
    return [entry for entry in logs if entry["event"] == "kafka_producer_down"]
