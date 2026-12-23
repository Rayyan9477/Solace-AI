"""MVP-053, MVP-028 (WS-06.8) on real Kafka and PostgreSQL: a service whose broker is down at boot, or goes away later,
keeps every crisis event and delivers it once the broker is back.

``pause()`` freezes the broker: it accepts connections and answers nothing, the worst kind of outage. The planes run with
``strict=False`` because the test broker is published on localhost, which a strict plane refuses.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any
from uuid import uuid4

import docker.errors
import pytest

from solace_events.config import KafkaSettings
from solace_events.errors import EventStoreSchemaError
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_events.service_plane import (
    ServiceEventPlane,
    shutdown_service_event_plane,
    start_service_event_plane,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

CRISIS = "safety.crisis.detected"


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _wait_until(condition: Callable[[], Any], timeout: float) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.05)


def _settings(kafka: Any) -> KafkaSettings:
    return KafkaSettings(bootstrap_servers=kafka.bootstrap)


async def _pause(kafka: Any) -> None:
    """Freeze the broker. On a loaded machine runc may need several tries ("unable to freeze")."""
    for tries_left in reversed(range(20)):
        try:
            return await asyncio.to_thread(kafka.pause)
        except docker.errors.APIError as e:
            if "unable to freeze" not in str(e) or not tries_left:
                raise
        await asyncio.sleep(0.5)


async def _row(pg: Any, event: Any) -> Any:
    (row,) = await pg.superuser_fetch(
        "SELECT status, retry_count, source_service FROM event_outbox WHERE event_id = $1", event.metadata.event_id)
    return row


async def test_mvp_053_plane_boots_with_broker_down_then_delivers(kafka_bootstrap, pg_migrated):
    service = f"svc-053-{uuid4().hex[:6]}"
    await _pause(kafka_bootstrap)
    try:
        started = time.monotonic()
        plane = await start_service_event_plane(service, pool=pg_migrated.app_pool,
                                                kafka_settings=_settings(kafka_bootstrap), strict=False)
        assert time.monotonic() - started < 10.0
        assert plane.readiness() == (False, "kafka producer not connected")
        ev = _crisis()
        await plane.publish(ev)
        await asyncio.sleep(1.0)  # ten polls of the outbox
        row = await _row(pg_migrated, ev)
        assert (row["status"], row["retry_count"], row["source_service"]) == ("PENDING", 0, service)
    finally:
        kafka_bootstrap.unpause()
    await _wait_until(lambda: plane.readiness()[0], timeout=90)
    got = await kafka_bootstrap.consume_until(
        "solace.safety", lambda m: m["metadata"]["event_id"] == str(ev.metadata.event_id), timeout=60)
    assert len(got) == 1
    assert (await _row(pg_migrated, ev))["status"] == "PUBLISHED"
    await shutdown_service_event_plane(service)


async def test_mvp_053_a_broker_that_goes_away_later_is_visible_and_loses_nothing(kafka_bootstrap, pg_migrated):
    service = f"svc-053-{uuid4().hex[:6]}"
    plane = await start_service_event_plane(service, pool=pg_migrated.app_pool,
                                            kafka_settings=_settings(kafka_bootstrap), strict=False)
    try:
        assert plane.readiness() == (True, "ok")
        before, during = _crisis(), _crisis()
        await plane.publish(before)
        await kafka_bootstrap.consume_until(
            "solace.safety", lambda m: m["metadata"]["event_id"] == str(before.metadata.event_id), timeout=60)
        await _pause(kafka_bootstrap)
        try:
            started = time.monotonic()
            await plane.publish(during)
            await _wait_until(lambda: not plane.readiness()[0], timeout=20)
            assert plane.readiness() == (False, "kafka sends failing: solace.safety")
            assert 9.0 < time.monotonic() - started < 13.0  # the bound on one send
        finally:
            kafka_bootstrap.unpause()
        await _wait_until(lambda: plane.readiness()[0], timeout=90)
        got = await kafka_bootstrap.consume_until(
            "solace.safety", lambda m: m["metadata"]["event_id"] == str(during.metadata.event_id), timeout=60)
        assert got  # at least once: the timed-out send may reach the broker too
        assert (await _row(pg_migrated, during))["status"] == "PUBLISHED"
    finally:
        await shutdown_service_event_plane(service)


async def test_ws06_8_an_outage_that_no_event_runs_into_is_visible(kafka_bootstrap, pg_migrated):
    """CR-2: the notification service consumes and hardly publishes. It said "ready" for as long as the broker was gone,
    although no crisis event reached it."""
    service, group = f"svc-068-{uuid4().hex[:6]}", f"g-068-{uuid4().hex[:6]}"
    idle = await start_service_event_plane(f"{service}-idle", pool=pg_migrated.app_pool,
                                           kafka_settings=_settings(kafka_bootstrap), strict=False)
    plane = await start_service_event_plane(service, pool=pg_migrated.app_pool,
                                            kafka_settings=_settings(kafka_bootstrap), strict=False)
    try:
        plane.subscribe("solace.safety", [CRISIS], _noop, group_id=group)
        await _wait_until(lambda: plane.readiness()[0], timeout=60)
        steady_until = time.monotonic() + 35  # longer than the limit: a healthy, idle broker stays visible
        while time.monotonic() < steady_until:
            assert (plane.readiness(), idle.readiness()) == ((True, "ok"), (True, "ok"))
            await asyncio.sleep(0.5)
        await _pause(kafka_bootstrap)
        try:
            cut_off = "cut off from the broker"  # producer and consumer notice it some seconds apart
            await _wait_until(lambda: idle.readiness() == (False, f"kafka producer {cut_off}")
                              and plane._groups[group].problem() == cut_off, timeout=45)
            assert plane.readiness() == (False, f"kafka producer {cut_off}")
        finally:
            kafka_bootstrap.unpause()
        await _wait_until(lambda: idle.readiness()[0] and plane.readiness()[0], timeout=60)
    finally:
        await plane.stop()
        await idle.stop()


async def test_ws06_8_a_metadata_request_without_an_answer_is_no_outage_while_events_flow(
        kafka_bootstrap, pg_migrated):
    """In a cluster, a dead broker can hold the metadata request up for a minute while the others still answer."""
    service, group = f"svc-068-{uuid4().hex[:6]}", f"g-068-{uuid4().hex[:6]}"
    handled: list[Any] = []

    async def note(event: Any) -> None:
        handled.append(event.metadata.event_id)

    async def no_answer(*_: Any) -> bool:
        await asyncio.Event().wait()
        return False

    plane = await start_service_event_plane(service, pool=pg_migrated.app_pool,
                                            kafka_settings=_settings(kafka_bootstrap), strict=False)
    try:
        plane.subscribe("solace.safety", [CRISIS], note, group_id=group)
        await _wait_until(lambda: plane.readiness()[0], timeout=60)
        clients = [plane._groups[group].consumer._consumer._consumer._client,
                   plane.publisher._producer._producer.client]
        for client in clients:
            client._metadata_update = no_answer
        await asyncio.sleep(11)  # each client is in a request now
        for client in clients:
            client.cluster._last_successful_refresh_ms = (time.time() - 60) * 1000
        event = _crisis()
        await plane.publish(event)
        await _wait_until(lambda: event.metadata.event_id in handled, timeout=20)
        assert plane.readiness() == (True, "ok")
    finally:
        await plane.stop()


@pytest.mark.parametrize("handler", ["idle", "slow"])
async def test_mvp_053_stop_with_a_silent_broker_ends_in_time_and_releases_the_claims(
        kafka_bootstrap, pg_migrated, handler):
    """With a slow handler, the plane cuts the consumer and the publisher off before their own time limits."""
    service, entered, ours = f"svc-053-{uuid4().hex[:6]}", asyncio.Event(), _crisis()

    async def slow(event: Any) -> None:
        if event.metadata.event_id == ours.metadata.event_id:
            entered.set()
            await asyncio.sleep(30)

    before = asyncio.all_tasks()
    plane = await start_service_event_plane(service, pool=pg_migrated.app_pool,
                                            kafka_settings=_settings(kafka_bootstrap), strict=False)
    plane.subscribe("solace.safety", [CRISIS], slow, group_id=f"g-053-{uuid4().hex[:6]}")
    await _wait_until(lambda: plane.readiness()[0], timeout=60)
    if handler == "slow":
        await plane.publish(ours)
        await asyncio.wait_for(entered.wait(), 60)
    await _pause(kafka_bootstrap)
    try:
        ev = _crisis()
        await plane.publish(ev)
        await asyncio.sleep(1.0)
        assert (await _row(pg_migrated, ev))["status"] == "PUBLISHING"
        started = time.monotonic()
        await plane.stop()
        assert time.monotonic() - started < 5.0
        row = await _row(pg_migrated, ev)
        assert (row["status"], row["retry_count"]) == ("PENDING", 0)
        # Nothing of the two aiokafka clients lives on: neither a sender that still holds the batch, nor a connection.
        with contextlib.suppress(TimeoutError):
            await _wait_until(lambda: not asyncio.all_tasks() - before, timeout=1.0)
        assert {t.get_coro().__qualname__ for t in asyncio.all_tasks() - before} == set()
    finally:
        kafka_bootstrap.unpause()


async def _noop(event: Any) -> None: ...


async def test_mvp_028_consumers_wait_for_the_broker_and_the_reaper_shares_their_ledger(kafka_bootstrap, pg_migrated):
    """Producer and consumer halves of one plane: subscribe while the broker is down, add a topic later, and hand a
    failing event to the dead letters, from which the reaper brings it back exactly once."""
    service, group = f"svc-028-{uuid4().hex[:6]}", f"g-028-{uuid4().hex[:6]}"
    healthy = asyncio.Event()
    handled: list[Any] = []
    ours: dict[Any, str] = {}

    async def on_crisis(event):
        if event.metadata.event_id not in ours:
            return  # the topic is shared with the other tests of this session
        if ours[event.metadata.event_id] == "fails first" and not healthy.is_set():
            raise RuntimeError("pager down")
        handled.append(event.metadata.event_id)

    await _pause(kafka_bootstrap)
    try:
        plane = ServiceEventPlane(service, pool=pg_migrated.app_pool, kafka_settings=_settings(kafka_bootstrap),
                                  strict=False, reaper_interval_seconds=0.5)
        plane.subscribe("solace.safety", [CRISIS], on_crisis, group_id=group, max_attempts=1)
        await plane.start()
    finally:
        kafka_bootstrap.unpause()
    try:
        await _wait_until(lambda: plane.readiness()[0], timeout=120)
        good, bad = _crisis(), _crisis()
        ours.update({good.metadata.event_id: "fine", bad.metadata.event_id: "fails first"})
        for event in (good, bad):
            await plane.publish(event)
        await _wait_until(lambda: good.metadata.event_id in handled, timeout=60)

        async def dead_letter() -> Any:
            rows = await pg_migrated.superuser_fetch(
                "SELECT consumer_group, resolved, resolution_notes FROM event_dead_letter WHERE event_id = $1",
                bad.metadata.event_id)
            return rows[0] if rows else None

        async with asyncio.timeout(60):
            while await dead_letter() is None:
                await asyncio.sleep(0.1)
        healthy.set()
        await pg_migrated.superuser_fetch(  # due now, without waiting out the first backoff of a minute
            "UPDATE event_dead_letter SET next_retry_at = NULL WHERE event_id = $1 RETURNING id", bad.metadata.event_id)
        await _wait_until(lambda: bad.metadata.event_id in handled, timeout=60)
        async with asyncio.timeout(20):
            while not (await dead_letter())["resolved"]:
                await asyncio.sleep(0.1)
        row = await dead_letter()
        assert (row["consumer_group"], row["resolution_notes"]) == (group, "redriven")
        assert handled.count(bad.metadata.event_id) == 1
        ledger = await pg_migrated.superuser_fetch(
            "SELECT event_id FROM processed_events WHERE consumer_group = $1", group)
        assert {good.metadata.event_id, bad.metadata.event_id} <= {r["event_id"] for r in ledger}

        # A topic added to the running group.
        moved = _crisis()
        ours[moved.metadata.event_id] = "fine"
        plane.subscribe("solace.personality", [CRISIS], on_crisis, group_id=group, max_attempts=1)
        await kafka_bootstrap.produce("solace.personality", moved)
        await _wait_until(lambda: moved.metadata.event_id in handled, timeout=90)
        assert plane.consumer_groups() == (group,) and plane.readiness() == (True, "ok")
    finally:
        await plane.stop()


async def test_ws06_8_a_topic_that_does_not_exist_yet_is_consumed_soon_after_it_appears(kafka_bootstrap, pg_migrated):
    """A fresh deployment: the crisis consumer subscribes before anything created its topic. aiokafka looks for new
    topics every 5 minutes by default, and nobody would have been paged until then."""
    first, second = (f"solace.fresh-{uuid4().hex[:8]}" for _ in range(2))
    handled: list[Any] = []

    async def on_crisis(event):
        handled.append(event.metadata.event_id)

    plane = await start_service_event_plane(f"svc-068-{uuid4().hex[:6]}", pool=pg_migrated.app_pool,
                                            kafka_settings=_settings(kafka_bootstrap), strict=False)
    try:
        for topic in (first, second):  # a new group, then a new topic of a running one
            plane.subscribe(topic, [CRISIS], on_crisis, group_id=f"g-{first[-8:]}")
            await _wait_until(lambda: plane.readiness()[0], timeout=30)
            event = _crisis()
            await kafka_bootstrap.produce(topic, event)
            await _wait_until(lambda: event.metadata.event_id in handled, timeout=30)  # noqa: B023 - awaited here
    finally:
        await plane.stop()


async def test_mvp_053_a_database_without_the_event_tables_is_fatal(kafka_bootstrap, pg_migrated):
    name = f"noevents_{uuid4().hex[:8]}"
    old = await pg_migrated.create_database(name, migrate_to="009_platform_roles_rls")
    plane = ServiceEventPlane("svc-053-old", pool=old.app_pool, kafka_settings=_settings(kafka_bootstrap), strict=False)
    with pytest.raises(EventStoreSchemaError):
        await plane.start()
    assert plane.background_tasks() == {} and plane.publisher.is_connected is False
