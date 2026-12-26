"""WS-13.F7 on real PostgreSQL: connections that go silent stop no crisis page, no retry, no re-page and no acknowledgement.

The pager's connections go through the proxy of WS-06.F1: the ones that are open go silent, as after a failover or on a
dropped route, and new ones work. Each test has a private database, because the sweeps look at every alert there is.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import time
from collections.abc import AsyncIterator, Awaitable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio

import notification_repo_contract as contract
from notification_fakes import FakeNotifier, FakeRoster, FixedClock, clinician
from solace_events import postgres_stores as stores
from solace_events.consumer import ProcessingStatus
from solace_events.service_plane import ServiceEventPlane
from src.consumers import NOTIFICATION_GROUP, SAFETY_TOPIC, register_safety_handlers
from src.domain.alert_settings import AlertSettings
from src.domain.crisis_paging import CrisisPager
from src.domain.episodes import AckOutcome
from src.domain.monitoring import RiskDigest
from src.infrastructure import delivery_repository
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository
from src.infrastructure.delivery_repository import PostgresDeliveryRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

PRIMARY, BACKUP = clinician("clin-primary@test.invalid"), clinician("clin-backup@test.invalid", backup=True)
FALLBACK = "fallback-oncall@test.invalid"


def _silent() -> Any:
    """The module of WS-06.F1, by path: its directory is no package, and its name is no module name."""
    path = Path(__file__).parents[1] / "event-plane" / "test_ws06_f1_silent_connection_pg.py"
    spec = importlib.util.spec_from_file_location("_ws13_f7_ws06_f1", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


silent = _silent()


@pytest.fixture
def short_limits(monkeypatch) -> None:
    for name, seconds in (("STORE_ACQUIRE_TIMEOUT_SECONDS", 3.0), ("STORE_QUERY_TIMEOUT_SECONDS", 1.0),
                          ("STORE_RELEASE_TIMEOUT_SECONDS", 0.5), ("_RESET_TIMEOUT_SECONDS", 1.0)):
        monkeypatch.setattr(stores, name, seconds)


@pytest_asyncio.fixture(loop_scope="session")
async def env(pg_migrated) -> AsyncIterator[SimpleNamespace]:
    """The pager behind the proxy with four warm connections; ``direct`` sees the database whatever happens to them."""
    before = asyncio.all_tasks()
    db = await pg_migrated.create_database(f"silent13f7_{uuid4().hex[:8]}")
    clock, notifier = FixedClock(), FakeNotifier()
    async with silent._pool(db, size=4) as (proxy, pool):
        parts = dict(episodes=PostgresCrisisAlertRepository(pool), deliveries=PostgresDeliveryRepository(pool),
                     roster=FakeRoster(on_call=[PRIMARY, BACKUP]), notifier=notifier, clock=clock, monotonic=clock.monotonic,
                     settings=AlertSettings(user_service_url="http://user-service:8001", repage_after_seconds=900,
                                            ack_base_url="https://api.example.test", fallback_oncall_email=FALLBACK,
                                            max_repages=3))
        yield SimpleNamespace(
            proxy=proxy, pool=pool, clock=clock, notifier=notifier, pager=CrisisPager(**parts), digest=RiskDigest(**parts),
            episodes=parts["episodes"], deliveries=parts["deliveries"], direct=PostgresCrisisAlertRepository(db.app_pool))
    for _ in range(20):  # a call that hangs fails its own test only
        if left := asyncio.all_tasks() - before - {asyncio.current_task()}:
            for task in left:
                task.cancel()
            await asyncio.wait(left, timeout=0.02)
    await db.app_pool.close()


async def _within(call: Awaitable[Any], seconds: float) -> Any:
    return await silent._within(call, seconds)


def _consumer(env):
    """The consumer of the crisis events as the service builds it: five attempts of 30 s."""
    plane = ServiceEventPlane("notification-service-test", pool=None, strict=False, use_mock=True)
    register_safety_handlers(plane, pager=env.pager, digest=env.digest)
    return plane._groups[NOTIFICATION_GROUP].consumer


async def test_a_detection_pages_on_another_connection_within_its_first_two_attempts(env) -> None:
    """With the limits of production, and every open connection silent."""
    event = silent._crisis()
    env.proxy.silence_open_connections()
    began = time.monotonic()
    result = await _within(_consumer(env)._process_message(SAFETY_TOPIC, 0, 0, event.to_dict()), 45)
    assert result.status is ProcessingStatus.SUCCESS and time.monotonic() - began < 30
    assert [m.address for m in env.notifier.sent] == [PRIMARY.email]
    [episode] = await env.direct.list_episodes(statuses=["open"])
    assert (episode.user_id, episode.page_count) == (event.user_id, 1)


async def test_a_detection_that_goes_silent_with_the_users_lock_does_not_block_the_next_attempt(env, short_limits) -> None:
    event, consumer = silent._crisis(), _consumer(env)
    first = await _within(consumer._process_message(SAFETY_TOPIC, 0, 0, silent._crisis().to_dict()), 10)
    assert first.status is ProcessingStatus.SUCCESS  # from now on the statements are prepared
    env.proxy.silent_after = b"SELECT 1\x00"  # the answer to the lock; the server has it, and hears nothing more
    result = await _within(consumer._process_message(SAFETY_TOPIC, 0, 1, event.to_dict()), 25)
    assert env.proxy.silent_after is None and result.status is ProcessingStatus.SUCCESS
    assert event.user_id in {e.user_id for e in await env.direct.list_episodes(statuses=["open"])}
    assert len(env.notifier.sent) == 2


async def _sweeps(sweep, done, *, seconds: float) -> None:
    """Run ``sweep`` again and again, as the service does; every run must end."""
    async with asyncio.timeout(seconds):
        while not done():
            await _within(sweep(), 10)


async def test_a_retry_sweep_reaches_every_patient(env, short_limits) -> None:
    waiting = [await contract.open_episode(env.direct, env.clock) for _ in range(6)]
    await env.pager.retry_pending_pages()  # nothing in it matters but that every connection has been used
    env.notifier.sent.clear()
    waiting = [await contract.open_episode(env.direct, env.clock) for _ in waiting]
    env.proxy.silence_open_connections()
    await _sweeps(env.pager.retry_pending_pages, lambda: len(env.notifier.sent) >= 6, seconds=40)
    assert [(await env.direct.get(e.alert_id)).page_count for e in waiting] == [1] * 6


async def test_a_repage_sweep_reaches_every_patient(env, short_limits) -> None:
    waiting = [await contract.open_episode(env.direct, env.clock) for _ in range(6)]
    for episode in waiting:
        await env.direct.mark_page_complete(episode.alert_id, page_seq=1, paged_at=env.clock())
    env.clock.advance(900)
    env.proxy.silence_open_connections()

    async def both() -> None:  # a claim whose answer was lost is sent by the other sweep
        await env.pager.repage_due()
        await env.pager.retry_pending_pages()

    await _sweeps(both, lambda: len(env.notifier.to(BACKUP.email)) >= 6, seconds=60)
    stored = [await env.direct.get(e.alert_id) for e in waiting]
    assert all(e.repage_count == 1 and e.page_count == e.pages_requested == 2 for e in stored)


async def test_an_acknowledgement_fails_in_time_and_works_when_it_is_repeated(env, short_limits) -> None:
    episode, who = await contract.open_episode(env.direct, env.clock), uuid4()
    env.proxy.silence_open_connections()
    with pytest.raises(TimeoutError):
        await _within(env.episodes.acknowledge(episode.alert_id, clinician_id=who, now=env.clock()), 5)
    done = await _within(env.episodes.acknowledge(episode.alert_id, clinician_id=who, now=env.clock()), 5)
    assert done.outcome is AckOutcome.ACKNOWLEDGED


async def test_a_call_that_is_given_up_gives_its_connection_back(env, short_limits) -> None:
    """As the consumer and ``count_unacknowledged`` do, which have a limit of their own."""
    async def give_up() -> None:
        with contextlib.suppress(TimeoutError):  # a new connection answers in time
            async with asyncio.timeout(0.2):
                await env.episodes.get(uuid4())

    env.proxy.silence_open_connections()
    for _ in range(5):
        await _within(give_up(), 2)
    await silent._wait_until(lambda: env.pool.get_idle_size() == env.pool.get_size(), 5)
    assert await _within(env.episodes.count_open(), 5) == 0


async def test_a_decision_that_waits_too_long_for_a_lock_leaves_a_clean_connection(env, short_limits) -> None:
    """The connection is well: it stays in the pool, without the transaction."""
    episode = await contract.open_episode(env.direct, env.clock)
    async with env.direct._pool.acquire() as holder, holder.transaction():
        await holder.execute("SELECT 1 FROM crisis_alerts WHERE alert_id = $1 FOR UPDATE", episode.alert_id)
        with pytest.raises(TimeoutError):
            await _within(env.episodes.acknowledge(episode.alert_id, clinician_id=uuid4(), now=env.clock()), 5)
    assert env.pool.get_size() == env.pool.get_idle_size() == 4
    assert (await env.direct.get(episode.alert_id)).status == "open"
    done = await _within(env.episodes.acknowledge(episode.alert_id, clinician_id=uuid4(), now=env.clock()), 5)
    assert done.outcome is AckOutcome.ACKNOWLEDGED


def _lose_the_record_of_the_next_mail(env, monkeypatch, when: str) -> None:
    """The next mail arrives. The connection that records it goes silent before the first statement, before the commit
    is sent (``uncommitted``) or before the commit is answered (``stored``)."""
    original, transaction = env.notifier.deliver_one, delivery_repository.bounded_transaction
    if when == "uncommitted":  # as in production, the server has ended the first transaction before the second begins
        monkeypatch.setattr(stores, "STORE_QUERY_TIMEOUT_SECONDS", stores._IDLE_TRANSACTION_TIMEOUT_SECONDS + 1.0)

    @contextlib.asynccontextmanager
    async def commit_without_an_answer(pool):
        monkeypatch.setattr(delivery_repository, "bounded_transaction", transaction)
        async with transaction(pool) as conn:
            yield conn
        raise TimeoutError

    async def then_silent(*args, **kwargs):
        monkeypatch.setattr(env.notifier, "deliver_one", original)
        result = await original(*args, **kwargs)
        if when == "unwritten":
            env.proxy.silence_open_connections()
        elif when == "uncommitted":
            env.proxy.silent_after = b"INSERT 0 1\x00"  # the answer to the last statement before the commit
        else:
            monkeypatch.setattr(delivery_repository, "bounded_transaction", commit_without_an_answer)
        return result

    monkeypatch.setattr(env.notifier, "deliver_one", then_silent)


async def _attempts(env) -> list[tuple[str, int]]:
    """Status and number of attempts, per delivery record."""
    async with env.direct._pool.acquire() as conn:
        rows = await conn.fetch("SELECT n.status, count(a.id) AS attempts FROM notifications n "
                                "LEFT JOIN delivery_attempts a ON a.notification_id = n.id GROUP BY n.id, n.status")
    return [(row["status"], row["attempts"]) for row in rows]


LOST = pytest.mark.parametrize("when", ["unwritten", "uncommitted", "stored"])


@LOST
async def test_a_page_that_arrived_is_sent_once_when_its_record_meets_a_silent_connection(
        env, short_limits, monkeypatch, when) -> None:
    episode = await contract.open_episode(env.direct, env.clock)
    _lose_the_record_of_the_next_mail(env, monkeypatch, when)
    assert await _within(env.pager.retry_pending_pages(), 15) == 1
    env.clock.advance(15)
    assert await _within(env.pager.retry_pending_pages(), 15) == 0
    assert env.proxy.silent_after is None and [m.address for m in env.notifier.sent] == [PRIMARY.email]
    assert (await env.direct.get(episode.alert_id)).page_count == 1 and await _attempts(env) == [("DELIVERED", 1)]


@LOST
async def test_a_summary_that_arrived_is_sent_once_when_the_store_goes_silent_after_it(
        env, short_limits, monkeypatch, when) -> None:
    for _ in range(3):
        await env.direct.record_risk(user_id=uuid4(), level="ELEVATED", categories=[], now=env.clock())
        env.clock.advance(1)
    env.clock.advance(900)
    _lose_the_record_of_the_next_mail(env, monkeypatch, when)
    assert await _within(env.digest.send_due(), 25) == 3
    env.clock.advance(60)
    assert await _within(env.digest.send_due(), 15) == 0
    assert env.proxy.silent_after is None and [m.address for m in env.notifier.sent] == [PRIMARY.email] * 3
    assert await env.direct.due_risk_windows(now=env.clock(), window_seconds=0) == []
    assert await _attempts(env) == [("DELIVERED", 1)] * 3


async def test_a_summary_whose_mark_meets_a_silent_connection_is_marked_by_the_next_sweep(
        env, short_limits, monkeypatch) -> None:
    for _ in range(3):
        await env.direct.record_risk(user_id=uuid4(), level="ELEVATED", categories=[], now=env.clock())
    env.clock.advance(900)
    original = env.episodes.mark_risk_sent

    async def silent_first(*args, **kwargs):
        monkeypatch.setattr(env.episodes, "mark_risk_sent", original)
        env.proxy.silence_open_connections()
        await original(*args, **kwargs)

    monkeypatch.setattr(env.episodes, "mark_risk_sent", silent_first)
    assert await _within(env.digest.send_due(), 25) == 3
    assert len(await env.direct.due_risk_windows(now=env.clock(), window_seconds=0)) == 1
    env.clock.advance(60)
    assert await _within(env.digest.send_due(), 15) == 0
    assert await env.direct.due_risk_windows(now=env.clock(), window_seconds=0) == []
    assert [m.address for m in env.notifier.sent] == [PRIMARY.email] * 3
