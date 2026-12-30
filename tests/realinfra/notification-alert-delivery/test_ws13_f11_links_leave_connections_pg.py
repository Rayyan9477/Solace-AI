"""WS-13.F11 on real PostgreSQL: a flood of acknowledgement links holds two connections at most, so the pager finds one."""
from __future__ import annotations

import asyncio
import time
from uuid import uuid4

import asyncpg
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_infrastructure.database.connection_manager import init_connection
from src import api
from src.infrastructure import crisis_alert_repository
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


@pytest_asyncio.fixture(loop_scope="session")
async def pool(pg_migrated):
    """The size that both compose files give notification-service."""
    async with asyncpg.create_pool(pg_migrated.dsn_app, min_size=1, max_size=8, init=init_connection) as pool:
        yield pool


@pytest_asyncio.fixture(loop_scope="session")
async def blocked_links(pg_migrated, pool):
    """Holds the table of the links locked, so every lookup of a link keeps its connection until the test lets go."""
    holder = await asyncpg.connect(pg_migrated.dsn_superuser)
    transaction = holder.transaction()
    await transaction.start()
    await holder.execute("LOCK TABLE crisis_alert_ack_tokens IN ACCESS EXCLUSIVE MODE")
    try:
        yield transaction
    finally:
        await holder.close()


def _in_use(pool) -> int:
    return pool.get_size() - pool.get_idle_size()


async def test_a_flood_of_links_leaves_the_pager_a_connection(pool, blocked_links) -> None:
    repo, clock = PostgresCrisisAlertRepository(pool), FixedClock()
    flood = [asyncio.create_task(repo.peek_ack_token(f"{n:043d}", now=clock())) for n in range(40)]
    flood += [asyncio.create_task(repo.acknowledge_with_token(f"{n:043d}", now=clock())) for n in range(40)]
    try:
        await asyncio.sleep(0.5)
        assert _in_use(pool) == 2
        began = time.monotonic()
        user = uuid4()
        async with repo.transaction() as tx:  # the store part of a detection
            await repo.lock_user(tx, user)
            assert await repo.latest_for_user(tx, user) is None
        assert time.monotonic() - began < 2
    finally:
        await blocked_links.rollback()
        answers = await asyncio.gather(*flood)
    assert len(answers) == 80 and _in_use(pool) == 0  # every place was given back


async def test_a_link_that_gets_no_turn_ends_soon_and_blocks_no_later_one(pool, blocked_links, monkeypatch) -> None:
    """The page then says "try again" (503) instead of holding the clinician up."""
    monkeypatch.setattr(crisis_alert_repository, "LINK_WAIT_SECONDS", 0.3)
    repo, clock = PostgresCrisisAlertRepository(pool), FixedClock()
    first = [asyncio.create_task(repo.peek_ack_token(f"{n:043d}", now=clock())) for n in range(2)]
    await asyncio.sleep(0.1)
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        await repo.peek_ack_token("late", now=clock())
    assert time.monotonic() - began < 2
    await blocked_links.rollback()
    assert await asyncio.gather(*first) == [None, None]
    episode = await contract.open_episode(repo, clock)
    raw = await repo.issue_ack_token(episode.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    assert (await repo.peek_ack_token(raw, now=clock())).alert_id == episode.alert_id


class _FloodAfterThePeek(PostgresCrisisAlertRepository):
    """After a link was found, a flood of other links takes every turn, for longer than a lookup waits for one."""

    waiting: list[asyncio.Task]

    async def peek_ack_token(self, raw, *, now):
        episode = await super().peek_ack_token(raw, now=now)
        if episode is not None:
            self.waiting = [asyncio.create_task(self._look_up_slowly()) for _ in range(20)]
            await asyncio.sleep(0.05)
        return episode

    async def _look_up_slowly(self) -> None:
        async with self._link_turn():
            await asyncio.sleep(0.6)


async def test_an_acknowledgement_that_waits_behind_a_flood_is_made_and_leaves_no_row_of_a_lost_change(pool, monkeypatch) -> None:
    """Only a link that was just found is acknowledged. It used to give up while it waited for its turn: nothing had been
    asked of the store, but the audit trail said that the change may have been made."""
    monkeypatch.setattr(crisis_alert_repository, "LINK_WAIT_SECONDS", 0.2)
    rows: list[tuple] = []

    async def audit(event_type, **fields):
        rows.append((fields["action"], fields["outcome"].value, fields.get("details")))

    monkeypatch.setattr(api, "audit", audit)
    repo, app = _FloodAfterThePeek(pool), FastAPI()
    app.state.crisis_alerts, app.state.clock = repo, FixedClock()
    app.include_router(api.crisis_router)
    episode = await contract.open_episode(repo, app.state.clock)
    raw = await repo.issue_ack_token(episode.alert_id, recipient_hash="a" * 64, now=app.state.clock(), ttl_seconds=86_400)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://probe") as client:
        answer = await client.post(f"/api/v1/notifications/crisis-alerts/ack/{raw}", data={"level": episode.max_level})
    lost = [r for r in await asyncio.gather(*repo.waiting, return_exceptions=True) if isinstance(r, TimeoutError)]
    assert lost, "the flood waited for no turn, so this case shows nothing"
    assert (answer.status_code, rows) == (200, [("acknowledge", "success", None)])
    assert (await repo.get(episode.alert_id)).status == "acknowledged"


async def test_an_acknowledgement_waits_behind_one_lookup_and_not_behind_all_that_wait(pool) -> None:
    repo, clock = PostgresCrisisAlertRepository(pool), FixedClock()
    episode = await contract.open_episode(repo, clock)
    raw = await repo.issue_ack_token(episode.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    turns: list[str] = []

    async def look_up_slowly() -> None:
        async with repo._link_turn():
            turns.append("lookup")
            await asyncio.sleep(0.5)

    flood = [asyncio.create_task(look_up_slowly()) for _ in range(12)]
    await asyncio.sleep(0.05)
    assert (await repo.acknowledge_with_token(raw, now=clock())).outcome == "acknowledged"
    turns.append("acknowledgement")
    await asyncio.gather(*flood)
    # Two lookups held the turns and one was next. Behind all of them it would come last.
    assert len(turns) == 13 and turns.index("acknowledgement") <= 5, turns
