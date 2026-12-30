"""WS-13.F4 on real Postgres (solace_app): a rise and an acknowledgement by id in two sessions, in both orders.

Whichever takes the row first, the higher level ends up open: it is refused, or the rise opens the alert again.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import timedelta
from uuid import uuid4

import pytest
import pytest_asyncio

import notification_repo_contract as contract
from notification_fakes import START, FixedClock
from src.domain.episodes import AckOutcome
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


@pytest_asyncio.fixture(loop_scope="session")
async def two(pg_migrated) -> AsyncIterator[tuple]:
    """One repository that raises, one that acknowledges, and an open HIGH alert that is resolved afterwards."""
    # A year before the other tests of this database, so their sweeps never take this alert for their own.
    clock = FixedClock(START - timedelta(days=365))
    raising = PostgresCrisisAlertRepository(pg_migrated.app_pool)
    acking = PostgresCrisisAlertRepository(pg_migrated.app_pool)
    ep = await contract.open_episode(raising, clock, level="HIGH")
    yield raising, acking, clock, ep
    await raising.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock())  # an open rise is not resolved (WS-13.F10)
    await raising.resolve(ep.alert_id, clinician_id=uuid4(), now=clock())


async def test_an_acknowledgement_that_waits_for_a_rise_is_refused(two) -> None:
    raising, acking, clock, ep = two
    async with raising.transaction() as tx:
        await raising.lock_user(tx, ep.user_id)
        found = await raising.latest_for_user(tx, ep.user_id)
        ack = asyncio.create_task(acking.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock(),
                                                     shown_level="HIGH"))
        await asyncio.sleep(0.3)
        assert not ack.done()  # the rise holds the row
        await raising.save(tx, replace(found, max_level="CRITICAL", pages_requested=2, last_event_at=clock()))
    refused = await asyncio.wait_for(ack, 10)
    assert (refused.outcome, refused.user_id, refused.max_level) == (AckOutcome.EXPIRED, ep.user_id, "CRITICAL")
    stored = await raising.get(ep.alert_id)
    assert (stored.status, stored.max_level, stored.acknowledged_by) == ("open", "CRITICAL", None)


async def test_a_rise_that_waits_for_an_acknowledgement_opens_the_alert_again(two, monkeypatch) -> None:
    raising, acking, clock, ep = two
    checked, release = asyncio.Event(), asyncio.Event()
    write = acking._acknowledge

    async def held(*args, **kwargs):
        """The level has been compared and the row is still held."""
        checked.set()
        await release.wait()
        return await write(*args, **kwargs)

    monkeypatch.setattr(acking, "_acknowledge", held)
    clinician = uuid4()
    ack = asyncio.create_task(acking.acknowledge(ep.alert_id, clinician_id=clinician, now=clock(), shown_level="HIGH"))
    await asyncio.wait_for(checked.wait(), 10)
    rise = asyncio.create_task(contract.raise_level(raising, clock, ep))
    await asyncio.sleep(0.3)
    assert not rise.done()  # no rise can slip between the comparison and the update
    release.set()
    assert (await asyncio.wait_for(ack, 10)).outcome == AckOutcome.ACKNOWLEDGED
    await asyncio.wait_for(rise, 10)
    stored = await raising.get(ep.alert_id)
    assert (stored.status, stored.max_level, stored.pages_requested, stored.acknowledged_by) == (
        "open", "CRITICAL", 2, clinician)


async def test_a_resolution_that_waits_for_a_rise_is_refused(two) -> None:
    """WS-13.F10: the alert was acknowledged at HIGH, and the rise is stored while the resolution waits for the row."""
    raising, acking, clock, ep = two
    await acking.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="HIGH")
    for shown in ({}, {"shown_level": "HIGH"}):
        clock.advance(60)
        async with raising.transaction() as tx:
            await raising.lock_user(tx, ep.user_id)
            found = await raising.latest_for_user(tx, ep.user_id)
            done = asyncio.create_task(acking.resolve(ep.alert_id, clinician_id=uuid4(), now=clock(), **shown))
            await asyncio.sleep(0.3)
            assert not done.done()
            await raising.save(tx, replace(found, max_level="CRITICAL", status="open",
                                           pages_requested=found.pages_requested + 1, last_event_at=clock()))
        refused = await asyncio.wait_for(done, 10)
        assert refused.outcome is (AckOutcome.EXPIRED if shown else AckOutcome.NEWER_CRISIS)
        assert (await raising.get(ep.alert_id)).status == "open"


async def test_the_record_of_an_update_that_waits_for_an_acknowledgement_is_not_written(two, monkeypatch) -> None:
    """WS-13.F10: the mail went to who had the alert before the rise, and somebody else is just taking it over."""
    raising, acking, clock, ep = two
    await acking.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="HIGH")
    clock.advance(60)
    await contract.newer_crisis(raising, clock, ep)
    sent_for = await raising.get(ep.alert_id)
    await contract.raise_level(raising, clock, ep)
    checked, release, write = asyncio.Event(), asyncio.Event(), acking._acknowledge

    async def held(*args, **kwargs):
        checked.set()
        await release.wait()
        return await write(*args, **kwargs)

    monkeypatch.setattr(acking, "_acknowledge", held)
    clock.advance(1)
    ack = asyncio.create_task(acking.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="CRITICAL"))
    await asyncio.wait_for(checked.wait(), 10)
    clock.advance(1)
    mark = asyncio.create_task(raising.mark_update_sent(
        ep.alert_id, now=clock(), acknowledged_at=sent_for.acknowledged_at, acknowledged_by=sent_for.acknowledged_by))
    await asyncio.sleep(0.3)
    assert not mark.done()  # it waits for the row and compares again afterwards
    release.set()
    assert (await asyncio.wait_for(ack, 10)).outcome == AckOutcome.ACKNOWLEDGED
    assert await asyncio.wait_for(mark, 10) is False
    assert (await raising.get(ep.alert_id)).last_update_sent_at is None
