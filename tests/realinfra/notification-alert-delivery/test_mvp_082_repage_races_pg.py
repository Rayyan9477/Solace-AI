"""MVP-082, review focus 2 on real Postgres (solace_app): two replicas re-page once, and an acknowledgement wins the race."""
from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio
from prometheus_client import REGISTRY

from notification_fakes import START, FakeNotifier, FakeRoster, FixedClock, clinician, crisis_signal
from src.domain.alert_settings import AlertSettings
from src.domain.crisis_paging import CrisisPager
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository
from src.infrastructure.delivery_repository import PostgresDeliveryRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

C1, C3 = clinician("clin-c1@test.invalid"), clinician("clin-c3@test.invalid", backup=True)
FALLBACK = "fallback-oncall@test.invalid"


class Replicas:
    """Two pagers with their own repositories on one database, one relay and one clock.

    The database is shared with the other tests of this directory. The clock runs a year before theirs, so that their
    open episodes are never due here.
    """

    def __init__(self, pool) -> None:
        self.clock, self.notifier = FixedClock(START - timedelta(days=365)), FakeNotifier()
        settings = AlertSettings(user_service_url="http://user-service:8001", ack_base_url="https://api.example.test",
                                 fallback_oncall_email=FALLBACK, repage_after_seconds=900, max_repages=3)
        self.episodes = PostgresCrisisAlertRepository(pool)
        self.pagers = [CrisisPager(episodes=PostgresCrisisAlertRepository(pool), deliveries=PostgresDeliveryRepository(pool),
                                   roster=FakeRoster(on_call=[C1, C3]), notifier=self.notifier, settings=settings,
                                   clock=self.clock, monotonic=self.clock.monotonic) for _ in range(2)]
        self.opened: list = []

    async def page_one(self):
        outcome = await self.pagers[0].handle_detection(crisis_signal(uuid4(), at=self.clock()))
        self.opened.append(outcome.alert_id)
        self.clock.advance(900)
        return outcome.alert_id


@pytest_asyncio.fixture(loop_scope="session")
async def replicas(pg_migrated) -> AsyncIterator[Replicas]:
    made = Replicas(pg_migrated.app_pool)
    yield made
    for alert_id in made.opened:
        await made.episodes.resolve(alert_id, clinician_id=C1.user_id, now=made.clock())


async def test_review_focus_2_two_sweepers_repage_once(replicas) -> None:
    alert_id = await replicas.page_one()
    sent = await asyncio.gather(*(pager.repage_due() for pager in replicas.pagers))
    assert sum(sent) == 1 and len(replicas.notifier.to(C3.email)) == len(replicas.notifier.to(FALLBACK)) == 1
    assert replicas.notifier.to(C3.email)[0].subject.endswith("(re-page 1)")
    episode = await replicas.episodes.get(alert_id)
    assert (episode.repage_count, episode.pages_requested, episode.page_count) == (1, 2, 2)


async def test_review_focus_2_two_sweepers_that_both_saw_it_due_claim_it_once(replicas, monkeypatch) -> None:
    """Both have read the episode before either claims it: only the statement in the database decides."""
    await replicas.page_one()
    both = asyncio.Barrier(2)
    for pager in replicas.pagers:
        original = pager._episodes.claim_repage
        async def together(alert_id, *, _original=original, **kw):
            async with asyncio.timeout(10):
                await both.wait()
            return await _original(alert_id, **kw)
        monkeypatch.setattr(pager._episodes, "claim_repage", together)
    assert sum(await asyncio.gather(*(pager.repage_due() for pager in replicas.pagers))) == 1
    assert len(replicas.notifier.to(C3.email)) == 1


async def test_review_focus_2_ack_between_listing_and_claim_blocks_the_repage(replicas, monkeypatch) -> None:
    alert_id = await replicas.page_one()
    pager = replicas.pagers[0]
    due = await replicas.episodes.due_for_repage(now=replicas.clock(), after_seconds=900, max_repages=3)
    assert [episode.alert_id for episode in due] == [alert_id]
    await replicas.episodes.acknowledge(alert_id, clinician_id=C1.user_id, now=replicas.clock())
    async def stale(**kw):
        return due
    monkeypatch.setattr(pager._episodes, "due_for_repage", stale)
    assert await pager.repage_due() == 0
    assert [s.address for s in replicas.notifier.sent] == [C1.email]


async def test_review_focus_2_ack_right_before_the_claim_blocks_the_repage(replicas, monkeypatch) -> None:
    alert_id = await replicas.page_one()
    pager = replicas.pagers[0]
    original = pager._episodes.claim_repage
    async def acknowledged_first(alert, **kw):
        await replicas.episodes.acknowledge(alert, clinician_id=C1.user_id, now=replicas.clock())
        return await original(alert, **kw)
    monkeypatch.setattr(pager._episodes, "claim_repage", acknowledged_first)
    assert await pager.repage_due() == 0
    assert [s.address for s in replicas.notifier.sent] == [C1.email]
    assert (await replicas.episodes.get(alert_id)).pages_requested == 1


@pytest.mark.parametrize("acknowledged", [False, True])
async def test_a_refused_repage_reaches_the_backup_and_the_fallback_unless_it_was_acknowledged(
        replicas, monkeypatch, acknowledged: bool) -> None:
    alert_id = await replicas.page_one()
    pager, notifier = replicas.pagers[0], replicas.notifier
    original = pager._episodes.pending_pages
    async def of_this_test(**kw):                                                  # other tests leave pages behind
        return [episode for episode in await original(**kw) if episode.alert_id == alert_id]
    monkeypatch.setattr(pager._episodes, "pending_pages", of_this_test)
    notifier.reject = {C3.email, FALLBACK}
    assert await pager.repage_due() == 0
    replicas.clock.advance(15)
    assert await pager.retry_pending_pages() == 1                                  # the primary has it, the escalation waits
    episode = await replicas.episodes.get(alert_id)
    assert (episode.page_count, episode.pages_requested) == (1, 2)
    if acknowledged:
        await replicas.episodes.acknowledge(alert_id, clinician_id=C1.user_id, now=replicas.clock())
    notifier.reject = set()
    replicas.clock.advance(15)
    await pager.retry_pending_pages()
    expected = [] if acknowledged else ["(re-page 1)"]
    assert [[s.subject[-11:] for s in notifier.to(address)] for address in (C3.email, FALLBACK)] == [expected, expected]
    assert len(notifier.to(C1.email)) == 2
    assert (await replicas.episodes.get(alert_id)).page_count == (1 if acknowledged else 2)


async def test_if09_the_gauge_is_the_count_of_the_database(replicas) -> None:
    await replicas.page_one()
    await replicas.pagers[0].repage_due()
    [row] = await replicas.pagers[0]._episodes._pool.fetch("SELECT count(*) AS open FROM crisis_alerts WHERE status = 'open'")
    assert REGISTRY.get_sample_value("solace_crisis_alerts_unacknowledged") == row["open"] >= 1


async def test_the_queries_of_the_runbook_run_on_the_schema(replicas, pg_migrated) -> None:
    alert_id = await replicas.page_one()
    runbook = Path(__file__).resolve().parents[3] / "docs" / "runbooks" / "crisis-escalation.md"
    open_alerts, dead_letters, unsent_events = re.findall(r'psql -U postgres -d solace -c "([^"]+)"', runbook.read_text(encoding="utf-8"))
    assert alert_id in {row["alert_id"] for row in await pg_migrated.superuser_fetch(open_alerts)}
    await pg_migrated.superuser_fetch(dead_letters)
    await pg_migrated.superuser_fetch(unsent_events)
