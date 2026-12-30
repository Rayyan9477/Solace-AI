"""MVP-082 re-paging and review focus 2: unacknowledged episodes re-page, acknowledgements win races, sweeps never raise."""
from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import src.main as main
from notification_fakes import FakeNotifier, FakeRoster, FixedClock, care_team, clinician, crisis_signal, make_pager
from src.domain import crisis_paging, monitoring
from src.domain.crisis_paging import CrisisPager
from src.domain.episodes import EpisodeAction
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository
from src.infrastructure.delivery_repository import InMemoryDeliveryRepository

C1, C2 = clinician("clin-c1@test.invalid"), clinician("clin-c2@test.invalid")
C3 = clinician("clin-c3@test.invalid", backup=True)
FALLBACK = "fallback-oncall@test.invalid"


def _setup(notifier=None, *, roster=None, fallback=FALLBACK):
    clock, notifier = FixedClock(), notifier or FakeNotifier()
    pager, episodes, deliveries = make_pager(roster=roster or FakeRoster(on_call=[C1, C3]), notifier=notifier, clock=clock,
                                             fallback=fallback)
    return pager, episodes, notifier, clock


def _metric(outcome: str) -> float:
    return REGISTRY.get_sample_value("solace_crisis_alert_delivery_total", {"outcome": outcome, "channel": "email"}) or 0.0


def _gauge() -> float:
    return REGISTRY.get_sample_value("solace_crisis_alerts_unacknowledged")


async def test_mvp_082_unacknowledged_episode_repages_backup_and_fallback() -> None:
    pager, _, notifier, clock = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(899)
    assert await pager.repage_due() == 0
    clock.advance(1)
    assert await pager.repage_due() == 1
    assert [len(notifier.to(a)) for a in (C1.email, C3.email, FALLBACK)] == [1, 1, 1]
    assert notifier.to(C3.email)[0].subject.endswith("(re-page 1)")


async def test_mvp_082_repages_stop_at_the_budget() -> None:
    pager, _, notifier, clock = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))
    for _ in range(5):
        clock.advance(900)
        await pager.repage_due()
    assert len(notifier.to(C3.email)) == 3
    assert [s.subject[-11:] for s in notifier.to(C3.email)] == ["(re-page 1)", "(re-page 2)", "(re-page 3)"]


async def test_mvp_082_acknowledged_or_resolved_episodes_never_repage() -> None:
    pager, episodes, notifier, clock = _setup()
    a = await pager.handle_detection(crisis_signal(uuid4()))
    b = await pager.handle_detection(crisis_signal(uuid4()))
    await episodes.acknowledge(a.alert_id, clinician_id=C1.user_id, now=clock())
    await episodes.resolve(b.alert_id, clinician_id=C1.user_id, now=clock())
    clock.advance(900)
    assert await pager.repage_due() == 0 and notifier.to(C3.email) == []


async def test_review_focus_2_ack_racing_the_repage_wins(monkeypatch) -> None:
    pager, episodes, notifier, clock = _setup()
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    due = await episodes.due_for_repage(now=clock(), after_seconds=900, max_repages=3)
    await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
    async def stale(**kw):
        return due
    monkeypatch.setattr(episodes, "due_for_repage", stale)
    assert await pager.repage_due() == 0 and notifier.to(C3.email) == []


async def test_review_focus_2_an_ack_in_the_last_moment_before_the_claim_wins(monkeypatch) -> None:
    pager, episodes, notifier, clock = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    original = episodes.claim_repage
    async def acknowledged_first(alert_id, **kw):
        await episodes.acknowledge(alert_id, clinician_id=C1.user_id, now=clock())
        return await original(alert_id, **kw)
    monkeypatch.setattr(episodes, "claim_repage", acknowledged_first)
    assert await pager.repage_due() == 0 and notifier.to(C3.email) == [] and notifier.to(FALLBACK) == []


async def test_review_focus_2_accepted_then_bounced_page_is_repaged() -> None:
    pager, _, notifier, clock = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))   # relay accepted it; the mailbox bounced it later
    clock.advance(900)
    assert await pager.repage_due() == 1 and len(notifier.to(FALLBACK)) == 1


async def test_repage_failures_are_counted_not_raised() -> None:
    pager, _, notifier, clock = _setup(FakeNotifier(reject={C3.email, FALLBACK}))
    await pager.handle_detection(crisis_signal(uuid4()))
    before = _metric("failed")
    clock.advance(900)
    assert await pager.repage_due() == 0
    assert _metric("failed") - before == 2.0


async def test_if09_unacknowledged_gauge_tracks_open_episodes() -> None:
    pager, episodes, _, clock = _setup()
    outcomes = [await pager.handle_detection(crisis_signal(uuid4())) for _ in range(2)]
    await pager.repage_due()
    assert _gauge() == 2.0
    await episodes.acknowledge(outcomes[0].alert_id, clinician_id=C1.user_id, now=clock())
    await pager.repage_due()
    assert _gauge() == 1.0


# --- When a re-page is complete -------------------------------------------------------------------------------------------


async def test_a_fallback_only_repage_is_complete_when_a_clinician_had_the_page_before_it() -> None:
    """Else the 15 s sweep would send it to the clinician who already has the first page."""
    pager, episodes, notifier, clock = _setup(roster=FakeRoster(on_call=[C1]))
    await pager.handle_detection(crisis_signal(uuid4()))
    for number in (1, 2):
        clock.advance(900)
        assert await pager.repage_due() == 1
        assert await episodes.pending_pages() == []
        assert (await episodes.list_episodes(statuses=["open"]))[0].page_count == number + 1
    clock.advance(15)
    assert await pager.retry_pending_pages() == 0
    assert [s.address for s in notifier.sent] == [C1.email, FALLBACK, FALLBACK]


async def test_a_fallback_only_repage_never_closes_a_first_page_that_no_clinician_got() -> None:
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={C1.email}), roster=FakeRoster(on_call=[C1]))
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert await pager.repage_due() == 1                                          # the fallback mailbox has it
    assert [e.page_count for e in await episodes.pending_pages()] == [0]
    notifier.reject.clear()
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1 and len(notifier.to(C1.email)) == 1


async def test_a_fallback_only_repage_never_closes_a_rise_that_no_clinician_got() -> None:
    """The clinician knows of HIGH only: page 1 arrived, the page for CRITICAL did not."""
    pager, episodes, notifier, clock = _setup(roster=FakeRoster(on_call=[C1]))
    user = uuid4()
    await pager.handle_detection(crisis_signal(user, "HIGH"))
    notifier.reject = {C1.email}
    await pager.handle_detection(crisis_signal(user, "CRITICAL"))
    clock.advance(900)
    assert await pager.repage_due() == 1
    assert [e.page_count for e in await episodes.pending_pages()] == [1]
    notifier.reject.clear()
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1
    assert [s.subject.split("]")[0] for s in notifier.to(C1.email)] == ["[Solace CRISIS HIGH", "[Solace CRISIS CRITICAL"]


async def test_a_repage_that_reached_nobody_stays_pending_for_the_sweep() -> None:
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={C3.email, FALLBACK}))
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert await pager.repage_due() == 0
    assert [(e.page_count, e.pages_requested) for e in await episodes.pending_pages()] == [(1, 2)]
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1 and len(notifier.to(C1.email)) == 2


async def test_a_backup_who_gets_the_repage_completes_the_first_page_too() -> None:
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={C1.email}))
    count = REGISTRY.get_sample_value("solace_crisis_alert_latency_seconds_count") or 0.0
    notifier.reject.add(C3.email)
    await pager.handle_detection(crisis_signal(uuid4()))
    notifier.reject.discard(C3.email)
    clock.advance(900)
    assert await pager.repage_due() == 1 and await episodes.pending_pages() == []
    assert (REGISTRY.get_sample_value("solace_crisis_alert_latency_seconds_count") or 0.0) - count == 1.0  # the first delivery


# --- A re-page that reached nobody, and the settings (fix round 1) ----------------------------------------------------------


async def _sweeps(pager, clock, seconds: int) -> None:
    """Both sweeps, every 15 s."""
    for _ in range(seconds // 15):
        clock.advance(15)
        await pager.repage_due()
        await pager.retry_pending_pages()


async def test_after_an_outage_that_used_up_every_repage_the_backup_and_the_fallback_get_it_too() -> None:
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={C1.email, C3.email, FALLBACK}))
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    await _sweeps(pager, clock, 3600)
    assert (await episodes.get(outcome.alert_id)).repage_count == 3 and notifier.sent == []
    notifier.reject.clear()
    await _sweeps(pager, clock, 6 * 3600)
    assert sorted((s.address, s.subject[-11:].startswith("(re-page")) for s in notifier.sent) == [
        (C1.email, False), (C3.email, True), (FALLBACK, True)]
    assert await episodes.pending_pages() == []


@pytest.mark.parametrize("number", [1, 3])
async def test_one_refused_repage_reaches_the_backup_and_the_fallback_with_the_next_sweep(number: int) -> None:
    pager, episodes, notifier, clock = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))
    for _ in range(number - 1):
        clock.advance(900)
        await pager.repage_due()
    notifier.reject = {C3.email, FALLBACK}
    clock.advance(900)
    assert await pager.repage_due() == 0
    notifier.reject = set()
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1
    for address in (C3.email, FALLBACK):
        assert [s.subject[-11:] for s in notifier.to(address)] == [f"(re-page {n})" for n in range(1, number + 1)]
    assert await episodes.pending_pages() == []


@pytest.mark.parametrize("pages_before", ["delivered", "refused"])
async def test_a_primary_who_accepts_does_not_end_a_repage_that_the_backup_and_the_fallback_still_refuse(pages_before) -> None:
    refused = {C3.email, FALLBACK} | ({C1.email} if pages_before == "refused" else set())
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject=refused))
    latency = "solace_crisis_alert_latency_seconds_count"
    count = REGISTRY.get_sample_value(latency) or 0.0
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert await pager.repage_due() == 0
    notifier.reject = {C3.email, FALLBACK}
    for _ in range(3):
        clock.advance(15)
        await pager.retry_pending_pages()
    assert len(notifier.to(C1.email)) == (2 if pages_before == "delivered" else 1)  # once for each page number
    episode = await episodes.get(outcome.alert_id)
    assert (episode.page_count, episode.pages_requested) == (1, 2)                 # a clinician has it, the escalation waits
    assert (REGISTRY.get_sample_value(latency) or 0.0) - count == 1.0
    notifier.reject = {C3.email}
    clock.advance(15)
    await pager.retry_pending_pages()
    assert len(notifier.to(FALLBACK)) == 1 and await episodes.pending_pages() == []


async def test_a_primary_who_accepts_a_waiting_repage_restarts_the_clock_once_only() -> None:
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={C1.email, C3.email, FALLBACK}))
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    await pager.repage_due()
    notifier.reject = {C3.email, FALLBACK}
    clock.advance(15)
    await pager.retry_pending_pages()
    reached = clock()
    await _sweeps(pager, clock, 885)
    episode = await episodes.get(outcome.alert_id)
    assert (episode.last_paged_at, episode.repage_count) == (reached, 1)
    await _sweeps(pager, clock, 15)
    assert (await episodes.get(outcome.alert_id)).repage_count == 2


async def test_a_waiting_repage_also_tries_the_primary_on_call_when_nobody_else_accepts() -> None:
    user = uuid4()
    pager, episodes, notifier, clock = _setup(roster=FakeRoster(on_call=[C2, C3], care_teams={user: care_team(user, C1)}))
    await pager.handle_detection(crisis_signal(user))
    notifier.reject = {C1.email, C3.email, FALLBACK}
    clock.advance(900)
    await pager.repage_due()
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1 and len(notifier.to(C2.email)) == 1


async def test_a_backup_alone_ends_a_repage() -> None:
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={FALLBACK}))
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert await pager.repage_due() == 1 and await episodes.pending_pages() == []


async def test_a_primary_and_the_fallback_in_one_pass_end_a_repage_that_no_clinician_had_before() -> None:
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={C1.email, FALLBACK}), roster=FakeRoster(on_call=[C1]))
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert await pager.repage_due() == 0
    notifier.reject.clear()
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1 and await episodes.pending_pages() == []


async def test_without_a_backup_a_primary_does_not_end_a_repage_that_the_fallback_mailbox_still_refuses() -> None:
    """WS-09.F6 (HUNT-tests-2): a pilot roster can lack a backup. The mailbox is then the only escalation of a crisis
    that nobody has acknowledged, so the clinician who has not done so must not end it."""
    notifier = FakeNotifier(reject={FALLBACK})
    pager, episodes, notifier, clock = _setup(notifier, roster=FakeRoster(on_call=[C1]))
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert await pager.repage_due() == 0
    clock.advance(15)
    await pager.retry_pending_pages()
    assert len(notifier.to(C1.email)) == 2 and notifier.to(FALLBACK) == []
    assert len(await episodes.pending_pages()) == 1
    notifier.reject.clear()
    clock.advance(15)
    await pager.retry_pending_pages()
    assert len(notifier.to(FALLBACK)) == 1 and await episodes.pending_pages() == []


async def test_without_a_backup_and_a_fallback_mailbox_a_primary_ends_the_repage() -> None:
    """Only possible outside staging and production, which require the mailbox."""
    pager, episodes, notifier, clock = _setup(roster=FakeRoster(on_call=[C1]), fallback="")
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert await pager.repage_due() == 0 and len(await episodes.pending_pages()) == 1
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1 and await episodes.pending_pages() == []


async def test_a_fallback_only_repage_after_a_refused_one_is_complete_too() -> None:
    """A clinician had the page that both repeat."""
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={FALLBACK}), roster=FakeRoster(on_call=[C1]))
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert await pager.repage_due() == 0
    notifier.reject.clear()
    clock.advance(900)
    assert await pager.repage_due() == 1 and await episodes.pending_pages() == []


@pytest.mark.parametrize("refuses", [set(), {C1.email}], ids=["primary_accepts", "primary_refuses"])
@pytest.mark.parametrize("listed_before", [False, True])
async def test_a_refused_repage_is_not_sent_after_a_clinician_acknowledged(monkeypatch, refuses, listed_before) -> None:
    pager, episodes, notifier, clock = _setup()
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    notifier.reject = {C3.email, FALLBACK}
    for _ in range(2):
        clock.advance(900)
        assert await pager.repage_due() == 0
    listed = await episodes.pending_pages()
    clock.advance(5)
    await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
    if listed_before:
        async def stale(**kw):
            return listed
        monkeypatch.setattr(episodes, "pending_pages", stale)
    notifier.reject = refuses
    notifier.attempts.clear()
    for _ in range(3):
        clock.advance(600)
        assert await pager.retry_pending_pages() == 0
    assert notifier.attempts == []


async def test_a_repage_that_an_acknowledgement_ended_costs_the_sweep_no_query(monkeypatch) -> None:
    """The episode can stay acknowledged for ever."""
    pager, episodes, notifier, clock = _setup()
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    notifier.reject = {C3.email, FALLBACK}
    clock.advance(900)
    await pager.repage_due()
    await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
    reads, original = [], episodes.get
    async def counted(alert_id):
        reads.append(alert_id)
        return await original(alert_id)
    monkeypatch.setattr(episodes, "get", counted)
    assert await pager.retry_pending_pages() == 0 and reads == []


async def test_an_acknowledged_repage_that_no_clinician_ever_got_is_still_sent_but_not_as_an_escalation() -> None:
    """Who reads the fallback mailbox acknowledged it. A clinician has to know; the backups do not."""
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={C1.email, C3.email}))
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    await pager.repage_due()
    await episodes.acknowledge(outcome.alert_id, clinician_id=uuid4(), now=clock())
    notifier.reject.clear()
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1
    assert len(notifier.to(C1.email)) == 1 and notifier.to(C3.email) == []


async def test_an_acknowledged_rise_that_no_clinician_got_is_still_sent_after_a_refused_repage() -> None:
    """As without the re-page: the clinicians had the page for HIGH only."""
    user = uuid4()
    pager, episodes, notifier, clock = _setup()
    outcome = await pager.handle_detection(crisis_signal(user, "HIGH"))
    notifier.reject = {C1.email, C3.email, FALLBACK}
    await pager.handle_detection(crisis_signal(user, "CRITICAL"))
    clock.advance(900)
    await pager.repage_due()
    await episodes.acknowledge(outcome.alert_id, clinician_id=uuid4(), now=clock())
    notifier.reject.clear()
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1 and len(notifier.to(C1.email)) == 2


async def test_the_configured_wait_and_budget_decide_which_episodes_are_repaged() -> None:
    pager, _, notifier, clock = _setup()
    pager._settings = pager.settings.model_copy(update={"repage_after_seconds": 30, "max_repages": 1})
    user = uuid4()
    await pager.handle_detection(crisis_signal(user))
    clock.advance(29)
    assert await pager.repage_due() == 0
    clock.advance(1)
    assert await pager.repage_due() == 1 and len(notifier.to(C3.email)) == 1
    clock.advance(570)
    assert await pager.repage_due() == 0
    assert (await pager.handle_detection(crisis_signal(user))).action is EpisodeAction.FOLD
    clock.advance(400)                                                             # the budget of 1 is used up, the window over
    assert (await pager.handle_detection(crisis_signal(user))).action is EpisodeAction.ESCALATE


async def test_a_longer_wait_than_the_default_is_respected_too() -> None:
    pager, _, notifier, clock = _setup()
    pager._settings = pager.settings.model_copy(update={"repage_after_seconds": 1800, "max_repages": 4})
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(1799)
    assert await pager.repage_due() == 0
    clock.advance(1)
    assert await pager.repage_due() == 1
    for _ in range(5):
        clock.advance(1800)
        await pager.repage_due()
    assert len(notifier.to(C3.email)) == 4


async def test_no_repages_in_the_settings_switches_repaging_off() -> None:
    pager, _, notifier, clock = _setup()
    pager._settings = pager.settings.model_copy(update={"max_repages": 0})
    await pager.handle_detection(crisis_signal(uuid4()))
    for _ in range(3):
        clock.advance(900)
        assert await pager.repage_due() == 0
    assert notifier.attempts == [C1.email]


# --- Recipients and content -----------------------------------------------------------------------------------------------


async def test_a_roster_outage_repages_the_fallback_mailbox_only() -> None:
    roster = FakeRoster(on_call=[C1, C3])
    pager, _, notifier, clock = _setup(roster=roster)
    await pager.handle_detection(crisis_signal(uuid4()))
    roster.fail_on_call = roster.fail_care_team = True
    clock.advance(900)
    failed = _metric("failed")
    assert await pager.repage_due() == 1
    assert [s.address for s in notifier.sent] == [C1.email, FALLBACK]
    assert _metric("failed") - failed == 1.0                                       # no clinician to page still alerts


async def test_a_repage_looks_the_on_call_list_up_once_and_tells_who_the_patient_is(monkeypatch) -> None:
    user, roster = uuid4(), FakeRoster(on_call=[C3])
    roster.care_teams[user] = care_team(user, C1, consent=True, name="Taylor Q")
    pager, _, notifier, clock = _setup(roster=roster)
    await pager.handle_detection(crisis_signal(user))
    lookups, original = [], roster.on_call
    async def counted():
        lookups.append(1)
        return await original()
    monkeypatch.setattr(roster, "on_call", counted)
    clock.advance(900)
    assert await pager.repage_due() == 1 and lookups == [1]
    assert notifier.to(C1.email) and len(notifier.to(C1.email)) == 1               # the care team is not re-paged
    body = notifier.to(C3.email)[0].body
    assert "Taylor Q" in body and "/api/v1/notifications/crisis-alerts/ack/" in body


async def test_every_repage_attempt_is_recorded_with_its_page_number() -> None:
    notifier, clock = FakeNotifier(reject={C3.email}), FixedClock()
    pager, _, deliveries = make_pager(roster=FakeRoster(on_call=[C1, C3]), notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    await pager.repage_due()
    assert [(r.kind, r.page_seq, r.recipient_role, r.status) for r in deliveries.records()] == [
        ("crisis_page", 1, "on_call", "DELIVERED"), ("crisis_page", 2, "backup", "FAILED"),
        ("crisis_page", 2, "fallback", "DELIVERED")]


# --- Races with the other senders -----------------------------------------------------------------------------------------


async def test_the_retry_sweep_cannot_take_a_repage_between_the_claim_and_the_send(monkeypatch) -> None:
    pager, episodes, notifier, clock = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    original, retried = episodes.claim_repage, []
    async def swept_right_after_the_claim(*args, **kw):
        claimed = await original(*args, **kw)
        retried.append(await pager.retry_pending_pages())
        return claimed
    monkeypatch.setattr(episodes, "claim_repage", swept_right_after_the_claim)
    assert await pager.repage_due() == 1 and retried == [0]
    assert notifier.attempts == [C1.email, C3.email, FALLBACK]
    assert pager._in_flight == set()


async def test_the_repager_leaves_an_episode_alone_while_a_page_is_being_sent(monkeypatch) -> None:
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.1)
    pager, episodes, notifier, clock = _setup(FakeNotifier(hang={C1.email}))
    inline = asyncio.create_task(pager.handle_detection(crisis_signal(uuid4())))
    while C1.email not in notifier.attempts:
        await asyncio.sleep(0)
    clock.advance(900)
    assert await pager.repage_due() == 0
    assert (await episodes.list_episodes(statuses=["open"]))[0].repage_count == 0
    await inline


async def test_a_rise_during_a_repage_keeps_its_own_reservation(monkeypatch) -> None:
    """The rise and the re-page may want the same page number; the end of one must not free the other for the sweep."""
    pager, episodes, notifier, clock = _setup()
    user = uuid4()
    await pager.handle_detection(crisis_signal(user, "HIGH"))
    clock.advance(900)
    original, sending = episodes.claim_repage, asyncio.Event()
    async def rise_first(alert_id, **kw):
        notifier.hang = {C1.email}
        rise = asyncio.create_task(pager.handle_detection(crisis_signal(user, "CRITICAL")))
        while notifier.attempts.count(C1.email) < 2:
            await asyncio.sleep(0)
        sending.set()
        tasks.append(rise)
        return None
    tasks: list[asyncio.Task] = []
    monkeypatch.setattr(episodes, "claim_repage", rise_first)
    assert await pager.repage_due() == 0 and sending.is_set()
    assert await pager.retry_pending_pages() == 0
    assert notifier.attempts.count(C1.email) == 2                                  # the rise is still in hand
    tasks[0].cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    monkeypatch.setattr(episodes, "claim_repage", original)


@pytest.mark.parametrize("change", ["delivered", "risen"])
async def test_a_listing_that_is_out_of_date_repages_nobody_early(monkeypatch, change: str) -> None:
    """Both restart the clock and leave the re-page count as it was, so the claim alone would not notice."""
    user = uuid4()
    pager, episodes, notifier, clock = _setup(FakeNotifier(reject={C1.email, C3.email}))
    outcome = await pager.handle_detection(crisis_signal(user, "HIGH"))
    clock.advance(900)
    due = await episodes.due_for_repage(now=clock(), after_seconds=900, max_repages=3)
    notifier.reject.clear()
    if change == "delivered":
        await episodes.mark_page_complete(outcome.alert_id, page_seq=1, paged_at=clock())
    else:
        await pager.handle_detection(crisis_signal(user, "CRITICAL"))
    notifier.attempts.clear()
    async def stale(**kw):
        return due
    monkeypatch.setattr(episodes, "due_for_repage", stale)
    assert await pager.repage_due() == 0 and notifier.attempts == []


async def test_two_sweeps_at_once_repage_once() -> None:
    pager, _, notifier, clock = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert sum(await asyncio.gather(pager.repage_due(), pager.repage_due())) == 1
    assert len(notifier.to(C3.email)) == 1


# --- The sweep ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("step", ["get", "claim_repage", "mark_page_complete"])
async def test_one_bad_episode_does_not_stop_the_others_and_the_gauge_is_still_set(monkeypatch, step: str) -> None:
    pager, episodes, notifier, clock = _setup()
    bad = await pager.handle_detection(crisis_signal(uuid4()))
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    original = getattr(episodes, step)
    async def broken(alert_id, **kw):
        if alert_id == bad.alert_id:
            raise ConnectionError("clin-c1@test.invalid pool closed")
        return await original(alert_id, **kw)
    monkeypatch.setattr(episodes, step, broken)
    crisis_paging.CRISIS_ALERTS_UNACKNOWLEDGED.set(0)
    failed = _metric("failed")
    with capture_logs() as logs:
        assert await pager.repage_due() == 1
    [entry] = [e for e in logs if e["event"] == "crisis_repage_failed"]
    assert (entry["log_level"], entry["alert_ref"], entry["error_type"]) == ("error", str(bad.alert_id)[:8], "ConnectionError")
    assert "test.invalid" not in repr(logs)
    assert _metric("failed") - failed == 1.0 and _gauge() == 2.0 and pager._in_flight == set()


async def test_an_unexpected_error_for_one_recipient_is_logged_and_the_others_are_repaged(monkeypatch) -> None:
    pager, episodes, notifier, clock = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    original = notifier.deliver_one
    async def broken_for_the_backup(channel, target, rendered, **kw):
        if target == C3.email:
            raise RuntimeError(f"text that quotes {target}")
        return await original(channel, target, rendered, **kw)
    monkeypatch.setattr(notifier, "deliver_one", broken_for_the_backup)
    with capture_logs() as logs:
        assert await pager.repage_due() == 1
    assert [e["error_type"] for e in logs if e["event"] == "crisis_repage_failed"] == ["RuntimeError"]
    assert len(notifier.to(FALLBACK)) == 1 and "test.invalid" not in repr(logs)


async def test_a_listing_that_fails_is_logged_and_the_gauge_is_still_set(monkeypatch) -> None:
    pager, episodes, _, _ = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))
    async def down(**kw):
        raise ConnectionError("pool closed")
    monkeypatch.setattr(episodes, "due_for_repage", down)
    crisis_paging.CRISIS_ALERTS_UNACKNOWLEDGED.set(0)
    with capture_logs() as logs:
        assert await pager.repage_due() == 0
    assert [e["error_type"] for e in logs if e["event"] == "crisis_repage_sweep_failed"] == ["ConnectionError"]
    assert _gauge() == 1.0


@pytest.mark.parametrize("fault", ["error", "hang"])
async def test_a_count_that_fails_is_unknown_and_never_zero(monkeypatch, fault: str) -> None:
    """0 would say that nobody waits. The alert rule keeps its last state while the value is not a number."""
    monkeypatch.setattr(crisis_paging, "COUNT_TIMEOUT_SECONDS", 0.05)
    pager, episodes, _, _ = _setup()
    crisis_paging.CRISIS_ALERTS_UNACKNOWLEDGED.set(0)
    async def down() -> int:
        if fault == "hang":
            await asyncio.sleep(60)
        raise ConnectionError("pool closed")
    monkeypatch.setattr(episodes, "count_open", down)
    with capture_logs() as logs:
        async with asyncio.timeout(5):
            assert await pager.repage_due() == 0
    assert math.isnan(_gauge())
    assert [e["log_level"] for e in logs if e["event"] == "crisis_unacknowledged_count_failed"] == ["error"]


async def test_once_it_is_told_to_stop_the_sweep_claims_nothing() -> None:
    pager, episodes, notifier, clock = _setup()
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    assert await pager.repage_due(stopping=lambda: True) == 0
    [episode] = await episodes.list_episodes(statuses=["open"])
    assert (episode.repage_count, episode.pages_requested, len(notifier.attempts)) == (0, 1, 1)


async def test_the_sweep_repages_at_most_four_episodes_at_once(monkeypatch) -> None:
    pager, _, notifier, clock = _setup(fallback="")
    for _ in range(9):
        await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(900)
    running, most, original = 0, 0, notifier.deliver_one
    async def counted(*args, **kw):
        nonlocal running, most
        running += 1
        most = max(most, running)
        try:
            await asyncio.sleep(0.02)
            return await original(*args, **kw)
        finally:
            running -= 1
    monkeypatch.setattr(notifier, "deliver_one", counted)
    assert await pager.repage_due() == 9 and most == 4


# --- Nobody but a backup can be reached (controller ruling 2026-12-23) ------------------------------------------------------


@pytest.mark.parametrize("nobody", [[], [clinician(None)]], ids=["empty", "no_address"])
async def test_page_1_goes_to_the_backups_at_once_when_nobody_else_can_be_paged(nobody: list) -> None:
    user = uuid4()
    pager, episodes, notifier, _ = _setup(roster=FakeRoster(on_call=[*nobody, C3], care_teams={user: care_team(user, *nobody)}))
    failed = _metric("failed")
    outcome = await pager.handle_detection(crisis_signal(user))
    assert notifier.attempts == [C3.email, FALLBACK] and _metric("failed") == failed
    assert (outcome.clinician_deliveries, outcome.fallback_delivered) == (1, True)
    assert "re-page" not in notifier.to(C3.email)[0].subject
    assert await episodes.pending_pages() == []


async def test_page_1_goes_to_the_backups_at_once_when_the_primary_on_call_refuses_it() -> None:
    pager, _, notifier, _ = _setup(FakeNotifier(reject={C1.email}))
    assert (await pager.handle_detection(crisis_signal(uuid4()))).clinician_deliveries == 1
    assert notifier.attempts == [C1.email, C3.email, FALLBACK]


async def test_the_backups_wait_for_the_primary_on_call_when_only_the_care_team_fails() -> None:
    user = uuid4()
    pager, _, notifier, _ = _setup(FakeNotifier(reject={C1.email}),
                                   roster=FakeRoster(on_call=[C2, C3], care_teams={user: care_team(user, C1)}))
    await pager.handle_detection(crisis_signal(user))
    assert notifier.attempts == [C1.email, C2.email, FALLBACK]


async def test_the_next_sweep_pages_the_backups_when_the_care_team_and_the_primary_on_call_failed() -> None:
    """A third tier in the same pass would not fit into the consumer's time limit."""
    user = uuid4()
    pager, _, notifier, clock = _setup(FakeNotifier(reject={C1.email, C2.email}),
                                       roster=FakeRoster(on_call=[C2, C3], care_teams={user: care_team(user, C1)}))
    await pager.handle_detection(crisis_signal(user))
    assert notifier.to(C3.email) == []
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1 and len(notifier.to(C3.email)) == 1


async def test_an_update_reaches_the_backups_when_nobody_else_is_there() -> None:
    """A backup who took over by link is unknown here; without this the update would be owed for ever."""
    pager, episodes, notifier, clock = _setup(roster=FakeRoster(on_call=[C3]))
    user = uuid4()
    outcome = await pager.handle_detection(crisis_signal(user))
    await episodes.acknowledge(outcome.alert_id, clinician_id=uuid4(), now=clock())
    notifier.attempts.clear()
    clock.advance(60)
    updated = await pager.handle_detection(crisis_signal(user))
    assert (updated.action, updated.clinician_deliveries) == (EpisodeAction.UPDATE, 1)
    assert notifier.attempts == [C3.email, FALLBACK]


async def test_the_next_sweep_sends_an_update_to_the_backups_when_every_primary_failed() -> None:
    user = uuid4()
    pager, episodes, notifier, clock = _setup(roster=FakeRoster(on_call=[C2, C3], care_teams={user: care_team(user, C1)}))
    outcome = await pager.handle_detection(crisis_signal(user))
    await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
    notifier.reject = {C1.email, C2.email}
    clock.advance(60)
    await pager.handle_detection(crisis_signal(user))
    assert notifier.to(C3.email) == []
    clock.advance(15)
    assert await pager.retry_pending_pages() == 1
    assert [s.subject.split("]")[0] for s in notifier.to(C3.email)] == ["[Solace CRISIS UPDATE CRITICAL"]


# --- Composition ----------------------------------------------------------------------------------------------------------


def test_mvp_082_repager_runs_as_a_registered_background_task(monkeypatch) -> None:
    import time as _time
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    with TestClient(main.app) as client:
        assert client.get("/live").status_code == 200
        task = main.app.state.background_tasks["crisis_repager"]
        task.get_loop().call_soon_threadsafe(task.cancel)      # the app loop runs in the TestClient's thread
        deadline = _time.monotonic() + 2.0
        while client.get("/live").status_code != 503 and _time.monotonic() < deadline:
            _time.sleep(0.05)
        assert client.get("/live").status_code == 503


@pytest.mark.parametrize(("repage_after", "interval"), [(900, 30.0), (30, 15.0), (10, 5.0)])
async def test_the_repager_is_registered_like_the_other_sweeps_and_stops_with_them(monkeypatch, repage_after, interval) -> None:
    pager, _, _, _ = _setup()
    pager._settings = pager.settings.model_copy(update={"repage_after_seconds": repage_after})
    started, calls = {}, []
    async def recorded(name, fn, *, interval_seconds, stop):
        started[name] = (fn, interval_seconds)
        await stop.wait()
    monkeypatch.setattr(monitoring, "run_periodic", recorded)
    closers = {}
    runtime = SimpleNamespace(register_background_task=lambda name, task: calls.append(("task", name)),
                              register_shutdown=lambda name, closer: (calls.append(("shutdown", name)), closers.update({name: closer})))
    digest = SimpleNamespace(send_due=None)
    async def nothing(**kw) -> int:
        return 0
    digest.send_due = nothing
    tasks = main._start_sweeps(runtime, main.Alerting(None, None, None, pager, digest))
    await asyncio.sleep(0)
    sweep, seconds = started["crisis_repager"]
    assert (sweep.func, seconds) == (pager.repage_due, interval) and sweep.keywords["stopping"]() is False
    # WS-13.F10: the 15 s for a page nobody got and the 60 s of the summary are promised in the runbook and the clinical record
    assert [(started[name][0].func, started[name][1]) for name in ("crisis_page_retry", "risk_digest")] == [
        (pager.retry_pending_pages, 15), (digest.send_due, 60)]
    assert ("task", "crisis_repager") in calls and calls[-1] == ("shutdown", "sweeps_drain")
    await closers["sweeps_drain"]()
    assert tasks["crisis_repager"].done() and sweep.keywords["stopping"]() is True


async def _stored_open(count: int) -> InMemoryCrisisAlertRepository:
    pager, episodes, _, _ = _setup()
    for _ in range(count):
        await pager.handle_detection(crisis_signal(uuid4()))
    return episodes


def test_the_first_scrape_after_a_restart_counts_the_open_alerts_of_the_store(monkeypatch) -> None:
    """0 until the end of the first sweep would say that nobody waits, and for ever when no sweep ever ends."""
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    episodes = asyncio.run(_stored_open(2))
    episodes._lock = asyncio.Lock()
    monkeypatch.setattr(main, "build_stores", lambda runtime: (episodes, InMemoryDeliveryRepository()))
    async def never_ends(self, *, stopping) -> int:
        await asyncio.sleep(3600)
        return 0
    monkeypatch.setattr(CrisisPager, "repage_due", never_ends)
    crisis_paging.CRISIS_ALERTS_UNACKNOWLEDGED.set(0)
    with TestClient(main.app) as client:
        lines = [line for line in client.get("/metrics").text.splitlines() if line.startswith("solace_crisis_alerts_unacknowledged")]
    assert [line.split()[-1] for line in lines] == ["2.0"]


def test_runbook_documents_the_lifecycle() -> None:
    folder = Path(__file__).resolve().parents[3] / "docs" / "runbooks"
    text = (folder / "crisis-escalation.md").read_text(encoding="utf-8")
    for heading in ("## Episode lifecycle", "## Acknowledging a crisis alert", "## Re-paging and the fallback mailbox",
                    "## When delivery fails (DLQ and re-drive)", "## Configuration"):
        assert heading in text
    for name in ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "NOTIFICATION_ALERT_COALESCE_SECONDS", "NOTIFICATION_REPAGE_AFTER_SECONDS",
                 "NOTIFICATION_MAX_REPAGES", "NOTIFICATION_ACK_BASE_URL", "EMAIL_SMTP_TLS_MODE"):
        assert name in text
    alerts = (folder / "alerting.md").read_text(encoding="utf-8")
    for alert in ("CrisisAlertsUnacknowledged", "CrisisAlertDeliveryFailed", "DLQUnresolved"):
        assert f"(alerting.md#{alert.lower()})" in text and f"## {alert}\n" in alerts
