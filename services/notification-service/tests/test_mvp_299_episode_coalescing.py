"""MVP-299 + D-06: one turn reported by several producers is one page; episodes coalesce per user and window; a rise always pages."""
from __future__ import annotations

import asyncio
import dataclasses
import re
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from notification_fakes import (
    START,
    FakeNotifier,
    FakeRoster,
    FixedClock,
    care_team,
    clinician,
    crisis_signal,
    make_pager,
)

from src.domain import crisis_paging
from src.domain.episodes import AckOutcome, CrisisEpisode, EpisodeAction, decide_episode

C1, C2 = clinician("clin-c1@test.invalid"), clinician("clin-c2@test.invalid")


async def test_mvp_299_one_turn_from_three_events_pages_once() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    user, turn = uuid4(), uuid4()
    for source in ("orchestrator-service", "safety-service", "safety-service"):
        await pager.handle_detection(crisis_signal(user, "CRITICAL", turn, source=source))
    assert [s.address for s in notifier.sent] == [C1.email]
    [episode] = await episodes.list_episodes(statuses=["open"])
    assert episode.correlation_ids == [turn] and sorted(episode.sources) == ["orchestrator-service", "safety-service"]


async def test_d06_new_turns_fold_and_a_higher_level_pages_again() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    user = uuid4()
    await pager.handle_detection(crisis_signal(user, "HIGH"))
    clock.advance(60); await pager.handle_detection(crisis_signal(user, "HIGH"))
    clock.advance(60); await pager.handle_detection(crisis_signal(user, "CRITICAL"))
    clock.advance(901); await pager.handle_detection(crisis_signal(user, "HIGH"))
    assert [s.subject.split("]")[0] for s in notifier.sent] == ["[Solace CRISIS HIGH", "[Solace CRISIS CRITICAL", "[Solace CRISIS HIGH"]
    assert len({s.subject[-8:] for s in notifier.sent}) == 2


async def test_d06_acknowledged_episode_sends_one_update_to_the_acknowledger() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1, C2]), notifier=notifier, clock=clock)
    user = uuid4()
    outcome = await pager.handle_detection(crisis_signal(user, "CRITICAL"))
    await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
    for _ in range(2):
        clock.advance(30); await pager.handle_detection(crisis_signal(user, "CRITICAL"))
    updates = [s for s in notifier.sent if s.subject.startswith("[Solace CRISIS UPDATE")]
    assert [u.address for u in updates] == [C1.email]
    assert updates[0].subject == f"[Solace CRISIS UPDATE CRITICAL] ref {str(outcome.alert_id)[:8]}"


async def test_redelivered_turn_is_a_duplicate_even_after_the_window() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    signal = crisis_signal(uuid4(), "CRITICAL")
    await pager.handle_detection(signal)
    clock.advance(3600)
    await pager.handle_detection(signal)
    assert len(notifier.sent) == 1 and len(await episodes.list_episodes(statuses=["open"])) == 1


async def test_crisis_review_f8_a_higher_level_reported_later_for_the_same_turn_pages_again() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    user, turn = uuid4(), uuid4()
    await pager.handle_detection(crisis_signal(user, "HIGH", turn, source="orchestrator-service"))      # local screen, /check timed out
    clock.advance(5)
    critical = crisis_signal(user, "CRITICAL", turn, source="safety-service")                        # safety's LLM layer raised it
    await pager.handle_detection(critical)
    await pager.handle_detection(critical)                                                           # redelivered: no third page
    assert [s.subject.split("]")[0] for s in notifier.sent] == ["[Solace CRISIS HIGH", "[Solace CRISIS CRITICAL"]
    [episode] = await episodes.list_episodes(statuses=["open"])
    assert episode.max_level == "CRITICAL" and episode.correlation_ids == [turn]


async def test_crisis_review_f9_a_rise_after_acknowledgement_pages_and_is_never_only_an_update() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user = uuid4()
    roster = FakeRoster(on_call=[C2], care_teams={user: care_team(user, C1)})
    pager, episodes, _ = make_pager(roster=roster, notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(user, "HIGH"))
    token = re.search(r"/crisis-alerts/ack/([A-Za-z0-9_-]{43,})", notifier.sent[0].body).group(1)
    await episodes.acknowledge_with_token(token, now=clock())                      # by link: acknowledged_by is NULL
    clock.advance(60); await pager.handle_detection(crisis_signal(user, "HIGH"))  # same level: one update
    clock.advance(300); await pager.handle_detection(crisis_signal(user, "CRITICAL"))
    pages = [s for s in notifier.sent if s.subject.startswith("[Solace CRISIS CRITICAL]")]
    assert sorted(p.address for p in pages) == sorted([C1.email, C2.email])       # primary tier plus on-call for CRITICAL
    assert len([s for s in notifier.sent if s.subject.startswith("[Solace CRISIS UPDATE")]) == 1
    [episode] = await episodes.list_episodes(statuses=["open"])                    # the rise waits for an acknowledgement again
    assert episode.max_level == "CRITICAL" and episode.page_count == 2


def _episode(**changes) -> CrisisEpisode:
    values = dict(alert_id=uuid4(), user_id=uuid4(), opened_at=START, last_event_at=START, max_level="HIGH",
                  correlation_ids=[uuid4()], sources=["orchestrator-service"], categories=["self_harm"], pages_requested=1,
                  page_count=1, last_paged_at=START, first_detected_at=START - timedelta(hours=1))
    return CrisisEpisode(**{**values, **changes})


def _decide(latest, signal, *, after: float = 60, duplicate_of=None):
    return decide_episode(latest, signal, now=START + timedelta(seconds=after), window_seconds=900, max_repages=3,
                          duplicate_of=duplicate_of)


def test_an_opened_episode_keeps_the_detection_time_of_the_event() -> None:
    signal = crisis_signal(uuid4(), "HIGH", at=START - timedelta(hours=2), categories=("self_harm",))
    action, episode = _decide(None, signal, after=0)
    assert action is EpisodeAction.OPEN
    assert (episode.first_detected_at, episode.opened_at, episode.last_event_at) == (START - timedelta(hours=2), START, START)
    assert (episode.status, episode.pages_requested, episode.page_count, episode.max_level) == ("open", 1, 0, "HIGH")
    assert (episode.correlation_ids, episode.sources, episode.categories) == (
        [signal.correlation_id], ["safety-service"], ["self_harm"])


@pytest.mark.parametrize(("after", "action"), [(900, EpisodeAction.FOLD), (901, EpisodeAction.OPEN)])
def test_d06_the_window_counts_from_the_last_event(after: int, action: EpisodeAction) -> None:
    assert _decide(_episode(), crisis_signal(uuid4(), "HIGH"), after=after)[0] is action


def test_a_decision_does_not_change_the_episode_it_was_given() -> None:
    latest = _episode()
    before = (list(latest.correlation_ids), list(latest.sources), list(latest.categories), latest.last_event_at)
    _, folded = _decide(latest, crisis_signal(latest.user_id, "HIGH"))
    assert (latest.correlation_ids, latest.sources, latest.categories, latest.last_event_at) == before
    assert folded.categories == ["self_harm", "suicidal_ideation"] and len(folded.correlation_ids) == 2


def test_a_duplicate_merges_its_source_and_leaves_the_window_alone() -> None:
    known = _episode()
    signal = crisis_signal(known.user_id, "HIGH", known.correlation_ids[0])
    action, episode = _decide(known, signal, duplicate_of=known)
    assert action is EpisodeAction.DUPLICATE and episode.last_event_at == START and episode.pages_requested == 1
    assert episode.sources == ["orchestrator-service", "safety-service"]
    assert episode.categories == ["self_harm", "suicidal_ideation"]


async def test_the_user_is_locked_before_the_episodes_are_read(monkeypatch) -> None:
    """On Postgres two first detections at the same moment would otherwise open two episodes and page twice."""
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=FakeNotifier(), clock=FixedClock())
    calls, user = [], uuid4()
    def spied(name):
        original = getattr(episodes, name)
        async def spy(tx, user_id, *args):
            calls.append((name, user_id))
            return await original(tx, user_id, *args)
        monkeypatch.setattr(episodes, name, spy)
    for name in ("lock_user", "find_by_correlation", "latest_for_user"):
        spied(name)
    await pager.handle_detection(crisis_signal(user))
    assert calls == [("lock_user", user), ("find_by_correlation", user), ("latest_for_user", user)]


def test_a_rise_after_acknowledgement_reopens_and_keeps_who_acknowledged() -> None:
    who = uuid4()
    latest = _episode(status="acknowledged", acknowledged_by=who, acknowledged_at=START, repage_count=2)
    action, episode = _decide(latest, crisis_signal(latest.user_id, "CRITICAL"))
    assert action is EpisodeAction.ESCALATE
    assert (episode.status, episode.repage_count, episode.pages_requested) == ("open", 0, 2)
    assert (episode.acknowledged_by, episode.acknowledged_at, episode.last_event_at) == (who, START, START + timedelta(seconds=60))


def test_a_rise_of_a_turn_whose_episode_is_resolved_opens_a_new_episode() -> None:
    known = _episode(status="resolved", resolved_at=START)
    signal = crisis_signal(known.user_id, "CRITICAL", known.correlation_ids[0])
    action, episode = _decide(known, signal, duplicate_of=known)
    assert action is EpisodeAction.OPEN and episode.alert_id != known.alert_id and episode.pages_requested == 1


def test_a_rise_of_a_resolved_turn_joins_the_episode_that_is_open_now() -> None:
    known = _episode(status="resolved", resolved_at=START)
    latest = _episode(user_id=known.user_id)
    signal = crisis_signal(known.user_id, "CRITICAL", known.correlation_ids[0])
    action, episode = _decide(latest, signal, duplicate_of=known)
    assert action is EpisodeAction.ESCALATE and episode.alert_id == latest.alert_id


def test_a_repeated_event_of_a_resolved_turn_pages_no_one() -> None:
    known = _episode(status="resolved", resolved_at=START)
    signal = crisis_signal(known.user_id, "HIGH", known.correlation_ids[0])
    assert _decide(known, signal, after=5000, duplicate_of=known)[0] is EpisodeAction.DUPLICATE


async def test_d06_seam_detections_every_ten_minutes_keep_paging_when_nobody_acknowledges() -> None:
    """The window slides, so without its own rule the episode goes quiet once the re-pages are used up."""
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    user, page_times = uuid4(), []
    for minute in range(0, 121, 5):
        if minute % 10 == 0:
            outcome = await pager.handle_detection(crisis_signal(user, "HIGH"))
            if outcome.action in (EpisodeAction.OPEN, EpisodeAction.ESCALATE):
                page_times.append(minute)
        for due in await episodes.due_for_repage(now=clock(), after_seconds=900, max_repages=3):   # the WS-13.10 sweep
            claimed = await episodes.claim_repage(due.alert_id, expected_repage_count=due.repage_count, now=clock())
            await episodes.mark_page_complete(due.alert_id, page_seq=claimed.pages_requested, paged_at=clock())
            page_times.append(minute)
        clock.advance(300)
    [episode] = await episodes.list_episodes(statuses=["open"])                    # still one episode, never forked
    assert len(notifier.to(C1.email)) >= 2 and episode.pages_requested == len(page_times)
    gaps = [later - earlier for earlier, later in zip(page_times, [*page_times[1:], 120], strict=True)]
    assert max(gaps) <= 25                                                         # the window plus one detection interval


def test_exhausted_repages_do_not_page_again_inside_the_window() -> None:
    latest = _episode(repage_count=3, last_paged_at=START)
    assert _decide(latest, crisis_signal(latest.user_id, "HIGH"), after=900)[0] is EpisodeAction.FOLD
    latest = _episode(repage_count=3, last_paged_at=START, last_event_at=START + timedelta(seconds=600))
    action, episode = _decide(latest, crisis_signal(latest.user_id, "HIGH"), after=901)
    assert action is EpisodeAction.ESCALATE
    assert (episode.repage_count, episode.pages_requested, episode.last_event_at) == (0, 2, START + timedelta(seconds=901))


async def test_d06_a_rise_reaches_the_known_acknowledger_and_its_link_works() -> None:
    """The acknowledger is a backup, so no tier would reach them."""
    clock, notifier, user, backup = FixedClock(), FakeNotifier(), uuid4(), clinician("clin-c3@test.invalid", backup=True)
    roster = FakeRoster(on_call=[backup], care_teams={user: care_team(user, C1)})
    pager, episodes, _ = make_pager(roster=roster, notifier=notifier, clock=clock)
    outcome = await pager.handle_detection(crisis_signal(user, "HIGH"))
    await episodes.acknowledge(outcome.alert_id, clinician_id=backup.user_id, now=clock())
    roster.care_teams[user] = care_team(user, clinician("clin-c4@test.invalid"))
    roster.on_call_clinicians = [clinician("clin-c5@test.invalid"), backup]
    clock.advance(60)
    await pager.handle_detection(crisis_signal(user, "CRITICAL"))
    pages = [s for s in notifier.sent if s.subject.startswith("[Solace CRISIS CRITICAL]")]
    assert sorted(p.address for p in pages) == ["clin-c3@test.invalid", "clin-c4@test.invalid", "clin-c5@test.invalid"]
    token = re.search(r"/crisis-alerts/ack/([A-Za-z0-9_-]{43,})", pages[0].body).group(1)
    assert (await episodes.acknowledge_with_token(token, now=clock())).outcome is AckOutcome.ACKNOWLEDGED


async def test_a_failed_update_is_tried_again_at_the_next_detection() -> None:
    clock, notifier, user = FixedClock(), FakeNotifier(), uuid4()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    outcome = await pager.handle_detection(crisis_signal(user))
    await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
    notifier.reject.add(C1.email)
    await pager.handle_detection(crisis_signal(user))
    notifier.reject.clear()
    for _ in range(2):
        clock.advance(30)
        await pager.handle_detection(crisis_signal(user))
    assert [s.subject.startswith("[Solace CRISIS UPDATE") for s in notifier.to(C1.email)] == [False, True]


async def test_d06_an_acknowledged_episode_gets_the_next_update_after_the_window() -> None:
    clock, notifier, user = FixedClock(), FakeNotifier(), uuid4()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    outcome = await pager.handle_detection(crisis_signal(user))
    await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
    for _ in range(4):                                                              # at 600, 1200, 1800 and 2400 s
        clock.advance(600)
        await pager.handle_detection(crisis_signal(user, "HIGH"))
    assert len([s for s in notifier.sent if s.subject.startswith("[Solace CRISIS UPDATE")]) == 2


# --- Updates that did not arrive ------------------------------------------------------------------------------------------

FALLBACK = "fallback-oncall@test.invalid"


async def _acknowledged(notifier: FakeNotifier, clock: FixedClock, *, by_link: bool = False):
    """An episode that C1 (care team) acknowledged ten minutes ago; C2 is on call."""
    user = uuid4()
    roster = FakeRoster(on_call=[C2], care_teams={user: care_team(user, C1)})
    pager, episodes, _ = make_pager(roster=roster, notifier=notifier, clock=clock)
    outcome = await pager.handle_detection(crisis_signal(user))
    clock.advance(60)
    if by_link:
        token = re.search(r"/crisis-alerts/ack/([A-Za-z0-9_-]{43,})", notifier.sent[0].body).group(1)
        await episodes.acknowledge_with_token(token, now=clock())
    else:
        await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
    clock.advance(600)
    notifier.sent.clear()
    notifier.attempts.clear()
    return user, roster, pager, episodes


async def _sweep(pager, clock: FixedClock, times: int = 1) -> int:
    done = 0
    for _ in range(times):
        clock.advance(15)
        done += await pager.retry_pending_pages()
    return done


async def test_an_update_the_acknowledger_does_not_get_goes_to_the_other_clinicians_and_the_fallback() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, _, pager, _ = await _acknowledged(notifier, clock)
    notifier.reject = {C1.email}
    outcome = await pager.handle_detection(crisis_signal(user))
    assert (outcome.action, outcome.clinician_deliveries, outcome.fallback_delivered) == (EpisodeAction.UPDATE, 1, True)
    assert notifier.attempts == [C1.email, C2.email, FALLBACK]
    assert all(s.subject.startswith("[Solace CRISIS UPDATE CRITICAL]") for s in notifier.sent)
    assert await _sweep(pager, clock, 40) == 0 and len(notifier.attempts) == 3     # a clinician has it: done


async def test_an_update_the_acknowledger_does_not_get_also_goes_to_the_rest_of_the_care_team() -> None:
    clock, notifier, c3 = FixedClock(), FakeNotifier(), clinician("clin-c3@test.invalid")
    user, roster, pager, _ = await _acknowledged(notifier, clock)
    roster.care_teams[user] = care_team(user, C1, c3)
    notifier.reject = {C1.email}
    outcome = await pager.handle_detection(crisis_signal(user))
    assert (outcome.action, outcome.clinician_deliveries, outcome.fallback_delivered) == (EpisodeAction.UPDATE, 2, True)
    assert notifier.attempts[0] == C1.email and sorted(notifier.attempts[1:]) == sorted([c3.email, C2.email, FALLBACK])


async def test_an_update_during_a_roster_outage_reaches_the_fallback_at_once_and_a_clinician_later() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, roster, pager, _ = await _acknowledged(notifier, clock, by_link=True)
    roster.fail_care_team = roster.fail_on_call = True
    signal = crisis_signal(user)
    outcome = await pager.handle_detection(signal)
    assert (outcome.clinician_deliveries, outcome.fallback_delivered) == (0, True)
    assert (await pager.handle_detection(signal)).action is EpisodeAction.DUPLICATE
    assert await _sweep(pager, clock, 8) == 0
    assert [s.address for s in notifier.sent] == [FALLBACK]                        # told once, not in every sweep
    roster.fail_care_team = roster.fail_on_call = False
    assert await _sweep(pager, clock, 40) == 1
    assert [s.address for s in notifier.sent] == [FALLBACK, C1.email]


async def test_an_update_whose_handler_was_cut_off_is_sent_by_the_sweep() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, _, pager, _ = await _acknowledged(notifier, clock)
    notifier.hang = {C1.email}
    signal = crisis_signal(user)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(pager.handle_detection(signal), 0.05)
    notifier.hang = set()
    assert (await pager.handle_detection(signal)).action is EpisodeAction.DUPLICATE
    assert await _sweep(pager, clock, 2) == 1 and [s.address for s in notifier.sent] == [C1.email]


async def test_an_undelivered_update_slows_down_and_is_never_given_up() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, _, pager, _ = await _acknowledged(notifier, clock)
    notifier.reject = {C1.email, C2.email, FALLBACK}
    await pager.handle_detection(crisis_signal(user))
    tries = []
    for second in range(15, 7201, 15):
        before = len(notifier.attempts)
        await _sweep(pager, clock)
        if len(notifier.attempts) > before:
            tries.append(second)
    late = [b - a for a, b in zip(tries, tries[1:], strict=False) if a >= 600]
    assert tries[:10] == list(range(15, 151, 15)) and min(late) >= 120 and max(late) < 300 and tries[-1] > 6900
    notifier.reject = {C1.email}
    assert await _sweep(pager, clock, 20) == 1
    assert sorted(s.address for s in notifier.sent) == [C2.email, FALLBACK]


async def test_an_update_is_not_sent_again_when_only_its_record_failed(monkeypatch) -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, _, pager, episodes = await _acknowledged(notifier, clock)
    original, calls = episodes.mark_update_sent, []
    async def fails_twice(*args, **kw):
        calls.append(args)
        if len(calls) < 3:
            raise ConnectionError("pool closed")
        await original(*args, **kw)
    monkeypatch.setattr(episodes, "mark_update_sent", fails_twice)
    with pytest.raises(ConnectionError):
        await pager.handle_detection(crisis_signal(user))
    await _sweep(pager, clock, 5)
    assert [s.address for s in notifier.sent] == [C1.email] and len(calls) == 3


@pytest.mark.parametrize("ending", ["resolved", "rise"])
async def test_an_owed_update_ends_with_a_resolution_or_a_new_page(ending: str) -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, _, pager, episodes = await _acknowledged(notifier, clock)
    notifier.reject = {C1.email, C2.email, FALLBACK}
    outcome = await pager.handle_detection(crisis_signal(user))
    if ending == "resolved":
        await episodes.resolve(outcome.alert_id, clinician_id=C1.user_id, crisis_at=clock(), now=clock())
    else:
        async with episodes.transaction() as tx:
            episode = await episodes.latest_for_user(tx, user)
            await episodes.save(tx, dataclasses.replace(episode, status="open", pages_requested=2, last_event_at=clock()))
    notifier.reject = set()
    await _sweep(pager, clock, 5)
    assert not [s for s in notifier.sent if s.subject.startswith("[Solace CRISIS UPDATE")]


async def test_the_sweep_skips_an_update_that_was_settled_after_it_was_listed(monkeypatch) -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, _, pager, episodes = await _acknowledged(notifier, clock)
    notifier.reject = {C1.email, C2.email, FALLBACK}
    outcome = await pager.handle_detection(crisis_signal(user))
    listed = await episodes.list_episodes(statuses=["acknowledged"])
    await episodes.resolve(outcome.alert_id, clinician_id=C1.user_id, crisis_at=clock(), now=clock())
    async def stale(**kw):
        return listed
    monkeypatch.setattr(episodes, "owed_updates", stale)
    notifier.attempts.clear()
    assert await _sweep(pager, clock) == 0 and notifier.attempts == []


async def test_an_acknowledged_episode_without_a_new_detection_gets_no_update() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, _, pager, _ = await _acknowledged(notifier, clock)
    assert await _sweep(pager, clock, 80) == 0 and notifier.attempts == []
    await pager.handle_detection(crisis_signal(user))
    clock.advance(600)
    await pager.handle_detection(crisis_signal(user))                              # inside the window of the update
    assert await _sweep(pager, clock, 80) == 0 and notifier.attempts == [C1.email]


async def test_the_fallback_gets_one_undelivered_update_per_window() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, roster, pager, _ = await _acknowledged(notifier, clock)
    roster.fail_care_team = roster.fail_on_call = True
    for _ in range(4):                                                             # at 0, 600, 1200 and 1800 s
        await pager.handle_detection(crisis_signal(user))
        await _sweep(pager, clock, 40)
    assert [s.address for s in notifier.sent] == [FALLBACK, FALLBACK]


async def test_two_detections_at_once_send_one_update() -> None:
    clock, notifier = FixedClock(), FakeNotifier()
    user, _, pager, _ = await _acknowledged(notifier, clock)
    original = notifier.deliver_one
    async def slow(*args, **kw):
        await asyncio.sleep(0.05)
        return await original(*args, **kw)
    notifier.deliver_one = slow
    outcomes = await asyncio.gather(*(pager.handle_detection(crisis_signal(user)) for _ in range(2)),
                                    pager.retry_pending_pages())
    assert [o.action for o in outcomes[:2]] == [EpisodeAction.UPDATE] * 2 and notifier.attempts == [C1.email]


async def test_a_failed_list_of_acknowledged_episodes_does_not_stop_the_pending_pages(monkeypatch) -> None:
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email})
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(uuid4()))
    async def down(**kw):
        raise ConnectionError("pool closed")
    monkeypatch.setattr(episodes, "owed_updates", down)
    notifier.reject.clear()
    assert await _sweep(pager, clock) == 1


async def _owe_updates(pager, episodes, notifier: FakeNotifier, clock: FixedClock, count: int) -> list[str]:
    """``count`` acknowledged episodes whose update C1 did not get; returns their references."""
    refs = []
    for _ in range(count):
        user = uuid4()
        notifier.reject = set()
        outcome = await pager.handle_detection(crisis_signal(user))
        await episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=clock())
        notifier.reject = {C1.email}
        clock.advance(1)
        await pager.handle_detection(crisis_signal(user))
        refs.append(str(outcome.alert_id)[:8])
    return refs


async def test_settled_episodes_never_push_an_owed_update_off_the_sweeps_list(monkeypatch) -> None:
    """The sweep reads a bounded list: newer acknowledged episodes that owe nothing must not take its places."""
    monkeypatch.setattr(crisis_paging, "_MAX_LISTED", 2)
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock, fallback="")
    [ref] = await _owe_updates(pager, episodes, notifier, clock, 1)
    notifier.reject = set()
    for _ in range(2):
        clock.advance(1)
        settled = await pager.handle_detection(crisis_signal(uuid4()))
        await episodes.acknowledge(settled.alert_id, clinician_id=C1.user_id, now=clock())
    notifier.sent.clear()
    assert await _sweep(pager, clock) == 1
    assert [s.subject for s in notifier.sent] == [f"[Solace CRISIS UPDATE CRITICAL] ref {ref}"]


async def test_a_page_nobody_has_goes_before_the_updates_that_are_owed(monkeypatch) -> None:
    monkeypatch.setattr(crisis_paging, "MAX_CONCURRENT_RETRIES", 1)
    clock, notifier = FixedClock(), FakeNotifier()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock, fallback="")
    refs = await _owe_updates(pager, episodes, notifier, clock, 3)
    clock.advance(1)
    page = await pager.handle_detection(crisis_signal(uuid4()))                    # failed last, so it was tried last
    notifier.reject = set()
    notifier.sent.clear()
    assert await _sweep(pager, clock) == 4                                         # the updates are still sent
    assert [s.subject[-8:] for s in notifier.sent] == [str(page.alert_id)[:8], *refs]


async def test_updates_on_a_slow_relay_do_not_hold_up_the_next_sweep_and_all_get_their_turn(monkeypatch) -> None:
    """A page that fails while a sweep is running waits for the next one, so the updates of a sweep are bounded."""
    monkeypatch.setattr(crisis_paging, "MAX_CONCURRENT_RETRIES", 1)
    clock, notifier, tried = FixedClock(), FakeNotifier(), []
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock, fallback="")
    refs = await _owe_updates(pager, episodes, notifier, clock, 8)
    original = notifier.deliver_one
    async def slow(channel, target, rendered, **kw):
        clock.advance(6)
        tried.append(rendered.subject[-8:])
        return await original(channel, target, rendered, **kw)
    monkeypatch.setattr(notifier, "deliver_one", slow)
    monkeypatch.setattr(crisis_paging, "time", SimpleNamespace(monotonic=lambda: clock().timestamp()))
    await _sweep(pager, clock)
    assert tried == refs[:3]                                                       # none starts after 15 s
    page = str((await pager.handle_detection(crisis_signal(uuid4()))).alert_id)[:8]
    tried.clear()
    await _sweep(pager, clock, 2)
    assert tried == [page, *refs[3:6], page, *refs[6:], refs[0]]                   # each sweep: the page, then who waited longest
