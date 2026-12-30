"""Repository contract shared by the in-memory (unit) and Postgres (real-infra) tests. MVP-150/151, MVP-082."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta
from uuid import uuid4

import pytest

from src.domain.episodes import MAX_REMEMBERED_TURNS, AckOutcome, CrisisEpisode

KEY = dict(kind="crisis_page", channel="email", template_id="crisis_alert", recipient_hash="a" * 64, recipient_role="on_call")
EVERYTHING = 100_000  # the real-infra database is shared by the session: ask for all rows, then filter on our own ids


async def open_episode(episodes, clock, *, user=None, level="CRITICAL", turn=None) -> CrisisEpisode:
    ep = CrisisEpisode(alert_id=uuid4(), user_id=user or uuid4(), opened_at=clock(), last_event_at=clock(),
                       max_level=level, correlation_ids=[turn or uuid4()], sources=["safety-service"],
                       categories=["suicidal_ideation"], pages_requested=1)
    async with episodes.transaction() as tx:
        await episodes.lock_user(tx, ep.user_id)
        await episodes.insert(tx, ep)
    return ep


async def update_sent(episodes, alert_id, at) -> bool:
    """An update that was sent for the acknowledgement that the episode has now."""
    ep = await episodes.get(alert_id)
    return await episodes.mark_update_sent(alert_id, now=at, acknowledged_at=ep.acknowledged_at,
                                           acknowledged_by=ep.acknowledged_by)


async def check_claim_is_idempotent_per_recipient_and_page(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    key = dict(KEY, alert_id=ep.alert_id, page_seq=1, subject_user_id=ep.user_id)
    first = await deliveries.claim(**key, now=clock())
    assert (await deliveries.claim(**key, now=clock())).notification_id == first.notification_id
    await deliveries.record_attempt(first, delivered=False, error_code="SMTPRecipientsRefused", duration_ms=12, now=clock())
    second = await deliveries.claim(**key, now=clock())
    assert (second.already_delivered, second.attempt_number) == (False, 2)
    await deliveries.record_attempt(second, delivered=True, error_code=None, duration_ms=30, now=clock())
    assert (await deliveries.claim(**key, now=clock())).already_delivered is True
    assert (await deliveries.claim(**dict(key, page_seq=2), now=clock())).notification_id != first.notification_id
    assert await deliveries.page_status(alert_id=ep.alert_id, page_seq=1) == {("a" * 64, "email"): "DELIVERED"}


async def check_concurrent_claims_share_one_record(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    key = dict(KEY, alert_id=ep.alert_id, page_seq=1, subject_user_id=ep.user_id)
    claims = await asyncio.gather(*(deliveries.claim(**key, now=clock()) for _ in range(5)))
    assert len({c.notification_id for c in claims}) == 1


async def check_ack_token_is_one_time(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    assert len(raw) >= 43
    first = await episodes.acknowledge_with_token(raw, now=clock())
    assert (first.outcome, first.alert_id) == (AckOutcome.ACKNOWLEDGED, ep.alert_id)
    stored = await episodes.get(ep.alert_id)
    assert (stored.status, stored.acknowledged_by, stored.acknowledged_at) == ("acknowledged", None, clock())
    assert (await episodes.acknowledge_with_token(raw, now=clock())).outcome == AckOutcome.ALREADY_ACKNOWLEDGED


async def check_expired_and_unknown_tokens_change_nothing(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    assert (await episodes.acknowledge_with_token("x" * 43, now=clock())).outcome == AckOutcome.INVALID
    clock.advance(86_401)
    assert (await episodes.acknowledge_with_token(raw, now=clock())).outcome == AckOutcome.EXPIRED
    assert (await episodes.get(ep.alert_id)).status == "open"


async def check_claim_repage_wins_once(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    results = await asyncio.gather(
        episodes.claim_repage(ep.alert_id, expected_repage_count=0, now=clock()),
        episodes.claim_repage(ep.alert_id, expected_repage_count=0, now=clock()))
    won = [r for r in results if r is not None]
    assert len(won) == 1 and (won[0].repage_count, won[0].pages_requested) == (1, 2)


async def check_ack_before_claim_blocks_the_repage(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    assert (await episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock())).outcome == AckOutcome.ACKNOWLEDGED
    assert await episodes.claim_repage(ep.alert_id, expected_repage_count=0, now=clock()) is None


async def check_due_for_repage_respects_interval_and_budget(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    await episodes.mark_page_complete(ep.alert_id, page_seq=1, paged_at=clock())
    clock.advance(899)
    assert ep.alert_id not in {e.alert_id for e in await episodes.due_for_repage(now=clock(), after_seconds=900, max_repages=3)}
    clock.advance(1)
    assert ep.alert_id in {e.alert_id for e in await episodes.due_for_repage(now=clock(), after_seconds=900, max_repages=3)}
    assert ep.alert_id not in {e.alert_id for e in await episodes.due_for_repage(now=clock(), after_seconds=900, max_repages=0)}


async def check_correlation_lookup_and_latest(episodes, deliveries, clock) -> None:
    user, old_turn = uuid4(), uuid4()
    old = await open_episode(episodes, clock, user=user, turn=old_turn)
    clock.advance(3600)
    new = await open_episode(episodes, clock, user=user)
    async with episodes.transaction() as tx:
        await episodes.lock_user(tx, user)
        assert (await episodes.find_by_correlation(tx, user, old_turn)).alert_id == old.alert_id
        assert (await episodes.latest_for_user(tx, user)).alert_id == new.alert_id


async def check_risk_windows_coalesce_per_user(episodes, deliveries, clock) -> None:
    user = uuid4()
    for level in ("ELEVATED", "ELEVATED", "HIGH"):
        await episodes.record_risk(user_id=user, level=level, categories=["hopelessness"], now=clock())
    assert user not in {w.user_id for w in await episodes.due_risk_windows(now=clock(), window_seconds=900)}
    clock.advance(900)
    [window] = [w for w in await episodes.due_risk_windows(now=clock(), window_seconds=900) if w.user_id == user]
    assert (window.assessment_count, window.max_level, window.status) == (3, "HIGH", "pending")
    await episodes.mark_risk_sent(user, now=clock())
    restarted = await episodes.record_risk(user_id=user, level="ELEVATED", categories=[], now=clock())
    assert (restarted.assessment_count, restarted.status) == (1, "pending")


async def _risk(episodes, clock, user, turn, level="ELEVATED", categories=()):
    return await episodes.record_risk(user_id=user, level=level, categories=list(categories), now=clock(), correlation_id=turn)


async def _owed_window(episodes, clock, user):
    listed = await episodes.due_risk_windows(now=clock() + timedelta(days=9), window_seconds=0, limit=EVERYTHING)
    return next((w for w in listed if w.user_id == user), None)


async def check_a_turn_counts_once_in_its_window(episodes, deliveries, clock) -> None:
    """WS-13.F8: a repeated turn adds its categories and a higher level, never an assessment."""
    user, other, turn = uuid4(), uuid4(), uuid4()
    await _risk(episodes, clock, user, turn, "LOW", ["hopelessness"])
    await _risk(episodes, clock, user, turn, "ELEVATED", ["means_access"])
    window = await _risk(episodes, clock, user, turn, "LOW")
    assert (window.assessment_count, window.max_level, window.categories) == (1, "ELEVATED", ["hopelessness", "means_access"])
    assert (await _risk(episodes, clock, user, uuid4())).assessment_count == 2
    assert (await _risk(episodes, clock, user, None)).assessment_count == 3
    assert (await _risk(episodes, clock, user, None)).assessment_count == 4      # no id is never a known one
    assert (await _risk(episodes, clock, other, turn)).assessment_count == 1    # the ids belong to one user


async def check_a_turn_of_the_sent_window_opens_no_other_one(episodes, deliveries, clock) -> None:
    user, turn = uuid4(), uuid4()
    await _risk(episodes, clock, user, turn, "ELEVATED", ["hopelessness"])
    await _risk(episodes, clock, user, uuid4(), "ELEVATED", ["means_access"])
    await episodes.mark_risk_failed_attempt(user)
    await episodes.mark_risk_sent(user, now=clock())
    sent_at = clock()
    clock.advance(5)
    same = await _risk(episodes, clock, user, turn, "LOW", ["hopelessness"])
    assert (same.status, same.sent_at, same.last_event_at) == ("sent", sent_at, sent_at)
    assert (same.assessment_count, same.attempts, same.window_started_at) == (2, 1, sent_at)
    assert await _owed_window(episodes, clock, user) is None
    more = await _risk(episodes, clock, user, turn, "LOW", ["self_harm"])
    assert (more.status, more.assessment_count, more.max_level, more.attempts, more.sent_at) == ("pending", 1, "ELEVATED", 0, None)
    assert (more.categories, more.window_started_at) == (["hopelessness", "means_access", "self_harm"], clock())
    await episodes.mark_risk_sent(user, now=clock())
    fresh = await _risk(episodes, clock, user, uuid4(), "LOW", [])
    assert (fresh.assessment_count, fresh.max_level, fresh.categories) == (1, "LOW", [])
    late = await _risk(episodes, clock, user, turn, "ELEVATED", ["hopelessness"])  # it belongs to the window before
    assert (late.assessment_count, late.max_level, late.categories) == (1, "ELEVATED", ["hopelessness"])


async def check_the_turns_of_a_user_are_remembered_up_to_a_limit(episodes, deliveries, clock) -> None:
    user, turns = uuid4(), [uuid4() for _ in range(MAX_REMEMBERED_TURNS + 1)]
    for turn in turns:
        window = await _risk(episodes, clock, user, turn)
    assert (window.turn_ids, window.assessment_count) == (turns[1:], len(turns))
    assert (await _risk(episodes, clock, user, turns[1])).assessment_count == len(turns)
    assert (await _risk(episodes, clock, user, turns[0])).assessment_count == len(turns) + 1  # forgotten: counts twice


async def check_a_summary_that_is_out_of_date_leaves_the_window_open(episodes, deliveries, clock) -> None:
    """A repeated turn changes the level or the categories and not the count."""
    for level, categories in (("ELEVATED", []), ("LOW", ["means_access"])):
        user, turn = uuid4(), uuid4()
        mailed = await _risk(episodes, clock, user, turn, "LOW")
        await _risk(episodes, clock, user, turn, level, categories)
        for window, still_owed in ((mailed, True), (await _owed_window(episodes, clock, user), False)):
            await episodes.mark_risk_sent(user, now=clock(), assessment_count=window.assessment_count,
                                          max_level=window.max_level, categories=window.categories)
            assert (await _owed_window(episodes, clock, user) is not None) is still_owed


async def check_concurrent_events_of_one_turn_count_once(episodes, deliveries, clock) -> None:
    user, turn = uuid4(), uuid4()
    await asyncio.gather(*(_risk(episodes, clock, user, turn, "ELEVATED", [c]) for c in "abcde"))
    window = await _owed_window(episodes, clock, user)
    assert (window.assessment_count, window.categories, window.turn_ids) == (1, ["a", "b", "c", "d", "e"], [turn])


# Beyond the brief: the W1 readiness corrections and the WS-13.3 hand-offs, on both stores.
async def acknowledged(episodes, clock, ep: CrisisEpisode) -> str:
    """Acknowledge ``ep`` by link and return the used token."""
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    assert (await episodes.acknowledge_with_token(raw, now=clock())).outcome == AckOutcome.ACKNOWLEDGED
    return raw


async def raise_level(episodes, clock, ep: CrisisEpisode, **changes) -> None:
    """What the pager does for a rise: a higher level, a new page, status open and a fresh re-page budget."""
    async with episodes.transaction() as tx:
        await episodes.lock_user(tx, ep.user_id)
        found = await episodes.latest_for_user(tx, ep.user_id)
        found = replace(found, max_level="CRITICAL", pages_requested=found.pages_requested + 1, status="open",
                        repage_count=0, last_event_at=clock())
        await episodes.save(tx, replace(found, **changes))


async def _ack_during_transaction(episodes, clock, ep: CrisisEpisode, find) -> None:
    async with episodes.transaction() as tx:
        await episodes.lock_user(tx, ep.user_id)
        found = await find(tx)
        ack = asyncio.create_task(episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock()))
        await asyncio.sleep(0.2)
        assert not ack.done()  # the row is held until the decision commits
        await episodes.save(tx, replace(found, sources=[*found.sources, "orchestrator-service"]))
    assert (await asyncio.wait_for(ack, 10)).outcome == AckOutcome.ACKNOWLEDGED
    stored = await episodes.get(ep.alert_id)
    assert (stored.status, stored.sources) == ("acknowledged", ["safety-service", "orchestrator-service"])


async def check_an_acknowledgement_between_find_and_save_survives(episodes, deliveries, clock) -> None:
    turn = uuid4()
    ep = await open_episode(episodes, clock, turn=turn)
    await _ack_during_transaction(episodes, clock, ep, lambda tx: episodes.find_by_correlation(tx, ep.user_id, turn))
    ep = await open_episode(episodes, clock)
    await _ack_during_transaction(episodes, clock, ep, lambda tx: episodes.latest_for_user(tx, ep.user_id))


async def check_save_writes_only_the_decision(episodes, deliveries, clock) -> None:
    detected, turn = clock() - timedelta(hours=3), uuid4()
    ep = replace(await open_episode(episodes, clock), alert_id=uuid4(), first_detected_at=detected)
    async with episodes.transaction() as tx:
        await episodes.insert(tx, ep)
    clock.advance(60)
    await episodes.mark_page_complete(ep.alert_id, page_seq=1, paged_at=clock())
    await episodes.claim_repage(ep.alert_id, expected_repage_count=0, now=clock())
    clinician, acked_at = uuid4(), clock()
    await episodes.acknowledge(ep.alert_id, clinician_id=clinician, now=acked_at)
    await update_sent(episodes, ep.alert_id, acked_at)
    clock.advance(60)
    stale = replace(ep, first_detected_at=clock(), opened_at=clock(), last_event_at=clock(), pages_requested=2,
                    correlation_ids=[*ep.correlation_ids, turn], sources=["safety-service", "orchestrator-service"],
                    categories=["suicidal_ideation", "means_access"])
    async with episodes.transaction() as tx:
        await episodes.save(tx, stale)  # read before all of the above
    stored = await episodes.get(ep.alert_id)
    assert stored == replace(stale, first_detected_at=detected, opened_at=ep.opened_at, status="acknowledged",
                             page_count=1, repage_count=1, last_paged_at=acked_at, acknowledged_by=clinician,
                             acknowledged_at=acked_at, last_update_sent_at=acked_at)
    with pytest.raises(LookupError):
        async with episodes.transaction() as tx:
            await episodes.save(tx, replace(ep, alert_id=uuid4()))


async def check_a_rise_reopens_an_acknowledged_episode(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock, level="HIGH")
    await episodes.claim_repage(ep.alert_id, expected_repage_count=0, now=clock())
    clinician, acked_at = uuid4(), clock()
    await episodes.acknowledge(ep.alert_id, clinician_id=clinician, now=acked_at)
    clock.advance(300)
    await raise_level(episodes, clock, ep)
    stored = await episodes.get(ep.alert_id)
    assert (stored.status, stored.max_level, stored.pages_requested, stored.repage_count) == ("open", "CRITICAL", 3, 0)
    assert (stored.acknowledged_by, stored.acknowledged_at) == (clinician, acked_at)  # history is kept
    clock.advance(900)
    assert ep.alert_id in {e.alert_id for e in await episodes.due_for_repage(now=clock(), after_seconds=900, max_repages=3)}
    assert (await episodes.claim_repage(ep.alert_id, expected_repage_count=0, now=clock())).repage_count == 1
    second = uuid4()
    assert (await episodes.acknowledge(ep.alert_id, clinician_id=second, now=clock())).outcome == AckOutcome.ACKNOWLEDGED
    stored = await episodes.get(ep.alert_id)
    assert (stored.status, stored.acknowledged_by, stored.acknowledged_at) == ("acknowledged", second, clock())


async def _due(episodes, clock, ep: CrisisEpisode) -> bool:
    return ep.alert_id in {e.alert_id for e in await episodes.due_for_repage(now=clock(), after_seconds=900, max_repages=3)}


async def check_a_requested_page_restarts_the_repage_clock(episodes, deliveries, clock) -> None:
    acked, exhausted, undelivered = [await open_episode(episodes, clock, level="HIGH") for _ in range(3)]
    for ep in (acked, exhausted):
        await episodes.mark_page_complete(ep.alert_id, page_seq=1, paged_at=clock())
    await episodes.acknowledge(acked.alert_id, clinician_id=uuid4(), now=clock())
    for count in range(3):
        await episodes.claim_repage(exhausted.alert_id, expected_repage_count=count, now=clock())
    clock.advance(1200)
    for ep in (acked, exhausted, undelivered):
        await raise_level(episodes, clock, ep)
        stored = await episodes.get(ep.alert_id)
        assert (stored.status, stored.repage_count, stored.last_paged_at) == ("open", 0, clock())
        assert not await _due(episodes, clock, ep)  # the new page is still on its way
    requested = clock()
    clock.advance(899)
    assert not any([await _due(episodes, clock, ep) for ep in (acked, exhausted, undelivered)])
    clock.advance(1)
    assert all([await _due(episodes, clock, ep) for ep in (acked, exhausted, undelivered)])
    await episodes.claim_repage(acked.alert_id, expected_repage_count=0, now=clock())
    await raise_level(episodes, clock, acked, last_event_at=requested)  # an older request never moves the clock back
    assert (await episodes.get(acked.alert_id)).last_paged_at == clock()


async def check_a_used_link_cannot_acknowledge_a_later_rise(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock, level="HIGH")
    used = await acknowledged(episodes, clock, ep)
    await raise_level(episodes, clock, ep)
    assert (await episodes.acknowledge_with_token(used, now=clock())).outcome == AckOutcome.EXPIRED
    assert await episodes.peek_ack_token(used, now=clock()) is None
    assert (await episodes.get(ep.alert_id)).status == "open"
    await acknowledged(episodes, clock, ep)  # the link of the new page still works
    assert (await episodes.get(ep.alert_id)).status == "acknowledged"


async def check_a_confirmation_of_a_lower_level_acknowledges_nothing(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock, level="HIGH")
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    await raise_level(episodes, clock, ep)
    before = await episodes.get(ep.alert_id)
    refused = await episodes.acknowledge_with_token(raw, now=clock(), shown_level="HIGH")
    assert (refused.outcome, await episodes.get(ep.alert_id)) == (AckOutcome.EXPIRED, before)
    assert await episodes.peek_ack_token(raw, now=clock()) == before  # the link is not used up
    done = await episodes.acknowledge_with_token(raw, now=clock(), shown_level="CRITICAL")
    assert done.outcome == AckOutcome.ACKNOWLEDGED
    late = await episodes.acknowledge_with_token(raw, now=clock(), shown_level="HIGH")  # nothing is left to refuse
    assert late.outcome == AckOutcome.ALREADY_ACKNOWLEDGED


async def check_a_resolved_episode_stays_resolved(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock, level="HIGH")
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    first, resolved_at = uuid4(), clock()
    done = await episodes.resolve(ep.alert_id, clinician_id=first, now=resolved_at)
    assert (done.outcome, done.alert_id, done.at) == (AckOutcome.RESOLVED, ep.alert_id, resolved_at)
    clock.advance(60)
    for result in (await episodes.resolve(ep.alert_id, clinician_id=uuid4(), now=clock()),
                   await episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock()),
                   await episodes.acknowledge_with_token(raw, now=clock())):
        assert (result.outcome, result.at) == (AckOutcome.ALREADY_RESOLVED, resolved_at)
    await raise_level(episodes, clock, ep)
    stored = await episodes.get(ep.alert_id)
    assert (stored.status, stored.resolved_by, stored.resolved_at) == ("resolved", first, resolved_at)
    assert await episodes.claim_repage(ep.alert_id, expected_repage_count=0, now=clock()) is None


async def check_the_first_acknowledger_is_kept_and_unknown_alerts_are_reported(episodes, deliveries, clock) -> None:
    ep, first, acked_at = await open_episode(episodes, clock), uuid4(), clock()
    done = await episodes.acknowledge(ep.alert_id, clinician_id=first, now=acked_at)
    assert (done.outcome, done.alert_id, done.at) == (AckOutcome.ACKNOWLEDGED, ep.alert_id, acked_at)
    clock.advance(60)
    again = await episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock())
    assert (again.outcome, again.at) == (AckOutcome.ALREADY_ACKNOWLEDGED, acked_at)
    assert (await episodes.get(ep.alert_id)).acknowledged_by == first
    assert (await episodes.acknowledge(uuid4(), clinician_id=first, now=clock())).outcome == AckOutcome.NOT_FOUND
    assert (await episodes.resolve(uuid4(), clinician_id=first, now=clock())).outcome == AckOutcome.NOT_FOUND
    assert await episodes.get(uuid4()) is None


async def check_peek_reads_the_episode_and_changes_nothing(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    before = await episodes.get(ep.alert_id)
    for _ in range(2):
        assert await episodes.peek_ack_token(raw, now=clock()) == before
    assert await episodes.get(ep.alert_id) == before
    assert await episodes.peek_ack_token("x" * 43, now=clock()) is None
    assert (await episodes.acknowledge_with_token(raw, now=clock())).outcome == AckOutcome.ACKNOWLEDGED  # not used up
    assert (await episodes.peek_ack_token(raw, now=clock())).status == "acknowledged"
    clock.advance(86_401)
    assert await episodes.peek_ack_token(raw, now=clock()) is None


async def check_an_expired_link_is_refused_from_its_last_second(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=60)
    clock.advance(60)
    assert await episodes.peek_ack_token(raw, now=clock()) is None
    assert (await episodes.acknowledge_with_token(raw, now=clock())).outcome == AckOutcome.EXPIRED


async def check_pending_pages_are_listed_oldest_first(episodes, deliveries, clock) -> None:
    waiting = await open_episode(episodes, clock)
    clock.advance(60)
    acked = await open_episode(episodes, clock)
    await acknowledged(episodes, clock, acked)
    clock.advance(60)
    delivered, closed = await open_episode(episodes, clock), await open_episode(episodes, clock)
    await episodes.mark_page_complete(delivered.alert_id, page_seq=1, paged_at=clock())
    await episodes.resolve(closed.alert_id, clinician_id=uuid4(), now=clock())
    mine = {e.alert_id for e in (waiting, acked, delivered, closed)}
    pending = [e for e in await episodes.pending_pages(limit=EVERYTHING) if e.alert_id in mine]
    assert [e.alert_id for e in pending] == [waiting.alert_id, acked.alert_id]
    assert len(await episodes.pending_pages(limit=1)) == 1
    await episodes.claim_repage(delivered.alert_id, expected_repage_count=0, now=clock())
    assert delivered.alert_id in {e.alert_id for e in await episodes.pending_pages(limit=EVERYTHING)}


async def check_a_late_first_page_does_not_undo_a_newer_one(episodes, deliveries, clock) -> None:
    ep, early = await open_episode(episodes, clock), clock()
    clock.advance(30)
    await episodes.mark_page_complete(ep.alert_id, page_seq=2, paged_at=clock())
    await episodes.mark_page_complete(ep.alert_id, page_seq=1, paged_at=early)
    stored = await episodes.get(ep.alert_id)
    assert (stored.page_count, stored.last_paged_at) == (2, clock())


async def check_listing_is_newest_first_and_open_episodes_are_counted(episodes, deliveries, clock) -> None:
    before = await episodes.count_open()
    old = await open_episode(episodes, clock)
    clock.advance(1)
    new, acked = await open_episode(episodes, clock), await open_episode(episodes, clock)
    await acknowledged(episodes, clock, acked)
    assert await episodes.count_open() == before + 2
    mine = {old.alert_id, new.alert_id, acked.alert_id}
    listed = [e for e in await episodes.list_episodes(statuses=["open"], limit=EVERYTHING) if e.alert_id in mine]
    assert [e.alert_id for e in listed] == [new.alert_id, old.alert_id]
    both = await episodes.list_episodes(statuses=["open", "acknowledged"], limit=EVERYTHING)
    assert mine <= {e.alert_id for e in both}
    assert len(await episodes.list_episodes(statuses=["open"], limit=1)) == 1


async def check_a_reused_turn_id_finds_the_latest_episode_of_that_user_only(episodes, deliveries, clock) -> None:
    user, turn = uuid4(), uuid4()
    await open_episode(episodes, clock, user=user, turn=turn)
    clock.advance(60)
    latest = await open_episode(episodes, clock, user=user, turn=turn)
    clock.advance(60)
    await open_episode(episodes, clock, turn=turn)  # another user
    async with episodes.transaction() as tx:
        assert (await episodes.find_by_correlation(tx, user, turn)).alert_id == latest.alert_id
        assert await episodes.find_by_correlation(tx, uuid4(), turn) is None
        assert await episodes.latest_for_user(tx, uuid4()) is None


async def check_a_failed_transaction_stores_nothing(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    fresh = replace(ep, alert_id=uuid4())
    with pytest.raises(ConnectionError):
        async with episodes.transaction() as tx:
            await episodes.insert(tx, fresh)
            await episodes.save(tx, replace(ep, sources=["orchestrator-service"]))
            raise ConnectionError("synthetic")
    assert await episodes.get(fresh.alert_id) is None and await episodes.get(ep.alert_id) == ep


async def check_returned_episodes_are_copies(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    for held in (ep, await episodes.get(ep.alert_id)):
        held.status = "resolved"
        held.sources.append("changed")
    stored = await episodes.get(ep.alert_id)
    assert (stored.status, stored.sources) == ("open", ["safety-service"])


async def check_levels_below_high_are_never_an_episode(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    for bad in (replace(ep, alert_id=uuid4(), max_level="ELEVATED"), replace(ep, alert_id=uuid4(), status="closed")):
        with pytest.raises(ValueError):
            async with episodes.transaction() as tx:
                await episodes.insert(tx, bad)
        assert await episodes.get(bad.alert_id) is None


async def check_a_late_failure_never_reopens_a_delivered_page(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    key = dict(KEY, alert_id=ep.alert_id, page_seq=1, subject_user_id=ep.user_id)
    slow, fast = await deliveries.claim(**key, now=clock()), await deliveries.claim(**key, now=clock())
    await deliveries.record_attempt(fast, delivered=True, error_code=None, duration_ms=5, now=clock())
    await deliveries.record_attempt(slow, delivered=False, error_code="TimeoutError", duration_ms=8000, now=clock())
    again = await deliveries.claim(**key, now=clock())
    assert (again.already_delivered, again.attempt_number) == (True, 3)
    assert await deliveries.page_status(alert_id=ep.alert_id, page_seq=1) == {("a" * 64, "email"): "DELIVERED"}


async def check_every_recipient_channel_and_alert_has_its_own_record(episodes, deliveries, clock) -> None:
    ep, other = await open_episode(episodes, clock), await open_episode(episodes, clock)
    a, b = "a" * 64, "b" * 64
    key = dict(KEY, alert_id=ep.alert_id, page_seq=1, subject_user_id=ep.user_id)
    first = await deliveries.claim(**key, now=clock())
    await deliveries.record_attempt(first, delivered=True, error_code=None, duration_ms=5, now=clock())
    keys = {"recipient": dict(key, recipient_hash=b), "channel": dict(key, channel="sms"),
            "alert": dict(key, alert_id=other.alert_id, subject_user_id=other.user_id)}
    claims = {name: await deliveries.claim(**changed, now=clock()) for name, changed in keys.items()}
    for name, claim in claims.items():  # the first delivery must not count for any of them
        assert (claim.already_delivered, claim.attempt_number) == (False, 1), name
    assert len({first.notification_id, *(c.notification_id for c in claims.values())}) == 4
    await deliveries.record_attempt(claims["recipient"], delivered=False, error_code="TimeoutError", duration_ms=9, now=clock())
    again = await deliveries.claim(**keys["recipient"], now=clock())
    assert (again.notification_id, again.already_delivered, again.attempt_number) == (claims["recipient"].notification_id, False, 2)
    for name in ("channel", "alert"):
        again = await deliveries.claim(**keys[name], now=clock())
        assert (again.notification_id, again.already_delivered, again.attempt_number) == (claims[name].notification_id, False, 1), name
    assert await deliveries.page_status(alert_id=ep.alert_id, page_seq=1) == {
        (a, "email"): "DELIVERED", (b, "email"): "FAILED", (a, "sms"): "PENDING"}
    assert await deliveries.page_status(alert_id=other.alert_id, page_seq=1) == {(a, "email"): "PENDING"}
    assert await deliveries.page_status(alert_id=ep.alert_id, page_seq=2) == {}


async def check_a_page_without_its_full_key_is_refused(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    key = dict(KEY, alert_id=ep.alert_id, page_seq=1, subject_user_id=ep.user_id)
    for bad in ({"alert_id": None}, {"page_seq": None}, {"recipient_hash": None}, {"recipient_hash": "a" * 63},
                {"recipient_hash": "clin-a@test.invalid"}):
        with pytest.raises(ValueError):
            await deliveries.claim(**dict(key, **bad), now=clock())
    assert await deliveries.page_status(alert_id=ep.alert_id, page_seq=1) == {}
    with pytest.raises(ValueError):
        await episodes.issue_ack_token(ep.alert_id, recipient_hash="clin-a@test.invalid", now=clock(), ttl_seconds=60)


async def check_updates_and_digests_are_never_taken_for_duplicates(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock)
    update = dict(KEY, kind="crisis_update", template_id="crisis_update", alert_id=ep.alert_id, subject_user_id=ep.user_id)
    digest = dict(KEY, kind="risk_digest", template_id="risk_alert", subject_user_id=ep.user_id)
    for key in (update, digest):
        first = await deliveries.claim(**key, now=clock())
        await deliveries.record_attempt(first, delivered=True, error_code=None, duration_ms=5, now=clock())
        second = await deliveries.claim(**key, now=clock())
        assert second.notification_id != first.notification_id and not second.already_delivered


async def check_a_failed_risk_digest_stays_owed_and_keeps_what_it_holds(episodes, deliveries, clock) -> None:
    """WS-13.F7: no number of failures ends a window, and an assessment after them joins it."""
    user, started = uuid4(), clock()
    async def due() -> list:
        listed = await episodes.due_risk_windows(now=clock(), window_seconds=0, limit=EVERYTHING)
        return [w for w in listed if w.user_id == user]
    await episodes.record_risk(user_id=user, level="HIGH", categories=["means_access"], now=started)
    first = await episodes.mark_risk_failed_attempt(user)
    assert (first.attempts, first.status) == (1, "pending")
    lower = await episodes.record_risk(user_id=user, level="ELEVATED", categories=["hopelessness", "means_access"], now=clock())
    assert (lower.max_level, lower.categories, lower.attempts) == ("HIGH", ["hopelessness", "means_access"], 1)
    for _ in range(20):
        last = await episodes.mark_risk_failed_attempt(user)
    assert (last.attempts, last.status) == (21, "pending") and await due() == [last]
    clock.advance(5)
    joined = await episodes.record_risk(user_id=user, level="ELEVATED", categories=[], now=clock())
    assert (joined.max_level, joined.categories, joined.attempts, joined.status) == ("HIGH", ["hopelessness", "means_access"], 21, "pending")
    assert (joined.assessment_count, joined.window_started_at, joined.sent_at) == (3, started, None)
    await episodes.mark_risk_sent(user, now=clock(), assessment_count=3)
    assert await due() == []
    clock.advance(5)
    fresh = await episodes.record_risk(user_id=user, level="ELEVATED", categories=[], now=clock())
    assert (fresh.max_level, fresh.categories, fresh.attempts, fresh.status) == ("ELEVATED", [], 0, "pending")
    assert (fresh.assessment_count, fresh.window_started_at, fresh.sent_at) == (1, clock(), None)
    with pytest.raises(LookupError):
        await episodes.mark_risk_failed_attempt(uuid4())
    with pytest.raises(ValueError):
        await episodes.record_risk(user_id=user, level="WORRYING", categories=[], now=clock())


async def check_a_risk_recorded_while_the_digest_is_sent_is_kept(episodes, deliveries, clock) -> None:
    user = uuid4()
    sent = await episodes.record_risk(user_id=user, level="ELEVATED", categories=[], now=clock())
    await episodes.record_risk(user_id=user, level="ELEVATED", categories=["means_access"], now=clock())
    await episodes.mark_risk_sent(user, now=clock(), assessment_count=sent.assessment_count)
    [window] = [w for w in await episodes.due_risk_windows(now=clock(), window_seconds=0, limit=EVERYTHING) if w.user_id == user]
    await episodes.mark_risk_sent(user, now=clock(), assessment_count=window.assessment_count)
    assert user not in {w.user_id for w in await episodes.due_risk_windows(now=clock(), window_seconds=0, limit=EVERYTHING)}


async def check_concurrent_risks_are_all_counted(episodes, deliveries, clock) -> None:
    user = uuid4()
    await asyncio.gather(*(episodes.record_risk(user_id=user, level="ELEVATED", categories=[c], now=clock()) for c in "abcde"))
    [window] = [w for w in await episodes.due_risk_windows(now=clock(), window_seconds=0, limit=EVERYTHING) if w.user_id == user]
    assert (window.assessment_count, window.categories) == (5, ["a", "b", "c", "d", "e"])


async def check_owed_updates_are_listed_until_one_is_sent(episodes, deliveries, clock) -> None:
    """Acknowledged, a detection after the acknowledgement, and no update in the window before that detection."""
    window = 900
    async def detected(ep: CrisisEpisode, at) -> None:
        async with episodes.transaction() as tx:
            await episodes.save(tx, replace(await episodes.latest_for_user(tx, ep.user_id), last_event_at=at))
    async def owed() -> list:
        listed = await episodes.owed_updates(window_seconds=window, limit=EVERYTHING)
        return [e.alert_id for e in listed if e.alert_id in mine]
    late, early, quiet, still_open, resolved = [await open_episode(episodes, clock) for _ in range(5)]
    mine = {e.alert_id for e in (late, early, quiet, still_open, resolved)}
    for episode in (late, early, quiet, resolved):
        await acknowledged(episodes, clock, episode)
    assert await owed() == []                                                     # no detection since the acknowledgement
    await episodes.resolve(resolved.alert_id, clinician_id=uuid4(), now=clock())
    for episode in (early, late, resolved, still_open):
        clock.advance(10)
        await detected(episode, clock())
    assert await owed() == [early.alert_id, late.alert_id]                         # the longest waiting first
    assert len(await episodes.owed_updates(window_seconds=window, limit=1)) == 1
    sent_at = clock()
    await update_sent(episodes, early.alert_id, sent_at)
    assert await owed() == [late.alert_id]
    clock.advance(window)
    await detected(early, sent_at + timedelta(seconds=window))
    assert await owed() == [late.alert_id]                                         # the update still covers its window
    await detected(early, sent_at + timedelta(seconds=window + 1))
    assert set(await owed()) == {early.alert_id, late.alert_id}


async def check_a_subject_is_erased_from_the_delivery_records(episodes, deliveries, clock) -> None:
    """MVP-029 (D-24): the records about one user go, with their attempts, and those about another user stay."""
    mine, theirs = await open_episode(episodes, clock), await open_episode(episodes, clock)
    page = dict(KEY, alert_id=mine.alert_id, page_seq=1, subject_user_id=mine.user_id)
    others = dict(KEY, alert_id=theirs.alert_id, page_seq=1, subject_user_id=theirs.user_id)
    mail = dict(kind="api_email", channel="email", template_id="email_verification", subject_user_id=mine.user_id)
    in_flight = await deliveries.claim(**page, now=clock())
    await deliveries.record_attempt(in_flight, delivered=False, error_code="TimeoutError", duration_ms=5, now=clock())
    await deliveries.claim(**mail, now=clock())
    kept = await deliveries.claim(**others, now=clock())
    assert await deliveries.erase_subject(mine.user_id) == 2
    assert await deliveries.page_status(alert_id=mine.alert_id, page_seq=1) == {}
    assert (await deliveries.claim(**others, now=clock())).notification_id == kept.notification_id
    with pytest.raises(LookupError):  # a mail in hand cannot bring its record back
        await deliveries.record_attempt(in_flight, delivered=True, error_code=None, duration_ms=5, now=clock())
    assert await deliveries.erase_subject(mine.user_id) == 0


async def check_a_risk_window_is_deleted_for_one_user(episodes, deliveries, clock) -> None:
    user, other = uuid4(), uuid4()
    for someone in (user, other):
        await episodes.record_risk(user_id=someone, level="ELEVATED", categories=[], now=clock())
    assert [await episodes.delete_risk_window(user), await episodes.delete_risk_window(user)] == [1, 0]
    due = {w.user_id for w in await episodes.due_risk_windows(now=clock(), window_seconds=0, limit=EVERYTHING)}
    assert user not in due and other in due


async def check_a_risk_window_is_found_until_it_is_deleted_or_replaced(episodes, deliveries, clock) -> None:
    """The digest asks this before each mail, because its list can be minutes old (D-24)."""
    user = uuid4()
    window = await episodes.record_risk(user_id=user, level="ELEVATED", categories=[], now=clock())
    async def there() -> bool:
        return await episodes.has_risk_window(user, started_at=window.window_started_at)
    assert await there() is True
    assert await episodes.has_risk_window(uuid4(), started_at=window.window_started_at) is False
    clock.advance(1)
    await episodes.record_risk(user_id=user, level="HIGH", categories=[], now=clock())
    assert await there() is True                                                   # one more assessment in the same window
    await episodes.delete_risk_window(user)
    assert await there() is False
    await episodes.record_risk(user_id=user, level="ELEVATED", categories=[], now=clock())
    assert await there() is False                                                  # a late assessment opened another one


async def check_pseudonymized_episodes_change_only_their_user(episodes, deliveries, clock) -> None:
    user, pseudonym = uuid4(), uuid4()
    first = await open_episode(episodes, clock, user=user, level="HIGH")
    clock.advance(3600)
    second, theirs = await open_episode(episodes, clock, user=user), await open_episode(episodes, clock)
    await acknowledged(episodes, clock, first)
    before = [await episodes.get(ep.alert_id) for ep in (first, second, theirs)]
    clock.advance(60)
    assert await episodes.pseudonymize_user(user, pseudonym=pseudonym, now=clock()) == 2
    after = [await episodes.get(ep.alert_id) for ep in (first, second, theirs)]
    assert after == [replace(before[0], user_id=pseudonym), replace(before[1], user_id=pseudonym), before[2]]
    async with episodes.transaction() as tx:
        assert await episodes.latest_for_user(tx, user) is None
        assert (await episodes.latest_for_user(tx, pseudonym)).alert_id == second.alert_id
    assert await episodes.pseudonymize_user(user, pseudonym=pseudonym, now=clock()) == 0


async def check_only_the_links_that_can_still_be_needed_survive_a_pseudonym(episodes, deliveries, clock) -> None:
    """The clinician who was just paged keeps the button. A used link stays as the trace of the acknowledgement."""
    user = uuid4()
    still_open, taken, closed = [await open_episode(episodes, clock, user=user) for _ in range(3)]
    async def link(ep: CrisisEpisode, ttl_seconds: int = 86_400) -> str:
        return await episodes.issue_ack_token(ep.alert_id, recipient_hash="b" * 64, now=clock(), ttl_seconds=ttl_seconds)
    async def answer(raw: str) -> AckOutcome:
        return (await episodes.acknowledge_with_token(raw, now=clock())).outcome
    needed, expired, unused = await link(still_open), await link(still_open, ttl_seconds=60), await link(taken)
    of_closed, foreign = await link(closed), await link(await open_episode(episodes, clock), ttl_seconds=60)
    used = await acknowledged(episodes, clock, taken)
    await episodes.resolve(closed.alert_id, clinician_id=uuid4(), now=clock())
    clock.advance(60)
    await episodes.pseudonymize_user(user, pseudonym=uuid4(), now=clock())
    assert [await answer(raw) for raw in (expired, unused, of_closed)] == [AckOutcome.INVALID] * 3
    assert await answer(foreign) == AckOutcome.EXPIRED                             # another user's link is not touched
    assert (await answer(used), await answer(needed)) == (AckOutcome.ALREADY_ACKNOWLEDGED, AckOutcome.ACKNOWLEDGED)


async def check_a_pseudonym_waits_for_the_decision_in_hand(episodes, deliveries, clock) -> None:
    """An episode that is being opened while its user is erased is found too."""
    user, pseudonym = uuid4(), uuid4()
    ep = CrisisEpisode(alert_id=uuid4(), user_id=user, opened_at=clock(), last_event_at=clock(), max_level="HIGH")
    async with episodes.transaction() as tx:
        await episodes.lock_user(tx, user)
        erasure = asyncio.create_task(episodes.pseudonymize_user(user, pseudonym=pseudonym, now=clock()))
        await asyncio.sleep(0.2)
        assert not erasure.done()
        await episodes.insert(tx, ep)
    assert await erasure == 1 and (await episodes.get(ep.alert_id)).user_id == pseudonym


async def check_two_erasures_at_once_count_every_row_once(episodes, deliveries, clock) -> None:
    ep, pseudonym = await open_episode(episodes, clock), uuid4()
    await deliveries.claim(**dict(KEY, alert_id=ep.alert_id, page_seq=1, subject_user_id=ep.user_id), now=clock())
    await episodes.record_risk(user_id=ep.user_id, level="ELEVATED", categories=[], now=clock())
    for erase in (lambda: deliveries.erase_subject(ep.user_id), lambda: episodes.delete_risk_window(ep.user_id),
                  lambda: episodes.pseudonymize_user(ep.user_id, pseudonym=pseudonym, now=clock())):
        assert sorted(await asyncio.gather(erase(), erase())) == [0, 1]


async def check_an_acknowledgement_by_id_at_another_level_acknowledges_nothing(episodes, deliveries, clock) -> None:
    ep, clinician = await open_episode(episodes, clock, level="HIGH"), uuid4()
    unrisen = await episodes.get(ep.alert_id)
    higher = await episodes.acknowledge(ep.alert_id, clinician_id=clinician, now=clock(), shown_level="CRITICAL")
    assert (higher.outcome, await episodes.get(ep.alert_id)) == (AckOutcome.EXPIRED, unrisen)
    # What was refused, as it was under the lock: the caller needs no second read.
    assert (higher.alert_id, higher.user_id, higher.max_level) == (ep.alert_id, ep.user_id, "HIGH")
    await raise_level(episodes, clock, ep)
    before = await episodes.get(ep.alert_id)
    refused = await episodes.acknowledge(ep.alert_id, clinician_id=clinician, now=clock(), shown_level="HIGH")
    assert (refused.outcome, await episodes.get(ep.alert_id)) == (AckOutcome.EXPIRED, before)
    assert (refused.alert_id, refused.user_id, refused.max_level) == (ep.alert_id, ep.user_id, "CRITICAL")
    done = await episodes.acknowledge(ep.alert_id, clinician_id=clinician, now=clock(), shown_level="CRITICAL")
    assert done.outcome == AckOutcome.ACKNOWLEDGED
    late = await episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="HIGH")
    assert late.outcome == AckOutcome.ALREADY_ACKNOWLEDGED  # nothing is left to refuse


async def check_who_signs_in_after_a_link_is_recorded_once(episodes, deliveries, clock) -> None:
    """WS-13.F7: the link knows nobody. Only the name is added: no new time, page, level or status."""
    ep, first = await open_episode(episodes, clock), uuid4()
    await acknowledged(episodes, clock, ep)
    before, acked_at = await episodes.get(ep.alert_id), clock()
    clock.advance(60)
    done = await episodes.acknowledge(ep.alert_id, clinician_id=first, now=clock(), shown_level="CRITICAL")
    assert (done.outcome, done.alert_id, done.at) == (AckOutcome.ACKNOWLEDGED, ep.alert_id, acked_at)
    named = await episodes.get(ep.alert_id)
    assert named == replace(before, acknowledged_by=first)
    for clinician in (first, uuid4()):
        again = await episodes.acknowledge(ep.alert_id, clinician_id=clinician, now=clock())
        assert (again.outcome, again.at) == (AckOutcome.ALREADY_ACKNOWLEDGED, acked_at)
    assert await episodes.get(ep.alert_id) == named


async def check_two_who_sign_in_after_a_link_at_once_leave_one_name(episodes, deliveries, clock) -> None:
    ep, both = await open_episode(episodes, clock), [uuid4(), uuid4()]
    await acknowledged(episodes, clock, ep)
    results = await asyncio.gather(*(episodes.acknowledge(ep.alert_id, clinician_id=c, now=clock()) for c in both))
    outcomes = [r.outcome for r in results]
    assert sorted(outcomes) == [AckOutcome.ACKNOWLEDGED, AckOutcome.ALREADY_ACKNOWLEDGED]
    assert (await episodes.get(ep.alert_id)).acknowledged_by == both[outcomes.index(AckOutcome.ACKNOWLEDGED)]


async def check_who_signs_in_after_a_link_must_have_seen_the_level(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock, level="HIGH")
    await raise_level(episodes, clock, ep)
    await acknowledged(episodes, clock, ep)
    before = await episodes.get(ep.alert_id)
    refused = await episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="HIGH")
    assert (refused.outcome, await episodes.get(ep.alert_id)) == (AckOutcome.EXPIRED, before)
    await episodes.resolve(ep.alert_id, clinician_id=uuid4(), now=clock())
    late = await episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="CRITICAL")
    assert late.outcome == AckOutcome.ALREADY_RESOLVED and (await episodes.get(ep.alert_id)).acknowledged_by is None


async def check_an_admin_who_acknowledges_leaves_the_place_for_a_clinician(episodes, deliveries, clock) -> None:
    """WS-13.F9: only a clinician can open the record, so only a clinician takes the place that opens it."""
    ep, first = await open_episode(episodes, clock), uuid4()
    acked_at = clock()
    done = await episodes.acknowledge(ep.alert_id, clinician_id=None, now=acked_at, shown_level="CRITICAL")
    assert (done.outcome, done.alert_id, done.at) == (AckOutcome.ACKNOWLEDGED, ep.alert_id, acked_at)
    before = await episodes.get(ep.alert_id)
    assert (before.status, before.acknowledged_by, before.acknowledged_at) == ("acknowledged", None, acked_at)
    clock.advance(900)
    assert not await _due(episodes, clock, ep)  # the re-pages have stopped
    again = await episodes.acknowledge(ep.alert_id, clinician_id=None, now=clock())
    assert (again.outcome, again.at, await episodes.get(ep.alert_id)) == (AckOutcome.ALREADY_ACKNOWLEDGED, acked_at, before)
    named = await episodes.acknowledge(ep.alert_id, clinician_id=first, now=clock(), shown_level="CRITICAL")
    assert (named.outcome, named.at) == (AckOutcome.ACKNOWLEDGED, acked_at)
    assert await episodes.get(ep.alert_id) == replace(before, acknowledged_by=first)
    # nor does an admin who comes later take the place away again
    late = await episodes.acknowledge(ep.alert_id, clinician_id=None, now=clock())
    assert late.outcome == AckOutcome.ALREADY_ACKNOWLEDGED
    assert (await episodes.get(ep.alert_id)).acknowledged_by == first


async def check_an_admin_after_a_link_changes_nothing(episodes, deliveries, clock) -> None:
    ep, first = await open_episode(episodes, clock), uuid4()
    await acknowledged(episodes, clock, ep)
    before = await episodes.get(ep.alert_id)
    clock.advance(60)
    for level in ("CRITICAL", None):
        answer = await episodes.acknowledge(ep.alert_id, clinician_id=None, now=clock(), shown_level=level)
        assert (answer.outcome, answer.at) == (AckOutcome.ALREADY_ACKNOWLEDGED, before.acknowledged_at)
        assert await episodes.get(ep.alert_id) == before
    assert (await episodes.acknowledge(ep.alert_id, clinician_id=first, now=clock())).outcome == AckOutcome.ACKNOWLEDGED
    assert (await episodes.get(ep.alert_id)).acknowledged_by == first


async def check_an_admin_must_have_seen_the_level_too(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock, level="HIGH")
    await raise_level(episodes, clock, ep)
    before = await episodes.get(ep.alert_id)
    refused = await episodes.acknowledge(ep.alert_id, clinician_id=None, now=clock(), shown_level="HIGH")
    assert (refused.outcome, await episodes.get(ep.alert_id)) == (AckOutcome.EXPIRED, before)


async def check_after_a_rise_the_earlier_clinician_is_recorded_again(episodes, deliveries, clock) -> None:
    """WS-13.F9: a link or an admin on the reopened alert clears the name, so that any clinician can take it over. The one who
    had it does so by acknowledging by id once more."""
    async def by_link(ep) -> None:
        await acknowledged(episodes, clock, ep)

    async def by_admin(ep) -> None:
        done = await episodes.acknowledge(ep.alert_id, clinician_id=None, now=clock(), shown_level="CRITICAL")
        assert done.outcome == AckOutcome.ACKNOWLEDGED

    for takes_it in (by_link, by_admin):
        for same in (True, False):
            ep, earlier = await open_episode(episodes, clock, level="HIGH"), uuid4()
            await episodes.acknowledge(ep.alert_id, clinician_id=earlier, now=clock(), shown_level="HIGH")
            clock.advance(60)
            await raise_level(episodes, clock, ep)
            assert (await episodes.get(ep.alert_id)).acknowledged_by == earlier  # open again: the access goes on
            clock.advance(60)
            risen_at = clock()
            await takes_it(ep)
            stored = await episodes.get(ep.alert_id)
            assert (stored.status, stored.acknowledged_by, stored.acknowledged_at) == ("acknowledged", None, risen_at)
            clock.advance(60)
            now_there = earlier if same else uuid4()
            named = await episodes.acknowledge(ep.alert_id, clinician_id=now_there, now=clock(), shown_level="CRITICAL")
            assert (named.outcome, named.at) == (AckOutcome.ACKNOWLEDGED, risen_at)
            assert await episodes.get(ep.alert_id) == replace(stored, acknowledged_by=now_there)


async def newer_crisis(episodes, clock, ep: CrisisEpisode) -> None:
    """What the pager does for a further detection at the same level: only the time of the last event moves."""
    async with episodes.transaction() as tx:
        await episodes.lock_user(tx, ep.user_id)
        await episodes.save(tx, replace(await episodes.latest_for_user(tx, ep.user_id), last_event_at=clock()))


async def _not_resolved(episodes, clock, ep: CrisisEpisode, outcome: AckOutcome, **shown) -> None:
    """The refusal carries what the caller has to look at, as it was under the lock, and changes nothing."""
    before = await episodes.get(ep.alert_id)
    refused = await episodes.resolve(ep.alert_id, clinician_id=uuid4(), now=clock(), **shown)
    assert (refused.outcome, await episodes.get(ep.alert_id)) == (outcome, before)
    assert (refused.alert_id, refused.user_id, refused.max_level, refused.status, refused.last_event_at) == (
        ep.alert_id, ep.user_id, before.max_level, before.status, before.last_event_at)


async def check_a_rise_that_nobody_acknowledged_is_not_resolved(episodes, deliveries, clock) -> None:
    """WS-13.F10: resolving ends every page, so it closes what was acknowledged and never a later rise."""
    acked, never = [await open_episode(episodes, clock, level="HIGH") for _ in range(2)]
    await episodes.acknowledge(acked.alert_id, clinician_id=uuid4(), now=clock(), shown_level="HIGH")
    for ep in (never, acked):  # in the same moment: a rise is one whatever the clocks of two replicas say
        await raise_level(episodes, clock, ep)
        await _not_resolved(episodes, clock, ep, AckOutcome.EXPIRED, shown_level="HIGH")
        for shown in ({}, {"shown_level": "CRITICAL"}, {"crisis_at": clock()}):  # knowing it does not acknowledge it
            await _not_resolved(episodes, clock, ep, AckOutcome.NEWER_CRISIS, **shown)
        clock.advance(60)
        await episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="CRITICAL")
        done = await episodes.resolve(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="CRITICAL")
        assert (done.outcome, done.at) == (AckOutcome.RESOLVED, clock())


async def check_an_open_alert_with_a_further_crisis_is_acknowledged_first(episodes, deliveries, clock) -> None:
    ep, single = await open_episode(episodes, clock), await open_episode(episodes, clock)
    clock.advance(60)
    await newer_crisis(episodes, clock, ep)
    await _not_resolved(episodes, clock, ep, AckOutcome.NEWER_CRISIS, shown_level="CRITICAL")
    await episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock())
    for each in (ep, single):  # one crisis that the caller knows needs no acknowledgement before
        await episodes.claim_repage(each.alert_id, expected_repage_count=0, now=clock())
        done = await episodes.resolve(each.alert_id, clinician_id=uuid4(), now=clock(), shown_level="CRITICAL")
        assert done.outcome == AckOutcome.RESOLVED


async def check_a_newer_crisis_at_the_same_level_is_resolved_only_by_its_time(episodes, deliveries, clock) -> None:
    ep = await open_episode(episodes, clock, level="HIGH")
    await episodes.acknowledge(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="HIGH")
    clock.advance(60)
    await newer_crisis(episodes, clock, ep)
    first = clock()
    await _not_resolved(episodes, clock, ep, AckOutcome.NEWER_CRISIS, shown_level="HIGH")
    clock.advance(1)
    await update_sent(episodes, ep.alert_id, clock())  # a mail that was accepted was not read yet
    await newer_crisis(episodes, clock, ep)
    for seen in (None, first, clock() + timedelta(days=1)):
        await _not_resolved(episodes, clock, ep, AckOutcome.NEWER_CRISIS, shown_level="HIGH", crisis_at=seen)
    await _not_resolved(episodes, clock, ep, AckOutcome.EXPIRED, shown_level="CRITICAL", crisis_at=clock())
    # a browser keeps milliseconds only
    done = await episodes.resolve(ep.alert_id, clinician_id=uuid4(), now=clock(), shown_level="HIGH",
                                  crisis_at=clock() - timedelta(microseconds=999))
    assert done.outcome == AckOutcome.RESOLVED


async def check_nobody_closes_the_alert_about_themselves(episodes, deliveries, clock) -> None:
    """WS-13.F10: whatever the status is, also as an admin, who has no ``clinician_id``."""
    ep = await open_episode(episodes, clock, level="HIGH")
    async def refused_all() -> None:
        before = await episodes.get(ep.alert_id)
        for answer in (await episodes.acknowledge(ep.alert_id, clinician_id=ep.user_id, now=clock(), shown_level="HIGH"),
                       await episodes.acknowledge(ep.alert_id, clinician_id=None, caller_id=ep.user_id, now=clock()),
                       await episodes.acknowledge(ep.alert_id, clinician_id=ep.user_id, now=clock(), shown_level="CRITICAL"),
                       await episodes.resolve(ep.alert_id, clinician_id=ep.user_id, now=clock())):
            assert (answer.outcome, answer.alert_id, answer.user_id) == (AckOutcome.OWN_ALERT, ep.alert_id, ep.user_id)
        assert await episodes.get(ep.alert_id) == before
    await refused_all()
    await acknowledged(episodes, clock, ep)  # by link: the place for a name is free, and it is not theirs
    await refused_all()
    somebody = uuid4()
    named = await episodes.acknowledge(ep.alert_id, clinician_id=somebody, caller_id=somebody, now=clock())
    assert named.outcome == AckOutcome.ACKNOWLEDGED
    await episodes.resolve(ep.alert_id, clinician_id=somebody, now=clock())
    await refused_all()


async def check_an_update_from_before_the_acknowledgement_covers_nothing_after_it(episodes, deliveries, clock) -> None:
    """WS-13.F10: it went to who had the alert then."""
    risen, by_link = await open_episode(episodes, clock, level="HIGH"), await open_episode(episodes, clock)
    async def owed(ep: CrisisEpisode) -> bool:
        return ep.alert_id in {e.alert_id for e in await episodes.owed_updates(window_seconds=900, limit=EVERYTHING)}
    await episodes.acknowledge(risen.alert_id, clinician_id=uuid4(), now=clock())
    await acknowledged(episodes, clock, by_link)
    for ep in (risen, by_link):
        clock.advance(60)
        await newer_crisis(episodes, clock, ep)
        assert await owed(ep)
        clock.advance(1)
        await update_sent(episodes, ep.alert_id, clock())
        assert not await owed(ep)
    clock.advance(60)
    await raise_level(episodes, clock, risen)
    clock.advance(60)
    await episodes.acknowledge(risen.alert_id, clinician_id=uuid4(), now=clock())
    assert not await owed(risen)  # nothing happened since
    clock.advance(60)
    await newer_crisis(episodes, clock, risen)
    assert await owed(risen)
    # Who signs in after a link was told nothing yet, not even what the update before said. Only once.
    await episodes.acknowledge(by_link.alert_id, clinician_id=uuid4(), now=clock())
    assert await owed(by_link)
    await update_sent(episodes, by_link.alert_id, clock())
    await episodes.acknowledge(by_link.alert_id, clinician_id=uuid4(), now=clock())
    assert not await owed(by_link)


async def check_an_update_is_recorded_only_for_the_acknowledgement_it_was_sent_for(episodes, deliveries, clock) -> None:
    """WS-13.F10: somebody signs in, or acknowledges a rise, between the send and its record."""
    by_link, risen = await open_episode(episodes, clock), await open_episode(episodes, clock, level="HIGH")
    async def mark(sent_for: CrisisEpisode) -> bool:
        clock.advance(1)
        return await episodes.mark_update_sent(sent_for.alert_id, now=clock(), acknowledged_at=sent_for.acknowledged_at,
                                               acknowledged_by=sent_for.acknowledged_by)
    async def owed(ep: CrisisEpisode) -> bool:
        return ep.alert_id in {e.alert_id for e in await episodes.owed_updates(window_seconds=900, limit=EVERYTHING)}
    await acknowledged(episodes, clock, by_link)
    await episodes.acknowledge(risen.alert_id, clinician_id=(first := uuid4()), now=clock())
    for ep in (by_link, risen):
        clock.advance(60)
        await newer_crisis(episodes, clock, ep)
    for_link, for_first = await episodes.get(by_link.alert_id), await episodes.get(risen.alert_id)
    await episodes.acknowledge(by_link.alert_id, clinician_id=uuid4(), now=clock())  # the time stays, the name is new
    await raise_level(episodes, clock, risen)
    clock.advance(1)
    await episodes.acknowledge(risen.alert_id, clinician_id=first, now=clock())       # the name stays, the time is new
    for ep, sent_for in ((by_link, for_link), (risen, for_first)):
        before = await episodes.get(ep.alert_id)
        assert await mark(sent_for) is False and await episodes.get(ep.alert_id) == before
    assert await owed(by_link)
    clock.advance(60)
    await newer_crisis(episodes, clock, risen)
    assert await owed(risen)
    for ep in (by_link, risen):
        assert await mark(await episodes.get(ep.alert_id)) is True and not await owed(ep)
        assert (await episodes.get(ep.alert_id)).last_update_sent_at == clock()
    assert await mark(replace(by_link, alert_id=uuid4())) is False


async def check_ended_links_are_deleted_in_steps_and_valid_ones_stay(episodes, deliveries, clock) -> None:
    """WS-13.F10: a used link ends when it is used, any other one when it expires."""
    ep, taken = await open_episode(episodes, clock), await open_episode(episodes, clock)
    async def link(ttl_seconds: int) -> str:
        return await episodes.issue_ack_token(ep.alert_id, recipient_hash="b" * 64, now=clock(), ttl_seconds=ttl_seconds)
    async def answer(raw: str) -> AckOutcome:
        return (await episodes.acknowledge_with_token(raw, now=clock())).outcome
    expired, also_expired, later, valid = await link(60), await link(60), await link(61), await link(30 * 86_400)
    used = await episodes.issue_ack_token(taken.alert_id, recipient_hash="b" * 64, now=clock(), ttl_seconds=30 * 86_400)
    assert await answer(used) == AckOutcome.ACKNOWLEDGED
    clock.advance(60)
    async def purge(limit: int) -> int:
        return await episodes.purge_ack_tokens(ended_before=clock(), limit=limit)
    assert await purge(1) == 1
    while await purge(1000):
        pass
    assert [await answer(raw) for raw in (expired, also_expired, used)] == [AckOutcome.INVALID] * 3
    clock.advance(1)
    assert (await answer(later), await answer(valid)) == (AckOutcome.EXPIRED, AckOutcome.ACKNOWLEDGED)
    assert (await episodes.get(taken.alert_id)).status == "acknowledged"


CHECKS = [check_a_rise_that_nobody_acknowledged_is_not_resolved,
          check_an_open_alert_with_a_further_crisis_is_acknowledged_first,
          check_a_newer_crisis_at_the_same_level_is_resolved_only_by_its_time,
          check_nobody_closes_the_alert_about_themselves,
          check_an_update_from_before_the_acknowledgement_covers_nothing_after_it,
          check_an_update_is_recorded_only_for_the_acknowledgement_it_was_sent_for,
          check_ended_links_are_deleted_in_steps_and_valid_ones_stay,
          check_after_a_rise_the_earlier_clinician_is_recorded_again, check_an_admin_who_acknowledges_leaves_the_place_for_a_clinician,
          check_an_admin_after_a_link_changes_nothing, check_an_admin_must_have_seen_the_level_too,
          check_claim_is_idempotent_per_recipient_and_page, check_concurrent_claims_share_one_record,
          check_ack_token_is_one_time, check_expired_and_unknown_tokens_change_nothing, check_claim_repage_wins_once,
          check_ack_before_claim_blocks_the_repage, check_due_for_repage_respects_interval_and_budget,
          check_correlation_lookup_and_latest, check_risk_windows_coalesce_per_user,
          check_a_turn_counts_once_in_its_window,
          check_a_turn_of_the_sent_window_opens_no_other_one,
          check_the_turns_of_a_user_are_remembered_up_to_a_limit,
          check_a_summary_that_is_out_of_date_leaves_the_window_open,
          check_concurrent_events_of_one_turn_count_once,
          check_an_acknowledgement_between_find_and_save_survives,
          check_save_writes_only_the_decision,
          check_a_rise_reopens_an_acknowledged_episode,
          check_a_requested_page_restarts_the_repage_clock,
          check_a_used_link_cannot_acknowledge_a_later_rise,
          check_a_confirmation_of_a_lower_level_acknowledges_nothing,
          check_an_acknowledgement_by_id_at_another_level_acknowledges_nothing,
          check_a_resolved_episode_stays_resolved,
          check_the_first_acknowledger_is_kept_and_unknown_alerts_are_reported,
          check_peek_reads_the_episode_and_changes_nothing,
          check_an_expired_link_is_refused_from_its_last_second,
          check_pending_pages_are_listed_oldest_first,
          check_a_late_first_page_does_not_undo_a_newer_one,
          check_listing_is_newest_first_and_open_episodes_are_counted,
          check_a_reused_turn_id_finds_the_latest_episode_of_that_user_only,
          check_a_failed_transaction_stores_nothing,
          check_returned_episodes_are_copies,
          check_levels_below_high_are_never_an_episode,
          check_a_late_failure_never_reopens_a_delivered_page,
          check_every_recipient_channel_and_alert_has_its_own_record,
          check_a_page_without_its_full_key_is_refused,
          check_updates_and_digests_are_never_taken_for_duplicates,
          check_a_failed_risk_digest_stays_owed_and_keeps_what_it_holds,
          check_a_risk_recorded_while_the_digest_is_sent_is_kept,
          check_concurrent_risks_are_all_counted, check_owed_updates_are_listed_until_one_is_sent,
          check_a_subject_is_erased_from_the_delivery_records,
          check_a_risk_window_is_deleted_for_one_user,
          check_a_risk_window_is_found_until_it_is_deleted_or_replaced,
          check_pseudonymized_episodes_change_only_their_user,
          check_only_the_links_that_can_still_be_needed_survive_a_pseudonym,
          check_a_pseudonym_waits_for_the_decision_in_hand,
          check_two_erasures_at_once_count_every_row_once,
          check_who_signs_in_after_a_link_is_recorded_once,
          check_two_who_sign_in_after_a_link_at_once_leave_one_name,
          check_who_signs_in_after_a_link_must_have_seen_the_level]
