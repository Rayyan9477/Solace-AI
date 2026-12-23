"""MVP-150/151, MVP-082: the Postgres repositories keep the shared contract as solace_app, on slot 015."""
from __future__ import annotations

import asyncio
import hashlib
from uuid import uuid4

import pytest

import notification_repo_contract as contract
from notification_fakes import FixedClock
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository
from src.infrastructure.delivery_repository import PostgresDeliveryRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


@pytest.mark.parametrize("check", contract.CHECKS, ids=lambda f: f.__name__)
async def test_postgres_repositories_honour_the_contract(check, pg_migrated) -> None:
    await check(PostgresCrisisAlertRepository(pg_migrated.app_pool), PostgresDeliveryRepository(pg_migrated.app_pool), FixedClock())


async def test_mvp_150_page_records_hold_no_body_and_only_a_recipient_hash(pg_migrated) -> None:
    episodes, deliveries, clock = PostgresCrisisAlertRepository(pg_migrated.app_pool), PostgresDeliveryRepository(pg_migrated.app_pool), FixedClock()
    ep = await contract.open_episode(episodes, clock)
    claim = await deliveries.claim(**dict(contract.KEY, alert_id=ep.alert_id, page_seq=1, subject_user_id=ep.user_id), now=clock())
    await deliveries.record_attempt(claim, delivered=True, error_code=None, duration_ms=20, now=clock())
    (row,) = await pg_migrated.superuser_fetch("SELECT body, html_body, title, status, recipient_hash FROM notifications WHERE id = $1", claim.notification_id)
    assert (row["body"], row["html_body"], row["status"], row["recipient_hash"]) == (None, None, "DELIVERED", "a" * 64)
    (att,) = await pg_migrated.superuser_fetch("SELECT status, attempt_number, error_message FROM delivery_attempts WHERE notification_id = $1", claim.notification_id)
    assert (att["status"], att["attempt_number"], att["error_message"]) == ("DELIVERED", 1, None)


async def test_mvp_082_raw_ack_tokens_are_never_stored(pg_migrated) -> None:
    episodes, clock = PostgresCrisisAlertRepository(pg_migrated.app_pool), FixedClock()
    ep = await contract.open_episode(episodes, clock)
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    rows = await pg_migrated.superuser_fetch("SELECT token_hash FROM crisis_alert_ack_tokens WHERE alert_id = $1", ep.alert_id)
    assert [r["token_hash"] for r in rows] == [hashlib.sha256(raw.encode()).hexdigest()]


async def test_mvp_082_a_used_link_leaves_its_hash_on_the_episode_and_a_peek_leaves_nothing(pg_migrated) -> None:
    episodes, clock = PostgresCrisisAlertRepository(pg_migrated.app_pool), FixedClock()
    ep = await contract.open_episode(episodes, clock)
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    state = ("SELECT e.xmin::text AS episode, t.xmin::text AS token, e.ack_token_hash, t.used_at, t.expires_at - t.issued_at AS ttl "
             "FROM crisis_alerts e JOIN crisis_alert_ack_tokens t USING (alert_id) WHERE alert_id = $1")
    before = await pg_migrated.superuser_fetch(state, ep.alert_id)
    assert await episodes.peek_ack_token(raw, now=clock()) is not None
    assert await pg_migrated.superuser_fetch(state, ep.alert_id) == before  # no row version was written
    await episodes.acknowledge_with_token(raw, now=clock())
    (row,) = await pg_migrated.superuser_fetch(state, ep.alert_id)
    assert (row["ack_token_hash"], row["used_at"], row["ttl"].total_seconds()) == (
        hashlib.sha256(raw.encode()).hexdigest(), clock(), 86_400)


async def test_mvp_082_a_click_that_waits_for_a_rise_does_not_silence_it(pg_migrated) -> None:
    """The level is compared under the row lock: comparing it before the click is not enough."""
    episodes, clock = PostgresCrisisAlertRepository(pg_migrated.app_pool), FixedClock()
    ep = await contract.open_episode(episodes, clock, level="HIGH")
    raw = await episodes.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    async with episodes.transaction() as tx:
        await episodes.lock_user(tx, ep.user_id)
        risen = await episodes.latest_for_user(tx, ep.user_id)
        click = asyncio.create_task(episodes.acknowledge_with_token(raw, now=clock(), shown_level="HIGH"))
        await asyncio.sleep(0.3)
        assert not click.done()
        risen.max_level, risen.pages_requested = "CRITICAL", risen.pages_requested + 1
        await episodes.save(tx, risen)
    assert (await click).outcome == contract.AckOutcome.EXPIRED
    stored = await episodes.get(ep.alert_id)
    assert (stored.status, stored.max_level) == ("open", "CRITICAL")


async def test_mvp_150_server_text_and_long_values_never_break_or_leak_into_a_record(pg_migrated) -> None:
    deliveries, clock = PostgresDeliveryRepository(pg_migrated.app_pool), FixedClock()
    claim = await deliveries.claim(kind="api_email", channel="email", template_id="email_verification", title="t" * 300, now=clock())
    await deliveries.record_attempt(claim, delivered=False, error_code="550 no such user clin-a@test.invalid", duration_ms=3,
                                    now=clock(), external_message_id="m" * 400)
    (row,) = await pg_migrated.superuser_fetch(
        "SELECT n.category, n.status, length(n.title) AS title, n.error_message, n.sent_at, n.delivered_at, a.error_code, "
        "a.error_message AS attempt_message, length(a.external_message_id) AS message_id, a.attempted_at "
        "FROM notifications n JOIN delivery_attempts a ON a.notification_id = n.id WHERE n.id = $1", claim.notification_id)
    assert tuple(row) == ("transactional", "FAILED", 200, None, None, None, "unclassified", None, 256, clock())


async def test_mvp_150_an_smtp_reply_that_quotes_the_recipient_is_not_stored_as_a_message_id(pg_migrated) -> None:
    deliveries, clock = PostgresDeliveryRepository(pg_migrated.app_pool), FixedClock()
    stored = ("SELECT n.external_message_id AS record, a.external_message_id AS attempt FROM notifications n "
              "JOIN delivery_attempts a ON a.notification_id = n.id WHERE n.id = $1")
    for reply, kept in (("2.0.0 OK accepted for clin-a@test.invalid", None), ("SM" + "0f" * 16, "SM" + "0f" * 16)):
        claim = await deliveries.claim(kind="api_email", channel="email", template_id="email_verification", now=clock())
        await deliveries.record_attempt(claim, delivered=True, error_code=None, duration_ms=3, now=clock(), external_message_id=reply)
        assert [tuple(row) for row in await pg_migrated.superuser_fetch(stored, claim.notification_id)] == [(kept, kept)]


async def test_mvp_150_alert_records_are_safety_records_with_their_delivery_time(pg_migrated) -> None:
    episodes, deliveries, clock = PostgresCrisisAlertRepository(pg_migrated.app_pool), PostgresDeliveryRepository(pg_migrated.app_pool), FixedClock()
    ep = await contract.open_episode(episodes, clock)
    claim = await deliveries.claim(**dict(contract.KEY, alert_id=ep.alert_id, page_seq=1, subject_user_id=ep.user_id), now=clock())
    delivered_at = clock()
    await deliveries.record_attempt(claim, delivered=True, error_code=None, duration_ms=20, now=delivered_at)
    clock.advance(60)
    await deliveries.record_attempt(claim, delivered=True, error_code=None, duration_ms=20, now=clock())
    (row,) = await pg_migrated.superuser_fetch(
        "SELECT category, kind, user_id, subject_user_id, recipient_role, sent_at, delivered_at FROM notifications WHERE id = $1",
        claim.notification_id)
    assert tuple(row) == ("safety", "crisis_page", None, ep.user_id, "on_call", delivered_at, delivered_at)


async def test_d06_two_turns_of_one_user_are_decided_one_after_the_other(pg_migrated) -> None:
    """Without the per-user lock both transactions would see no episode, open one each and page twice."""
    episodes, clock, user = PostgresCrisisAlertRepository(pg_migrated.app_pool), FixedClock(), uuid4()

    async def detect() -> bool:
        async with episodes.transaction() as tx:
            await episodes.lock_user(tx, user)
            if await episodes.latest_for_user(tx, user) is not None:
                return False
            await asyncio.sleep(0.1)
            await episodes.insert(tx, contract.CrisisEpisode(alert_id=uuid4(), user_id=user, opened_at=clock(),
                                                             last_event_at=clock(), max_level="HIGH"))
            return True

    assert sorted(await asyncio.gather(*(detect() for _ in range(4)))) == [False, False, False, True]
