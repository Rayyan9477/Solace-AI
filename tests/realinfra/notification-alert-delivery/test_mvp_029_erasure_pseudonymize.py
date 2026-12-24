"""MVP-029 (supporting, D-24) on real Postgres as solace_app: records deleted, episodes kept under the salted pseudonym."""
from __future__ import annotations

from uuid import UUID, uuid4

import pytest

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_common.request_context import acting_as_user
from solace_security.phi_codec import crisis_pseudonym, reset_phi_codec
from src.domain.erasure import build_notification_erasure
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository
from src.infrastructure.delivery_repository import PostgresDeliveryRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


@pytest.fixture
def salt(monkeypatch):
    reset_phi_codec()
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "s" * 32)
    yield
    reset_phi_codec()


async def test_mvp_029_erasure_completes_and_pseudonymizes(pg_migrated, salt) -> None:
    clock, fetch = FixedClock(), pg_migrated.superuser_fetch
    episodes, deliveries = PostgresCrisisAlertRepository(pg_migrated.app_pool), PostgresDeliveryRepository(pg_migrated.app_pool)
    user, other = uuid4(), uuid4()

    async def rows_of(someone: UUID) -> list:
        """Everything the three tables and their children hold for one user, as the superuser sees it."""
        return [await fetch(sql, someone) for sql in (
            "SELECT n.*, a.status AS attempt FROM notifications n JOIN delivery_attempts a ON a.notification_id = n.id "
            "WHERE n.subject_user_id = $1 ORDER BY n.id",
            "SELECT * FROM risk_alert_windows WHERE user_id = $1",
            "SELECT * FROM crisis_alerts WHERE user_id = $1 ORDER BY opened_at, alert_id",
            "SELECT t.* FROM crisis_alert_ack_tokens t JOIN crisis_alerts USING (alert_id) WHERE user_id = $1 ORDER BY token_hash")]

    async def crisis_of(someone: UUID):
        episode = await contract.open_episode(episodes, clock, user=someone)
        claim = await deliveries.claim(**dict(contract.KEY, alert_id=episode.alert_id, page_seq=1, subject_user_id=someone),
                                       now=clock())
        await deliveries.record_attempt(claim, delivered=True, error_code=None, duration_ms=5, now=clock())
        await episodes.issue_ack_token(episode.alert_id, recipient_hash="b" * 64, now=clock(), ttl_seconds=86_400)
        return episode, claim

    (taken, claim), _ = await crisis_of(user), clock.advance(60)
    (still_open, _), (_, _) = await crisis_of(user), await crisis_of(other)
    await contract.acknowledged(episodes, clock, taken)
    for someone in (user, other):
        await episodes.record_risk(user_id=someone, level="ELEVATED", categories=["hopelessness"], now=clock())
    before, others = await rows_of(user), await rows_of(other)
    assert [len(rows) for rows in before] == [2, 1, 2, 3] and [len(rows) for rows in others] == [1, 1, 1, 1]

    clock.advance(60)
    erasure = build_notification_erasure(deliveries=deliveries, episodes=episodes, pseudonym=crisis_pseudonym, clock=clock)
    with acting_as_user(user):
        report = await erasure.erase(str(user))
    assert report.complete and report.deleted == {
        "notification_delivery_records": 2, "notification_risk_windows": 1, "crisis_episodes_pseudonymized": 2}

    assert await rows_of(user) == [[], [], [], []]
    assert await fetch("SELECT 1 FROM delivery_attempts WHERE notification_id = $1", claim.notification_id) == []
    records, windows, kept, links = await rows_of(crisis_pseudonym(user))
    assert records == windows == []
    changed = {"user_id": crisis_pseudonym(user), "pseudonymized_at": clock()}
    assert [dict(row) for row in kept] == [dict(row) | changed for row in before[2]]
    # Of the acknowledged episode only the used link is left; the clinician can still acknowledge the open one.
    assert {(row["alert_id"], row["used_at"] is None) for row in links} == {(taken.alert_id, False), (still_open.alert_id, True)}
    assert await rows_of(other) == others

    with acting_as_user(user):
        assert (await erasure.erase(str(user))).total_deleted == 0


async def test_mvp_029_a_record_under_the_account_column_of_the_first_schema_is_erased(pg_migrated) -> None:
    """``notifications.user_id`` of slot 001: this service leaves it empty, but an older row can still have it."""
    deliveries, user = PostgresDeliveryRepository(pg_migrated.app_pool), uuid4()
    claim = await deliveries.claim(kind="api_email", channel="email", template_id="email_verification")
    await pg_migrated.superuser_fetch(
        "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
        "VALUES ($1, now(), now(), 'synthetic', $2, 'synthetic', 'synthetic')", user, f"{user}@test.invalid")
    try:
        await pg_migrated.superuser_fetch("UPDATE notifications SET user_id = $1 WHERE id = $2", user, claim.notification_id)
        assert await deliveries.erase_subject(user) == 1
        assert await pg_migrated.superuser_fetch("SELECT 1 FROM notifications WHERE id = $1", claim.notification_id) == []
    finally:
        await pg_migrated.superuser_fetch("DELETE FROM users WHERE id = $1", user)
