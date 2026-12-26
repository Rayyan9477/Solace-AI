"""WS-13.F7 on real PostgreSQL: a summary that an older version gave up is sent, and who signs in after the link gets in."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_security.authorization import PostgresSubjectAccessChecker
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def _given_up(pg, episodes, clock):
    """Three assessments in a window that was marked ``failed`` before WS-13.F7."""
    user = uuid4()
    for category in ("hopelessness", "self_harm", "self_harm"):
        window = await episodes.record_risk(user_id=user, level="ELEVATED", categories=[category], now=clock())
    await pg.superuser_fetch("UPDATE risk_alert_windows SET status = 'failed', attempts = 10 WHERE user_id = $1", user)
    return user, window


async def _due(episodes, clock, user) -> list:
    listed = await episodes.due_risk_windows(now=clock(), window_seconds=0, limit=contract.EVERYTHING)
    return [w for w in listed if w.user_id == user]


async def test_a_window_that_was_given_up_is_due_again_and_can_be_closed(pg_migrated) -> None:
    episodes, clock = PostgresCrisisAlertRepository(pg_migrated.app_pool), FixedClock()
    user, window = await _given_up(pg_migrated, episodes, clock)
    [due] = await _due(episodes, clock, user)
    assert (due.assessment_count, due.categories, due.window_started_at) == (3, ["hopelessness", "self_harm"], window.window_started_at)
    again = await episodes.mark_risk_failed_attempt(user)
    assert (again.status, again.attempts) == ("pending", 11)
    user, _ = await _given_up(pg_migrated, episodes, clock)
    await episodes.mark_risk_sent(user, now=clock(), assessment_count=3)
    assert await _due(episodes, clock, user) == []


async def test_a_new_assessment_joins_the_window_that_was_given_up(pg_migrated) -> None:
    episodes, clock = PostgresCrisisAlertRepository(pg_migrated.app_pool), FixedClock()
    user, window = await _given_up(pg_migrated, episodes, clock)
    clock.advance(3600)
    joined = await episodes.record_risk(user_id=user, level="LOW", categories=["means_access"], now=clock())
    assert (joined.status, joined.assessment_count, joined.max_level, joined.window_started_at) == (
        "pending", 4, "ELEVATED", window.window_started_at)
    assert joined.categories == ["hopelessness", "means_access", "self_harm"]


async def test_who_signs_in_after_the_link_can_open_the_record_and_nobody_else(pg_migrated) -> None:
    clock = FixedClock(datetime.now(UTC) - timedelta(minutes=5))  # the access ends 72 h of the database clock later
    episodes, access = PostgresCrisisAlertRepository(pg_migrated.app_pool), PostgresSubjectAccessChecker(pg_migrated.app_pool)
    episode, clinician, other = await contract.open_episode(episodes, clock), uuid4(), uuid4()
    await contract.acknowledged(episodes, clock, episode)
    assert not await access.acknowledged_recent_episode(str(clinician), str(episode.user_id))
    for who in (clinician, other):
        await episodes.acknowledge(episode.alert_id, clinician_id=who, now=clock())
    assert await access.acknowledged_recent_episode(str(clinician), str(episode.user_id))
    assert not await access.acknowledged_recent_episode(str(other), str(episode.user_id))
