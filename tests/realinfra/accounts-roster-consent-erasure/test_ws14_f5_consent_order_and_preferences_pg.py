"""WS-14.F5 on Postgres, as solace_app: the database orders the consents, and a change of the preferences writes only the
columns it means to change.

``services/user-service/tests/test_ws14_f5_names_consents_preferences.py`` holds what needs no database.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import asyncpg
import pytest

from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

LIVE = {"role": "user", "status": "active", "locale": "en-US"}


def _service(us):
    repo = us.mod("infrastructure.postgres_repository")
    return us.mod("domain.service").UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        consent_repository=repo.PostgresConsentRepository())


def _shift_service_clock(us, monkeypatch, by: timedelta) -> None:
    """The clock from which user-service takes the time of a consent; the database keeps its own."""
    class _Shifted(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + by

    monkeypatch.setattr(us.mod("domain.value_objects"), "datetime", _Shifted)


# ------------------------------------------------------------------------------------------- identity-3: the consents


async def _decide(us, svc, uid, granted: bool, *kinds):
    results = []
    with acting_as_user(uid):  # as the authenticated route does
        for kind in kinds:
            results.append(await svc.record_consent(uid, kind, granted, "1.0"))
    assert all(result.success for result in results)
    return results[-1].consent


async def test_ws14_f5_a_withdrawal_counts_after_the_clock_of_the_service_was_set_back(
        us, cpm_default, seed_user, monkeypatch) -> None:
    svc, vo, uid = _service(us), us.mod("domain.value_objects"), await seed_user(**LIVE)
    with monkeypatch.context() as patch:
        _shift_service_clock(us, patch, timedelta(minutes=5))
        await _decide(us, svc, uid, True, *vo.REQUIRED_CONSENTS, vo.ConsentType.CRISIS_CONTACT)
    assert (await svc.get_consent_claim(uid))["ok"] is True
    assert (await svc.get_care_team(uid)).crisis_contact_consent is True

    await _decide(us, svc, uid, False, vo.REQUIRED_CONSENTS[0], vo.ConsentType.CRISIS_CONTACT)
    assert (await svc.get_consent_status(uid)).missing == (vo.REQUIRED_CONSENTS[0].value,)
    team = await svc.get_care_team(uid)
    assert (team.crisis_contact_consent, team.display_name, team.contact_email) == (False, None, None)


@pytest.mark.parametrize("ahead", [timedelta(minutes=5), timedelta(days=-1)], ids=["future", "past"])
async def test_ws14_f5_the_last_decision_wins_whatever_time_the_newest_record_carries(
        us, cpm_default, superuser_conn, seed_user, ahead) -> None:
    """A record of an older release, or from a database host whose clock was ahead, holds a time that is still to come."""
    svc, vo, uid = _service(us), us.mod("domain.value_objects"), await seed_user(**LIVE)
    kind, other = vo.ConsentType.CRISIS_CONTACT, vo.ConsentType.PRIVACY_POLICY
    await _decide(us, svc, uid, True, kind)
    newest = datetime.now(UTC) + ahead
    await superuser_conn.execute("UPDATE consent_records SET granted_at = $2 WHERE user_id = $1", uid, newest)
    times = [newest]
    for granted in (False, True, False, True):
        stored = await _decide(us, svc, uid, granted, kind)
        times.append(stored.granted_at)
        assert await svc._has_crisis_contact_consent(uid) is granted
        with acting_as_user(uid):
            assert await svc.check_consent(uid, kind) is granted
            assert await svc._consent_repo.get_by_id(stored.consent_id) == stored  # the answer tells the stored time
    assert times == sorted(set(times))  # each one later than the one before
    assert times[-1] - max(newest, datetime.now(UTC)) < timedelta(seconds=1)
    # A time ahead of one type says nothing about another.
    assert abs((await _decide(us, svc, uid, True, other)).granted_at - datetime.now(UTC)) < timedelta(minutes=1)


async def test_ws14_f5_of_two_records_with_one_time_every_reader_takes_the_withdrawal(
        us, cpm_default, superuser_conn, seed_user) -> None:
    svc, vo = _service(us), us.mod("domain.value_objects")
    kind = vo.ConsentType.CRISIS_CONTACT
    for order in ((True, False), (False, True)):
        uid = await seed_user(**LIVE)
        await _decide(us, svc, uid, order[0], kind)
        await _decide(us, svc, uid, order[1], kind)
        await superuser_conn.execute("UPDATE consent_records SET granted_at = now() WHERE user_id = $1", uid)
        assert await svc._has_crisis_contact_consent(uid) is False
        with acting_as_user(uid):
            assert await svc.check_consent(uid, kind) is False
            assert [record.granted for record in await svc.get_consent_records(uid)] == [True, False]


# ---------------------------------------------------------------------------------------- identity-4: the preferences


async def _row(conn: asyncpg.Connection, uid) -> dict:
    return dict(await conn.fetchrow("SELECT * FROM user_preferences WHERE user_id = $1", uid))


async def _until_waiting(conn: asyncpg.Connection, tasks: list[asyncio.Task]) -> None:
    """Return once one session per task waits for a lock."""
    try:
        async with asyncio.timeout(30):
            while await conn.fetchval("SELECT count(DISTINCT pid) FROM pg_locks WHERE NOT granted") < len(tasks):
                await asyncio.sleep(0.02)
    except BaseException:
        for task in tasks:
            task.cancel()
        raise


async def test_ws14_f5_two_overlapping_changes_of_the_preferences_are_both_kept(
        us, cpm_default, superuser_conn, seed_user) -> None:
    svc, uid = _service(us), await seed_user(**LIVE)
    assert (await svc.update_preferences(uid, data_sharing_research=True, marketing_emails=True)).success is True
    async with superuser_conn.transaction():  # both have read the row before either can write it
        await superuser_conn.execute("SELECT 1 FROM user_preferences WHERE user_id = $1 FOR UPDATE", uid)
        tasks = [asyncio.create_task(svc.update_preferences(uid, **changes)) for changes in (
            {"data_sharing_research": False}, {"theme": "dark"}, {"marketing_emails": False},
            {"accessibility_screen_reader": True})]
        await _until_waiting(superuser_conn, tasks)
    results = await asyncio.gather(*tasks)
    assert [result.success for result in results] == [True] * 4
    row = await _row(superuser_conn, uid)
    assert (row["data_sharing_research"], row["theme"], row["marketing_emails"], row["accessibility_screen_reader"]) == (
        False, "dark", False, True)


async def test_ws14_f5_a_change_writes_its_columns_and_answers_with_the_stored_row(
        us, cpm_default, superuser_conn, seed_user) -> None:
    svc, uid = _service(us), await seed_user(**LIVE)
    assert (await svc.update_preferences(uid, language="de", notification_channels=["push"])).success is True
    read = svc._prefs_repo.get_by_user_id
    between: list[dict] = []

    async def read_then_change(user_id):
        preferences = await read(user_id)
        await superuser_conn.execute(
            "UPDATE user_preferences SET data_sharing_improvement = false, notification_sms = true WHERE user_id = $1", uid)
        between.append(await _row(superuser_conn, uid))
        return preferences

    svc._prefs_repo.get_by_user_id = read_then_change
    result = await svc.update_preferences(uid, theme="dark")
    after = await _row(superuser_conn, uid)
    assert {name for name in after if after[name] != between[0][name]} == {"theme", "updated_at"}
    stored = result.preferences
    assert (stored.theme, stored.language, stored.data_sharing_improvement, stored.notification_sms) == (
        "dark", "de", False, True)
    assert stored.notification_channels == ["push"]


async def test_ws14_f5_the_defaults_of_a_first_use_do_not_replace_a_choice_made_meanwhile(
        us, cpm_default, superuser_conn, seed_user) -> None:
    """Two devices of an account that has no row yet: the one whose defaults come last must not reset the other."""
    svc, phone, uid = _service(us), _service(us), await seed_user(**LIVE)
    save = svc._prefs_repo.save

    async def after_the_phone(preferences):
        assert (await phone.update_preferences(uid, data_sharing_improvement=False)).success is True
        return await save(preferences)

    svc._prefs_repo.save = after_the_phone
    result = await svc.update_preferences(uid, theme="dark")
    row = await _row(superuser_conn, uid)
    assert (row["data_sharing_improvement"], row["theme"]) == (False, "dark")
    assert (result.success, result.preferences.data_sharing_improvement) == (True, False)


async def test_ws14_f5_a_change_of_the_preferences_takes_no_other_column(us, cpm_default, superuser_conn, seed_user) -> None:
    svc, uid = _service(us), await seed_user(**LIVE)
    assert (await svc.update_preferences(uid)).success is True
    before = await _row(superuser_conn, uid)
    for name in ("user_id", "id", "created_at", "updated_at", "theme = 'dark', language"):
        with acting_as_user(uid), pytest.raises(ValueError):
            await svc._prefs_repo.update(uid, {"theme": "dark", name: "x"})
    assert await _row(superuser_conn, uid) == before
