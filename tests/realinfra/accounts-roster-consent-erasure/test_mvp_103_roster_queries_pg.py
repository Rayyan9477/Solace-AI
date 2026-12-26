"""MVP-103 / MVP-105: roster and care-team queries are correct as solace_app, including RLS-protected consent."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from solace_common.request_context import acting_as_user, get_current_user_id

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def _account(seed_user, **columns):
    """An ACTIVE account as the service writes one. The column defaults (role 'USER', locale 'en') are not values
    the User entity accepts, and no service row carries them."""
    return await seed_user(**{"role": "user", "status": "active", "locale": "en-US", **columns})


def _service(us):
    repo = us.mod("infrastructure.postgres_repository")
    return us.mod("domain.service").UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        consent_repository=repo.PostgresConsentRepository())


async def test_mvp_103_care_team_reads_consent_without_request_context(us, cpm_default, seed_user) -> None:
    vo = us.mod("domain.value_objects")
    clinician = await _account(seed_user, role="clinician", is_on_call=True, email_verified=True,
                               phone_number="+15555550100")
    patient = await _account(seed_user)
    svc = _service(us)
    await svc._user_repo.assign_patient_to_clinician(clinician, patient)
    with acting_as_user(patient):
        await svc._consent_repo.save(vo.ConsentRecord(consent_id=uuid4(), user_id=patient,
                                                      consent_type=vo.ConsentType.CRISIS_CONTACT, granted=True,
                                                      version="1.0"))
    assert get_current_user_id() is None
    team = await svc.get_care_team(patient)
    assert team.crisis_contact_consent is True and team.contact_email is not None
    assert [c.user_id for c in team.clinicians] == [clinician] and team.clinicians[0].phone_e164 == "+15555550100"


async def test_mvp_105_roster_lists_only_active_on_call_clinicians(us, cpm_default, seed_user, superuser_conn) -> None:
    on = await _account(seed_user, role="clinician", is_on_call=True)
    off = await _account(seed_user, role="clinician", is_on_call=False)
    gone = await _account(seed_user, role="clinician", is_on_call=True)
    await superuser_conn.execute("UPDATE users SET deleted_at = now() WHERE id = $1", gone)
    plain = await _account(seed_user, is_on_call=True)
    not_active = {await _account(seed_user, role="clinician", is_on_call=True, status=status.value)
                  for status in us.mod("domain.value_objects").AccountStatus if status.value != "active"}
    svc = _service(us)
    assert await svc._user_repo.set_on_call_flags(on, on_call=True, backup=True) is True
    roster = {c.user_id: c for c in await svc.get_on_call_roster()}
    assert on in roster and roster[on].is_backup is True
    assert len(not_active) >= 3 and not ({off, gone, plain} | not_active) & set(roster)


async def test_mvp_103_the_latest_decision_wins_and_an_unknown_patient_is_none(us, cpm_default, seed_user,
                                                                              superuser_conn) -> None:
    vo = us.mod("domain.value_objects")
    patient, other, svc = await _account(seed_user), await _account(seed_user), _service(us)
    now = datetime.now(UTC)

    async def _decide(user_id, granted, at, consent_type=vo.ConsentType.CRISIS_CONTACT) -> None:
        with acting_as_user(user_id):
            stored = await svc._consent_repo.save(vo.ConsentRecord(
                consent_id=uuid4(), user_id=user_id, granted=granted, consent_type=consent_type, version="1.0"))
        # The store sets the time itself (WS-14.F5), so the one of this case is written past it.
        await superuser_conn.execute("UPDATE consent_records SET granted_at = $2 WHERE id = $1", stored.consent_id, at)

    async def _granted(user_id) -> bool:
        return (await svc.get_care_team(user_id)).crisis_contact_consent

    await _decide(other, True, now)
    await _decide(patient, True, now, vo.ConsentType.MARKETING_COMMUNICATIONS)
    assert await _granted(patient) is False  # neither another user's grant nor another type counts
    await _decide(patient, True, now - timedelta(days=2))
    assert await _granted(patient) is True
    await _decide(patient, False, now - timedelta(days=1))
    revoked = await svc.get_care_team(patient)
    assert (revoked.crisis_contact_consent, revoked.display_name, revoked.contact_email,
            revoked.contact_phone_e164, revoked.clinicians) == (False, None, None, None, ())
    await _decide(patient, True, now - timedelta(days=1))  # the same instant as the revocation
    assert await _granted(patient) is False
    assert await svc.get_care_team(uuid4()) is None
    await superuser_conn.execute("UPDATE users SET deleted_at = now() WHERE id = $1", patient)
    assert await svc.get_care_team(patient) is None


async def test_mvp_103_care_team_lists_only_active_undeleted_clinicians(us, cpm_default, seed_user,
                                                                        superuser_conn) -> None:
    svc, patient = _service(us), await _account(seed_user)
    backup = await _account(seed_user, role="clinician", is_on_call=True, is_backup=True)
    active = await _account(seed_user, role="clinician")
    suspended = await _account(seed_user, role="clinician", status="suspended")
    gone, demoted = await _account(seed_user, role="clinician"), await _account(seed_user)
    for clinician in (backup, active, suspended, gone, demoted):
        await svc._user_repo.assign_patient_to_clinician(clinician, patient)
    await superuser_conn.execute("UPDATE users SET deleted_at = now() WHERE id = $1", gone)
    team = await svc.get_care_team(patient)
    assert [(c.user_id, c.is_backup, c.role) for c in team.clinicians] == [
        (active, False, "clinician"), (backup, True, "clinician")]


async def test_mvp_105_flags_are_written_together_and_primaries_come_first(us, cpm_default, seed_user,
                                                                          superuser_conn) -> None:
    svc = _service(us)
    first, second = (await _account(seed_user, role="clinician"), await _account(seed_user, role="clinician"))

    async def _mine() -> list[tuple]:
        return [(c.user_id, c.is_backup) for c in await svc.get_on_call_roster() if c.user_id in (first, second)]

    assert (await svc.set_on_call_status(first, True, backup=True)).success is True
    assert (await svc.set_on_call_status(second, True)).success is True
    assert await _mine() == [(second, False), (first, True)]
    assert (await svc.set_on_call_status(first, False, backup=True)).success is True
    assert await _mine() == [(second, False)]
    row = await superuser_conn.fetchrow("SELECT is_on_call, is_backup FROM users WHERE id = $1", first)
    assert (row["is_on_call"], row["is_backup"]) == (False, False)
    await superuser_conn.execute("UPDATE users SET deleted_at = now() WHERE id = $1", second)
    assert await svc._user_repo.set_on_call_flags(second, on_call=True, backup=False) is False
    assert await svc._user_repo.set_on_call_flags(uuid4(), on_call=True, backup=False) is False


async def test_mvp_103_a_locked_consent_table_does_not_hold_back_the_clinicians(us, cpm_default, seed_user,
                                                                               superuser_conn) -> None:
    """A migration can lock consent_records for longer than the pager waits (3 s); the clinicians still arrive."""
    vo, svc = us.mod("domain.value_objects"), _service(us)
    clinician, patient = await _account(seed_user, role="clinician"), await _account(seed_user)
    await svc._user_repo.assign_patient_to_clinician(clinician, patient)
    with acting_as_user(patient):
        await svc._consent_repo.save(vo.ConsentRecord(consent_id=uuid4(), user_id=patient, granted=True,
                                                      consent_type=vo.ConsentType.CRISIS_CONTACT, version="1.0"))
    async with superuser_conn.transaction():
        await superuser_conn.execute("LOCK TABLE consent_records IN ACCESS EXCLUSIVE MODE")
        team = await asyncio.wait_for(svc.get_care_team(patient), timeout=2.5)
    assert (team.crisis_contact_consent, team.contact_email) == (False, None)
    assert [c.user_id for c in team.clinicians] == [clinician]
    assert (await svc.get_care_team(patient)).crisis_contact_consent is True  # the pool is healthy afterwards
