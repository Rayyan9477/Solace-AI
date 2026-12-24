"""MVP-220: the consent document version is stored in its own column and read back as text, per user under RLS."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def _record(vo, user_id, *, granted=True, version="1.0",
            consent_type=None, granted_at=None, expires_at=None):
    return vo.ConsentRecord(consent_id=uuid4(), user_id=user_id, granted=granted, version=version,
                            consent_type=consent_type or vo.ConsentType.CRISIS_CONTACT,
                            granted_at=granted_at or datetime.now(UTC), expires_at=expires_at)


async def test_mvp_220_document_version_round_trips(us, cpm_default, seed_user, superuser_conn) -> None:
    repo, vo = us.mod("infrastructure.postgres_repository"), us.mod("domain.value_objects")
    consents, owner, other = repo.PostgresConsentRepository(), await seed_user(), await seed_user()
    with acting_as_user(owner):
        await consents.save(vo.ConsentRecord(consent_id=uuid4(), user_id=owner,
                                             consent_type=vo.ConsentType.PRIVACY_POLICY, granted=True, version="2.1"))
        records = await consents.get_by_user_id(owner)
    assert [(r.consent_type.value, r.version) for r in records] == [("privacy_policy", "2.1")]
    row = await superuser_conn.fetchrow("SELECT version, document_version FROM consent_records WHERE user_id = $1", owner)
    assert (row["document_version"], row["version"]) == ("2.1", 1)
    with acting_as_user(other):
        assert await consents.get_by_user_id(owner) == []


async def test_mvp_220_expiry_round_trips_and_an_expired_consent_is_not_consent(us, cpm_default, seed_user) -> None:
    repo, vo = us.mod("infrastructure.postgres_repository"), us.mod("domain.value_objects")
    consents, owner, now = repo.PostgresConsentRepository(), await seed_user(), datetime.now(UTC)
    kind = vo.ConsentType.CRISIS_CONTACT
    current = _record(vo, owner, granted_at=now - timedelta(days=3), expires_at=now + timedelta(days=30))
    with acting_as_user(owner):
        await consents.save(current)
        assert (await consents.get_by_id(current.consent_id)).expires_at == current.expires_at
        assert await consents.has_active_consent(owner, kind) is True
        # The latest decision has run out: the older grant that has not must not come back.
        lapsed = _record(vo, owner, granted_at=now - timedelta(days=2), expires_at=now - timedelta(minutes=1))
        await consents.save(lapsed)
        assert await consents.has_active_consent(owner, kind) is False
        assert [r.expires_at for r in await consents.get_by_user_id(owner)] == [current.expires_at, lapsed.expires_at]
        await consents.save(_record(vo, owner, granted_at=now - timedelta(days=1)))
        assert await consents.has_active_consent(owner, kind) is True  # no expiry: it does not run out
        await consents.save(_record(vo, owner, granted=False, expires_at=now + timedelta(days=30)))
        assert await consents.has_active_consent(owner, kind) is False


async def test_mvp_220_an_over_long_version_is_refused_and_nothing_is_stored(us, cpm_default, seed_user,
                                                                             superuser_conn) -> None:
    repo, vo = us.mod("infrastructure.postgres_repository"), us.mod("domain.value_objects")
    svc = us.mod("domain.service").UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        consent_repository=repo.PostgresConsentRepository())
    owner = await seed_user(role="user", status="active", locale="en-US")
    longest, too_long = "1." + "1" * 18, "1." + "1" * 19
    with acting_as_user(owner):
        refused = await svc.record_consent(owner, vo.ConsentType.CRISIS_CONTACT, True, too_long)
        accepted = await svc.record_consent(owner, vo.ConsentType.CRISIS_CONTACT, True, longest)
    assert (refused.success, refused.error_code, accepted.success) == (False, "RECORD_FAILED", True)
    rows = await superuser_conn.fetch("SELECT document_version FROM consent_records WHERE user_id = $1", owner)
    assert [r["document_version"] for r in rows] == [longest]
