"""MVP-100: the consent claim is right on real Postgres, where row level security hides the records of everybody else."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
import pytest_asyncio

from solace_common.request_context import acting_as_user, get_current_user_id
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

LIVE = {"role": "user", "status": "active", "locale": "en-US"}


def _service(us, plane=None):
    repo = us.mod("infrastructure.postgres_repository")
    return us.mod("domain.service").UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        consent_repository=repo.PostgresConsentRepository(), event_plane=plane)


async def _grant_all(us, svc, uid) -> None:
    with acting_as_user(uid):  # as the authenticated route does
        for consent in us.mod("domain.value_objects").REQUIRED_CONSENTS:
            assert (await svc.record_consent(uid, consent, True, "1.0")).success is True


@pytest_asyncio.fixture(loop_scope="session")
async def plane(cpm_default):
    yield await start_service_event_plane("user-service", pool=cpm_default, strict=False, use_mock=True)
    await shutdown_service_event_plane("user-service")


async def test_mvp_100_the_claim_is_read_without_a_request_context(us, cpm_default, seed_user) -> None:
    svc, types = _service(us), us.mod("domain.value_objects")
    owner, other = await seed_user(**LIVE), await seed_user(**LIVE)
    await _grant_all(us, svc, owner)
    assert get_current_user_id() is None  # as at login and refresh
    assert await svc.get_consent_claim(owner) == {"ok": True, "version": "1.0"}
    assert await svc.get_consent_claim(other) == {"ok": False, "version": "1.0"}
    with acting_as_user(other):
        assert await svc.get_consent_claim(owner) == {"ok": True, "version": "1.0"}
    with acting_as_user(owner):
        assert await svc.get_consent_claim(other) == {"ok": False, "version": "1.0"}
        assert (await svc.record_consent(owner, types.ConsentType.AI_COMPANION_DISCLOSURE, False, "0.9")).success is True
    status = await svc.get_consent_status(owner)
    assert (status.ok, status.version, status.missing) == (False, "1.0", ("ai_companion_disclosure",))


async def test_mvp_100_a_tie_an_expired_and_a_stale_record_are_no_consent(us, cpm_default, seed_user,
                                                                          superuser_conn) -> None:
    svc, types = _service(us), us.mod("domain.value_objects")
    consents, now = us.mod("infrastructure.postgres_repository").PostgresConsentRepository(), datetime.now(UTC)
    kind = types.ConsentType.PRIVACY_POLICY
    cases = {
        "tie": [{"granted": False}, {}],
        "expired": [{"expires_at": now - timedelta(minutes=1)}],
        "stale": [{"version": "0.9"}],
    }
    for name, records in cases.items():
        owner = await seed_user(**LIVE)
        await _grant_all(us, svc, owner)
        assert (await svc.get_consent_claim(owner))["ok"] is True, name
        at = datetime.now(UTC)
        with acting_as_user(owner):
            for fields in records:
                stored = await consents.save(types.ConsentRecord(**{
                    "consent_id": uuid4(), "user_id": owner, "consent_type": kind, "granted": True, "version": "1.0",
                    **fields}))
                # The store sets the time itself (WS-14.F5), so the one of this case is written past it.
                await superuser_conn.execute(
                    "UPDATE consent_records SET granted_at = $2 WHERE id = $1", stored.consent_id, at)
        assert (await svc.get_consent_status(owner)).missing == ("privacy_policy",), name


async def test_mvp_100_a_change_reaches_the_outbox_under_this_services_name(us, plane, seed_user, superuser_conn) -> None:
    svc, types = _service(us, plane), us.mod("domain.value_objects")
    owner = await seed_user(**LIVE)
    with acting_as_user(owner):
        for granted in (True, False):
            assert (await svc.record_consent(owner, types.ConsentType.PRIVACY_POLICY, granted, "1.0",
                                             ip_address="192.0.2.1")).success is True
    rows = await superuser_conn.fetch(
        "SELECT source_service, event_payload FROM event_outbox WHERE event_type = 'user.consent_changed' "
        "AND aggregate_id = $1 ORDER BY created_at", owner)
    assert [(r["source_service"], r["event_payload"]["consent_type"], r["event_payload"]["action"]) for r in rows] == [
        ("user-service", "privacy_policy", "granted"), ("user-service", "privacy_policy", "revoked")]
    assert {r["event_payload"]["metadata"]["source_service"] for r in rows} == {"user-service"}
    assert "192.0.2.1" not in repr(rows)
