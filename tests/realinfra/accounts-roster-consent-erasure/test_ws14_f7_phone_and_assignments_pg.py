"""WS-14.F7 on the migrated schema: the phone number is ciphertext and goes with the account; an assignment can be ended."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import pytest

from solace_common.request_context import acting_as_user
from solace_security.authorization import PostgresSubjectAccessChecker
from solace_security.phi_codec import get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
PHONE = "+15555550142"
REPO = Path(__file__).resolve().parents[3]
SERVICE = REPO / "services" / "user-service"  # see test_mvp_105_provision_cli_pg.py
ENCRYPTION = ("ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "ENCRYPTION_KEY_ID")


def _service(us):
    repo = us.mod("infrastructure.postgres_repository")
    return us.mod("domain.service").UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        consent_repository=repo.PostgresConsentRepository())


async def _account(seed_user, **columns):
    return await seed_user(**{"role": "user", "status": "active", "locale": "en-US", **columns})


async def test_ws14_f7_the_number_is_ciphertext_and_can_be_removed(us, cpm_default, superuser_conn, seed_user) -> None:
    svc, uid = _service(us), await _account(seed_user, bio="walks")
    stored = "SELECT phone_number FROM users WHERE id = $1"
    saved = await svc.update_user(uid, phone_number=PHONE)
    assert saved.success and saved.user.phone_number == PHONE and saved.user.bio == "walks"
    sealed = await superuser_conn.fetchval(stored, uid)
    assert sealed.startswith("enc:") and "5555550142" not in sealed
    assert get_phi_codec().decrypt(sealed, field="users.phone_number", owner_id=uid) == PHONE
    assert (await svc.update_user(uid, display_name="Pat Two")).user.phone_number == PHONE
    removed = await svc.update_user(uid, phone_number="")
    assert removed.success and removed.user.phone_number is None
    assert await superuser_conn.fetchval(stored, uid) is None


async def test_ws14_f7_a_removal_under_a_new_key_removes_the_number(us, cpm_default, superuser_conn, seed_user, monkeypatch) -> None:
    """The change of the key writes every column again, and must not bring the number back."""
    svc, uid = _service(us), await _account(seed_user, phone_number=PHONE)
    monkeypatch.setenv("ENCRYPTION_RETIRED_KEYS_JSON", '{"test-k1": "%s"}' % ("ab" * 32))
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k2")
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "cd" * 32)
    reset_phi_codec()
    assert (await svc.update_user(uid, phone_number="")).user.phone_number is None
    row = await superuser_conn.fetchrow("SELECT phone_number, encryption_key_id FROM users WHERE id = $1", uid)
    assert tuple(row) == (None, "test-k2")


async def test_ws14_f7_an_erasure_takes_the_number(us, cpm_default, superuser_conn, seed_user) -> None:
    svc, uid = _service(us), await _account(seed_user)
    assert (await svc.update_user(uid, phone_number=PHONE)).success
    assert (await svc.delete_user(uid)).success
    assert await superuser_conn.fetchval("SELECT phone_number FROM users WHERE id = $1", uid) is None


async def test_ws14_f7_a_page_has_the_number_only_with_the_consent(us, cpm_default, seed_user) -> None:
    vo, svc, uid = us.mod("domain.value_objects"), _service(us), await _account(seed_user)
    assert (await svc.update_user(uid, phone_number=PHONE)).success
    assert (await svc.get_care_team(uid)).contact_phone_e164 is None
    with acting_as_user(uid):
        assert (await svc.record_consent(uid, vo.ConsentType.CRISIS_CONTACT, True, "1.0")).success
    assert (await svc.get_care_team(uid)).contact_phone_e164 == PHONE


async def test_ws14_f7_the_end_of_an_assignment_counts_at_once(us, cpm_default, seed_user) -> None:
    svc, checker = _service(us), PostgresSubjectAccessChecker()
    patient = await _account(seed_user)
    clinician, other = [await _account(seed_user, role="clinician") for _ in range(2)]
    for one in (clinician, other):
        assert (await svc.assign_patient(one, patient, uuid4(), "admin")).success
    assert await checker.is_assigned(str(clinician), str(patient)) is True
    assert (await svc.unassign_patient(clinician, patient, uuid4(), "admin")).success
    assert await checker.is_assigned(str(clinician), str(patient)) is False
    assert [one.user_id for one in (await svc.get_care_team(patient)).clinicians] == [other]
    assert (await svc.unassign_patient(clinician, patient, uuid4(), "admin")).error_code == "ASSIGNMENT_NOT_FOUND"


async def test_ws14_f7_the_lists_page_through_in_the_order_of_the_dates(us, cpm_default, seed_user) -> None:
    svc, clinician = _service(us), await _account(seed_user, role="clinician")
    patients = [await _account(seed_user) for _ in range(3)]
    for patient in patients:
        assert (await svc.assign_patient(clinician, patient, uuid4(), "admin")).success
    pages = [await svc.list_assignments(clinician_id=clinician, limit=2, offset=offset) for offset in (0, 2)]
    assert [one.patient_id for page in pages for one in page] == patients
    assert [(one.clinician_id, one.patient_id) for one in await svc.list_assignments(patient_id=patients[1], limit=10)] == [
        (clinician, patients[1])]


async def test_ws14_f7_an_operator_changes_the_number_of_a_clinician(us, pg_migrated, cpm_default, superuser_conn,
                                                                     seed_user) -> None:
    """The command as it runs in the image: the next page has the new number, and the trail has who and whose, not which."""
    svc = _service(us)
    clinician, patient = await _account(seed_user, role="clinician", phone_number=PHONE), await _account(seed_user)
    assert (await svc.assign_patient(clinician, patient, uuid4(), "admin")).success
    before = await superuser_conn.fetchval("SELECT coalesce(max(chain_seq), 0) FROM audit_events")

    def run(user_id, *more: str):
        parts = urlsplit(pg_migrated.dsn_app)
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
        env.update(PYTHONPATH=os.pathsep.join([str(SERVICE), str(REPO), str(REPO / "src")]), ENVIRONMENT="test",
                   POSTGRES_HOST=parts.hostname, POSTGRES_PORT=str(parts.port), POSTGRES_USER=unquote(parts.username),
                   POSTGRES_PASSWORD=unquote(parts.password), POSTGRES_DATABASE=parts.path.lstrip("/"),
                   POSTGRES_SSL_MODE="disable", AUDIT_HMAC_KEY="k" * 40, **{name: os.environ[name] for name in ENCRYPTION})
        return subprocess.run([sys.executable, "-m", "scripts.provision_clinician", "set-phone", "--user-id", str(user_id),
                               "--phone", "+15555550177", "--operator", "op.one", *more],
                              cwd=SERVICE, env=env, capture_output=True, text=True, timeout=120)

    async def paged():
        return [one.phone_e164 for one in (await svc.get_care_team(patient)).clinicians]

    shown = run(clinician)
    assert (shown.returncode, await paged()) == (0, [PHONE]), shown.stderr[-800:]
    refused = run(patient, "--confirm")
    assert (refused.returncode, refused.stdout) == (2, "")
    done = run(clinician, "--confirm")
    assert done.returncode == 0 and "result=changed" in done.stdout.splitlines(), done.stderr[-800:]
    assert "55555501" not in done.stdout + done.stderr
    assert await paged() == ["+15555550177"]
    assert (await superuser_conn.fetchval("SELECT phone_number FROM users WHERE id = $1", clinician)).startswith("enc:")
    rows = await superuser_conn.fetch(
        "SELECT actor_id, action, outcome, subject_user_id FROM audit_events WHERE chain_seq > $1 ORDER BY chain_seq", before)
    assert [tuple(row) for row in rows if row["action"] == "set_staff_phone"] == [
        ("op.one", "set_staff_phone", outcome, clinician) for outcome in ("partial", "success")]
