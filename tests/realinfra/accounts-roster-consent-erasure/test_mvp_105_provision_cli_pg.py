"""MVP-105: the CLI, run as it runs in the user-service image, provisions an on-call clinician as solace_app."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import UUID, uuid4

import pytest

from solace_security.audit_runtime import AuditKeyring, verify_chain_on
from solace_security.phi_codec import get_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
REPO = Path(__file__).resolve().parents[3]
# ``python -m`` puts the working directory before PYTHONPATH. From the repository root ``src`` would be the shared
# package without user-service's modules; the image merges the two under /app/src.
SERVICE = REPO / "services" / "user-service"
ENCRYPTION = ("ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "ENCRYPTION_KEY_ID")


def _env(pg_migrated) -> dict[str, str]:
    parts = urlsplit(pg_migrated.dsn_app)
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
    env.update(PYTHONPATH=os.pathsep.join([str(SERVICE), str(REPO), str(REPO / "src")]),
               ENVIRONMENT="test", POSTGRES_HOST=parts.hostname, POSTGRES_PORT=str(parts.port),
               POSTGRES_USER=unquote(parts.username), POSTGRES_PASSWORD=unquote(parts.password),
               POSTGRES_DATABASE=parts.path.lstrip("/"), POSTGRES_SSL_MODE="disable",
               USER_SERVICE_FRONTEND_URL="https://app.example.test",
               **{name: os.environ[name] for name in ENCRYPTION})  # set by the autouse phi_codec fixture
    return env


def _hash(email: str) -> str:
    """How the address is found: the column itself holds ciphertext (MVP-218)."""
    return get_phi_codec().search_hash(email, purpose="users.email")


def _command(email: str, *extra: str) -> list[str]:
    return [sys.executable, "-m", "scripts.provision_clinician", "--email", email, "--display-name",
            "Dr Provisioned", "--phone", "+15555550123", *extra]


def _provision(pg_migrated, email: str, *extra: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(_command(email, *extra), cwd=SERVICE, env=_env(pg_migrated) | env,
                          capture_output=True, text=True, timeout=120)


async def test_mvp_105_cli_provisions_an_on_call_clinician(pg_migrated, superuser_conn) -> None:
    email = f"clin-{uuid4().hex[:8]}@test.invalid"
    out = _provision(pg_migrated, email, "--on-call", "--backup")
    assert out.returncode == 0, out.stderr[-500:]
    lines = out.stdout.splitlines()
    assert len(lines) == 2 and email not in out.stdout + out.stderr
    uid = UUID(lines[0].removeprefix("user_id="))
    token = parse_qs(urlsplit(lines[1].removeprefix("set_password_url=")).query)["token"][0]
    row = await superuser_conn.fetchrow(
        "SELECT role, status, email_verified, is_on_call, is_backup FROM users WHERE id = $1", uid)
    assert dict(row) == {"role": "clinician", "status": "active", "email_verified": True, "is_on_call": True,
                         "is_backup": True}
    tok = await superuser_conn.fetchrow("SELECT purpose, expires_at - created_at AS ttl FROM account_tokens "
                                        "WHERE token_hash = $1", hashlib.sha256(token.encode()).hexdigest())
    assert tok["purpose"] == "account_setup" and timedelta(hours=71) < tok["ttl"] <= timedelta(hours=72)
    # Beyond the brief's block: the logs are on stderr, and hold neither the token nor the phone number.
    assert "privileged_account_provisioned" in out.stderr
    assert all(isinstance(json.loads(line), dict) for line in out.stderr.splitlines())  # the service's JSON chain
    assert token not in out.stderr and "5555550123" not in out.stderr


async def test_mvp_105_cli_assigns_a_patient_and_refuses_the_same_email_again(
        pg_migrated, superuser_conn, seed_user) -> None:
    email = f"clin-{uuid4().hex[:8]}@test.invalid"
    patient = await seed_user(role="user", status="active", locale="en-US")
    unknown = _provision(pg_migrated, email, "--assign", str(uuid4()))
    assert (unknown.returncode, unknown.stdout) == (2, "")
    first = _provision(pg_migrated, email, "--assign", str(patient))
    assert first.returncode == 0, first.stderr[-500:]
    uid = UUID(first.stdout.splitlines()[0].removeprefix("user_id="))
    assert await superuser_conn.fetchval(
        "SELECT count(*) FROM clinician_patient_assignments WHERE clinician_id = $1 AND patient_id = $2", uid, patient) == 1
    again = _provision(pg_migrated, email)
    assert (again.returncode, again.stdout) == (3, "") and email not in again.stderr


async def test_mvp_105_cli_leaves_its_rows_in_the_audit_chain(pg_migrated, superuser_conn, seed_user, cpm_default) -> None:
    """WS-14.18: both rows are in the table when the command ends, name no person, and verify."""
    patient = await seed_user(role="user", status="active", locale="en-US")
    key = secrets.token_hex(32)
    before = await superuser_conn.fetchval("SELECT coalesce(max(chain_seq), 0) FROM audit_events")
    out = _provision(pg_migrated, f"clin-{uuid4().hex[:8]}@test.invalid", "--on-call", "--assign", str(patient),
                     AUDIT_HMAC_KEY=key)
    assert out.returncode == 0 and len(out.stdout.splitlines()) == 2, out.stderr[-500:]
    assert "provision_audit_not_configured" not in out.stderr and key not in out.stderr
    clinician = UUID(out.stdout.splitlines()[0].removeprefix("user_id="))
    rows = [dict(row) for row in await superuser_conn.fetch(
        "SELECT chain_seq, event_type, writer_service, actor_type, actor_id, outcome, subject_user_id, resource_id,"
        " details::text AS details FROM audit_events WHERE chain_seq > $1 ORDER BY chain_seq", before)]
    first = rows[0].pop("chain_seq")
    last = rows[1].pop("chain_seq")
    cli = {"writer_service": "user-service", "actor_type": "system", "actor_id": "provision_clinician_cli",
           "outcome": "success", "resource_id": str(clinician)}
    assert [row | {"details": json.loads(row["details"])} for row in rows] == [
        {"event_type": "admin_clinician_provisioned", "subject_user_id": clinician,
         "details": {"role": "clinician", "on_call": True, "backup": False}, **cli},
        {"event_type": "admin_assignment_changed", "subject_user_id": patient, "details": {"role": "clinician"}, **cli},
    ]
    checked = await verify_chain_on(cpm_default, AuditKeyring.from_keys(key), start_seq=first, end_seq=last)
    assert (checked.ok, checked.checked) == (True, 2)


async def test_mvp_105_cli_reports_an_unreachable_database_in_one_plain_line(pg_migrated) -> None:
    out = _provision(pg_migrated, "clin-x@test.invalid", POSTGRES_PORT="1")
    assert (out.returncode, out.stdout) == (1, "")
    assert out.stderr.splitlines()[-1].startswith("provision_clinician: ")
    assert "Traceback" not in out.stderr and "clin-x" not in out.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="SIGINT cannot be sent to one child process on Windows")
async def test_mvp_105_ctrl_c_while_the_token_is_issued_leaves_no_account(pg_migrated, superuser_conn) -> None:
    email = f"clin-{uuid4().hex[:8]}@test.invalid"
    rows = "SELECT count(*) FROM users WHERE email_hash = $1"
    async with superuser_conn.transaction():
        await superuser_conn.execute("LOCK TABLE account_tokens IN ACCESS EXCLUSIVE MODE")  # the slow database
        run = subprocess.Popen(_command(email, "--on-call"), cwd=SERVICE, env=_env(pg_migrated),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            async with asyncio.timeout(60):
                while not await superuser_conn.fetchval(rows, _hash(email)):
                    await asyncio.sleep(0.05)
                while not await superuser_conn.fetchval(
                        "SELECT count(*) FROM pg_locks WHERE NOT granted AND relation = 'account_tokens'::regclass"):
                    await asyncio.sleep(0.05)
            run.send_signal(signal.SIGINT)
        except BaseException:
            run.kill()
            raise
    out, err = await asyncio.to_thread(run.communicate, timeout=60)
    assert (run.returncode, out) == (1, ""), err[-500:]
    assert err.splitlines()[-1] == "provision_clinician: interrupted; no account was created"
    assert "Traceback" not in err and email not in err
    assert await superuser_conn.fetchval(rows, _hash(email)) == 0
    assert _provision(pg_migrated, email).returncode == 0


@pytest.mark.skipif(sys.platform == "win32", reason="SIGINT cannot be sent to one child process on Windows")
async def test_mvp_105_a_second_ctrl_c_during_the_removal_ends_the_run_with_a_plain_warning(
        pg_migrated, superuser_conn) -> None:
    email = f"clin-{uuid4().hex[:8]}@test.invalid"
    waiting = "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND query ILIKE $1"
    async with superuser_conn.transaction():
        # Blocks the token insert, then the removal, whose cascade needs the same table.
        await superuser_conn.execute("LOCK TABLE account_tokens IN ACCESS EXCLUSIVE MODE")
        run = subprocess.Popen(_command(email, "--on-call"), cwd=SERVICE, env=_env(pg_migrated),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            for statement in ("%INSERT INTO %account_tokens%", "%DELETE FROM %users%"):
                async with asyncio.timeout(60):
                    while not await superuser_conn.fetchval(waiting, statement):
                        await asyncio.sleep(0.05)
                        await superuser_conn.execute("SELECT pg_stat_clear_snapshot()")  # cached per transaction
                run.send_signal(signal.SIGINT)
            out, err = await asyncio.to_thread(run.communicate, timeout=60)  # ends while the database still blocks
        except BaseException:
            run.kill()
            raise
    assert (run.returncode, out) == (1, ""), err[-500:]
    assert err.splitlines()[-1] == ("provision_clinician: interrupted; an account may exist: rerun, "
                                    "and see the runbook if it exits 3")
    assert "Traceback" not in err and email not in err
    assert await superuser_conn.fetchval("SELECT count(*) FROM users WHERE email_hash = $1", _hash(email)) == 1
    assert _provision(pg_migrated, email).returncode == 3


async def test_mvp_105_a_failed_token_insert_leaves_no_row_and_the_link_works_once(
        us, cpm_default, superuser_conn, monkeypatch) -> None:
    pg = us.mod("infrastructure.postgres_repository")
    passwords = us.mod("infrastructure.password_service")
    role = us.mod("domain.value_objects").UserRole.CLINICIAN
    tokens = pg.PostgresAccountTokenRepository()
    svc = us.mod("domain.service").UserService(
        user_repository=pg.PostgresUserRepository(), preferences_repository=pg.PostgresUserPreferencesRepository(),
        account_token_repository=tokens, password_service=passwords.PasswordService())
    email = f"clin-{uuid4().hex[:8]}@test.invalid"
    account = {"email": email, "display_name": "Dr", "phone_e164": "+15555550123", "role": role, "on_call": True}

    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    with monkeypatch.context() as patch:
        patch.setattr(tokens, "issue", broken)
        failed = await svc.provision_privileged_account(**account)
    assert (failed.error_code, failed.user_id) == ("PROVISION_FAILED", None)
    assert await superuser_conn.fetchval("SELECT count(*) FROM users WHERE email_hash = $1", _hash(email)) == 0

    made = await svc.provision_privileged_account(**account)
    assert made.success and (await svc.provision_privileged_account(**account)).error_code == "EMAIL_EXISTS"
    assert await superuser_conn.fetchval("SELECT count(*) FROM user_preferences WHERE user_id = $1", made.user_id) == 1
    new_hash = passwords.PasswordService().hash_password("NewPassw0rd")
    assert (await svc.complete_account_setup(made.setup_token, new_hash)).success
    assert (await svc.complete_account_setup(made.setup_token, "other")).error_code == "INVALID_TOKEN"
    stored = await superuser_conn.fetchrow("SELECT password_hash, is_on_call FROM users WHERE id = $1", made.user_id)
    assert dict(stored) == {"password_hash": new_hash, "is_on_call": True}
