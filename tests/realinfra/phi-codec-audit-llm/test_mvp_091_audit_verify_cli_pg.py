"""MVP-091: `python -m solace_security.audit_runtime verify` as a real subprocess against slot 011.

The tests tamper with the trail, so they use a private database: the chain in the session's shared one stays intact.
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
import sys
import uuid
from urllib.parse import unquote, urlsplit

import asyncpg
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

from solace_security import audit_runtime as ar
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import AuditKeyring, AuditWriter
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

pytestmark = [pytest.mark.realinfra, pytest.mark.asyncio(loop_scope="session")]
REPO = pathlib.Path(__file__).resolve().parents[3]
KEY = "audit-key-A-" + "a" * 32
OLD_KEY = "audit-key-B-" + "b" * 32
PATIENT = "11111111-2222-4333-8444-555555555555"
OTHER_USER = "99999999-2222-4333-8444-555555555555"
OK = json.dumps({"ok": True, "first_bad_seq": None})
NOT_CHECKED = json.dumps({"ok": False, "first_bad_seq": None})


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def db(pg_migrated):
    return await pg_migrated.create_database(f"audit091_{uuid.uuid4().hex[:8]}")


@pytest_asyncio.fixture(loop_scope="session")
async def su(db):
    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        await conn.execute("ALTER TABLE audit_events DISABLE TRIGGER audit_events_no_truncate;"
                           " TRUNCATE audit_events RESTART IDENTITY;"
                           " ALTER TABLE audit_events ENABLE TRIGGER audit_events_no_truncate")
        yield conn
    finally:
        await conn.close()


async def _run(db, cwd, command, **overrides):
    dsn = urlsplit(db.dsn_app)
    env = dict(os.environ, ENVIRONMENT="test", AUDIT_HMAC_KEY=KEY, AUDIT_HMAC_RETIRED_KEYS_JSON="[]",
               POSTGRES_HOST=dsn.hostname, POSTGRES_PORT=str(dsn.port), POSTGRES_USER=unquote(dsn.username),
               POSTGRES_PASSWORD=unquote(dsn.password), POSTGRES_DATABASE=unquote(dsn.path.lstrip("/")),
               POSTGRES_SSL_MODE="disable", POSTGRES_MIN_POOL_SIZE="1", POSTGRES_MAX_POOL_SIZE="2",
               PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / "src")]))
    env.update(overrides)
    done = await asyncio.to_thread(
        subprocess.run, [sys.executable, *command], env=env, cwd=str(cwd), capture_output=True, text=True, timeout=120,
    )
    for secret in (env["AUDIT_HMAC_KEY"], OLD_KEY, env["POSTGRES_PASSWORD"]):
        assert secret not in done.stdout + done.stderr
    return done


async def _cli(db, cwd, *args, **overrides):
    done = await _run(db, cwd, ["-m", "solace_security.audit_runtime", "verify", *args], **overrides)
    return done.returncode, done.stdout.strip().splitlines()


async def _write(db, count, key=KEY):
    writer = AuditWriter("svc-0", db.app_pool, AuditKeyring.from_keys(key))
    for i in range(count):
        await writer.write(AuditEventType.PHI_READ, actor_id=f"a-{i}", actor_type="user", action="GET /x",
                           outcome=AuditOutcome.SUCCESS, resource_type="t")


async def _tamper(su, statement):
    """Slot 011 turns UPDATE and DELETE into nothing, also for a superuser."""
    await su.execute("DROP RULE audit_events_no_update ON audit_events; DROP RULE audit_events_no_delete ON audit_events")
    try:
        await su.execute(statement)
    finally:
        await su.execute("CREATE RULE audit_events_no_update AS ON UPDATE TO audit_events DO INSTEAD NOTHING;"
                         " CREATE RULE audit_events_no_delete AS ON DELETE TO audit_events DO INSTEAD NOTHING")


async def test_mvp_091_cli_verifies_detects_tamper_and_resumes(db, su, tmp_path):
    await _write(db, 10)
    assert await _cli(db, tmp_path) == (0, [OK])
    await _tamper(su, "UPDATE audit_events SET actor_id = 'someone-else' WHERE chain_seq = 5")
    assert await _cli(db, tmp_path) == (1, [json.dumps({"ok": False, "first_bad_seq": 5})])
    assert await _cli(db, tmp_path, "--start-seq", "6") == (0, [OK])
    assert await su.fetchval("SELECT count(*) FROM audit_events") == 10  # the check itself writes no row


async def test_mvp_091_cli_reports_on_stderr_and_writes_the_textfile(db, su, tmp_path):
    await _write(db, 3)
    target = tmp_path / "solace_audit.prom"
    done = await _run(db, tmp_path, ["-m", "solace_security.audit_runtime", "verify", "--textfile", str(target)])
    assert (done.returncode, done.stdout) == (0, OK + "\n")
    assert json.loads(done.stderr.strip().splitlines()[-1]) == {
        "event": "audit_chain_verify_cli", "reason": "ok", "checked": 3, "tip_seq": 3,
        "tip_hash": await su.fetchval("SELECT event_hash::text FROM audit_events WHERE chain_seq = 3"),
        "tip_regressed": None, "error": None}
    text = target.read_text(encoding="utf-8")
    assert "solace_audit_chain_verify_ok 1.0" in text
    assert "solace_audit_chain_tip_seq 3.0" in text
    assert [path.name for path in tmp_path.iterdir()] == ["solace_audit.prom"]


async def test_mvp_091_cli_sees_a_deleted_tail_with_the_tip_of_the_run_before(db, su, tmp_path):
    """The numbers are not wound back, so one new row lifts the tip above the old one."""
    async def last_line(*args):
        done = await _run(db, tmp_path, ["-m", "solace_security.audit_runtime", "verify", *args])
        return done.returncode, done.stdout, json.loads(done.stderr.strip().splitlines()[-1])

    await _write(db, 5)
    before = (await last_line())[2]
    expect = ("--expect-tip", f"{before['tip_seq']}:{before['tip_hash']}")
    await _write(db, 1)
    code, _, line = await last_line(*expect)
    assert (code, line["tip_regressed"]) == (0, False)  # the trail has only grown
    await _tamper(su, "UPDATE audit_events SET actor_id = 'someone-else' WHERE chain_seq = 1")
    code, out, line = await last_line(*expect)
    assert (code, json.loads(out)["first_bad_seq"], line["reason"], line["tip_regressed"]) == (
        1, 1, "hash_mismatch", False)
    await _tamper(su, "DELETE FROM audit_events WHERE chain_seq >= 4")
    code, out, line = await last_line(*expect)
    assert (code, json.loads(out)["first_bad_seq"], line["reason"], line["tip_regressed"]) == (
        1, 1, "hash_mismatch", True)  # the damaged row does not hide the cut
    await _tamper(su, "UPDATE audit_events SET actor_id = 'a-0' WHERE chain_seq = 1")
    await _write(db, 1)
    assert await _cli(db, tmp_path) == (0, [OK])
    code, out, line = await last_line(*expect)
    assert (code, json.loads(out)) == (1, {"ok": False, "first_bad_seq": 5})
    assert (line["reason"], line["tip_regressed"]) == ("tip_regressed", True)
    assert line["tip_seq"] > before["tip_seq"]


async def test_mvp_091_cli_needs_the_retired_key_after_a_rotation(db, su, tmp_path):
    await _write(db, 2, OLD_KEY)
    await _write(db, 2)
    assert await _cli(db, tmp_path) == (1, [json.dumps({"ok": False, "first_bad_seq": 1})])
    assert await _cli(db, tmp_path, AUDIT_HMAC_RETIRED_KEYS_JSON=json.dumps([OLD_KEY])) == (0, [OK])


@pytest.mark.parametrize("overrides", [
    {"POSTGRES_PORT": "1"},  # nothing listens there
    {"POSTGRES_PASSWORD": "not-the-password"},
    {"AUDIT_HMAC_KEY": "too-short"},
    {"ENVIRONMENT": "production"},  # strict refuses a connection without TLS, as for a service
])
async def test_mvp_091_cli_that_cannot_check_exits_one(db, su, tmp_path, overrides):
    await _write(db, 1)
    assert await _cli(db, tmp_path, **overrides) == (1, [NOT_CHECKED])


async def test_mvp_091_cli_loads_this_module_once(db, su, tmp_path):
    """The service bootstrap imports this module by name; under ``python -m`` that would be a second copy."""
    code = ("import runpy, sys\n"
            "sys.argv = ['audit_runtime', 'verify']\n"
            "try:\n"
            "    runpy.run_module('solace_security.audit_runtime', run_name='__main__', alter_sys=True)\n"
            "except SystemExit as done:\n"
            "    assert done.code == 0, done.code\n"
            "assert 'solace_security.audit_runtime' not in sys.modules\n"
            "assert 'solace_infrastructure.runtime.bootstrap' not in sys.modules\n")
    done = await _run(db, tmp_path, ["-c", code])
    assert (done.returncode, done.stdout) == (0, OK + "\n"), done.stderr


# --- WS-09.12 on a real table --------------------------------------------------------------------------------------


@pytest_asyncio.fixture(loop_scope="session")
async def configured(db, su, monkeypatch):
    monkeypatch.setenv("AUDIT_HMAC_KEY", KEY)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "")
    ar.reset_audit_runtime()
    await ar.configure_service_audit("user-service", db.app_pool)
    yield
    ar.reset_audit_runtime()


async def _until(condition):
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.02)


async def test_mvp_091_the_verifier_sees_a_deleted_tail_that_the_cli_cannot(db, su, configured, tmp_path):
    await _write(db, 5)
    ar.AUDIT_CHAIN_VERIFY_OK.set(float("nan"))
    stop = asyncio.Event()
    with capture_logs() as logs:
        task = asyncio.create_task(ar.audit_chain_verifier(interval_seconds=0.05, stop_event=stop))
        try:
            await _until(lambda: REGISTRY.get_sample_value("solace_audit_chain_verify_ok") == 1.0)
            await _tamper(su, "DELETE FROM audit_events WHERE chain_seq >= 4")
            await _write(db, 1)
            await _until(lambda: any(entry["event"] == "audit_chain_verify_failed" for entry in logs))
        finally:
            stop.set()
            await asyncio.wait_for(task, 10)
    failure = next(entry for entry in logs if entry["event"] == "audit_chain_verify_failed")
    assert (failure["reason"], failure["first_bad_seq"]) == ("tip_regressed", 5)
    assert await _cli(db, tmp_path) == (0, [OK])


async def test_mvp_091_a_request_leaves_one_row_that_verifies(db, su, configured):
    app = FastAPI()
    phi = ar.audit_phi_access("therapy_notes", subject=lambda request: request.path_params["user_id"])

    @app.get("/patients/{user_id}/notes", dependencies=[Depends(phi)])
    async def read_notes(user_id: str):
        return {"notes": "PHI BODY"}

    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=PATIENT, token_type=TokenType.SERVICE, via_service="orchestrator-service")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get(f"/patients/{PATIENT}/notes")).status_code == 200
    [row] = await su.fetch("SELECT writer_service, event_type, actor_id, actor_type, action, outcome, resource_type,"
                           " subject_user_id::text AS subject, details::text AS details FROM audit_events")
    assert json.loads(row["details"]) == {"method": "GET", "route": "/patients/{user_id}/notes", "status_code": 200,
                                          "via_service": "orchestrator-service"}
    assert tuple(row)[:-1] == ("user-service", "phi_read", "orchestrator-service", "service",
                               "GET /patients/{user_id}/notes", "success", "therapy_notes", PATIENT)
    assert (await ar.verify_chain()).ok is True


async def test_mvp_091_a_refused_service_call_for_another_person_leaves_both_users_in_the_row(db, su, configured):
    app = FastAPI()
    phi = ar.audit_phi_access("therapy_notes", subject=lambda request: request.path_params["user_id"])

    @app.get("/patients/{user_id}/notes", dependencies=[Depends(phi)])
    async def read_notes(user_id: str):
        raise HTTPException(status_code=403)

    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=OTHER_USER, token_type=TokenType.SERVICE, via_service="orchestrator-service")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get(f"/patients/{PATIENT}/notes")).status_code == 403
    [row] = await su.fetch("SELECT actor_id, outcome, subject_user_id::text AS subject,"
                           " details->>'on_behalf_of' AS on_behalf_of FROM audit_events")
    assert tuple(row) == ("orchestrator-service", "denied", PATIENT, OTHER_USER)
    assert (await ar.verify_chain()).ok is True
