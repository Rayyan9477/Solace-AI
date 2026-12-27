"""WS-13.F6 on Postgres: a change whose COMMIT got no answer has its row, and the operator's command leaves its rows.

A private database: other suites write to the shared one with their own keys, and this chain must verify as a whole.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import asyncpg
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_security import audit_runtime
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from src import api, crisis_lookup
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
REPO = Path(__file__).resolve().parents[3]
# ``python -m`` puts the working directory first: from the repository root ``src`` would be the shared package.
SERVICE = REPO / "services" / "notification-service"
ALERTS = "/api/v1/notifications/crisis-alerts"
CLINICIAN, KEY = str(uuid4()), "k" * 40


@pytest_asyncio.fixture(loop_scope="session")
async def db(pg_migrated, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the audit settings read a .env from the working directory
    monkeypatch.setenv("AUDIT_HMAC_KEY", KEY)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    db = await pg_migrated.create_database(f"audit13f6_{uuid4().hex[:8]}")
    audit_runtime.reset_audit_runtime()
    await audit_runtime.configure_service_audit("notification-service", db.app_pool)
    yield db
    audit_runtime.reset_audit_runtime()


@pytest_asyncio.fixture(loop_scope="session")
async def lossy_pool(db):
    """A pool behind a relay that takes the server's answer to COMMIT and then cuts the line, as a failing network does."""
    parts, relayed = urlsplit(db.dsn_app), set()

    async def relay(reader, writer) -> None:
        relayed.add(asyncio.current_task())
        up_reader, up_writer = await asyncio.open_connection(parts.hostname, parts.port)
        committing = asyncio.Event()

        async def upwards() -> None:
            while data := await reader.read(65536):
                if b"COMMIT" in data:
                    committing.set()
                up_writer.write(data)
                await up_writer.drain()

        async def downwards() -> None:
            while data := await up_reader.read(65536):
                if committing.is_set():
                    return  # the server has committed: this is its answer
                writer.write(data)
                await writer.drain()

        halves = [asyncio.create_task(upwards()), asyncio.create_task(downwards())]
        try:
            await asyncio.wait(halves, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for half in halves:
                half.cancel()
            writer.close()
            up_writer.close()

    server = await asyncio.start_server(relay, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    pool = await asyncpg.create_pool(
        host="127.0.0.1", port=port, user=unquote(parts.username), password=unquote(parts.password),
        database=parts.path.lstrip("/"), ssl=False, min_size=1, max_size=1)
    yield pool
    pool.terminate()
    server.close()
    await asyncio.gather(*relayed, return_exceptions=True)


async def _superuser(db, sql: str, *args) -> list[dict]:
    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        return [dict(row) for row in await conn.fetch(sql, *args)]
    finally:
        await conn.close()


async def _trail(db) -> list[dict]:
    rows = await _superuser(db, "SELECT event_type, outcome, action, actor_type, actor_id, resource_type, resource_id,"
                                " subject_user_id::text AS subject, details::text AS details FROM audit_events"
                                " ORDER BY chain_seq")
    return [row | {"details": json.loads(row["details"])} for row in rows]


async def test_ws13_f6_an_acknowledgement_that_was_committed_without_an_answer_is_in_the_trail(db, lossy_pool) -> None:
    clock, repo = FixedClock(), PostgresCrisisAlertRepository(db.app_pool)
    episode = await contract.open_episode(repo, clock)
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = PostgresCrisisAlertRepository(lossy_pool), clock
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=CLINICIAN, token_type=TokenType.ACCESS, roles=["clinician"], permissions=[], mfa=True)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        path = f"{ALERTS}/{episode.alert_id}/acknowledge"
        assert (await client.post(path)).status_code == 500
        assert (await repo.get(episode.alert_id)).status == "acknowledged"  # stored, whatever the caller was told
        app.state.crisis_alerts = repo
        assert (await client.post(path)).status_code == 200                 # the repeat finds it done: a read that names the patient (WS-13.16)
    assert await _trail(db) == [{
        "event_type": "phi_write", "outcome": "error", "action": "acknowledge", "actor_type": "user",
        "actor_id": CLINICIAN, "resource_type": "crisis_alert", "resource_id": str(episode.alert_id),
        "subject": str(episode.user_id), "details": {"reason_code": "change_unconfirmed"}}, {
        "event_type": "phi_read", "outcome": "success", "action": "acknowledge_repeat", "actor_type": "user",
        "actor_id": CLINICIAN, "resource_type": "crisis_alert", "resource_id": str(episode.alert_id),
        "subject": str(episode.user_id), "details": {}}]


def _look(db, *argv: str, **env: str) -> subprocess.CompletedProcess[str]:
    parts = urlsplit(db.dsn_app)
    base = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
    base.update(PYTHONPATH=os.pathsep.join([str(SERVICE), str(REPO), str(REPO / "src")]), ENVIRONMENT="test",
                POSTGRES_HOST=parts.hostname, POSTGRES_PORT=str(parts.port), POSTGRES_USER=unquote(parts.username),
                POSTGRES_PASSWORD=unquote(parts.password), POSTGRES_DATABASE=parts.path.lstrip("/"),
                POSTGRES_SSL_MODE="disable", AUDIT_HMAC_KEY=KEY)
    return subprocess.run([sys.executable, "-m", "src.crisis_lookup", *argv, "--operator", "j.doe"], cwd=SERVICE,
                          env=base | env, capture_output=True, text=True, timeout=120)


def _cells(out: str) -> list[list[str]]:
    _, _, *lines, _ = out.splitlines()
    return [[cell.strip() for cell in line.split("|")] for line in lines]


async def test_ws13_f6_the_command_shows_what_psql_shows_and_names_every_patient_first(db) -> None:
    clock, repo = FixedClock(), PostgresCrisisAlertRepository(db.app_pool)
    first, second = [await contract.open_episode(repo, clock) for _ in range(2)]
    parked, unread = uuid4(), uuid4()
    for letter, user in ((parked, first.user_id), (unread, None)):
        await _superuser(
            db, "INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, user_id, error_message,"
                " error_type, is_retriable) VALUES ($1, 'solace-group-notifications', 't', 't', $2, 'synthetic',"
                " 'ValueError', false)", letter, user)

    alerts = _look(db, "open-alerts")
    assert alerts.returncode == 0, alerts.stderr[-800:]
    assert {(row[0], row[1]) for row in _cells(alerts.stdout)} == {
        (str(e.alert_id), str(e.user_id)) for e in (first, second)}
    letters = _look(db, "dead-letters")
    assert letters.returncode == 0, letters.stderr[-800:]
    assert {(row[0], row[2], row[5]) for row in _cells(letters.stdout)} == {
        (str(parked), str(first.user_id), "f"), (str(unread), "", "f")}
    for run, view in ((alerts, "open-alerts"), (letters, "dead-letters")):
        assert tuple(cell.strip() for cell in run.stdout.splitlines()[0].split("|")) == crisis_lookup.VIEWS[view].columns
        assert all(isinstance(json.loads(line), dict) for line in run.stderr.splitlines())  # logs only, and no secret
        assert KEY not in run.stderr

    rows = await _trail(db)
    assert {(r["event_type"], r["outcome"], r["actor_type"], r["actor_id"]) for r in rows} == {
        ("phi_read", "success", "user", "operator:j.doe")}
    assert [(r["action"], r["resource_type"], r["details"]) for r in rows] == [
        ("crisis_lookup open-alerts", "crisis_alert", {"count": 1})] * 2 + [
        ("crisis_lookup dead-letters", "event_dead_letter", {"count": 1})]
    assert {r["subject"] for r in rows[:2]} == {str(first.user_id), str(second.user_id)}
    assert rows[2]["subject"] == str(first.user_id)
    result = await audit_runtime.verify_chain()
    assert result.ok is True and result.checked == 3


async def test_ws13_f6_without_the_trail_the_command_shows_nothing_but_in_an_emergency(db) -> None:
    episode = await contract.open_episode(PostgresCrisisAlertRepository(db.app_pool), FixedClock())
    await _superuser(db, "REVOKE INSERT ON audit_events FROM PUBLIC, solace_app")
    refused = _look(db, "open-alerts")
    assert (refused.returncode, refused.stdout) == (1, "")
    assert "nothing is shown" in refused.stderr.splitlines()[-1] and str(episode.user_id) not in refused.stderr
    shown = _look(db, "open-alerts", "--emergency")
    assert shown.returncode == 3 and str(episode.user_id) in shown.stdout
    *logs, last = shown.stderr.splitlines()
    [lost] = [line for line in map(json.loads, logs) if line["event"] == "audit_write_failed"]
    assert (lost["user_id"], lost["operator"], lost["view"]) == (str(episode.user_id), "j.doe", "open-alerts")
    assert "incident record" in last
    assert await _trail(db) == []


async def test_ws13_f6_the_command_refuses_an_unsafe_strict_shell(db) -> None:
    run = _look(db, "open-alerts", ENVIRONMENT="production", NOTIFICATION_SERVICE_ENV="production")
    assert (run.returncode, run.stdout) == (1, "") and await _trail(db) == []
