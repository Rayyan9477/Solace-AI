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
from solace_events.postgres_stores import PostgresIdempotencyStore
from solace_security import audit_runtime
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from src import api, crisis_lookup
from src.consumers import NOTIFICATION_GROUP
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


async def test_ws13_f9_the_person_is_found_wherever_the_event_was_left(db) -> None:
    """An event that its service could not send: in the outbox first, then a dead letter of the group ``outbox:<service>``."""
    async def letter(group: str, event_type: str, *, resolved: bool = False) -> str:
        user, event = uuid4(), uuid4()
        await _superuser(
            db, "INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, event_type, event_id, user_id,"
                " error_message, error_type, resolved) VALUES ($1, $2, 't', 't', $3, $4, $5, 'synthetic', 'TimeoutError', $6)",
            uuid4(), group, event_type, event, user, resolved)
        if group.startswith("outbox:"):  # as the publisher leaves it
            await stored(group.removeprefix("outbox:"), "FAILED", event_type, user=user, event=event)
        return str(user)

    async def stored(service: str, status: str, event_type: str = "safety.crisis.detected", *, user=None, event=None) -> str:
        user = user or uuid4()
        await _superuser(
            db, "INSERT INTO event_outbox (id, source_service, event_id, event_type, event_payload, aggregate_id, topic,"
                " partition_key, status, published_at) VALUES ($1, $2, $3, $4, '{}'::jsonb, $5, 'solace.safety', 'k', $6::text,"
                " CASE WHEN $6::text = 'PUBLISHED' THEN now() END)",
            uuid4(), service, event or uuid4(), event_type, user, status)
        return str(user)

    crisis, publishers = "safety.crisis.detected", ("safety-service", "orchestrator-service", "therapy-service", "diagnosis-service")
    gave_up = {await letter(f"outbox:{service}", crisis): f"outbox:{service}" for service in publishers}
    gave_up |= {await letter("outbox:safety-service", "safety.escalation.triggered"): "outbox:safety-service",
                await letter("solace-group-notifications", crisis): "solace-group-notifications"}
    # not a page: another event, another reader of the same event, and one that was sent in the end
    await letter("outbox:memory-service", "memory.stored")
    await letter("solace-group-analytics", crisis)
    await letter("outbox:therapy-service", crisis, resolved=True)
    waiting = {await stored(service, status): (service, status) for service, status in zip(
        publishers, ("PENDING", "PUBLISHING", "PENDING", "FAILED"), strict=True)}  # the last: its dead letter was never written
    done = uuid4()
    await stored("safety-service", "PUBLISHED", event=done)
    await PostgresIdempotencyStore(db.app_pool).mark_processed(done, NOTIFICATION_GROUP)
    await stored("safety-service", "PENDING", "safety.assessment.completed")

    letters, unsent = _look(db, "dead-letters"), _look(db, "unsent-events")
    assert (letters.returncode, unsent.returncode) == (0, 0), letters.stderr[-800:] + unsent.stderr[-800:]
    assert {row[2]: row[7] for row in _cells(letters.stdout)} == gave_up
    assert {row[2]: (row[7], row[4]) for row in _cells(unsent.stdout)} == waiting
    rows = await _trail(db)
    assert [(r["event_type"], r["resource_type"], r["actor_id"]) for r in rows] == [
        ("phi_read", "event_dead_letter", "operator:j.doe")] * 6 + [("phi_read", "event_outbox", "operator:j.doe")] * 4
    assert {r["subject"] for r in rows[:6]} == set(gave_up) and {r["subject"] for r in rows[6:]} == set(waiting)
    assert (await audit_runtime.verify_chain()).ok is True


async def test_ws13_f9_an_event_in_kafka_that_nobody_has_handled_is_shown(db) -> None:
    """Sent, and notification-service was stopped or stands still: no alert, no dead letter, and an outbox row that looks done."""
    async def sent(service: str = "safety-service", event_type: str = "safety.crisis.detected", *, days: int = 0,
                   handled_by: str | None = None, given_up_by: str | None = None) -> tuple[str, str]:
        user, event = uuid4(), uuid4()
        await _superuser(
            db, "INSERT INTO event_outbox (id, source_service, event_id, event_type, event_payload, aggregate_id, topic,"
                " partition_key, status, created_at, published_at) SELECT $1, $2, $3, $4, '{}'::jsonb, $5, 'solace.safety', 'k',"
                " 'PUBLISHED', at, at FROM (SELECT now() - make_interval(days => $6) AS at) AS sent",
            uuid4(), service, event, event_type, user, days)
        if handled_by is not None:
            await PostgresIdempotencyStore(db.app_pool).mark_processed(event, handled_by)
        if given_up_by is not None:
            await _superuser(
                db, "INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, event_type, event_id, user_id,"
                    " error_message, error_type) VALUES ($1, $2, 't', 't', $3, $4, $5, 'synthetic', 'TimeoutError')",
                uuid4(), given_up_by, event_type, event, user)
        return str(user), service

    waiting = {await sent(service) for service in
               ("safety-service", "orchestrator-service", "therapy-service", "diagnosis-service")}
    waiting |= {await sent(event_type="safety.escalation.triggered"), await sent(days=6),
                # what another reader of the topic did with it says nothing about the page
                await sent(handled_by="solace-group-analytics"), await sent(given_up_by="solace-group-analytics")}
    await sent(handled_by=NOTIFICATION_GROUP)
    given_up, _ = await sent(given_up_by=NOTIFICATION_GROUP)          # the other view names this one
    await sent(event_type="safety.assessment.completed")
    await sent(days=8)                                                # longer than Kafka and the outbox keep it

    unsent, letters = _look(db, "unsent-events"), _look(db, "dead-letters")
    assert (unsent.returncode, letters.returncode) == (0, 0), unsent.stderr[-800:] + letters.stderr[-800:]
    assert {(row[2], row[7]) for row in _cells(unsent.stdout)} == waiting and len(_cells(unsent.stdout)) == len(waiting)
    assert {row[4] for row in _cells(unsent.stdout)} == {"PUBLISHED"}
    assert [row[2] for row in _cells(letters.stdout)] == [given_up]
    assert {r["subject"] for r in await _trail(db)} == {user for user, _ in waiting} | {given_up}


async def test_ws13_f9_the_queries_of_the_runbook_run_in_psql_quotes(db) -> None:
    """The fallback for a service that does not run gives the same columns."""
    for view in crisis_lookup.VIEWS.values():
        assert '"' not in view.sql and "$" not in view.sql and "!" not in view.sql  # it stands between double quotes in a shell
        conn = await asyncpg.connect(db.dsn_app, timeout=30)
        try:
            assert tuple(a.name for a in (await conn.prepare(view.sql)).get_attributes()) == view.columns
        finally:
            await conn.close()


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
