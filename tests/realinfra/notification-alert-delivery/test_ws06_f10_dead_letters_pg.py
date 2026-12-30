"""WS-06.F10 on Postgres, as ``solace_app``: a parked dead letter is listed, sent again or closed, and the trail says by whom.

A private database: other suites write to the shared one with their own keys, and this chain must verify as a whole.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio

from solace_events.dead_letter import DeadLetterRecord
from solace_events.postgres_stores import PostgresDLQStore
from solace_events.reaper import DLQReaper
from solace_security import audit_runtime
from src.consumers import NOTIFICATION_GROUP
from src.domain.episodes import CrisisEpisode
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
REPO = Path(__file__).resolve().parents[3]
# ``python -m`` puts the working directory first: from the repository root ``src`` would be the shared package.
SERVICE = REPO / "services" / "notification-service"
KEY, SECRET = "k" * 40, "synthetic words of a patient"
NOW = datetime.now(UTC).replace(microsecond=0)
MINUTE = timedelta(minutes=1)


@pytest_asyncio.fixture(loop_scope="session")
async def db(pg_migrated, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the audit settings read a .env from the working directory
    monkeypatch.setenv("AUDIT_HMAC_KEY", KEY)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    db = await pg_migrated.create_database(f"letters06f10_{uuid4().hex[:8]}")
    audit_runtime.reset_audit_runtime()
    await audit_runtime.configure_service_audit("notification-service", db.app_pool)
    yield db
    audit_runtime.reset_audit_runtime()


def _command(db, *argv) -> subprocess.CompletedProcess[str]:
    parts = urlsplit(db.dsn_app)
    env = {k: os.environ[k] for k in ("PATH", "TEMP", "TMP") if k in os.environ}
    env.update(PYTHONPATH=os.pathsep.join([str(SERVICE), str(REPO), str(REPO / "src")]), ENVIRONMENT="test",
               POSTGRES_HOST=parts.hostname, POSTGRES_PORT=str(parts.port), POSTGRES_USER=unquote(parts.username),
               POSTGRES_PASSWORD=unquote(parts.password), POSTGRES_DATABASE=parts.path.lstrip("/"),
               POSTGRES_SSL_MODE="disable", AUDIT_HMAC_KEY=KEY)
    return subprocess.run([sys.executable, "-m", "src.dead_letters", *map(str, argv), "--operator", "j.doe"], cwd=SERVICE,  # noqa: S603
                          env=env, capture_output=True, text=True, timeout=120, check=False)


def _cells(run) -> dict[UUID, dict[str, str]]:
    assert run.returncode == 0, run.stderr[-800:]
    head, _, *lines, _ = ([cell.strip() for cell in line.split("|")] for line in run.stdout.splitlines())
    rows = [dict(zip(head, line, strict=True)) for line in lines]
    return {UUID(row["id"]): row for row in rows}


async def _letter(db, user=None, *, group=NOTIFICATION_GROUP, level="CRITICAL", at=NOW, turn=None, **changed) -> DeadLetterRecord:
    user, event = user or uuid4(), uuid4()
    record = DeadLetterRecord(**{
        "original_topic": "solace.safety", "dlq_topic": "solace.safety.dlq", "event_type": "safety.crisis.detected",
        "event_id": event, "user_id": user, "consumer_group": group, "error_message": "x", "error_type": "ConnectionError",
        "is_retriable": False, "redrive_count": 10, "resolution_notes": "redrive budget spent",
        "original_event": {
            "event_type": "safety.crisis.detected", "user_id": str(user), "session_id": None, "crisis_level": level,
            "trigger_indicators": [SECRET], "detection_layer": 1, "confidence": "0.9", "escalation_action": "page_on_call",
            "metadata": {"event_id": str(event), "timestamp": at.isoformat(), "correlation_id": str(turn or uuid4()),
                         "source_service": "safety-service", "version": 1, "causation_id": None}}} | changed)
    await PostgresDLQStore(db.app_pool).save(record)
    return record


async def _episode(db, user, *, first=NOW, last=NOW, level="CRITICAL", paged=True, **changed) -> CrisisEpisode:
    repo = PostgresCrisisAlertRepository(db.app_pool)
    episode = CrisisEpisode(**{
        "alert_id": uuid4(), "user_id": user, "opened_at": first, "first_detected_at": first, "last_event_at": last,
        "max_level": level, "correlation_ids": [uuid4()], "pages_requested": 1, "page_count": int(paged)} | changed)
    async with repo.transaction() as tx:
        await repo.insert(tx, episode)
    return episode


async def _all(db, sql, *args) -> list[dict]:
    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        return [dict(row) for row in await conn.fetch(sql, *args)]
    finally:
        await conn.close()


async def test_a_page_counts_only_for_the_episode_and_the_level_of_the_crisis(db) -> None:
    expected: dict[UUID, str] = {}

    async def case(went_out: str, *, letter=None, episode=None, user=None) -> None:
        user = user or uuid4()
        if episode is not None:
            await _episode(db, user, **episode)
        expected[(await _letter(db, user, **(letter or {}))).id] = went_out

    turn, pseudonym = uuid4(), uuid4()
    await case("f")                                                                       # nobody heard of the person
    await case("t", episode={})
    await case("f", episode={"paged": False})                                             # an alert, but no clinician got it
    await case("t", episode={"last": NOW + 60 * MINUTE}, letter={"at": NOW + 70 * MINUTE})  # within the window after the last
    await case("t", episode={}, letter={"at": NOW - 10 * MINUTE})                         # handled late: detected just before it
    await case("f", episode={}, letter={"at": NOW + 20 * MINUTE})                         # another episode
    await case("f", episode={}, letter={"at": NOW - 20 * MINUTE})
    await case("f", episode={"level": "HIGH"})                                            # nobody saw that it is CRITICAL
    await case("t", episode={"level": "HIGH"}, letter={"level": "HIGH"})
    await case("f", episode={"pages_requested": 2})                                       # the page for the rise did not arrive
    await case("t", episode={"pages_requested": 2, "repage_count": 1})                    # only a re-page did not
    await case("f", episode={"status": "resolved", "resolved_at": NOW - MINUTE, "last": NOW - 5 * MINUTE,
                             "first": NOW - 9 * MINUTE})                                  # a new crisis after the end
    await case("t", episode={"first": NOW - 300 * MINUTE, "last": NOW - 300 * MINUTE, "correlation_ids": [turn]},
               letter={"turn": turn})                                                     # the same turn, at any time
    await _episode(db, pseudonym, first=NOW - 300 * MINUTE, last=NOW - 300 * MINUTE, correlation_ids=[(late := uuid4())])
    await _all(db, "UPDATE crisis_alerts SET pseudonymized_at = now() WHERE user_id = $1", pseudonym)
    await case("t", letter={"turn": late})                                                # the account is closed
    await case("", letter={"level": "ELEVATED"}, episode={})                              # not a crisis
    rows = _cells(_command(db, "list"))
    assert {row_id: row["page_went_out"] for row_id, row in rows.items()} == expected


async def test_a_parked_crisis_is_sent_again_and_handled_and_the_rest_is_left_alone(db) -> None:
    waiting, paged_user = await _letter(db), uuid4()
    await _episode(db, paged_user)
    paged = await _letter(db, paged_user)
    other_group = await _letter(db, group="solace-group-analytics")
    retried = await _letter(db, is_retriable=True, redrive_count=2)

    listed = _command(db, "list")
    assert set(_cells(listed)) == {waiting.id, paged.id, other_group.id}  # one that is still tried is not parked
    dry = _command(db, "send-again", "--group", NOTIFICATION_GROUP)
    assert {row["result"] for row in _cells(dry).values()} == {"would be sent again", "held back: a page went out"}
    assert {row["is_retriable"] for row in await _all(
        db, "SELECT is_retriable FROM event_dead_letter WHERE id <> $1", retried.id)} == {False}

    done = _command(db, "send-again", "--group", NOTIFICATION_GROUP, "--confirm")
    assert {row_id: row["result"] for row_id, row in _cells(done).items()} == {
        waiting.id: "sent again", paged.id: "held back: a page went out"}
    handled = []

    async def handle(event) -> None:
        handled.append(event.user_id)

    reaper = DLQReaper(PostgresDLQStore(db.app_pool), handlers={NOTIFICATION_GROUP: {"safety.crisis.detected": handle}})
    await reaper.run_once()
    assert waiting.user_id in handled and paged_user not in handled
    states = {row["id"]: (row["resolved"], row["is_retriable"]) for row in await _all(
        db, "SELECT id, resolved, is_retriable FROM event_dead_letter")}
    assert states[waiting.id] == (True, True) and states[paged.id] == states[other_group.id] == (False, False)

    # Another turn of an alert that is open and recent: the pager only notes it.
    assert _cells(_command(db, "send-again", "--id", paged.id, "--although-paged", "--confirm"))[paged.id]["result"] == (
        "sent again, but pages nobody: it joins an open alert")
    for run in (listed, dry, done):
        assert SECRET not in run.stdout + run.stderr and KEY not in run.stderr
        assert all(isinstance(json.loads(line), dict) for line in run.stderr.splitlines() if not line.startswith("dead_letters: "))
    changes = await _all(db, "SELECT action, actor_id, resource_type, resource_id, subject_user_id, details::text AS details "
                             "FROM audit_events WHERE event_type = 'admin_action' ORDER BY chain_seq")
    assert [(r["action"], r["actor_id"], r["resource_type"], r["resource_id"], r["subject_user_id"], json.loads(r["details"]))
            for r in changes] == [
        ("dead_letters send-again", "operator:j.doe", "event_dead_letter", str(waiting.id), waiting.user_id,
         {"service": NOTIFICATION_GROUP}),
        ("dead_letters send-again", "operator:j.doe", "event_dead_letter", str(paged.id), paged_user,
         {"service": NOTIFICATION_GROUP, "reason_code": "although-paged"})]
    assert (await audit_runtime.verify_chain()).ok is True


async def test_the_turn_of_an_alert_is_never_said_to_be_paged_again(db) -> None:
    turn, other, user = uuid4(), uuid4(), uuid4()
    await _episode(db, user, first=NOW - 300 * MINUTE, last=NOW - 300 * MINUTE, level="HIGH", correlation_ids=[turn])
    same = await _letter(db, user, level="HIGH", turn=turn)
    rise = await _letter(db, user, turn=turn)
    old = await _letter(db, other, at=NOW - 300 * MINUTE)
    await _episode(db, other, first=NOW - 300 * MINUTE, last=NOW - 300 * MINUTE)
    run = _command(db, "send-again", "--group", NOTIFICATION_GROUP, "--although-paged", "--confirm")
    assert {row_id: row["result"] for row_id, row in _cells(run).items()} == {
        same.id: "held back: this turn has an alert already, so sending it again pages nobody",
        rise.id: "sent again", old.id: "sent again"}  # a higher level, and an alert that has ended: both are paged
    assert "1 of them page nobody: phone the clinician" in run.stderr.splitlines()[-1]
    changed = await _all(db, "SELECT id FROM event_dead_letter WHERE is_retriable ORDER BY id")
    assert [row["id"] for row in changed] == sorted([rise.id, old.id])


async def test_a_closed_dead_letter_ends_the_alert_and_can_be_purged(db) -> None:
    crisis = await _letter(db)
    unreadable = await _letter(db, original_event=None, raw_payload=SECRET.encode(), event_type=None, event_id=None,
                               user_id=None, resolution_notes="event cannot be read")
    store = PostgresDLQStore(db.app_pool)
    refused = _command(db, "close", "--group", NOTIFICATION_GROUP, "--reason", "not-needed", "--confirm")
    assert {row["result"] for row in _cells(refused).values()} == {"held back: say by-hand once the work is done"}
    assert await store.count_unresolved_by_group([NOTIFICATION_GROUP]) == {NOTIFICATION_GROUP: 2}
    closed = _command(db, "close", "--id", crisis.id, "--id", unreadable.id, "--reason", "by-hand", "--confirm")
    assert {row["result"] for row in _cells(closed).values()} == {"closed"} and SECRET not in closed.stdout + closed.stderr
    assert await store.count_unresolved_by_group([NOTIFICATION_GROUP]) == {NOTIFICATION_GROUP: 0}
    [row] = await _all(db, "SELECT resolved_at, resolution_notes FROM event_dead_letter WHERE id = $1", crisis.id)
    assert row["resolved_at"] is not None and row["resolution_notes"] == "closed by an operator: by-hand"
    again = _command(db, "close", "--id", crisis.id, "--reason", "by-hand", "--confirm")
    assert again.returncode == 1 and "not a parked dead letter" in again.stderr.splitlines()[-1]


async def test_without_the_trail_nothing_changes(db) -> None:
    letter = await _letter(db)
    await _all(db, "REVOKE INSERT ON audit_events FROM PUBLIC, solace_app")
    refused = _command(db, "send-again", "--id", letter.id, "--confirm")
    assert (refused.returncode, refused.stdout) == (1, "") and "nothing was changed" in refused.stderr.splitlines()[-1]
    [row] = await _all(db, "SELECT is_retriable FROM event_dead_letter WHERE id = $1", letter.id)
    assert row["is_retriable"] is False
