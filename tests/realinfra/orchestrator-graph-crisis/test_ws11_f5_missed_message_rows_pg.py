"""WS-11.F5 on real PostgreSQL: the queries of docs/runbooks/alerting.md find the user of a refused message that was not
screened, or whose page failed. The log lines name nobody, so there is no other way to them."""
# ruff: noqa: F811 - the fixtures of another test module are imported, and are arguments here
from __future__ import annotations

import asyncio
import re
import shlex
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import asyncpg
import pytest
import pytest_asyncio
from structlog.testing import capture_logs

from services.orchestrator_service.src import api, main
from services.orchestrator_service.tests.test_mvp_160_refused_chat_message import (  # noqa: F401 - two are fixtures
    BATCH,
    CALM_TEXT,
    CHAT,
    CRISIS_TEXT,
    USER,
    _bearer,
    _client,
    _is_refused,
    edge,
    jwt_manager,
)
from services.orchestrator_service.tests.ws_wire import FakeBuilder, stub_screen
from solace_security import audit_runtime as ar

pytestmark = [pytest.mark.realinfra, pytest.mark.asyncio(loop_scope="session")]

RUNBOOK = Path(__file__).resolve().parents[3] / "docs/runbooks/alerting.md"
OTHER = "9b4e1f5a-0000-4000-8000-000000000009"
LONG = {"message": "We went for a walk today. " * 4_000 + CRISIS_TEXT}  # over 64 KiB
TWO = [{"message": CALM_TEXT}, {"message": CRISIS_TEXT}]


@pytest_asyncio.fixture(loop_scope="session")
async def db(pg_migrated, monkeypatch):
    """A database of its own, in which the orchestrator writes its rows as ``solace_app``."""
    database = await pg_migrated.create_database(f"audit11f5_{uuid.uuid4().hex[:8]}")
    monkeypatch.setenv("AUDIT_HMAC_KEY", "audit-key-A-" + "a" * 32)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "")
    monkeypatch.setattr(api, "screen_local", stub_screen)
    monkeypatch.setattr(api, "_missed_rows", api._MissedRows())
    ar.reset_audit_runtime()
    await ar.configure_service_audit("orchestrator-service", database.app_pool)
    try:
        yield database
    finally:
        ar.reset_audit_runtime()


def _query(section, first, last):
    """The SQL of the section as the shell hands it to psql, with the two times put in."""
    text = RUNBOOK.read_text(encoding="utf-8").split(f"\n## {section}\n", 1)[1].split("\n## ", 1)[0]
    (command,) = re.findall(r"^ *(docker compose exec postgres psql .*)$", text, re.M)
    *_, option, sql = shlex.split(command)
    assert option == "-c"
    return sql.replace("<time of the first line>", first.isoformat()).replace("<time of the last line>", last.isoformat())


async def _find(db, section, first, last=None):
    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        return await conn.fetch(_query(section, first, last or first))
    finally:
        await conn.close()


def _facts(rows, counted="requests"):
    """``counted`` is what the runbook calls the count: a batch is one request, and no number of messages is stored."""
    return sorted((str(row["subject_user_id"]), row["reason"], row[counted]) for row in rows)


async def _send(app, manager, path, body, user=USER):
    async with _client(app) as client:
        answer = await client.post(path, json=body, headers=_bearer(manager, user))
    assert _is_refused(answer)
    return answer


async def test_ws11_f5_the_runbook_finds_who_was_not_screened(db, edge, jwt_manager, monkeypatch) -> None:
    app, started = edge(), datetime.now(UTC)
    with monkeypatch.context() as full:
        full.setattr(main._ScreenPlaces, "take", lambda self, user_id: None)
        first = await _send(app, jwt_manager, CHAT, LONG)
        for _ in range(4):
            await _send(app, jwt_manager, CHAT, LONG)

    async def broken(*args, **kwargs):
        raise RuntimeError(CRISIS_TEXT)
    with monkeypatch.context() as failing, capture_logs() as logs:
        failing.setattr(main, "_crisis_of_refused", broken)
        second = await _send(app, jwt_manager, CHAT, {"message": CRISIS_TEXT}, OTHER)
    assert [e["event"] for e in logs if e["log_level"] == "critical"] == ["rate_limit_refused_message_not_screened"]
    await api.finish_audit_rows()

    rows = await _find(db, "RefusedMessageNotScreened", started, datetime.now(UTC))
    assert _facts(rows) == [(USER, "not_screened_no_place", "1"), (USER, "not_screened_no_place", "4"),
                            (OTHER, "not_screened_failed", "1")]
    # Each line has the request_id of its row, but for the rest of a flood.
    assert {first.headers["X-Request-ID"], second.headers["X-Request-ID"]} <= {row["request_id"] for row in rows}
    # The window of the runbook: a row that was written up to 5 minutes after the line, or 2 before.
    for minutes, found in ((-4, 3), (-6, 0), (1, 3), (3, 0)):
        assert len(await _find(db, "RefusedMessageNotScreened", started + timedelta(minutes=minutes))) == found, minutes
    assert await _find(db, "RefusedMessagesLeftAtStop", started) == []

    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        stored = await conn.fetch("SELECT * FROM audit_events")
        # The index on (event_type, occurred_at) is for this query: the table is kept for six years.
        await conn.execute("SET enable_seqscan = off")
        plan = "\n".join(row[0] for row in await conn.fetch(
            "EXPLAIN " + _query("RefusedMessageNotScreened", started, started)))
    finally:
        await conn.close()
    assert CRISIS_TEXT not in repr(stored) and {row["outcome"] for row in stored} == {"failure"}
    assert "ix_audit_events_type_time" in plan
    assert (await ar.verify_chain()).ok


async def test_ws11_f5_the_runbook_finds_everybody_whose_message_a_stop_cut_off(db, edge, jwt_manager, monkeypatch) -> None:
    ended = asyncio.Event()

    async def hang(messages, answer_by=0.0):
        await ended.wait()
    monkeypatch.setattr(api, "_most_urgent", hang)
    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 0.1)
    monkeypatch.setattr(main, "REFUSED_SCREENS_STOP_SECONDS", 0.05)
    app = edge()
    for user in (USER, OTHER):
        await _send(app, jwt_manager, BATCH, TWO, user)
    try:
        with capture_logs() as logs:
            await main._finish_refused_screens()
        line = datetime.now(UTC)
        await api.finish_audit_rows()
        assert [e["event"] for e in logs] == ["chat_refused_messages_left_at_stop"]
        assert USER not in repr(logs) and OTHER not in repr(logs)
        assert _facts(await _find(db, "RefusedMessagesLeftAtStop", line)) == [
            (USER, "not_screened_stopped", "1"), (OTHER, "not_screened_stopped", "1")]
    finally:
        ended.set()
        while api._background:
            await asyncio.wait(set(api._background))


async def test_ws11_f5_the_runbook_finds_who_was_not_paged(db, edge, jwt_manager) -> None:
    class NoPage(FakeBuilder):
        async def crisis_for_refused_message(self, **kw):
            raise RuntimeError(CRISIS_TEXT)
    app = edge()
    app.state.graph_builder = NoPage()
    answer = await _send(app, jwt_manager, CHAT, {"message": CRISIS_TEXT})
    await api.finish_audit_rows()
    [row] = await _find(db, "RefusedMessageNotPaged", datetime.now(UTC))
    assert _facts([row], "failures") == [(USER, "not_paged", "1")] and row["request_id"] == answer.headers["X-Request-ID"]
