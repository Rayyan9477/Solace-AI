"""WS-13.F6: the operator's look at open alerts and dead letters names every patient in the audit trail first."""
from __future__ import annotations

import asyncio
import contextlib
import io
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from solace_events.retention import CRISIS_PAGE_EVENT_TYPES
from solace_infrastructure.database import ConnectionPoolManager
from solace_security import audit_runtime
from src import crisis_lookup as cli

P1, P2 = uuid4(), uuid4()
A1, A2, A3 = uuid4(), uuid4(), uuid4()
AT = datetime(2026, 12, 25, 10, 30, tzinfo=UTC)
OPERATOR = ("--operator", "j.doe")
RUNBOOK = Path(__file__).resolve().parents[3] / "docs" / "runbooks" / "crisis-escalation.md"


def _alert(alert_id, user_id) -> dict:
    return {"alert_id": alert_id, "user_id": user_id, "max_level": "CRITICAL", "opened_at": AT, "last_paged_at": None,
            "page_count": 0, "pages_requested": 1, "repage_count": 0}


def _letter(user_id, **changed) -> dict:
    return {"id": uuid4(), "event_type": "safety.crisis.detected", "user_id": user_id, "dlq_entry_at": AT,
            "redrive_count": 10, "is_retriable": False, "error_type": "ValueError",
            "consumer_group": "solace-group-notifications"} | changed


@pytest.fixture(autouse=True)
def _own_event_loop_policy():
    """``asyncio.run`` leaves the policy without a loop; other tests still need theirs."""
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


@pytest.fixture
def env(monkeypatch, tmp_path):
    """A pool with ``rows`` and a trail that keeps what it gets, or fails with ``trail_error`` from row ``fails_at`` on."""
    monkeypatch.chdir(tmp_path)  # the audit settings read a .env from the working directory
    monkeypatch.setenv("AUDIT_HMAC_KEY", "k" * 40)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("NOTIFICATION_SERVICE_ENV", raising=False)
    env = SimpleNamespace(rows=[_alert(A1, P1), _alert(A2, P2)], written=[], queries=[], out=io.StringIO(),
                          trail_error=None, fails_at=0, closed=0, seen_at_write=[])

    async def fetch(sql, *args, **kwargs):
        env.queries.append(sql)
        return env.rows

    async def append(self, record):
        env.seen_at_write.append(env.out.getvalue())
        if env.trail_error is not None and len(env.written) >= env.fails_at:
            await env.trail_error()
        env.written.append(record)
        return len(env.written)

    async def pool_factory():
        async def close() -> None:
            env.closed += 1
        return SimpleNamespace(fetch=fetch), close

    monkeypatch.setattr(audit_runtime.AuditWriter, "_append", append)
    env.pool_factory = pool_factory
    yield env
    audit_runtime.reset_audit_runtime()


def _run(env, *argv) -> tuple[int, str, str]:
    err = io.StringIO()
    env.out = io.StringIO()
    with contextlib.redirect_stdout(env.out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv), pool_factory=env.pool_factory)
    return code, env.out.getvalue(), err.getvalue()


async def _down() -> None:
    raise ConnectionError("synthetic")


async def _hangs() -> None:
    await asyncio.sleep(60)


def _rows(env) -> list[tuple]:
    return [(r["event_type"], r["outcome"], r["actor_id"], r["subject_user_id"], r["details"]) for r in env.written]


# --- What is shown and written --------------------------------------------------------------------------------------------


def test_the_open_alerts_are_shown_after_one_row_for_each_patient(env) -> None:
    env.rows.append(_alert(A3, P1))
    code, out, err = _run(env, "open-alerts", *OPERATOR)
    assert code == 0, err
    head, _, *lines, last = out.splitlines()
    assert [name.strip() for name in head.split("|")] == [
        "alert_id", "user_id", "max_level", "opened_at", "last_paged_at", "page_count", "pages_requested", "repage_count"]
    assert [[cell.strip() for cell in line.split("|")] for line in lines] == [
        [str(alert), str(user), "CRITICAL", "2026-12-25T10:30:00+00:00", "", "0", "1", "0"]
        for alert, user in ((A1, P1), (A2, P2), (A3, P1))]
    assert last == "(3 rows)"
    assert _rows(env) == [("phi_read", "success", "operator:j.doe", str(P1), '{"count":2}'),
                          ("phi_read", "success", "operator:j.doe", str(P2), '{"count":1}')]
    assert {(r["actor_type"], r["action"], r["resource_type"], r["writer_service"]) for r in env.written} == {
        ("user", "crisis_lookup open-alerts", "crisis_alert", "notification-service")}
    assert set(env.seen_at_write) == {""} and env.closed == 1  # nothing was out while the rows were written


def test_the_dead_letters_are_shown_and_one_that_names_nobody_needs_no_row(env) -> None:
    env.rows = [_letter(P1), _letter(None, is_retriable=True, event_type=None)]
    code, out, err = _run(env, "dead-letters", *OPERATOR)
    assert code == 0, err
    head, _, first, second, last = out.splitlines()
    assert [name.strip() for name in head.split("|")] == [
        "id", "event_type", "user_id", "dlq_entry_at", "redrive_count", "is_retriable", "error_type", "consumer_group"]
    assert [cell.strip() for cell in first.split("|")][5] == "f" and [cell.strip() for cell in second.split("|")][5] == "t"
    assert [(r["subject_user_id"], r["resource_type"], r["action"]) for r in env.written] == [
        (str(P1), "event_dead_letter", "crisis_lookup dead-letters")]
    assert last == "(2 rows)"


def test_an_empty_answer_says_so_and_names_nobody(env) -> None:
    env.rows = []
    code, out, _ = _run(env, "open-alerts", *OPERATOR)
    assert (code, out.splitlines()[-1], env.written) == (0, "(0 rows)", [])


def test_the_events_that_no_service_could_send_are_shown_after_one_row_for_each_patient(env) -> None:
    """WS-13.F9: the only place that names the person while Kafka is down and the event is not a dead letter yet."""
    env.rows = [{"id": uuid4(), "event_type": "safety.crisis.detected", "user_id": P1, "created_at": AT, "status": "PENDING",
                 "retry_count": 3, "next_retry_at": None, "source_service": service}
                for service in ("safety-service", "orchestrator-service")]
    code, out, err = _run(env, "unsent-events", *OPERATOR)
    assert (code, out.splitlines()[-1]) == (0, "(2 rows)"), err
    assert [name.strip() for name in out.splitlines()[0].split("|")] == [
        "id", "event_type", "user_id", "created_at", "status", "retry_count", "next_retry_at", "source_service"]
    assert out.count(str(P1)) == 2 and "safety-service" in out and "orchestrator-service" in out
    assert [(r["event_type"], r["subject_user_id"], r["resource_type"], r["action"], r["details"]) for r in env.written] == [
        ("phi_read", str(P1), "event_outbox", "crisis_lookup unsent-events", '{"count":2}')]


@pytest.mark.parametrize("view, looked_at", [
    ("dead-letters", ("solace-group-notifications", "outbox:", "unsent-events")),
    ("unsent-events", ("event_outbox", "every service", "dead-letters", "in Kafka", "not handled")),
    ("open-alerts", ("no event that did not reach notification-service", "not handled", "dead-letters", "unsent-events"))])
def test_an_empty_answer_says_where_it_looked(env, view, looked_at) -> None:
    """WS-13.F9: an empty list must not read as "nobody is waiting" when only one place was looked at."""
    env.rows = []
    code, out, err = _run(env, view, *OPERATOR)
    assert (code, out.splitlines()[-1]) == (0, "(0 rows)")
    last = err.splitlines()[-1]
    assert last.startswith("crisis_lookup: no row") and [word for word in looked_at if word not in last] == []


def test_the_views_look_for_every_event_type_that_pages() -> None:
    for view in ("dead-letters", "unsent-events"):
        (listed,) = re.findall(r"event_type IN \(([^)]+)\)", cli.VIEWS[view].sql)
        assert {name.strip("' ") for name in listed.split(",")} == CRISIS_PAGE_EVENT_TYPES, view


def test_a_value_cannot_move_the_cursor_of_the_terminal(env) -> None:
    env.rows = [_letter(P1, error_type="Bad\x1b[2J\nError")]
    _, out, _ = _run(env, "dead-letters", *OPERATOR)
    assert "\x1b" not in out and len(out.splitlines()) == 4


# --- Without a row there is no answer --------------------------------------------------------------------------------------


@pytest.mark.parametrize("fails_at", [0, 1], ids=["first-row", "second-row"])
def test_without_a_row_for_every_patient_nothing_is_shown(env, fails_at) -> None:
    env.trail_error, env.fails_at = _down, fails_at
    code, out, err = _run(env, "open-alerts", *OPERATOR)
    assert (code, out) == (1, "")
    last = err.splitlines()[-1]
    assert last.startswith("crisis_lookup: ") and "nothing is shown" in last and "--emergency" in last
    assert "ConnectionError" in last and "synthetic" not in err
    assert str(P1) not in err and str(P2) not in err and env.closed == 1


def test_a_trail_that_hangs_ends_the_command_without_an_answer(env, monkeypatch) -> None:
    monkeypatch.setattr(cli, "ROW_LIMIT_SECONDS", 0.05)
    env.trail_error = _hangs
    code, out, err = _run(env, "open-alerts", *OPERATOR)
    assert (code, out) == (1, "") and "TimeoutError" in err.splitlines()[-1]


def test_without_the_key_of_the_trail_nothing_is_shown(env, monkeypatch) -> None:
    monkeypatch.setenv("AUDIT_HMAC_KEY", "short")
    code, out, err = _run(env, "open-alerts", *OPERATOR)
    assert (code, out) == (1, "") and "AUDIT_HMAC_KEY" in err and "nothing is shown" in err.splitlines()[-1]


# --- An emergency ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cause", ["down", "hangs", "no-key"])
def test_an_emergency_shows_the_patients_and_logs_each_row_that_is_missing(env, monkeypatch, cause) -> None:
    from structlog.testing import capture_logs

    env.fails_at = 1
    if cause == "no-key":
        monkeypatch.setenv("AUDIT_HMAC_KEY", "short")
    else:
        monkeypatch.setattr(cli, "ROW_LIMIT_SECONDS", 0.05)
        env.trail_error = _down if cause == "down" else _hangs
    with capture_logs() as logs:
        code, out, err = _run(env, "open-alerts", *OPERATOR, "--emergency")
    assert code == 3 and str(P1) in out and str(P2) in out and out.splitlines()[-1] == "(2 rows)"
    lost = [(entry["log_level"], entry["user_id"], entry["operator"], entry["view"]) for entry in logs
            if entry["event"] == "audit_write_failed"]
    assert lost == [("critical", str(p), "j.doe", "open-alerts") for p in ((P1, P2) if cause == "no-key" else (P2,))]
    assert "incident record" in err.splitlines()[-1]


async def _is_slow() -> None:
    await asyncio.sleep(0.15)


@pytest.mark.parametrize("trail", [_hangs, _is_slow], ids=["hangs", "slow"])
def test_an_emergency_waits_for_the_trail_once_and_not_for_each_patient(env, monkeypatch, trail) -> None:
    monkeypatch.setattr(cli, "ROW_LIMIT_SECONDS", 0.4)
    env.rows, env.trail_error = [_alert(uuid4(), uuid4()) for _ in range(20)], trail
    started = time.monotonic()
    code, out, _ = _run(env, "open-alerts", *OPERATOR, "--emergency")
    assert code == 3 and out.splitlines()[-1] == "(20 rows)" and time.monotonic() - started < 2


def test_an_emergency_with_a_trail_that_works_leaves_the_same_rows_marked_as_one(env) -> None:
    code, _, _ = _run(env, "open-alerts", *OPERATOR, "--emergency")
    assert code == 0 and [r["details"] for r in env.written] == ['{"count":1,"reason_code":"emergency"}'] * 2


# --- Bad input, an outage, Ctrl-C ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("argv", [
    ("open-alerts",), ("open-alerts", "--operator", ""), ("open-alerts", "--operator", "Dr Jane Doe"),
    ("open-alerts", "--operator", "jane@test.invalid"), ("open-alerts", "--operator", "x" * 65),
    ("everything", *OPERATOR), (*OPERATOR,), ("open-alerts", *OPERATOR, "secret-leftover"),
], ids=["no-operator", "blank", "spaces", "address", "too-long", "unknown-view", "no-view", "leftover"])
def test_bad_input_is_one_line_that_repeats_nothing_and_reads_nothing(env, argv) -> None:
    code, out, err = _run(env, *argv)
    assert (code, out, len(err.splitlines()), env.queries) == (2, "", 1, [])
    assert not [text for text in ("Jane", "jane", "everything", "secret-leftover", "xxx") if text in err]


def test_a_database_that_does_not_answer_is_one_plain_line(env) -> None:
    async def no_pool():
        raise OSError("host=secret-host")

    env.pool_factory = no_pool
    code, out, err = _run(env, "open-alerts", *OPERATOR)
    assert (code, out) == (1, "") and "secret-host" not in err and "OSError" in err.splitlines()[-1]


def test_an_interrupted_look_shows_nothing(env) -> None:
    async def interrupted() -> None:
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    env.trail_error = interrupted
    code, out, err = _run(env, "open-alerts", *OPERATOR, "--emergency")
    assert (code, out) == (1, "") and "interrupted" in err.splitlines()[-1] and env.closed == 1


@pytest.mark.parametrize("error", [ConnectionError, asyncio.CancelledError])
def test_a_pool_that_does_not_close_does_not_cost_the_table(env, error) -> None:
    """The rows are written: the trail says that the patients were shown."""
    working = env.pool_factory

    async def pool_factory():
        pool, _ = await working()

        async def close() -> None:
            raise error("synthetic")
        return pool, close

    env.pool_factory = pool_factory
    code, out, err = _run(env, "open-alerts", *OPERATOR)
    assert code == 0 and out.splitlines()[-1] == "(2 rows)" and str(P1) in out and str(P2) in out
    assert len(env.written) == 2 and "nothing is shown" not in err and "synthetic" not in err


@pytest.mark.parametrize("emergency", [(), ("--emergency",)], ids=["normal", "emergency"])
@pytest.mark.parametrize("missing", [None, "POSTGRES_PASSWORD", "AUDIT_HMAC_KEY", "NOTIFICATION_SERVICE_ENV"])
def test_an_unsafe_strict_shell_is_refused_before_the_database_is_reached(
        env, monkeypatch, capsys, tmp_path, missing, emergency) -> None:
    """Only a key of the trail may be missing, and only in an emergency: the rows are then logged as lost."""
    reached = []
    for name, value in {
        "ENVIRONMENT": "production", "NOTIFICATION_SERVICE_ENV": "production", "POSTGRES_USER": "solace_app",
        "POSTGRES_PASSWORD": "qZ7-synthetic-9f3b7c1d-Kx42mW", "POSTGRES_SSL_MODE": "verify-full",
        "AUDIT_HMAC_KEY": "synthetic-only-Vq8Lr2Tz6Yw1Bn5Hd9Jc3Mk7",
    }.items():
        monkeypatch.setenv(name, value)
        if name in ("POSTGRES_PASSWORD", "AUDIT_HMAC_KEY"):  # as the entrypoint of the container leaves them
            (tmp_path / name).write_text(value)
            monkeypatch.setenv(f"{name}_FILE", str(tmp_path / name))
    if missing is not None:
        monkeypatch.delenv(missing)
        monkeypatch.delenv(f"{missing}_FILE", raising=False)

    async def get_pool(*args, **kwargs):
        reached.append(args)
        raise RuntimeError("the database was reached")

    monkeypatch.setattr(ConnectionPoolManager, "get_pool", get_pool)
    code = cli.main(["open-alerts", *OPERATOR, *emergency])
    captured = capsys.readouterr()
    safe = missing is None or (missing == "AUDIT_HMAC_KEY" and bool(emergency))
    assert (code, captured.out, bool(reached)) == (1, "", safe)
    assert captured.err.splitlines()[-1].startswith("crisis_lookup: ")


# --- The runbook ---------------------------------------------------------------------------------------------------------


def test_the_runbook_uses_the_command_and_keeps_psql_for_a_service_that_does_not_run() -> None:
    text = RUNBOOK.read_text(encoding="utf-8")
    commands = re.findall(r"^docker compose exec -T notification-service /app/docker/entrypoint.sh "
                          r"python -m src\.crisis_lookup (.+)$", text, re.MULTILINE)
    parsed = [cli.build_parser().parse_args(command.replace('"<your login>"', "j.doe").split()) for command in commands]
    assert {args.view for args in parsed} == set(cli.VIEWS)
    # The same reads by psql leave no row: both are under the one heading that says when, and what to write down.
    before, after = text.split("### When no notification container runs", 1)
    section = after.split("\n## ", 1)[0]
    assert "psql" not in before and re.findall(r'-d solace -c "([^"]+)"', section) == [
        cli.VIEWS["open-alerts"].sql, cli.VIEWS["dead-letters"].sql, cli.VIEWS["unsent-events"].sql]
    for word in ("name", "time", "alert ids", "incident record"):
        assert word in section
    assert "psql -U" not in after.split("\n## ", 1)[1]


def test_the_runbook_says_what_a_sent_event_in_the_list_means() -> None:
    """WS-13.F9: ``PUBLISHED`` reads as "done", and here it is a person whom nobody was told about."""
    text = RUNBOOK.read_text(encoding="utf-8")
    section = text.split("### The event was never sent\n", 1)[1].split("\n### ", 1)[0]
    (line,) = (line for line in section.splitlines() if line.startswith("- `status` `PUBLISHED`"))
    for needle in ("in Kafka", "has not handled it", "nobody is paged", "alerting.md#crisisconsumerstalled"):
        assert needle in line, needle
