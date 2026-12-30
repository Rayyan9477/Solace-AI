"""WS-06.F10: the operator's way out of a parked dead letter: list it, have it sent again, or close it after the work.

The queries run on Postgres in tests/realinfra/notification-alert-delivery/test_ws06_f10_dead_letters_pg.py.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from notification_fakes import (
    FakeNotifier,
    FakeRoster,
    FixedClock,
    clinician,
    crisis_signal,
    make_pager,
)

from solace_events.retention import CRISIS_PAGE_EVENT_TYPES
from solace_infrastructure.database import ConnectionPoolManager
from solace_security import audit_runtime
from src import dead_letters as cli
from src.consumers import NOTIFICATION_GROUP, SAFETY_EVENT_TYPES
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

AT = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)
OPERATOR = ("--operator", "j.doe")
GROUP = ("--group", NOTIFICATION_GROUP)
RUNBOOKS = Path(__file__).resolve().parents[3] / "docs" / "runbooks"
CRISIS, ESCALATION, ASSESSMENT = SAFETY_EVENT_TYPES


def _letter(event_type=CRISIS, level="CRITICAL", **changed) -> dict:
    return {"id": uuid4(), "consumer_group": NOTIFICATION_GROUP, "event_type": event_type, "user_id": uuid4(),
            "dlq_entry_at": AT, "redrive_count": 10, "error_type": "ConnectionError", "parked_because": "redrive budget spent",
            "level": level, "turn": str(uuid4()), "detected_at": AT.isoformat(), "first_failure_at": AT} | changed


@pytest.fixture(autouse=True)
def _own_event_loop_policy():
    """``asyncio.run`` leaves the policy without a loop; other tests still need theirs."""
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


@pytest.fixture
def env(monkeypatch, tmp_path):
    """A pool with parked ``rows``; a page went out for the users in ``paged``. The trail keeps what it gets, or fails."""
    monkeypatch.chdir(tmp_path)  # the audit settings read a .env from the working directory
    monkeypatch.setenv("AUDIT_HMAC_KEY", "k" * 40)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("NOTIFICATION_SERVICE_ENV", raising=False)
    env = SimpleNamespace(rows=[_letter()], paged=set(), written=[], changes=[], reads=[], trail_fails_at=None, closed=0,
                          written_at_change=[], episodes=InMemoryCrisisAlertRepository())

    async def fetch(sql, *args, **kwargs):
        if sql.startswith("UPDATE"):
            env.changes.append((sql, args))
            env.written_at_change.append(len(env.written))
            return [{"id": row["id"]} for row in env.rows if row["id"] in args[0]]
        env.reads.append(args)
        ids, group = args[:2]
        return [row for row in env.rows if (ids is None or row["id"] in ids) and group in (None, row["consumer_group"])]

    async def fetchval(sql, user_id, *args, **kwargs):
        return user_id in env.paged

    async def append(self, record):
        if env.trail_fails_at is not None and len(env.written) >= env.trail_fails_at:
            raise ConnectionError("synthetic")
        env.written.append(record)
        return len(env.written)

    async def pool_factory():
        async def close() -> None:
            env.closed += 1
        return SimpleNamespace(fetch=fetch, fetchval=fetchval), close

    monkeypatch.setattr(audit_runtime.AuditWriter, "_append", append)
    monkeypatch.setattr(cli, "PostgresCrisisAlertRepository", lambda pool: env.episodes, raising=False)
    env.pool_factory = pool_factory
    yield env
    audit_runtime.reset_audit_runtime()


def _run(env, *argv) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main([str(part) for part in argv], pool_factory=env.pool_factory)
    return code, out.getvalue(), err.getvalue()


def _cells(out: str) -> list[dict[str, str]]:
    head, _, *lines, _ = ([cell.strip() for cell in line.split("|")] for line in out.splitlines())
    return [dict(zip(head, line, strict=True)) for line in lines]


def _rows(env) -> list[tuple]:
    return [(r["event_type"], r["action"], r["resource_id"], r["subject_user_id"], json.loads(r["details"])) for r in env.written]


# --- list and dry run ----------------------------------------------------------------------------------------------------


def test_the_list_shows_ids_and_codes_after_one_row_for_each_patient(env) -> None:
    env.rows.append(_letter(None, None, user_id=None, consumer_group="solace-group-analytics", parked_because="event cannot be read"))
    env.rows.append(_letter(parked_because="what the patient wrote"))
    env.paged = {env.rows[2]["user_id"]}
    code, out, err = _run(env, "list", *OPERATOR)
    assert code == 0, err
    first, second, third = _cells(out)
    assert list(first) == ["id", "consumer_group", "event_type", "level", "user_id", "dlq_entry_at", "redrive_count",
                           "error_type", "parked_because", "page_went_out"]
    assert (first["id"], first["user_id"], first["parked_because"]) == (
        str(env.rows[0]["id"]), str(env.rows[0]["user_id"]), "redrive budget spent")
    assert (first["page_went_out"], second["page_went_out"], third["page_went_out"]) == ("f", "", "t")
    assert third["parked_because"] == "other" and "patient wrote" not in out + err
    assert _rows(env) == [("phi_read", "dead_letters list", None, str(env.rows[n]["user_id"]), {"count": 1}) for n in (0, 2)]
    assert {r["actor_id"] for r in env.written} == {"operator:j.doe"} and env.changes == [] and env.closed == 1


@pytest.mark.parametrize("command", [("send-again",), ("close", "--reason", "by-hand")])
def test_without_confirm_a_command_only_says_what_it_would_do(env, command) -> None:
    code, out, err = _run(env, *command, *GROUP, *OPERATOR)
    assert code == 0 and env.changes == []
    assert _cells(out)[0]["result"] == {"send-again": "would be sent again", "close": "would be closed"}[command[0]]
    assert "nothing was changed" in err.splitlines()[-1] and "--confirm" in err.splitlines()[-1]
    assert [r["event_type"] for r in env.written] == ["phi_read"]


def test_an_empty_answer_says_where_it_looked(env) -> None:
    env.rows = []
    code, out, err = _run(env, "list", *OPERATOR)
    assert (code, out.splitlines()[-1], env.written) == (0, "(0 rows)", [])
    assert "no parked dead letter" in err.splitlines()[-1] and "crisis_lookup dead-letters" in err.splitlines()[-1]


# --- send again ----------------------------------------------------------------------------------------------------------


def test_a_row_is_sent_again_after_its_own_row_in_the_trail(env) -> None:
    letter = env.rows[0]
    code, out, err = _run(env, "send-again", "--id", letter["id"], "--confirm", *OPERATOR)
    assert code == 0 and _cells(out)[0]["result"] == "sent again", err
    [(sql, args)] = env.changes
    assert args[0] == [letter["id"]]
    assert _rows(env)[-1] == ("admin_action", "dead_letters send-again", str(letter["id"]), str(letter["user_id"]),
                              {"service": NOTIFICATION_GROUP})
    assert env.written_at_change == [len(env.written)]  # the trail first


@pytest.mark.parametrize("event_type, level, held", [
    (CRISIS, "HIGH", True), (ESCALATION, "CRITICAL", True), (ASSESSMENT, "HIGH", True), (CRISIS, None, True),
    (CRISIS, "ELEVATED", False), (ESCALATION, "MEDIUM", False), (ASSESSMENT, "ELEVATED", False), ("user.deleted", None, False)])
def test_a_crisis_whose_episode_was_paged_is_held_back_unless_the_operator_says_so(env, event_type, level, held) -> None:
    env.rows = [_letter(event_type, level), _letter()]
    env.paged = {env.rows[0]["user_id"]}
    code, out, err = _run(env, "send-again", *GROUP, "--confirm", *OPERATOR)
    first, second = _cells(out)
    assert code == 0 and second["result"] == "sent again"
    assert first["result"] == ("held back: a page went out" if held else "sent again")
    assert env.changes[0][1][0] == [row["id"] for row in env.rows[int(held):]]
    assert ("--although-paged" in err.splitlines()[-1]) is held

    env.changes.clear()
    code, out, _ = _run(env, "send-again", *GROUP, "--confirm", "--although-paged", *OPERATOR)
    assert code == 0 and env.changes[0][1][0] == [row["id"] for row in env.rows]


PAGES_NOBODY = {
    "duplicate": "held back: this turn has an alert already, so sending it again pages nobody",
    "fold": "sent again, but pages nobody: it joins an open alert",
    "update": "sent again, but pages nobody: the clinician who took over gets an update",
}


@pytest.mark.parametrize("same_turn, acknowledged, minutes, level, action", [
    (True, False, 60, "CRITICAL", "duplicate"), (True, True, 120, "CRITICAL", "duplicate"), (True, False, 60, "HIGH", "duplicate"),
    (False, False, 5, "CRITICAL", "fold"), (False, True, 5, "CRITICAL", "update"), (False, False, 60, "CRITICAL", "open")])
def test_the_command_says_when_the_event_pages_nobody_as_the_pager_does(
        env, monkeypatch, same_turn, acknowledged, minutes, level, action) -> None:
    """Most crisis events of a paged episode send nothing when they are handled again. Whoever reads "sent again" would wait
    for a page that nobody gets, instead of phoning."""
    doctor, clock, notifier, turn = clinician("a@test.invalid"), FixedClock(), FakeNotifier(), uuid4()
    pager, env.episodes, _ = make_pager(roster=FakeRoster(on_call=[doctor]), notifier=notifier, clock=clock)
    monkeypatch.setattr(cli, "_now", clock, raising=False)
    letter = _letter(level=level, detected_at=clock().isoformat(), first_failure_at=clock())
    letter["turn"] = str(turn if same_turn else uuid4())
    env.rows, env.paged = [letter], {letter["user_id"]}

    async def paged() -> None:
        page = await pager.handle_detection(crisis_signal(letter["user_id"], "CRITICAL", turn))
        if acknowledged:
            await env.episodes.acknowledge(page.alert_id, clinician_id=doctor.user_id, now=clock())

    asyncio.run(paged())
    clock.advance(minutes * 60)
    sent = len(notifier.sent)
    dry = _run(env, "send-again", "--id", letter["id"], "--although-paged", *OPERATOR)
    code, out, err = _run(env, "send-again", "--id", letter["id"], "--although-paged", "--confirm", *OPERATOR)
    assert code == 0, err
    result, last = _cells(out)[0]["result"], err.splitlines()[-1]
    assert result == PAGES_NOBODY.get(action, "sent again")
    assert _cells(dry[1])[0]["result"] == result.replace("sent again,", "would be sent again,") or action == "open"
    assert ("phone" in last) is (action != "open") and ("phone" in dry[2].splitlines()[-1]) is (action != "open")
    assert bool(env.changes) is (action != "duplicate")

    outcome = asyncio.run(pager.handle_detection(crisis_signal(letter["user_id"], level, cli.UUID(letter["turn"]))))
    assert outcome.action.value == action
    pages = [message for message in notifier.sent[sent:] if action != "update"]
    assert bool(pages) is (action == "open")


def test_a_turn_whose_page_did_not_arrive_is_not_said_to_be_paged_by_sending_it_again(env, monkeypatch) -> None:
    """Its alert is there, and notification-service itself goes on trying to deliver the page."""
    clock, letter = FixedClock(), _letter()
    pager, env.episodes, _ = make_pager(roster=FakeRoster(), notifier=FakeNotifier(), clock=clock)
    monkeypatch.setattr(cli, "_now", clock, raising=False)
    env.rows = [letter]
    asyncio.run(pager.handle_detection(crisis_signal(letter["user_id"], "CRITICAL", cli.UUID(letter["turn"]))))
    code, out, err = _run(env, "send-again", *GROUP, "--confirm", *OPERATOR)
    assert code == 0 and _cells(out)[0]["result"] == PAGES_NOBODY["duplicate"] and env.changes == []
    assert "phone" in err.splitlines()[-1] and "--although-paged" not in err.splitlines()[-1]


@pytest.mark.parametrize("group, result", [
    ("outbox:safety-service", "sent again, but pages nobody: this turn has an alert already"), ("solace-group-analytics", "sent again")])
def test_an_event_that_others_still_need_goes_out_also_when_its_turn_has_an_alert(env, monkeypatch, group, result) -> None:
    clock, letter = FixedClock(), _letter(consumer_group=group)
    pager, env.episodes, _ = make_pager(roster=FakeRoster(on_call=[clinician("a@test.invalid")]), notifier=FakeNotifier(), clock=clock)
    monkeypatch.setattr(cli, "_now", clock, raising=False)
    env.rows, env.paged = [letter], {letter["user_id"]}
    asyncio.run(pager.handle_detection(crisis_signal(letter["user_id"], "CRITICAL", cli.UUID(letter["turn"]))))
    code, out, err = _run(env, "send-again", "--group", group, "--although-paged", "--confirm", *OPERATOR)
    assert code == 0 and _cells(out)[0]["result"] == result and len(env.changes) == 1


def test_every_event_that_can_page_is_looked_at() -> None:
    assert set(cli.PAGING_EVENT_TYPES) == set(SAFETY_EVENT_TYPES) >= CRISIS_PAGE_EVENT_TYPES


# --- close ---------------------------------------------------------------------------------------------------------------


def test_a_row_is_closed_with_a_reason_and_no_free_text(env) -> None:
    letter = env.rows[0]
    code, out, err = _run(env, "close", "--id", letter["id"], "--reason", "by-hand", "--confirm", *OPERATOR)
    assert code == 0 and _cells(out)[0]["result"] == "closed", err
    [(sql, args)] = env.changes
    assert args == ([letter["id"]], "closed by an operator: by-hand")
    assert _rows(env)[-1][1:] == ("dead_letters close", str(letter["id"]), str(letter["user_id"]),
                                  {"service": NOTIFICATION_GROUP, "reason_code": "by-hand"})


@pytest.mark.parametrize("letter, paged, reason, closes", [
    (_letter(), False, "not-needed", False), (_letter(), False, "paged", False), (_letter(), False, "by-hand", True),
    (_letter(), True, "paged", True), (_letter(), True, "not-needed", True),
    (_letter(None, None), False, "not-needed", False),          # nobody can say that it is no crisis
    (_letter("user.deleted", None), False, "not-needed", False),  # a service still has the data of the person
    (_letter("user.deleted", None), False, "by-hand", True),
    (_letter("memory.stored", None), False, "not-needed", True), (_letter(ASSESSMENT, "LOW"), False, "paged", False)])
def test_what_somebody_must_have_done_by_hand_is_closed_only_when_the_operator_says_that_it_was(
        env, letter, paged, reason, closes) -> None:
    env.rows, env.paged = [letter], {letter["user_id"]} if paged else set()
    code, out, err = _run(env, "close", "--id", letter["id"], "--reason", reason, "--confirm", *OPERATOR)
    assert code == 0 and bool(env.changes) is closes
    assert _cells(out)[0]["result"] == ("closed" if closes else "held back: say by-hand once the work is done")


# --- what stops a command ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("command", [("list",), ("send-again", *GROUP, "--confirm")])
@pytest.mark.parametrize("fails_at", [0, 1])
def test_without_the_trail_nothing_is_shown_and_nothing_is_changed(env, command, fails_at) -> None:
    if command == ("list",) and fails_at:
        env.rows.append(_letter())
    env.trail_fails_at = fails_at
    code, out, err = _run(env, *command, *OPERATOR)
    assert (code, out, env.changes) == (1, "", [])
    assert "audit trail" in err.splitlines()[-1] and "synthetic" not in err and str(env.rows[0]["user_id"]) not in err


def test_an_id_that_is_not_parked_stops_the_whole_command(env) -> None:
    stranger = uuid4()
    code, out, err = _run(env, "send-again", "--id", env.rows[0]["id"], "--id", stranger, "--confirm", *OPERATOR)
    assert (code, out, env.changes, env.written) == (1, "", [], [])
    assert str(stranger) in err.splitlines()[-1] and "not a parked dead letter" in err.splitlines()[-1]


def test_a_row_that_somebody_else_settled_meanwhile_is_not_claimed(env) -> None:
    pool_factory = env.pool_factory

    async def racing():
        pool, close = await pool_factory()
        fetch = pool.fetch

        async def late(sql, *args, **kwargs):
            return [] if sql.startswith("UPDATE") else await fetch(sql, *args, **kwargs)
        return SimpleNamespace(fetch=late, fetchval=pool.fetchval), close

    env.pool_factory = racing
    code, out, err = _run(env, "send-again", *GROUP, "--confirm", *OPERATOR)
    assert code == 1 and _cells(out)[0]["result"] == "not changed: settled meanwhile" and "run list again" in err.splitlines()[-1]


@pytest.mark.parametrize("argv", [
    ("list",), ("list", "--operator", "Dr Jane Doe"), ("send-again", *OPERATOR), ("close", *GROUP, *OPERATOR),
    ("close", *GROUP, "--reason", "secret words", *OPERATOR), ("send-again", *GROUP, "--id", uuid4(), *OPERATOR),
    ("send-again", "--id", "secret-id", *OPERATOR), ("list", "--confirm", *OPERATOR), ("delete", *GROUP, *OPERATOR),
    ("send-again", *GROUP, "--reason", "by-hand", *OPERATOR), ("close", *GROUP, "--reason", "by-hand", "--although-paged", *OPERATOR),
])
def test_bad_input_is_one_line_that_repeats_nothing_and_reads_nothing(env, argv) -> None:
    code, out, err = _run(env, *argv)
    assert (code, out, len(err.splitlines()), env.reads) == (2, "", 1, [])
    assert not [text for text in ("Jane", "secret") if text in err]


def test_an_unsafe_strict_shell_is_refused_before_the_database_is_reached(env, monkeypatch, capsys) -> None:
    async def get_pool(*args, **kwargs):
        raise AssertionError("the database was reached")

    monkeypatch.setattr(ConnectionPoolManager, "get_pool", get_pool)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("NOTIFICATION_SERVICE_ENV", "production")
    monkeypatch.delenv("AUDIT_HMAC_KEY")
    assert cli.main(["list", *OPERATOR]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "the database was reached" not in captured.err
    assert captured.err.splitlines()[-1].startswith("dead_letters: ")


# --- the runbooks --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, needs", [("crisis-escalation.md", {"list", "send-again", "close"}),
                                         ("alerting.md", {"list", "send-again", "close"})])
def test_the_runbooks_name_the_command_as_it_is(name, needs) -> None:
    text = (RUNBOOKS / name).read_text(encoding="utf-8")
    commands = re.findall(r"^ *docker compose exec -T notification-service /app/docker/entrypoint.sh "
                          r"python -m src\.dead_letters (.+)$", text, re.MULTILINE)
    parsed = [cli.parse(command.replace('"<your login>"', "j.doe").replace("<id>", str(uuid4())).split()) for command in commands]
    assert {args.command for args in parsed} == needs
    assert "No command re-drives" not in text and "have the message replayed" not in text


def test_the_runbook_does_not_offer_although_paged_in_place_of_the_phone() -> None:
    """A turn that has an alert is never paged again, and another one of the same episode seldom."""
    text = (RUNBOOKS / "crisis-escalation.md").read_text(encoding="utf-8")
    section = text.split("\n### Settle a parked dead letter\n", 1)[1].split("\n### ", 1)[0]
    (line,) = (line for line in section.splitlines() if line.startswith("- **A crisis event is held back"))
    assert "or add `--although-paged`" not in text
    assert "not sure that they took the person over, phone them:" in line and "`--although-paged` is no second page" in line
    (nobody,) = (line for line in section.splitlines() if "`pages nobody`" in line)
    assert "Phone the clinician" in nobody and "`by-hand`" in nobody and "`paged`" in nobody


def test_the_runbook_says_who_is_told_as_the_command_does() -> None:
    """After an acknowledgement the clinician who took over gets an update, so "nobody is told" would contradict ``result``."""
    text = (RUNBOOKS / "crisis-escalation.md").read_text(encoding="utf-8")
    (line,) = (line for line in text.splitlines() if "`pages nobody`" in line)
    assert "nobody is told" not in line and "nobody is paged" in line
    assert f"`{cli._PAGES_NOBODY[cli.EpisodeAction.UPDATE]}`" in line and "phone them all the same" in line
