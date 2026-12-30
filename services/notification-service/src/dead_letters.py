"""Send a parked dead letter again, or close it once its work was done by hand (WS-06.F10).

    python -m src.dead_letters list       --operator LOGIN [--group GROUP | --id ID ...]
    python -m src.dead_letters send-again --operator LOGIN (--group GROUP | --id ID ...) [--although-paged] [--confirm]
    python -m src.dead_letters close      --operator LOGIN (--group GROUP | --id ID ...) --reason REASON [--confirm]

A dead letter is parked when its consumer group does not try it any more. Until somebody settles it, it is counted and
alerted on, so a second one in the same group raises no new alert. The command covers every consumer group.

``send-again`` gives the row back to its service, which handles it within about a minute. A crisis event whose episode had a
page already is held back, unless ``--although-paged`` says otherwise. That is no second page: notification-service pages a turn
once, and an open episode seldom again. ``result`` says for which rows nobody is paged: phone for them. ``close`` marks the row as resolved; ``--reason`` is
``by-hand``, ``paged`` or ``not-needed``. What somebody must have looked after is closed with ``by-hand`` only.

An operator runs it inside the notification-service container. Without ``--confirm`` nothing changes. It never shows or reads
out what an event says. The audit trail gets one row for each patient that is shown, and one for each dead letter before it is
changed; without them nothing is shown and nothing changes.

Exit codes: 0 done; 1 failed, refused or interrupted; 2 bad arguments. See docs/runbooks/crisis-escalation.md.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, NoReturn
from uuid import UUID

import structlog

from solace_clinical import level_rank
from solace_common.enums import CrisisLevel
from solace_events.reaper import OUTBOX_GROUP_PREFIX
from solace_events.retention import PROTOCOL_EVENT_TYPES
from solace_infrastructure.database import ConnectionPoolManager
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.production_guards import ProductionGuards

from .consumers import NOTIFICATION_GROUP, SAFETY_EVENT_TYPES
from .crisis_lookup import (
    _SAFE_ERRORS,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    ROW_LIMIT_SECONDS,
    SERVICE_NAME,
    LookupCliError,
    PoolFactory,
    _configure_stderr_logging,
    _environment,
    _is_strict,
    _login,
    _table,
)
from .domain.alert_settings import AlertSettings
from .domain.crisis_paging import CrisisSignal
from .domain.episodes import EpisodeAction, decide_episode
from .infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository

logger = structlog.get_logger(__name__)

# The events for which notification-service pages, when their level is HIGH or CRITICAL.
PAGING_EVENT_TYPES = frozenset(SAFETY_EVENT_TYPES)
REASONS = ("by-hand", "paged", "not-needed")
MAX_ROWS = 200  # of one run: each has rows of its own in the audit trail
RESOURCE = "event_dead_letter"
# What ``solace_events.reaper`` writes when it parks a row. Any other text could come from an event.
_PARKED_BECAUSE = frozenset({"no handler for event type", "redrive budget spent", "event cannot be read",
                             "unknown event type", "rejected by the handler"})
_COLUMNS = ("id", "consumer_group", "event_type", "level", "user_id", "dlq_entry_at", "redrive_count", "error_type",
            "parked_because", "page_went_out")

_PARKED = "NOT resolved AND NOT is_retriable"
# Codes, ids and times of the event, and nothing else of it.
_SELECT = f"""SELECT id, consumer_group, event_type, user_id, dlq_entry_at, redrive_count, error_type,
    resolution_notes AS parked_because, first_failure_at,
    COALESCE(original_event->>'crisis_level', original_event->>'priority', original_event->>'risk_level') AS level,
    original_event#>>'{{metadata,correlation_id}}' AS turn, original_event#>>'{{metadata,timestamp}}' AS detected_at
FROM event_dead_letter
WHERE {_PARKED} AND ($1::uuid[] IS NULL OR id = ANY($1)) AND ($2::text IS NULL OR consumer_group = $2)
ORDER BY dlq_entry_at, id LIMIT {MAX_ROWS}"""
# Whether the page for the episode of a crisis reached a clinician, at the level of the crisis or above. An episode covers the
# turns that it holds, and every detection from one window before its first one to one window after its last one, but none that
# came after it was resolved. The page for a rise counts apart from the re-pages: a level that nobody saw did not go out.
_PAGE_WENT_OUT = """SELECT EXISTS (SELECT 1 FROM crisis_alerts
    WHERE page_count > 0 AND page_count >= pages_requested - repage_count AND (max_level = 'CRITICAL' OR NOT $5::boolean)
      AND ((correlation_ids @> ARRAY[$2::uuid] AND (user_id = $1 OR pseudonymized_at IS NOT NULL))
           OR (user_id = $1 AND $3::timestamptz BETWEEN COALESCE(first_detected_at, opened_at) - $4::interval
                                                    AND last_event_at + $4::interval
               AND (resolved_at IS NULL OR resolved_at >= $3))))"""
_SEND_AGAIN = f"""UPDATE event_dead_letter
SET is_retriable = TRUE, redrive_count = 0, next_retry_at = now(), resolution_notes = $2
WHERE id = ANY($1::uuid[]) AND {_PARKED} RETURNING id"""
_CLOSE = f"""UPDATE event_dead_letter
SET resolved = TRUE, resolved_at = now(), resolution_notes = $2
WHERE id = ANY($1::uuid[]) AND {_PARKED} RETURNING id"""

# What notification-service does with a crisis for which it pages nobody.
_PAGES_NOBODY: dict[EpisodeAction | None, str] = {
    EpisodeAction.DUPLICATE: "this turn has an alert already",
    EpisodeAction.FOLD: "it joins an open alert",
    EpisodeAction.UPDATE: "the clinician who took over gets an update",
}
_PAGE_IS_OUT = "held back: a page went out"


class _Parser(argparse.ArgumentParser):
    """An argument parser whose errors never repeat what the operator typed."""

    def error(self, message: str) -> NoReturn:
        raise LookupCliError(EXIT_USAGE, "usage: {list,send-again,close} --operator LOGIN [--group GROUP | --id ID ...]; list "
                                         "needs neither, the other two one of them and --confirm to change anything; close "
                                         f"needs --reason {{{','.join(REASONS)}}}, and send-again takes --although-paged")


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line."""
    parser = _Parser(prog="dead_letters", allow_abbrev=False,
                     description="List the parked dead letters, send them again or close them; the audit trail names you.")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    for name, needs_rows in (("list", False), ("send-again", True), ("close", True)):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--operator", required=True, type=_login, help="your own work login, for example j.doe")
        rows = command.add_mutually_exclusive_group(required=needs_rows)
        rows.add_argument("--group", help="every parked row of this consumer group")
        rows.add_argument("--id", action="append", type=UUID, dest="ids", help="one row; repeat it for more")
        if needs_rows:
            command.add_argument("--confirm", action="store_true", help="do it; without this nothing changes")
        if name == "send-again":
            command.add_argument("--although-paged", action="store_true",
                                 help="also a crisis event whose episode had a page already; seldom a second page, see result")
        if name == "close":
            command.add_argument("--reason", required=True, choices=REASONS)
    return parser.parse_args(argv)


def _is_crisis(row: Any) -> bool:
    """Whether the event pages. One whose level cannot be read counts as one."""
    if row["event_type"] not in PAGING_EVENT_TYPES:
        return False
    level = _level(row)
    return level is None or level_rank(level) >= level_rank(CrisisLevel.HIGH)


def _level(row: Any) -> CrisisLevel | None:
    try:
        return CrisisLevel.from_string(row["level"])
    except (AttributeError, TypeError, ValueError):
        return None


def _detected_at(row: Any) -> datetime:
    """When the crisis was detected; the time of the first failure when the event does not say it."""
    try:
        at = datetime.fromisoformat(row["detected_at"])
    except (TypeError, ValueError):
        return row["first_failure_at"]
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def _turn(row: Any) -> UUID | None:
    try:
        return UUID(row["turn"])
    except (AttributeError, TypeError, ValueError):
        return None


def _now() -> datetime:
    return datetime.now(UTC)


async def _next_action(row: Any, pool: Any, settings: AlertSettings) -> EpisodeAction | None:
    """What notification-service does with this crisis when it gets it again now, decided by its own rules.

    None for an event that is no crisis, or that only another service gets again.
    """
    group = row["consumer_group"]
    if row["user_id"] is None or not _is_crisis(row) or not (
            group == NOTIFICATION_GROUP or group.startswith(OUTBOX_GROUP_PREFIX)):
        return None
    signal = CrisisSignal(
        user_id=row["user_id"], level=(_level(row) or CrisisLevel.CRITICAL).value, correlation_id=_turn(row) or row["id"],
        source="", categories=(), detected_at=_detected_at(row), event_id=row["id"])
    episodes = PostgresCrisisAlertRepository(pool)
    async with episodes.transaction() as tx:
        known = await episodes.find_by_correlation(tx, signal.user_id, signal.correlation_id)
        latest = await episodes.latest_for_user(tx, signal.user_id)
    action, _ = decide_episode(latest, signal, now=_now(), window_seconds=settings.alert_coalesce_seconds,
                               max_repages=settings.max_repages, duplicate_of=known)
    return action


async def _page_went_out(row: Any, pool: Any, settings: AlertSettings) -> bool | None:
    """Whether a clinician got the page for this crisis; None for an event that is no crisis."""
    if not _is_crisis(row):
        return None
    if row["user_id"] is None:
        return False
    return bool(await pool.fetchval(
        _PAGE_WENT_OUT, row["user_id"], _turn(row), _detected_at(row), timedelta(seconds=settings.alert_coalesce_seconds),
        _level(row) in (None, CrisisLevel.CRITICAL), timeout=30))


def _held_back(args: argparse.Namespace, row: Any, paged: bool | None, action: EpisodeAction | None) -> str | None:
    """Why the command leaves ``row`` as it is, or None."""
    if args.command == "send-again":
        if action is EpisodeAction.DUPLICATE and row["consumer_group"] == NOTIFICATION_GROUP:
            return f"held back: {_PAGES_NOBODY[action]}, so sending it again pages nobody"
        return _PAGE_IS_OUT if paged and not args.although_paged else None
    if args.reason == "by-hand" or (paged and args.reason == "paged"):
        return None
    # A crisis without a page, an event that nobody can read, or an erasure that a service did not do.
    owed = paged is False or row["event_type"] is None or row["event_type"] in PROTOCOL_EVENT_TYPES
    return "held back: say by-hand once the work is done" if owed or args.reason == "paged" else None


def _shown(row: Any, paged: bool | None) -> dict[str, Any]:
    because, level = row["parked_because"], _level(row)
    return {**{name: row[name] for name in _COLUMNS if name not in ("level", "parked_because", "page_went_out")},
            "level": None if level is None else level.value,
            "parked_because": because if because is None or because in _PARKED_BECAUSE else "other", "page_went_out": paged}


async def _write_trail(args: argparse.Namespace, rows: Sequence[Any], chosen: Sequence[Any], pool: Any) -> None:
    """One row for each patient in ``rows``, then one for each dead letter in ``chosen``, which are changed next.

    Raises:
        LookupCliError: a row could not be written.
    """
    action, actor = f"dead_letters {args.command}", f"operator:{args.operator}"
    patients = Counter(row["user_id"] for row in rows if row["user_id"] is not None)
    entries: list[tuple[AuditEventType, str | None, UUID | None, dict[str, str | int]]] = [
        (AuditEventType.PHI_READ, None, user_id, {"count": count}) for user_id, count in patients.items()]
    for row in chosen:
        reason = {"reason_code": args.reason} if args.command == "close" else (
            {"reason_code": "although-paged"} if args.although_paged else {})
        entries.append((AuditEventType.ADMIN_ACTION, str(row["id"]), row["user_id"],
                        {"service": row["consumer_group"], **reason}))
    if not entries:
        return
    try:
        await audit_runtime.configure_service_audit(SERVICE_NAME, pool, strict=_is_strict())
        # ``audit()`` never says that a row was lost, so the writer is asked itself.
        writer = audit_runtime._runtime.writer
        for event_type, resource_id, user_id, details in entries:
            async with asyncio.timeout(ROW_LIMIT_SECONDS):
                await writer.write(event_type, actor_id=actor, actor_type="user", action=action, outcome=AuditOutcome.SUCCESS,
                                   resource_type=RESOURCE, resource_id=resource_id,
                                   subject_user_id=None if user_id is None else str(user_id), details=details)
    except audit_runtime.AuditConfigError as exc:
        stopped = str(exc)  # it names a variable, never a value
    except Exception as exc:
        stopped = type(exc).__name__
    else:
        return
    raise LookupCliError(EXIT_ERROR, f"the audit trail could not be written ({stopped}), so nothing is shown and nothing was "
                                     "changed; try again")


async def run(args: argparse.Namespace, pool: Any) -> tuple[int, str, str | None]:
    """Do ``args.command``; the exit code, the table and the last line.

    Raises:
        LookupCliError: an id is no parked dead letter, or the audit trail could not be written. Nothing was changed.
    """
    rows = await pool.fetch(_SELECT, args.ids, args.group, timeout=30)
    if missing := sorted({*map(str, args.ids or ())} - {str(row["id"]) for row in rows}):
        raise LookupCliError(EXIT_ERROR, f"not a parked dead letter: {', '.join(missing)}. It is settled, its service still "
                                         "tries it, or the id is wrong; nothing was changed")
    settings = AlertSettings()
    paged = [await _page_went_out(row, pool, settings) for row in rows]
    table = [_shown(row, page) for row, page in zip(rows, paged, strict=True)]
    more = f"; there can be more than these {MAX_ROWS} rows: run it again" if len(rows) == MAX_ROWS else ""
    if args.command == "list":
        await _write_trail(args, rows, (), pool)
        if rows:
            return EXIT_OK, _table(_COLUMNS, table), more[2:] or None
        return EXIT_OK, _table(_COLUMNS, table), (
            "no parked dead letter. One that a service still tries again is in crisis_lookup dead-letters")
    actions = [await _next_action(row, pool, settings) if args.command == "send-again" else None for row in rows]
    held = [_held_back(args, row, page, action) for row, page, action in zip(rows, paged, actions, strict=True)]
    chosen = [row for row, why in zip(rows, held, strict=True) if why is None]
    code, last, done = EXIT_OK, "", set()
    done_as, would_be = ("sent again", "would be sent again") if args.command == "send-again" else ("closed", "would be closed")
    await _write_trail(args, rows, chosen if args.confirm else (), pool)
    if not args.confirm:
        last = f"dry run: nothing was changed. {len(chosen)} of {len(rows)} {would_be}; add --confirm to do it"
    elif chosen:
        sql, note = (_SEND_AGAIN, "sent again by an operator") if args.command == "send-again" else (
            _CLOSE, f"closed by an operator: {args.reason}")
        done = {row["id"] for row in await pool.fetch(sql, [row["id"] for row in chosen], note, timeout=30)}
        last = f"{len(done)} of {len(rows)} {done_as}"
        if args.command == "send-again" and done:
            last += "; the service of the group handles them within about a minute"
        if len(done) < len(chosen):
            code, last = EXIT_ERROR, last + "; the others were settled meanwhile: run list again"
    else:
        last = f"0 of {len(rows)} {done_as}"
    if _PAGE_IS_OUT in held:
        last += "; a crisis event whose episode had a page is held back: --although-paged sends it too"
    if silent := sum(action in _PAGES_NOBODY for action in actions):
        last += f"; {silent} of them page nobody: phone the clinician"
    for row, why, action in zip(table, held, actions, strict=True):
        but = f", but pages nobody: {_PAGES_NOBODY[action]}" if action in _PAGES_NOBODY else ""
        row["result"] = why or (would_be + but if not args.confirm else done_as + but if row["id"] in done
                                else "not changed: settled meanwhile")
    return code, _table((*_COLUMNS, "result"), table), last + more


async def _run(args: argparse.Namespace, pool_factory: PoolFactory | None) -> tuple[int, str, str | None]:
    if pool_factory is not None:
        pool, close = await pool_factory()
    else:
        ProductionGuards.assert_startup(_environment(), service_name=SERVICE_NAME,
                                        required_vars=("POSTGRES_PASSWORD", "AUDIT_HMAC_KEY"))  # as service start-up does
        pool, close = await ConnectionPoolManager.get_pool("default"), ConnectionPoolManager.close_all_pools
    try:
        return await run(args, pool)
    finally:
        try:
            await close()
        except (Exception, asyncio.CancelledError) as exc:  # the table must still be printed
            logger.warning("dead_letters_pool_close_failed", error_type=type(exc).__name__)


def main(argv: Sequence[str] | None = None, *, pool_factory: PoolFactory | None = None,
         configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
    stdout = sys.stdout
    table, message = None, None
    unsure = "with --confirm the change may be done: run list again"
    try:
        args = parse(argv)
        # Nothing a library prints may join the table.
        with contextlib.redirect_stdout(sys.stderr):
            if configure_logging:
                _configure_stderr_logging()
            code, table, message = asyncio.run(_run(args, pool_factory))
    except LookupCliError as exc:
        code, message = exc.exit_code, str(exc)
    except _SAFE_ERRORS as exc:
        code, message = EXIT_ERROR, " ".join(str(exc).split())
    except (KeyboardInterrupt, asyncio.CancelledError):
        code, message = EXIT_ERROR, f"interrupted; {unsure}"
    except Exception as exc:  # the text can quote a connection string: class name only
        code, message = EXIT_ERROR, f"failed ({type(exc).__name__}); {unsure}"
    if table is not None:
        print(table, file=stdout, flush=True)
    if message is not None:
        print(f"dead_letters: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
