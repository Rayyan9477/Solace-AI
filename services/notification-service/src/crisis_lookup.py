"""Show an operator who may be waiting for a clinician, with a row in the audit trail (WS-13.F6, WS-13.F9).

    python -m src.crisis_lookup {open-alerts,dead-letters,unsent-events} --operator LOGIN [--emergency]

``open-alerts``: the alerts that nobody has acknowledged. ``dead-letters``: the events that notification-service could not
handle, and the crisis events that a service gave up sending. ``unsent-events``: the crisis events on their way, which still
wait in the outbox of a service, or are in Kafka and notification-service has not handled them.

An operator runs it inside the notification-service container. It writes one PHI_READ row for each patient it is about to
show, then prints the table. When a row cannot be written it prints nothing and says why; ``--emergency`` prints all the
same, and logs every row that is missing. Stdout is the table only. Everything else goes to stderr: JSON logs, and on
failure one last ``crisis_lookup: ...`` line. An empty table has such a line too: it says where the view looked.

Exit codes: 0 shown; 1 failed or interrupted, nothing is shown; 2 bad arguments; 3 shown in an emergency without all rows.
See docs/runbooks/crisis-escalation.md.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import re
import sys
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, NoReturn
from uuid import UUID

import structlog

from solace_infrastructure.database import ConnectionPoolManager
from solace_infrastructure.postgres import DatabaseConfigError
from solace_infrastructure.runtime import ServiceRuntimeSpec, StartupDependencyError
from solace_infrastructure.runtime.logging import configure_service_logging
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.production_guards import ProductionGuards, ProductionSecurityError, is_strict_environment

logger = structlog.get_logger(__name__)

PoolFactory = Callable[[], Awaitable[tuple[Any, Callable[[], Awaitable[None]]]]]

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_UNAUDITED = 0, 1, 2, 3
SERVICE_NAME = "notification-service"
ROW_LIMIT_SECONDS = 5.0  # for one row; in an emergency for all of them together
# A login, and not a full name or an address: the trail holds neither.
_LOGIN = re.compile(r"[A-Za-z][A-Za-z0-9._-]{1,63}")


@dataclass(frozen=True)
class View:
    """What can be shown: the query, whose ``user_id`` is the patient, what a row of the trail calls it, and what an empty
    answer says."""

    sql: str
    columns: tuple[str, ...]
    resource_type: str
    when_empty: str


def _view(columns: str, source: str, resource_type: str, when_empty: str) -> View:
    names = tuple(column.rsplit(" AS ", 1)[-1] for column in columns.split(", "))
    return View(f"SELECT {columns} FROM {source}", names, resource_type, when_empty)


# The events that page a clinician: ``solace_events.retention.CRISIS_PAGE_EVENT_TYPES``.
_PAGES = "event_type IN ('safety.crisis.detected', 'safety.escalation.triggered')"

# No table is under row level security, and no query reads what a patient wrote. The runbook has each query for psql too.
VIEWS = {
    "open-alerts": _view(
        "alert_id, user_id, max_level, opened_at, last_paged_at, page_count, pages_requested, repage_count",
        "crisis_alerts WHERE status = 'open' ORDER BY opened_at", "crisis_alert",
        "no row: no alert is open. This view shows no event that did not reach notification-service, or that it has not "
        "handled yet: look at dead-letters and unsent-events too"),
    "dead-letters": _view(
        "id, event_type, user_id, dlq_entry_at, redrive_count, is_retriable, error_type, consumer_group",
        "event_dead_letter WHERE NOT resolved AND (consumer_group = 'solace-group-notifications' "
        f"OR (consumer_group LIKE 'outbox:%' AND {_PAGES})) ORDER BY dlq_entry_at",
        "event_dead_letter",
        "no row in the group solace-group-notifications, and no crisis event in a group outbox:<service>, of any service. "
        "Other groups are not looked at. An event that still waits to be sent or handled is in unsent-events"),
    # A FAILED row has a dead letter, which the other view shows until it is resolved. One without any is shown here.
    # A PUBLISHED row is in Kafka. notification-service writes a ledger row once it has handled the event, or a dead letter;
    # with neither nobody was told. The outbox and Kafka keep an event for 7 days, the ledger for 30.
    "unsent-events": _view(
        "id, event_type, aggregate_id AS user_id, created_at, status, retry_count, next_retry_at, source_service",
        f"event_outbox AS event WHERE {_PAGES} AND (status IN ('PENDING', 'PUBLISHING') OR (status = 'FAILED' AND NOT EXISTS "  # noqa: S608 - constants of this module
        "(SELECT 1 FROM event_dead_letter AS letter WHERE letter.user_id = event.aggregate_id AND letter.event_id = "
        "event.event_id AND letter.consumer_group = 'outbox:' || event.source_service)) OR (status = 'PUBLISHED' AND "
        "published_at > now() - interval '7 days' AND NOT EXISTS (SELECT 1 FROM processed_events AS done WHERE done.event_id = "
        "event.event_id AND done.consumer_group = 'solace-group-notifications') AND NOT EXISTS (SELECT 1 FROM event_dead_letter "
        "AS letter WHERE letter.user_id = event.aggregate_id AND letter.event_id = event.event_id AND letter.consumer_group = "
        "'solace-group-notifications'))) ORDER BY created_at",
        "event_outbox",
        "no row: no crisis event waits in event_outbox, of every service, and none of the last 7 days is in Kafka and not "
        "handled by notification-service. An event that one of them gave up is in dead-letters, and one that could not be stored "
        "is in the logs of the service only"),
}

# Errors whose text names settings only, never their values.
_SAFE_ERRORS = (DatabaseConfigError, ProductionSecurityError, StartupDependencyError)


class LookupCliError(Exception):
    """A refused or failed run: the exit code and a message safe to print."""

    def __init__(self, exit_code: int, message: str) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class _Parser(argparse.ArgumentParser):
    """An argument parser whose errors never repeat what the operator typed."""

    def error(self, message: str) -> NoReturn:
        raise LookupCliError(EXIT_USAGE, "usage: {open-alerts,dead-letters,unsent-events} --operator LOGIN [--emergency]; the "
                                         "login is 2 to 64 letters, digits, dots, hyphens or underscores, and starts with "
                                         "a letter")


def _login(value: str) -> str:
    if not _LOGIN.fullmatch(value):
        raise ValueError
    return value


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = _Parser(prog="crisis_lookup", allow_abbrev=False,
                     description="Show the open crisis alerts, the unresolved dead letters or the crisis events that wait "
                                 "to be sent or handled; the audit trail names you.")
    parser.add_argument("view", choices=sorted(VIEWS))
    parser.add_argument("--operator", required=True, type=_login, help="your own work login, for example j.doe")
    parser.add_argument("--emergency", action="store_true", help="show the patients also when the trail cannot be written")
    return parser


async def _write_rows(args: argparse.Namespace, patients: Mapping[UUID, int], pool: Any) -> str | None:
    """Write one row for each of ``patients``, with the number of lines about them; what stopped it, or None.

    In an emergency each row that is missing is logged, and all rows together get the time of one: somebody is waiting.
    """
    view, stopped, written = VIEWS[args.view], None, 0
    details: dict[str, str | int] = {"reason_code": "emergency"} if args.emergency else {}
    try:
        await audit_runtime.configure_service_audit(SERVICE_NAME, pool, strict=_is_strict())
        trail = audit_runtime._runtime
        # ``audit()`` never says that a row was lost, so the writer is asked itself.
        async with asyncio.timeout(ROW_LIMIT_SECONDS if args.emergency else None):
            for user_id, count in patients.items():
                async with asyncio.timeout(ROW_LIMIT_SECONDS):
                    await trail.writer.write(
                        AuditEventType.PHI_READ, actor_id=f"operator:{args.operator}", actor_type="user",
                        action=f"crisis_lookup {args.view}", outcome=AuditOutcome.SUCCESS,
                        resource_type=view.resource_type, subject_user_id=str(user_id),
                        details={"count": count, **details})
                written += 1
    except audit_runtime.AuditConfigError as exc:
        stopped = str(exc)  # it names a variable, never a value
    except Exception as exc:
        stopped = type(exc).__name__
    if stopped is not None and args.emergency:
        for user_id in list(patients)[written:]:
            logger.critical("audit_write_failed", service=SERVICE_NAME, event_type=AuditEventType.PHI_READ.value,
                            error_type=stopped, operator=args.operator, view=args.view, user_id=str(user_id))
    return stopped


async def look_up(args: argparse.Namespace, pool: Any) -> tuple[str, bool, str | None]:
    """The table of ``args.view``, once every patient in it has a row, whether all of them have, and where an empty one looked.

    Raises:
        LookupCliError: a row could not be written, and this is no emergency.
    """
    rows = await pool.fetch(VIEWS[args.view].sql, timeout=30)
    patients = Counter(row["user_id"] for row in rows if row["user_id"] is not None)
    stopped = await _write_rows(args, patients, pool) if patients else None
    if stopped is not None and not args.emergency:
        raise LookupCliError(
            EXIT_ERROR, f"the audit trail could not be written ({stopped}), so nothing is shown; try again, or add "
                        "--emergency when a person may be in danger")
    return _table(VIEWS[args.view].columns, rows), stopped is None, None if rows else VIEWS[args.view].when_empty


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "t" if value else "f"
    text = value.astimezone(UTC).isoformat() if isinstance(value, datetime) else str(value)
    return "".join(c if c.isprintable() else "?" for c in text)  # the type of an event is the word of its sender


def _table(columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    """The rows as ``psql`` shows them."""
    cells = [tuple(columns), *(tuple(_cell(row[name]) for name in columns) for row in rows)]
    widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
    head, *lines = (" | ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)) for line in cells)
    count = f"({len(rows)} row{'' if len(rows) == 1 else 's'})"
    return "\n".join((head, "-+-".join("-" * width for width in widths), *lines, count))


def _environment() -> str:
    return os.environ.get("NOTIFICATION_SERVICE_ENV") or "development"


def _is_strict() -> bool:
    return is_strict_environment(_environment()) or is_strict_environment()


async def _run(args: argparse.Namespace, pool_factory: PoolFactory | None) -> tuple[str, bool, str | None]:
    if pool_factory is not None:
        pool, close = await pool_factory()
    else:
        # As service start-up does. In an emergency a bad key of the trail only costs the rows.
        ProductionGuards.assert_startup(
            _environment(), service_name=SERVICE_NAME,
            required_vars=("POSTGRES_PASSWORD",) if args.emergency else ("POSTGRES_PASSWORD", "AUDIT_HMAC_KEY"))
        pool, close = await ConnectionPoolManager.get_pool("default"), ConnectionPoolManager.close_all_pools
    try:
        return await look_up(args, pool)
    finally:
        try:
            await close()
        except (Exception, asyncio.CancelledError) as exc:  # the table must still be printed
            logger.warning("crisis_lookup_pool_close_failed", error_type=type(exc).__name__)


def _configure_stderr_logging() -> None:
    """The services' JSON logging, on stderr."""
    configure_service_logging(ServiceRuntimeSpec(service_name=SERVICE_NAME, environment=_environment(), handles_phi=True))
    # structlog's default factory keeps the process's original stdout; main() redirects sys.stdout for the rest.
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))


def main(argv: Sequence[str] | None = None, *, pool_factory: PoolFactory | None = None,
         configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
    stdout = sys.stdout
    code, table, message = EXIT_OK, None, None
    try:
        args = build_parser().parse_args(argv)
        # Nothing a library prints may join the table.
        with contextlib.redirect_stdout(sys.stderr):
            if configure_logging:
                _configure_stderr_logging()
            table, audited, message = asyncio.run(_run(args, pool_factory))
        if not audited:
            code, message = EXIT_UNAUDITED, ("shown without a row in the audit trail for every patient: write your name, the "
                                             "time and the ids above into the incident record")
    except LookupCliError as exc:
        code, message = exc.exit_code, str(exc)
    except _SAFE_ERRORS as exc:
        code, message = EXIT_ERROR, " ".join(str(exc).split())
    except (KeyboardInterrupt, asyncio.CancelledError):
        code, message = EXIT_ERROR, "interrupted; nothing is shown"
    except Exception as exc:  # the text can quote a connection string: class name only
        code, message = EXIT_ERROR, f"failed ({type(exc).__name__}); nothing is shown"
    if table is not None:
        print(table, file=stdout, flush=True)
    if message is not None:
        print(f"crisis_lookup: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
