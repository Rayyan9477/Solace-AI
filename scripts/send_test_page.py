"""Page whoever is on call once, to see that a page arrives (WS-03.F7).

    python -m scripts.send_test_page --operator NAME [--confirm]

An operator runs it inside the user-service container, after they have told the people on call by phone: the page looks like a
real one, also in its SMS. See docs/runbooks/backup-restore.md.

It stores one CRITICAL detection about a user id that nobody has in the outbox of user-service, and from there it goes the way
of a real one: Kafka, notification-service, the on-call roster, the mail relay. Nobody with that id has a care team, so the
primaries on call get it. It names no patient and no category. The alert is open, is sent again and raises the alerts of the
runbook like any other until somebody acknowledges it.

Stdout has ``user_id`` and ``result`` (``dry_run``, ``sent``, ``failed``). ``sent`` says that the event is stored, not that a mail
has arrived: ask the people.

Exit codes: 0 stored, or a dry run; 1 failed; 2 bad arguments.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from scripts import erase_accounts
from scripts.provision_clinician import (
    _SAFE_ERRORS,
    EXIT_ERROR,
    EXIT_OK,
    SERVICE_NAME,
    _configure_stderr_logging,
)
from scripts.reset_mfa import ResetCliError, _operator, _Parser
from solace_events.schemas import CrisisDetectedEvent, EventMetadata
from solace_security.audit import AuditEventType, AuditOutcome


@dataclass(frozen=True)
class PageTools:
    """``write_audit`` takes the arguments of ``AuditWriter.write``. Both raise when they fail."""

    publish: Callable[[CrisisDetectedEvent], Awaitable[Any]]
    write_audit: Callable[..., Awaitable[Any]]


ServiceFactory = Callable[[], Awaitable[tuple[PageTools, Callable[[], Awaitable[None]]]]]


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = _Parser(prog="send_test_page", allow_abbrev=False, description="Page whoever is on call once, as a test.")
    parser.add_argument("--operator", required=True, type=_operator, help="who runs this; it goes into the audit trail")
    parser.add_argument("--confirm", action="store_true", help="do it; without this nobody is paged")
    return parser


async def _send(operator: str, factory: ServiceFactory) -> str:
    """The user id of the page."""
    tools, close = await factory()
    try:
        event = CrisisDetectedEvent(
            user_id=uuid4(), crisis_level="CRITICAL", trigger_indicators=[], detection_layer=1, confidence="1",
            escalation_action="page_on_call", metadata=EventMetadata(source_service=SERVICE_NAME))
        await tools.write_audit(
            AuditEventType.ADMIN_ACTION, actor_id=operator, actor_type="system", action="send_test_page",
            outcome=AuditOutcome.SUCCESS, resource_type="crisis_page", resource_id=str(event.user_id))
        await tools.publish(event)
        return str(event.user_id)
    finally:
        await close()


async def default_service_factory() -> tuple[PageTools, Callable[[], Awaitable[None]]]:
    """The event plane and the audit trail of the running user-service."""
    tools, close = await erase_accounts.default_service_factory()
    return PageTools(publish=tools.publish, write_audit=tools.write_audit), close


def main(argv: Sequence[str] | None = None, *, service_factory: ServiceFactory | None = None,
         configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
    stdout, facts = sys.stdout, "result=failed"
    try:
        args = build_parser().parse_args(argv)
        if not args.confirm:
            code, facts = EXIT_OK, "result=dry_run"
            message = "nobody was paged. With --confirm everybody who is on call as a primary gets a page like a real one"
        else:
            with contextlib.redirect_stdout(sys.stderr):  # nothing a library prints may join the facts
                if configure_logging:
                    _configure_stderr_logging()
                user_id = asyncio.run(_send(args.operator, service_factory or default_service_factory))
            code, facts = EXIT_OK, f"user_id={user_id}\nresult=sent"
            message = "the page is on its way. Ask the people on call for it, and let one of them acknowledge it"
    except ResetCliError as exc:
        code, message = exc.exit_code, str(exc)
        facts = "" if code != EXIT_ERROR else facts
    except _SAFE_ERRORS as exc:
        code, message = EXIT_ERROR, " ".join(str(exc).split())
    except (KeyboardInterrupt, asyncio.CancelledError):
        code, message = EXIT_ERROR, "interrupted; the page may have gone out"
    except Exception as exc:  # the text can quote a connection string: class name only
        code, message = EXIT_ERROR, f"failed ({type(exc).__name__}); the page did not go out"
    if facts:
        print(facts, file=stdout, flush=True)
    print(f"send_test_page: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
