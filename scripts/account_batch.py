"""What the operator commands for several accounts share (WS-03.F7): ``erase_accounts`` and ``end_credentials``.

The accounts come from ``--user-id``, given once or more, or from a list of ``scripts.restore_list`` (``--list FILE``, ``-`` for
stdin). They are worked on one after the other, and each one gets a line of ``name=value`` parts on stdout as soon as it is done.
One that fails does not stop the next. Ctrl-C lets the account in hand finish and begins no other.

Exit codes: 0 done, or a dry run; 1 at least one account failed, or interrupted; 2 bad arguments or no list.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar
from uuid import UUID

import structlog

from scripts.provision_clinician import (
    _SAFE_ERRORS,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    _configure_stderr_logging,
)
from scripts.reset_mfa import _HINTS, ResetCliError, _operator, _Parser
from scripts.restore_list import load_list

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class Outcome:
    """What became of one account. ``message`` is for stderr."""

    result: str
    failed: bool = False
    facts: Mapping[str, str] = field(default_factory=dict)
    message: str = ""


@dataclass(frozen=True)
class Command:
    """A command: its name, the accounts that it takes from a list, and what it says at the end."""

    name: str
    description: str
    listed: Callable[[Mapping[str, Any]], Sequence[str]]
    dry_run: str  # what --confirm would do
    done: str
    run_one: Callable[[UUID, Any, argparse.Namespace], Awaitable[Outcome]]  # never raises for one account's sake


ServiceFactory = Callable[[], Awaitable[tuple[Any, Callable[[], Awaitable[None]]]]]


class _BatchParser(_Parser):
    hints: ClassVar[dict[str, str]] = {**_HINTS, "--list": "must be a file, or - for stdin"}


def build_parser(command: Command) -> argparse.ArgumentParser:
    """The command line."""
    parser = _BatchParser(prog=command.name, allow_abbrev=False, description=command.description)
    parser.add_argument("--user-id", type=UUID, action="append", metavar="UUID", help="an account; can be repeated")
    parser.add_argument("--list", metavar="FILE", help="or the accounts of a list of scripts.restore_list; - for stdin")
    parser.add_argument("--operator", required=True, type=_operator, help="who runs this; it goes into the audit trail")
    parser.add_argument("--confirm", action="store_true", help="do it; without this nothing is changed")
    return parser


def _accounts(command: Command, args: argparse.Namespace) -> list[UUID]:
    if (args.user_id is None) == (args.list is None):
        raise ResetCliError(EXIT_USAGE, "name the accounts with either --user-id or --list")
    ids = args.user_id if args.list is None else [UUID(one) for one in command.listed(load_list(args.list))]
    return list(dict.fromkeys(ids))


async def _run(command: Command, args: argparse.Namespace, ids: Sequence[UUID], factory: ServiceFactory,
               show: Callable[[str], None]) -> tuple[int, str]:
    tools, close = await factory()
    outcomes: list[Outcome] = []
    interrupted = False
    try:
        for user_id in ids:
            work = asyncio.ensure_future(command.run_one(user_id, tools, args))
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError:  # Ctrl-C: asyncio.run cancels this task
                interrupted = True
                await asyncio.wait({work})
            outcome = work.result()
            outcomes.append(outcome)
            show(" ".join([f"user_id={user_id}", f"result={outcome.result}",
                           *(f"{name}={value}" for name, value in outcome.facts.items())]))
            if outcome.failed:
                logger.error("account_failed", command=command.name, user_id=str(user_id), reason=outcome.message)
            if interrupted:
                break
    finally:
        try:
            await close()
        except (Exception, asyncio.CancelledError) as exc:  # what was done must be reported
            logger.warning("account_batch_close_failed", command=command.name, error_type=type(exc).__name__)
    failed = [outcome for outcome in outcomes if outcome.failed]
    if interrupted and len(outcomes) < len(ids):
        return EXIT_ERROR, f"interrupted after {len(outcomes)} of {len(ids)} accounts: run it again"
    if failed:
        return EXIT_ERROR, f"{len(failed)} of {len(ids)} accounts are not done: {failed[0].message}; run it again"
    if not ids:
        return EXIT_OK, "no account is on the list"
    return EXIT_OK, command.done if args.confirm else f"nothing was changed. With --confirm this will {command.dry_run}"


def main(command: Command, argv: Sequence[str] | None, factory: ServiceFactory, *, configure_logging: bool = False) -> int:
    """Run a command and return its exit code (``--help`` exits instead)."""
    stdout = sys.stdout
    try:
        args = build_parser(command).parse_args(argv)
        ids = _accounts(command, args)
        with contextlib.redirect_stdout(sys.stderr):  # nothing a library prints may join the result lines
            if configure_logging:
                _configure_stderr_logging()
            code, message = asyncio.run(_run(
                command, args, ids, factory, lambda line: print(line, file=stdout, flush=True)))
    except ResetCliError as exc:
        code, message = exc.exit_code, str(exc)
    except _SAFE_ERRORS as exc:
        code, message = EXIT_ERROR, " ".join(str(exc).split())
    except (KeyboardInterrupt, asyncio.CancelledError):  # before the first account, or a second Ctrl-C
        code, message = EXIT_ERROR, "interrupted; an account may be half done: run it again"
    except Exception as exc:  # the text can quote the input or a connection string: class name only
        code, message = EXIT_ERROR, f"failed ({type(exc).__name__}); see the lines of the accounts that are done, and run it again"
    print(f"{command.name}: {message}", file=sys.stderr)
    return code
