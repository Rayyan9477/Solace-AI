"""Say who may register: admit addresses, withdraw them, and list the admissions by number (WS-14.F7).

    python -m scripts.admissions admit --addresses FILE --operator NAME
    python -m scripts.admissions withdraw (--number N... | --addresses FILE) --operator NAME
    python -m scripts.admissions list

An operator runs it inside the user-service container; see docs/runbooks/clinician-onboarding.md, step 5.
With ``REGISTRATION_ADMISSION=list``, which staging and production need, only an admitted address gets an account, with a
password or with Google. Clinicians and admins need no admission: ``scripts.provision_clinician`` makes their accounts.

``--addresses`` is a file with one address on each line, or ``-`` for stdin; blank lines and lines that begin with ``#`` are
passed over. **An address is never an argument**, so it is in no shell history and no process list. One bad line stops the run
before anything is changed.

The database keeps a blind index of each address, who admitted it and when, and no address. So no output names one: ``admit``
gives for each ``line`` of the file its ``number``, and whoever keeps the file keeps the two together. ``result`` is ``admitted``,
``already_admitted``, ``withdrawn`` or ``not_on_the_list``, and ``account`` says whether the address has an account (``exists``,
``none``). A withdrawal says it for an address that is ``not_on_the_list`` too, but not for a number, which then leads to no
address any more. **A withdrawal does not close an account**; the last line says how many go on. A registration that runs at the
same moment either has its account by then or is refused. An account that is erased takes its admission with it.

Every change has its audit row (``admit_registration``, ``withdraw_registration``) with the number, and without the row it is not
made. Everything but the result lines goes to stderr.

Exit codes: 0 done, or nothing to do; 1 failed or interrupted: the lines that were printed are done, so run it again; 2 bad
arguments or a bad line.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import UTC
from pathlib import Path
from typing import Any, ClassVar

import structlog

from scripts.provision_clinician import (
    _REQUIRED_SECRETS,
    _SAFE_ERRORS,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    SERVICE_NAME,
    _configure_stderr_logging,
)
from scripts.reset_mfa import _AUDIT_TIMEOUT_SECONDS, ResetCliError, _operator, _Parser
from solace_infrastructure.database import ConnectionPoolManager
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.phi_codec import get_phi_codec
from solace_security.production_guards import ProductionGuards, is_strict_environment
from src.config import EmailValidationConfig, ServiceConfig, allow_special_use_tlds
from src.domain.entities import normalize_email
from src.infrastructure.admission_repository import Admission, PostgresAdmissionRepository

logger = structlog.get_logger(__name__)

Show = Callable[[str], None]


class _AdmissionsParser(_Parser):
    hints: ClassVar[dict[str, str]] = {
        "--addresses": "must be a file with one address on each line, or - for stdin",
        "--number": "must be a number that this command printed",
        "--operator": "must be your operator name: letters, digits, dot, dash and underscore, 64 at most, no address",
    }


def _number(value: str) -> int:
    if not value.isascii() or not value.isdigit() or not 0 < int(value) < 2**63:
        raise ValueError
    return int(value)


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = _AdmissionsParser(prog="admissions", allow_abbrev=False, description="Say who may register.")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_AdmissionsParser)
    for name, text in (("admit", "let these addresses register"), ("withdraw", "take admissions back; accounts stay"),
                       ("list", "show the admissions by number, without addresses")):
        command = commands.add_parser(name, help=text, description=text, allow_abbrev=False)
        if name == "list":
            continue
        command.add_argument("--addresses", metavar="FILE", required=name == "admit", help="one on each line, or - for stdin")
        if name == "withdraw":
            command.add_argument("--number", type=_number, action="append", metavar="N", help="or an admission; can be repeated")
        command.add_argument("--operator", required=True, type=_operator, help="who runs this; it goes into the audit trail")
    return parser


def read_addresses(source: str) -> list[tuple[int, str]]:
    """The line numbers and addresses of a file or of stdin, spelled as a registration stores them.

    Raises:
        ResetCliError: It cannot be read, holds no address, or a line is none. The message quotes nothing of it.
    """
    try:
        text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise ResetCliError(EXIT_USAGE, f"the addresses cannot be read ({type(exc).__name__}); nothing was changed") from None
    found = []
    for line, value in enumerate(text.removeprefix("\ufeff").splitlines(), start=1):
        if not (value := value.strip()) or value.startswith("#"):
            continue
        try:
            if len(address := normalize_email(value)) > 255:  # registration takes no longer one
                raise ValueError
        except ValueError:
            raise ResetCliError(EXIT_USAGE, f"line {line} is not an email address; nothing was changed") from None
        found.append((line, address))
    if not found:
        raise ResetCliError(EXIT_USAGE, "there is no address; nothing was changed")
    return found


def _facts(**facts: Any) -> str:
    return " ".join(f"{name}={value}" for name, value in facts.items() if value is not None)


def _account(admission: Admission) -> str | None:
    return {True: "exists", False: "none", None: None}[admission.has_account]


async def _audit(action: str, operator: str, number: int) -> None:
    """The row of one change. Not ``audit_runtime.audit``: that never raises, and without its row nothing may change."""
    await asyncio.wait_for(audit_runtime._runtime.writer.write(
        AuditEventType.ADMIN_ACTION, actor_id=operator, actor_type="system", action=action, outcome=AuditOutcome.SUCCESS,
        resource_type="registration_admission", resource_id=str(number), subject_user_id=None, details={}),
        _AUDIT_TIMEOUT_SECONDS)


async def _admit(operator: str, addresses: Iterable[tuple[int, str]], show: Show) -> str:
    async def audit(number: int) -> None:
        await _audit("admit_registration", operator, number)

    admissions, new = PostgresAdmissionRepository(operator), 0
    for line, address in addresses:
        admission = await admissions.admit(address, audit=audit)
        new += admission.changed
        show(_facts(line=line, number=admission.number, result="admitted" if admission.changed else "already_admitted",
                    account=_account(admission)))
    return f"{new} new on the list. Keep the numbers with your file: the list holds no address"


async def _withdraw(operator: str, what: Iterable[tuple[dict[str, Any], dict[str, Any]]], show: Show) -> str:
    async def audit(number: int) -> None:
        await _audit("withdraw_registration", operator, number)

    admissions, done = PostgresAdmissionRepository(operator), []
    for named, shown in what:
        done.append(admission := await admissions.withdraw(**named, audit=audit))
        if admission.changed:
            shown = shown | {"number": admission.number}
        show(_facts(**shown, result="withdrawn" if admission.changed else "not_on_the_list", account=_account(admission)))
    message, ending = f"{sum(admission.changed for admission in done)} admissions are withdrawn", ""
    for changed, whose in ((True, "of them"), (False, "of the addresses that are not on the list")):
        if count := sum(admission.changed is changed and admission.has_account is True for admission in done):
            message += f"; {count} {whose} {'has an account, which stays' if count == 1 else 'have accounts, which stay'} open"
            ending = ": a withdrawal closes none"
    return message + ending


async def _list(show: Show) -> str:
    # The name of the operator only opens the list here; nothing is written.
    rows = await PostgresAdmissionRepository("list").list_all()
    for row in rows:
        show(_facts(number=row.number, admitted_at=row.admitted_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    admitted_by=row.admitted_by, account=_account(row)))
    return f"{len(rows)} admissions"


async def _open_stores(*, changes: bool) -> Callable[[], Awaitable[None]]:
    """The keys and the pool of the running service, and the audit trail for a change; returns the closer."""
    # As service start-up does: a strict environment refuses unsafe or contradictory settings.
    environment = ServiceConfig().env
    ProductionGuards.assert_startup(environment, service_name=SERVICE_NAME, required_vars=_REQUIRED_SECRETS)
    strict = is_strict_environment(environment)
    get_phi_codec(strict=strict)
    pool = await ConnectionPoolManager.get_pool("default")
    try:
        if changes:  # refused in every environment when the trail is not configured
            await audit_runtime.configure_service_audit(SERVICE_NAME, pool, strict=strict)
    except BaseException:
        await ConnectionPoolManager.close_all_pools()
        raise
    return ConnectionPoolManager.close_all_pools


async def _run(args: argparse.Namespace, addresses: list[tuple[int, str]], show: Show) -> str:
    close = await _open_stores(changes=args.command != "list")
    try:
        if args.command == "admit":
            return await _admit(args.operator, addresses, show)
        if args.command == "withdraw":
            return await _withdraw(args.operator, [
                *(({"number": number}, {"number": number}) for number in dict.fromkeys(args.number or ())),
                *(({"email": address}, {"line": line}) for line, address in addresses)], show)
        return await _list(show)
    finally:
        try:
            await close()
        except (Exception, asyncio.CancelledError) as exc:  # what was done must be reported
            logger.warning("admissions_close_failed", error_type=type(exc).__name__)


def _parse(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[tuple[int, str]]]:
    args = build_parser().parse_args(argv)
    if args.command == "withdraw" and (args.number is None) == (args.addresses is None):
        raise ResetCliError(EXIT_USAGE, "name the admissions with either --number or --addresses")
    if getattr(args, "addresses", None) is None:
        return args, []
    # As the service reads them: the end-to-end tests register addresses of a reserved domain.
    allow_special_use_tlds(EmailValidationConfig().allow_special_use_tlds)
    return args, read_addresses(args.addresses)


def main(argv: Sequence[str] | None = None, *, configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
    stdout, code = sys.stdout, EXIT_OK
    again = "; the lines that were printed are done: run it again"
    try:
        with contextlib.redirect_stdout(sys.stderr):  # nothing a library prints may join the result lines
            if configure_logging:
                _configure_stderr_logging()
            args, addresses = _parse(argv)
            message = asyncio.run(_run(args, addresses, lambda line: print(line, file=stdout, flush=True)))
    except ResetCliError as exc:
        code, message = exc.exit_code, str(exc)
    except _SAFE_ERRORS as exc:
        code, message = EXIT_ERROR, " ".join(str(exc).split())
    except (KeyboardInterrupt, asyncio.CancelledError):
        code, message = EXIT_ERROR, f"interrupted{again}"
    except Exception as exc:  # the text can quote the input or a connection string: class name only
        code, message = EXIT_ERROR, f"failed ({type(exc).__name__}){again}"
    print(f"admissions: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
