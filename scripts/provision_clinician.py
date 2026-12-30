"""Create a CLINICIAN or ADMIN account and print its one-time set-password link (IF-08, MVP-105, D-13), or change the
phone number of one that exists (WS-14.F7).

    python -m scripts.provision_clinician --email E --display-name N --phone +1XXXXXXXXXX
        [--on-call] [--backup] [--role CLINICIAN|ADMIN] [--assign USER_ID]
    python -m scripts.provision_clinician set-phone --user-id UUID --phone +1XXXXXXXXXX --operator NAME [--confirm]

An operator runs it inside the user-service container; no public route creates privileged accounts. Stdout is
exactly two lines, ``user_id=<uuid>`` and ``set_password_url=<frontend>/set-password?token=<token>``. Everything
else goes to stderr: PHI-sanitised JSON logs, and on failure one last ``provision_clinician: ...`` line that never
repeats the email, name or phone number.

Exit codes: 0 created; 1 failed or interrupted; 2 bad arguments; 3 the email already has an account. After 1 the two lines are
printed only when the account was created and just the ``--assign`` step failed or was interrupted.

``set-phone``: the app refuses a clinician or admin who changes their own number, because the SMS of a page goes to it and a
stolen session must not move it. Prove who is asking first (see the runbook). Without ``--confirm`` it only shows whose
number it is. With it, an audit row comes first, without which nothing is changed, then the change, then a last row; both
have the operator and the account, and no number. Stdout has ``name=value`` lines: ``user_id``, ``role``, ``status``,
``on_call`` and ``result`` (``dry_run``, ``changed``, ``failed``). Exit codes: 0 done or a dry run; 1 failed, or changed but
the last audit row is missing; 2 bad arguments, or no such clinician or admin.
See docs/runbooks/clinician-onboarding.md.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import re
import sys
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from typing import Any, NoReturn, TypeVar
from urllib.parse import urlencode
from uuid import UUID

import structlog

from solace_infrastructure.database import ConnectionPoolManager
from solace_infrastructure.postgres import DatabaseConfigError
from solace_infrastructure.runtime import ServiceRuntimeSpec, StartupDependencyError
from solace_infrastructure.runtime.logging import configure_service_logging
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.phi_codec import PHIConfigError, get_phi_codec
from solace_security.production_guards import (
    ProductionGuards,
    ProductionSecurityError,
    is_strict_environment,
)
from src.config import ServiceConfig
from src.domain.entities import EMAIL_REGEX, User
from src.domain.service import PRIVILEGED_ROLES, ProvisioningCancelled, ServiceIntegrationSettings, UserService
from src.domain.value_objects import E164_NUMBER, UserRole
from src.infrastructure.password_service import PasswordConfig, PasswordService
from src.infrastructure.postgres_repository import (
    PostgresAccountTokenRepository,
    PostgresConsentRepository,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
)

logger = structlog.get_logger(__name__)

ServiceFactory = Callable[[], Awaitable[tuple[UserService, Callable[[], Awaitable[None]]]]]

T = TypeVar("T")

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_EXISTS = 0, 1, 2, 3
SET_PHONE = "set-phone"
_AUDIT_TIMEOUT_SECONDS = 5.0
_OPERATOR = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # as scripts.reset_mfa, which imports this module
SERVICE_NAME = "user-service"
# Every secret this command reads. The guard compares only the names it is given with the public development values.
_REQUIRED_SECRETS = ("POSTGRES_PASSWORD", "ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "AUDIT_HMAC_KEY")

# What each flag accepts. argparse's own messages quote the rejected value, so they are never printed.
_HINTS = {
    "--email": "must be an email address",
    "--display-name": "must be 1 to 100 printable characters",
    "--phone": "must be an E.164 number: +, the country code and the number, digits only",
    "--on-call": "takes no value",
    "--backup": "takes no value",
    "--role": "must be CLINICIAN or ADMIN",
    "--assign": "must be a user ID (UUID)",
    "--user-id": "must be a user ID (UUID)",
    "--operator": "must be your operator name: letters, digits, dot, dash and underscore, 64 at most, no address",
    "--confirm": "takes no value",
}

# Errors whose text names settings only, never their values.
_SAFE_ERRORS = (DatabaseConfigError, PHIConfigError, ProductionSecurityError, StartupDependencyError,
                audit_runtime.AuditConfigError)


class ProvisionCliError(Exception):
    """A refused or failed run: the exit code, a message safe to print, and the account if it exists anyway."""

    def __init__(self, exit_code: int, message: str, *, created: tuple[UUID, str] | None = None) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.created = created


class _Parser(argparse.ArgumentParser):
    """An argument parser whose errors never repeat what the operator typed."""

    def error(self, message: str) -> NoReturn:
        option = re.match(r"argument (--[a-z-]+):", message)
        if message.startswith("the following arguments are required: "):
            safe = message
        elif option and option[1] in _HINTS:
            safe = f"{option[1]} {_HINTS[option[1]]}"
        else:
            safe = "unrecognized arguments"
        raise ProvisionCliError(EXIT_USAGE, safe)


def _email(value: str) -> str:
    value = value.strip()
    if not EMAIL_REGEX.fullmatch(value) or len(value) > 255:
        raise ValueError
    return value


def _display_name(value: str) -> str:
    value = value.strip()
    if not 1 <= len(value) <= 100 or not value.isprintable():
        raise ValueError
    return value


def _phone(value: str) -> str:
    if not E164_NUMBER.fullmatch(value):
        raise ValueError
    return value


def _role(value: str) -> UserRole:
    role = UserRole(value.lower())
    if role not in PRIVILEGED_ROLES:
        raise ValueError
    return role


def _operator(value: str) -> str:
    if not _OPERATOR.fullmatch(value):
        raise ValueError
    return value


def build_parser() -> argparse.ArgumentParser:
    """The command line of IF-08."""
    parser = _Parser(prog="provision_clinician", allow_abbrev=False,
                     description="Create a CLINICIAN or ADMIN account and print its one-time set-password link.",
                     epilog=f"To change the phone number of an account that exists: provision_clinician {SET_PHONE} --help")
    parser.add_argument("--email", required=True, type=_email, help="work email; crisis pages go to it")
    parser.add_argument("--display-name", required=True, type=_display_name)
    parser.add_argument("--phone", required=True, type=_phone, help="E.164, for example +15555550100")
    parser.add_argument("--on-call", action="store_true", help="page this clinician from now on")
    parser.add_argument("--backup", action="store_true", help="with --on-call: page them after the primaries")
    parser.add_argument("--role", type=_role, default=UserRole.CLINICIAN, metavar="{CLINICIAN,ADMIN}",
                        help="default CLINICIAN")
    parser.add_argument("--assign", type=UUID, metavar="USER_ID", help="a patient to assign to the clinician")
    return parser


def build_set_phone_parser() -> argparse.ArgumentParser:
    """The command line of ``set-phone``."""
    parser = _Parser(prog=f"provision_clinician {SET_PHONE}", allow_abbrev=False,
                     description="Change the phone number of a clinician or admin.")
    parser.add_argument("--user-id", required=True, type=UUID, metavar="UUID", help="the clinician or admin")
    parser.add_argument("--phone", required=True, type=_phone, help="E.164, for example +15555550100")
    parser.add_argument("--operator", required=True, type=_operator, help="who runs this; it goes into the audit trail")
    parser.add_argument("--confirm", action="store_true", help="do it; without this nothing is changed")
    return parser


def _check_flags(args: argparse.Namespace) -> None:
    """Refuse flag combinations that would look like crisis cover but page nobody."""
    if args.role is not UserRole.CLINICIAN and (args.on_call or args.backup or args.assign is not None):
        raise ProvisionCliError(EXIT_USAGE, "--on-call, --backup and --assign need --role CLINICIAN")
    if args.backup and not args.on_call:
        raise ProvisionCliError(EXIT_USAGE, "--backup needs --on-call: a backup who is not on call is never paged")


def _left_behind(user_id: UUID | None) -> str:
    """What an unfinished run left in the database."""
    if user_id is None:
        return "no account was created"
    return f"account {user_id} may have been left behind without a link"


async def _audit(event_type: AuditEventType, *, outcome: AuditOutcome = AuditOutcome.SUCCESS, **fields: Any) -> bool:
    """Write one audit row, which takes 5 s at most, and wait for it also when interrupted; False when it was."""
    write = asyncio.ensure_future(audit_runtime.audit(
        event_type, actor_id="provision_clinician_cli", actor_type="system", action="provision_clinician",
        outcome=outcome, **fields))
    try:
        await asyncio.shield(write)
    except asyncio.CancelledError:
        await asyncio.wait({write})
        return False
    return True


async def _audit_left_behind(args: argparse.Namespace, user_id: UUID | None) -> None:
    """The row of an account that an unfinished run may have left (WS-13.F6); one that was removed again needs none."""
    if user_id is not None:
        await _audit(
            AuditEventType.ADMIN_CLINICIAN_PROVISIONED, outcome=AuditOutcome.ERROR, resource_type="user_account",
            resource_id=str(user_id), subject_user_id=str(user_id),
            details={"role": args.role.value, "on_call": args.on_call, "backup": args.backup,
                     "reason_code": "account_left_behind"})


async def provision(args: argparse.Namespace, service: UserService, *, frontend_url: str) -> tuple[UUID, str]:
    """Create the account; its id and one-time set-password URL.

    Raises:
        ProvisionCliError: nothing was created, unless ``created`` is set (only the assignment failed) or the
            message names an account that could not be removed again.
    """
    _check_flags(args)
    if args.assign is not None and await service.get_user(args.assign) is None:
        raise ProvisionCliError(EXIT_USAGE, "--assign does not name an existing account")

    try:
        result = await service.provision_privileged_account(
            email=args.email, display_name=args.display_name, phone_e164=args.phone, role=args.role,
            on_call=args.on_call, backup=args.backup,
        )
    except ProvisioningCancelled as exc:  # Ctrl-C: asyncio.run cancels this task
        await _audit_left_behind(args, exc.user_id)
        raise ProvisionCliError(EXIT_ERROR, f"interrupted; {_left_behind(exc.user_id)}") from None
    if result.error_code == "EMAIL_EXISTS":
        raise ProvisionCliError(EXIT_EXISTS, "this email already has an account")
    if not result.success or result.user_id is None or result.setup_token is None:
        await _audit_left_behind(args, result.user_id)
        raise ProvisionCliError(
            EXIT_ERROR, f"the account could not be created ({result.error_code}); {_left_behind(result.user_id)}")

    url = f"{frontend_url.rstrip('/')}/set-password?{urlencode({'token': result.setup_token})}"
    created = (result.user_id, url)
    uninterrupted = await _audit(
        AuditEventType.ADMIN_CLINICIAN_PROVISIONED, resource_type="user_account", resource_id=str(result.user_id),
        subject_user_id=str(result.user_id),
        details={"role": args.role.value, "on_call": args.on_call, "backup": args.backup})
    if args.assign is not None:
        assigned, doubt = False, ""
        assignment = {"resource_type": "clinician", "resource_id": str(result.user_id), "subject_user_id": str(args.assign)}
        try:
            # The operator has no user id of their own; "system" is the role for work outside a request.
            assigned = uninterrupted and (await service.assign_patient(
                result.user_id, args.assign, requesting_user_id=result.user_id, requesting_role="system")).success
        except (Exception, asyncio.CancelledError) as exc:  # interrupted or not, the link must still be printed
            logger.error("provision_assignment_failed", user_id=str(result.user_id), error_type=type(exc).__name__)
            doubt = " as far as is known: the store did not answer, and the assignment may exist"
            await _audit(AuditEventType.ADMIN_ASSIGNMENT_CHANGED, outcome=AuditOutcome.ERROR, **assignment,
                         details={"role": "clinician", "reason_code": "assignment_unconfirmed"})
        if not assigned:
            raise ProvisionCliError(
                EXIT_ERROR, f"the account was created, but the patient was not assigned{doubt}; "
                            "use POST /api/v1/admin/assignments", created=created)
        await _audit(AuditEventType.ADMIN_ASSIGNMENT_CHANGED, **assignment, details={"role": "clinician"})
    return created


async def _change_phone(
    args: argparse.Namespace, service: UserService, user: User, writer: audit_runtime.AuditWriter,
) -> tuple[str, int, str]:
    """Do it; the result, the exit code and the last line. Never raises."""

    async def audit(outcome: AuditOutcome) -> None:
        # Not ``audit_runtime.audit``: that never raises, and without the first row nothing may change.
        await asyncio.wait_for(writer.write(
            AuditEventType.ADMIN_ACTION, actor_id=args.operator, actor_type="system", action="set_staff_phone",
            outcome=outcome, resource_type="user_account", resource_id=str(user.user_id),
            subject_user_id=str(user.user_id), details={"role": user.role.value}), _AUDIT_TIMEOUT_SECONDS)

    try:
        await audit(AuditOutcome.PARTIAL)
    except Exception as exc:
        return "failed", EXIT_ERROR, f"the audit row could not be written ({type(exc).__name__}); nothing was changed"
    try:
        if not (await service.set_staff_phone(user.user_id, args.phone)).success:
            raise LookupError  # the account was deleted since the look-up
    except Exception as exc:
        logger.error("staff_phone_change_failed", user_id=str(user.user_id), error_type=type(exc).__name__)
        with contextlib.suppress(Exception):  # the first row names the operator and the account already
            await audit(AuditOutcome.ERROR)
        return "failed", EXIT_ERROR, f"the change has no answer ({type(exc).__name__}): the number may be changed; run it again"
    try:
        await audit(AuditOutcome.SUCCESS)
    except Exception as exc:
        return "changed", EXIT_ERROR, (f"the number is changed, but the last audit row could not be written "
                                       f"({type(exc).__name__}): the first one has the outcome 'partial'. Report that")
    return "changed", EXIT_OK, "the number is changed: the next page uses it"


async def set_phone(args: argparse.Namespace, service: UserService) -> tuple[User, str, int, str]:
    """Look the account up and, with ``--confirm``, change its number: the account, the result, the exit code, the last line.

    Raises:
        ProvisionCliError: There is no such clinician or admin, or no audit trail; nothing was changed
    """
    user = await service.get_user(args.user_id)
    if user is None or user.role not in PRIVILEGED_ROLES:
        raise ProvisionCliError(EXIT_USAGE, "--user-id does not name a clinician or admin; nothing was changed")
    if not args.confirm:
        return user, "dry_run", EXIT_OK, "nothing was changed. With --confirm this will change the phone number of this account"
    if audit_runtime._runtime is None:
        raise ProvisionCliError(EXIT_ERROR, "the audit trail is not configured; nothing was changed")
    # A Ctrl-C must not stop it half way: it ends within the time limits of the audit trail and the pool.
    work = asyncio.ensure_future(_change_phone(args, service, user, audit_runtime._runtime.writer))
    try:
        return user, *await asyncio.shield(work)
    except asyncio.CancelledError:
        await asyncio.wait({work})
        return user, *work.result()


async def default_service_factory() -> tuple[UserService, Callable[[], Awaitable[None]]]:
    """The user service on the ``POSTGRES_*`` pool, and the closer of every pool."""
    # As service start-up does: a strict environment refuses unsafe or contradictory settings.
    environment = ServiceConfig().env
    ProductionGuards.assert_startup(environment, service_name=SERVICE_NAME, required_vars=_REQUIRED_SECRETS)
    # The account's PII is encrypted: a bad key stops the run here, before anything is written. The codec reads the
    # bare ENVIRONMENT itself, so it is strict when either environment is.
    strict = is_strict_environment(environment)
    get_phi_codec(strict=strict)
    pool = await ConnectionPoolManager.get_pool("default")
    try:
        await audit_runtime.configure_service_audit(SERVICE_NAME, pool, strict=strict)
    except audit_runtime.AuditConfigError as exc:
        if strict or is_strict_environment():
            await ConnectionPoolManager.close_all_pools()
            raise
        logger.warning("provision_audit_not_configured", reason=str(exc))
    service = UserService(
        user_repository=PostgresUserRepository(),
        preferences_repository=PostgresUserPreferencesRepository(),
        consent_repository=PostgresConsentRepository(),
        password_service=PasswordService(PasswordConfig()),
        account_token_repository=PostgresAccountTokenRepository(),
    )
    return service, ConnectionPoolManager.close_all_pools


async def _run(args: argparse.Namespace, service_factory: ServiceFactory) -> tuple[UUID, str]:
    integration = ServiceIntegrationSettings()
    environment = ServiceConfig().env
    try:
        integration.validate_for_environment(environment)
    except ValueError as exc:
        raise ProvisionCliError(EXIT_ERROR, str(exc)) from None  # names the variable, never its value
    return await _with_service(
        lambda service: provision(args, service, frontend_url=integration.frontend_url), service_factory)


async def _with_service(work: Callable[[UserService], Awaitable[T]], service_factory: ServiceFactory) -> T:
    service, close = await service_factory()
    try:
        return await work(service)
    finally:
        try:
            await close()
        except (Exception, asyncio.CancelledError) as exc:  # what was done must be printed, an only link above all
            logger.warning("provision_pool_close_failed", error_type=type(exc).__name__)


def _configure_stderr_logging() -> None:
    """The services' PHI-sanitised JSON logging, on stderr."""
    config = ServiceConfig()
    configure_service_logging(ServiceRuntimeSpec(
        service_name=SERVICE_NAME, environment=config.env, log_level=config.log_level, handles_phi=True))
    # structlog's default factory keeps the process's original stdout; main() redirects sys.stdout for the rest.
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))


def _on_loop_error(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """A second Ctrl-C ends the loop while ``provision`` still cleans up. Its refusal then reaches nobody, and asyncio
    would print it with a traceback; ``main`` has the one line for this case."""
    if not isinstance(context.get("exception"), ProvisionCliError):
        loop.default_exception_handler(context)


def _run_to_the_end(work: Coroutine[Any, Any, tuple[UUID, str]]) -> tuple[UUID, str]:
    """``asyncio.run`` with the handler above."""
    with asyncio.Runner() as runner:
        runner.get_loop().set_exception_handler(_on_loop_error)
        return runner.run(work)


def _set_phone_main(argv: Sequence[str], service_factory: ServiceFactory, configure_logging: bool) -> int:
    """Run ``set-phone`` and return its exit code."""
    stdout, facts = sys.stdout, {}
    try:
        args = build_set_phone_parser().parse_args(argv)
        with contextlib.redirect_stdout(sys.stderr):  # nothing a library prints may join the facts
            if configure_logging:
                _configure_stderr_logging()
            user, result, code, message = asyncio.run(
                _with_service(lambda service: set_phone(args, service), service_factory))
        facts = {"user_id": user.user_id, "role": user.role.value, "status": user.status.value,
                 "on_call": "yes" if user.is_on_call else "no", "result": result}
    except ProvisionCliError as exc:
        code, message = exc.exit_code, str(exc)
    except _SAFE_ERRORS as exc:
        code, message = EXIT_ERROR, " ".join(str(exc).split())
    except (KeyboardInterrupt, asyncio.CancelledError):  # before the look-up ended, or a second Ctrl-C
        code, message = EXIT_ERROR, "interrupted; with --confirm the number may be changed: run it again"
    except Exception as exc:  # the text can quote the input or a connection string: class name only
        code, message = EXIT_ERROR, f"failed ({type(exc).__name__}); nothing was changed"
    if facts:  # outside the try: a stdout that is closed or full must not turn a change into "nothing was changed"
        try:
            print("\n".join(f"{name}={value}" for name, value in facts.items()), file=stdout, flush=True)
        except (OSError, ValueError):
            code, message = EXIT_ERROR, f"{message} (result={facts['result']}; the other lines could not be written)"
    print(f"provision_clinician: {message}", file=sys.stderr)
    return code


def main(argv: Sequence[str] | None = None, *, service_factory: ServiceFactory | None = None,
         configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == [SET_PHONE]:
        return _set_phone_main(argv[1:], service_factory or default_service_factory, configure_logging)
    stdout = sys.stdout
    code, created, message = EXIT_OK, None, None
    try:
        args = build_parser().parse_args(argv)
        _check_flags(args)
        # Nothing a library prints may join the two result lines.
        with contextlib.redirect_stdout(sys.stderr):
            if configure_logging:
                _configure_stderr_logging()
            created = _run_to_the_end(_run(args, service_factory or default_service_factory))
    except ProvisionCliError as exc:
        code, created, message = exc.exit_code, exc.created, str(exc)
    except _SAFE_ERRORS as exc:
        code, message = EXIT_ERROR, " ".join(str(exc).split())
    except (KeyboardInterrupt, asyncio.CancelledError):  # before the insert, or a second Ctrl-C during the clean-up
        code, message = EXIT_ERROR, "interrupted; an account may exist: rerun, and see the runbook if it exits 3"
    except Exception as exc:  # the text can quote the input or a connection string: class name only
        code, message = EXIT_ERROR, f"failed ({type(exc).__name__})"
    if created is not None:
        print(f"user_id={created[0]}\nset_password_url={created[1]}", file=stdout, flush=True)
    if message is not None:
        print(f"provision_clinician: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
