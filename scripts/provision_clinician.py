"""Create a CLINICIAN or ADMIN account and print its one-time set-password link (IF-08, MVP-105, D-13).

    python -m scripts.provision_clinician --email E --display-name N --phone +1XXXXXXXXXX
        [--on-call] [--backup] [--role CLINICIAN|ADMIN] [--assign USER_ID]

An operator runs it inside the user-service container; no public route creates privileged accounts. Stdout is
exactly two lines, ``user_id=<uuid>`` and ``set_password_url=<frontend>/set-password?token=<token>``. Everything
else goes to stderr: PHI-sanitised JSON logs, and on failure one last ``provision_clinician: ...`` line that never
repeats the email, name or phone number.

Exit codes: 0 created; 1 failed or interrupted; 2 bad arguments; 3 the email already has an account. After 1 the two lines are
printed only when the account was created and just the ``--assign`` step failed or was interrupted.
See docs/runbooks/clinician-onboarding.md.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import re
import sys
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from typing import Any, NoReturn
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
from src.domain.entities import EMAIL_REGEX
from src.domain.service import PRIVILEGED_ROLES, ProvisioningCancelled, ServiceIntegrationSettings, UserService
from src.domain.value_objects import UserRole
from src.infrastructure.password_service import PasswordConfig, PasswordService
from src.infrastructure.postgres_repository import (
    PostgresAccountTokenRepository,
    PostgresConsentRepository,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
)

logger = structlog.get_logger(__name__)

ServiceFactory = Callable[[], Awaitable[tuple[UserService, Callable[[], Awaitable[None]]]]]

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_EXISTS = 0, 1, 2, 3
SERVICE_NAME = "user-service"
# Every secret this command reads. The guard compares only the names it is given with the public development values.
_REQUIRED_SECRETS = ("POSTGRES_PASSWORD", "ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "AUDIT_HMAC_KEY")
_E164 = re.compile(r"\+[1-9][0-9]{7,14}")

# What each flag accepts. argparse's own messages quote the rejected value, so they are never printed.
_HINTS = {
    "--email": "must be an email address",
    "--display-name": "must be 1 to 100 printable characters",
    "--phone": "must be an E.164 number: +, the country code and the number, digits only",
    "--on-call": "takes no value",
    "--backup": "takes no value",
    "--role": "must be CLINICIAN or ADMIN",
    "--assign": "must be a user ID (UUID)",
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
    if not _E164.fullmatch(value):
        raise ValueError
    return value


def _role(value: str) -> UserRole:
    role = UserRole(value.lower())
    if role not in PRIVILEGED_ROLES:
        raise ValueError
    return role


def build_parser() -> argparse.ArgumentParser:
    """The command line of IF-08."""
    parser = _Parser(prog="provision_clinician", allow_abbrev=False,
                     description="Create a CLINICIAN or ADMIN account and print its one-time set-password link.")
    parser.add_argument("--email", required=True, type=_email, help="work email; crisis pages go to it")
    parser.add_argument("--display-name", required=True, type=_display_name)
    parser.add_argument("--phone", required=True, type=_phone, help="E.164, for example +15555550100")
    parser.add_argument("--on-call", action="store_true", help="page this clinician from now on")
    parser.add_argument("--backup", action="store_true", help="with --on-call: page them after the primaries")
    parser.add_argument("--role", type=_role, default=UserRole.CLINICIAN, metavar="{CLINICIAN,ADMIN}",
                        help="default CLINICIAN")
    parser.add_argument("--assign", type=UUID, metavar="USER_ID", help="a patient to assign to the clinician")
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
    service, close = await service_factory()
    try:
        return await provision(args, service, frontend_url=integration.frontend_url)
    finally:
        try:
            await close()
        except (Exception, asyncio.CancelledError) as exc:  # the account exists: its only link must be printed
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


def main(argv: Sequence[str] | None = None, *, service_factory: ServiceFactory | None = None,
         configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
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
