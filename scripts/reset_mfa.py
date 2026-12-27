"""Take a lost second factor and the links to Google accounts off an account, and end its sessions (MVP-344, WS-08.F1).

    python -m scripts.reset_mfa (--user-id UUID | --email E) --reason lost_device|lost_codes|compromised
        --operator NAME [--confirm]

An operator runs it inside the user-service container, once they know who is asking: see
docs/runbooks/clinician-onboarding.md. No route does this, or a stolen admin session could pass anybody's second factor.

Without ``--confirm`` it only shows the account and what it would do. With it, in this order: a first audit row; every
session and refresh token ends; the open links that set a password (a password reset, a new account) are used up; sign-ins
that wait for their second step end; the factor, its recovery codes and every link to a Google account are deleted, in one
transaction; the sessions that began meanwhile end; a last audit row. The first steps come first because without them nothing
may be deleted. Afterwards a clinician or an admin sets up a new factor at the next login, and a patient logs in with the
password alone.

The links go for every reason (WS-08.F4). Whoever had the password for a moment may have linked a Google account of their own:
that asks for no second factor, and without the factor it would open the account. The person links theirs again by signing in
with Google and giving the password, if the Google account has the address of the account: one with another address opens a new
account. A new password that the person sets removes the links too (WS-08.F5).

``compromised`` also makes the password unusable, in the same transaction (WS-03.F7): without the factor it would
open the account to whoever knows it. Then only a new link of "Forgot password" does. For the other reasons the password stays.

An account without a second factor is left alone, except for ``compromised``: its sessions, its links of both kinds and its
password end all the same. For the other reasons the last line then says how many links to Google accounts stay.

Stdout has ``name=value`` lines: ``user_id``, ``role``, ``status``, ``on_call``, ``second_factor``, ``open_sessions`` and
``result`` (``dry_run``, ``reset``, ``sessions_ended``, ``nothing_to_do``, ``failed``). Everything else goes to stderr:
PHI-sanitised JSON logs, and one last ``reset_mfa: ...`` line that says what happened, how many links to Google accounts there
were, and what is left to do. Neither repeats an address, a name or a Google account.

The audit rows count these links too, in ``stores``. In the first row (outcome ``partial``) ``oauth_accounts=<n>`` are those
that the run found, and in the last one those that it removed; without it there was none. ``oauth_accounts`` without a number,
in a row with the outcome ``error``, says that the deletion had no answer: the links may be gone, and a repeat finds none then.

Exit codes: 0 done, or nothing to do, or a dry run; 1 failed or interrupted, or done but the last audit row is missing
(``result`` tells them apart); 2 bad arguments; 3 no such account.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import re
import secrets
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, ClassVar, NoReturn
from uuid import UUID

import redis.asyncio as redis_asyncio
import structlog

from scripts.provision_clinician import (
    _REQUIRED_SECRETS,
    _SAFE_ERRORS,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    SERVICE_NAME,
    _configure_stderr_logging,
    _email,
)
from solace_infrastructure.database import ConnectionPoolManager
from solace_infrastructure.runtime.datastores import REDIS_SOCKET_TIMEOUT_SECONDS
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import RedisTokenBlacklist, TokenBlacklist
from solace_security.phi_codec import get_phi_codec
from solace_security.production_guards import ProductionGuards, is_strict_environment
from src.auth import RedisSessionManager, SessionConfig, SessionManager, SessionRevoker
from src.config import ServiceConfig, UserServiceSettings
from src.domain.entities import User
from src.identity_wiring import build_session_security
from src.infrastructure.mfa_repository import MFARepository, PostgresMFARepository
from src.infrastructure.oauth_account_repository import OAuthAccountRepository, PostgresOAuthAccountRepository
from src.infrastructure.password_service import PasswordService
from src.infrastructure.postgres_repository import (
    PostgresAccountTokenRepository,
    PostgresUserRepository,
)
from src.infrastructure.repository import AccountTokenRepository, UserRepository
from src.mfa import end_sign_ins_under_way
from src.password_reset import PasswordResetTokenStore, PostgresPasswordResetTokenStore

logger = structlog.get_logger(__name__)

EXIT_NOT_FOUND = 3
REQUIRED_SECRETS = (*_REQUIRED_SECRETS, "REDIS_URL")
REASONS = ("lost_device", "lost_codes", "compromised")
_COMPROMISED = "compromised"
RESTORED = "restored"  # not a choice of this command: ``scripts.end_credentials`` gives it after a restore
# Somebody else may have the password: it goes too, also where there is no second factor.
_CLOSES_PASSWORD = frozenset({_COMPROMISED, RESTORED})
_AUDIT_TIMEOUT_SECONDS = 5.0
_OPERATOR = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # the audit trail holds no addresses

# What each flag accepts. argparse's own messages quote the rejected value, so they are never printed.
_HINTS = {
    "--user-id": "must be a user ID (UUID)",
    "--email": "must be an email address",
    "--reason": f"must be one of {', '.join(REASONS)}",
    "--operator": "must be your operator name: letters, digits, dot, dash and underscore, 64 at most, no address",
    "--confirm": "takes no value",
}
_PLAN = ("write an audit row, end every session and every sign-in that has begun, use up the open password reset links and "
         "the set-password link, and delete the second factor with its recovery codes and {links}")
_ENROLL_NOW = ("The password alone opens the account now: a clinician or an admin must log in and enroll a new second factor at "
               "once")
_PLAN_CLOSING = ("; and make the password unusable, so that only a new link of \"Forgot password\" opens the account. Does somebody "
                 "else know the password? Then the person sets a new one with \"Forgot password\" before you go on, which locks "
                 "that person out at once, and asks for another link afterwards")
_NEW_LINK_NOW = ("The password is unusable: the person must ask for a new link with \"Forgot password\" now and set a new one; a "
                 "clinician or an admin must then log in and enroll a new second factor at once")
_LINK_AGAIN = ("Google sign-in opens the account only after the person has linked it again with the password; whoever never set "
               "one does so with \"Forgot password\". A Google account with another address opens a new, empty account: then log in "
               "with the address of the account and the password")
_REPEAT = ("run it again with --reason compromised --confirm, which ends the sessions also without a second factor and makes the "
           "password unusable")


class ResetCliError(Exception):
    """A run that ends early: the exit code and a message that is safe to print."""

    def __init__(self, exit_code: int, message: str) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class ResetTools:
    """What the command works on. ``write_audit`` takes the arguments of ``AuditWriter.write`` and raises when it fails."""

    users: UserRepository
    factors: MFARepository
    external_accounts: OAuthAccountRepository
    reset_links: PasswordResetTokenStore
    account_links: AccountTokenRepository
    blacklist: TokenBlacklist
    sessions: SessionManager | RedisSessionManager
    revoker: SessionRevoker
    write_audit: Callable[..., Awaitable[Any]]


ServiceFactory = Callable[[], Awaitable[tuple[ResetTools, Callable[[], Awaitable[None]]]]]


@dataclass(frozen=True)
class Account:
    """The account as it was before the run."""

    user: User
    enrolled: bool
    open_sessions: int
    google_links: int


@dataclass(frozen=True)
class Report:
    """How the run ended. ``message`` is the last line of stderr."""

    account: Account
    result: str
    message: str
    exit_code: int = EXIT_OK


class _Parser(argparse.ArgumentParser):
    """An argument parser whose errors never repeat what the operator typed."""

    hints: ClassVar[dict[str, str]] = _HINTS

    def error(self, message: str) -> NoReturn:
        option = re.match(r"argument (--[a-z-]+):", message)
        if message.startswith("the following arguments are required: "):
            safe = message
        elif option and option[1] in self.hints:
            safe = f"{option[1]} {self.hints[option[1]]}"
        else:
            safe = "unrecognized arguments"
        raise ResetCliError(EXIT_USAGE, safe)


def _operator(value: str) -> str:
    if not _OPERATOR.fullmatch(value):
        raise ValueError
    return value


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = _Parser(prog="reset_mfa", allow_abbrev=False,
                     description="Take a lost second factor and the links to Google accounts off an account, and end its "
                                 "sessions.")
    parser.add_argument("--user-id", type=UUID, metavar="UUID", help="the account, by its id")
    parser.add_argument("--email", type=_email, help="or by its address")
    parser.add_argument("--reason", required=True, choices=REASONS)
    parser.add_argument("--operator", required=True, type=_operator, help="who runs this; it goes into the audit trail")
    parser.add_argument("--confirm", action="store_true", help="do it; without this nothing is changed")
    return parser


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if (args.user_id is None) == (args.email is None):
        raise ResetCliError(EXIT_USAGE, "name the account with either --user-id or --email")
    return args


async def _look_up(args: argparse.Namespace, tools: ResetTools) -> Account:
    """The account.

    Raises:
        ResetCliError: There is none
    """
    user = await (tools.users.get_by_id(args.user_id) if args.email is None else tools.users.get_by_email(args.email))
    if user is None:
        raise ResetCliError(EXIT_NOT_FOUND, "no such account")
    factor = await tools.factors.get_factor(user.user_id)
    return Account(user=user, enrolled=factor is not None and factor.confirmed_at is not None,
                   open_sessions=len(await tools.sessions.get_user_sessions(user.user_id)),
                   google_links=await tools.external_accounts.count_for_user(user.user_id))


def _links(count: int) -> str:
    return "1 link to a Google account" if count == 1 else f"{count or 'no'} links to Google accounts"


async def _wait_until_after(second: int) -> None:
    """Let the second end: a sign-in that begins in it is refused as one from before the reset."""
    await asyncio.sleep(min(1.0, max(0.0, second + 1 - time.time())))


async def _reset(args: argparse.Namespace, tools: ResetTools, account: Account) -> Report:
    """Do it. Never raises: the report says how far it came and what is left to do."""
    user_id, ended, removed = account.user.user_id, 0, 0
    closes_password = args.reason in _CLOSES_PASSWORD
    next_step = _NEW_LINK_NOW if closes_password else _ENROLL_NOW

    async def audit(outcome: AuditOutcome, *, links: int | None = 0, **details: int) -> None:
        """``links`` to Google accounts; None: nobody knows whether they are gone."""
        stores = {"stores": "oauth_accounts" if links is None else f"oauth_accounts={links}"} if links != 0 else {}
        await tools.write_audit(
            AuditEventType.ADMIN_ACTION, actor_id=args.operator, actor_type="system", action="reset_mfa",
            outcome=outcome, resource_type="user_account", resource_id=str(user_id), subject_user_id=str(user_id),
            details={"reason_code": args.reason, "role": account.user.role.value, **details, **stores})

    async def failed(error: Exception, message: str, *, links: int | None = 0) -> Report:
        logger.error("mfa_reset_failed", user_id=str(user_id), error_type=type(error).__name__)
        with contextlib.suppress(Exception):  # the first row names the operator, the reason and the account already
            await audit(AuditOutcome.ERROR, links=links, count=ended)
        return Report(account, "failed", message, EXIT_ERROR)

    def why(error: Exception) -> str:  # the text can quote a row or a connection string: class name only
        return type(error).__name__

    try:
        await audit(AuditOutcome.PARTIAL, links=account.google_links)
    except Exception as e:
        return Report(account, "failed", f"the audit row could not be written ({why(e)}); nothing was changed", EXIT_ERROR)
    try:
        ended += await tools.revoker.revoke_all(user_id, reason="mfa_reset")
    except Exception as e:
        return await failed(e, f"the sessions could not be ended ({why(e)}); some may have ended, and the second factor was "
                               "not touched: run it again")
    try:
        await tools.reset_links.revoke(user_id)
        await tools.account_links.revoke(user_id, "account_setup")
    except Exception as e:
        return await failed(e, f"the links that set a password (password reset links, set-password link) could not be used up "
                               f"({why(e)}); the sessions have ended, and the second factor was not touched: run it again")
    try:
        last_second = await end_sign_ins_under_way(tools.blacklist, user_id)
    except Exception as e:
        return await failed(e, f"the sign-ins that have begun could not be ended ({why(e)}); the sessions have ended, and the "
                               "second factor was not touched: run it again")
    try:
        unusable = await PasswordService().hash_password_async(secrets.token_urlsafe(32)) if closes_password else None
        deleted = await tools.users.close_credentials(
            user_id, unusable, mfa_repository=tools.factors, oauth_account_repository=tools.external_accounts)
        removed = (deleted or {}).get("oauth_accounts", 0)  # None: the account has been erased since, with all of it
    except Exception as e:
        return await failed(e, f"the second factor and the links to Google accounts could not be deleted, or they may be deleted "
                               f"and the answer was lost "
                               f"({why(e)}): run it again without --confirm; if it shows second_factor=yes, repeat the "
                               f"command, and if not, {_REPEAT}", links=None)
    try:
        # Whoever passed the old factor just before the deletion has a session that the first call did not see.
        ended += await tools.revoker.revoke_all(user_id, reason="mfa_reset")
    except Exception as e:
        return await failed(e, f"the second factor is deleted, but a session that began during this run may be left "
                               f"({why(e)}): {_REPEAT}", links=removed)
    await _wait_until_after(last_second)
    logger.info("mfa_reset", user_id=str(user_id), sessions_ended=ended)
    result = "reset" if account.enrolled else "sessions_ended"
    done = ("the second factor is deleted and every session has ended" if account.enrolled
            else "there was no second factor; every session has ended")
    if removed:
        done += f"; {_links(removed)} {'was' if removed == 1 else 'were'} removed"
        next_step += f". {_LINK_AGAIN}"
    try:
        await audit(AuditOutcome.SUCCESS, links=removed, count=ended)
    except Exception as e:
        return Report(account, result, f"{done}, but the last audit row could not be written ({why(e)}): the first one has "
                                       f"the outcome 'partial'. Report that. {next_step}", EXIT_ERROR)
    return Report(account, result, f"{done}. {next_step}")


async def reset(args: argparse.Namespace, tools: ResetTools) -> Report:
    """Look the account up and, with ``--confirm``, reset it.

    Raises:
        ResetCliError: There is no such account, or the run was interrupted before it changed anything
    """
    try:
        account = await _look_up(args, tools)
    except asyncio.CancelledError:  # Ctrl-C: asyncio.run cancels this task
        raise ResetCliError(EXIT_ERROR, "interrupted; nothing was changed") from None
    if not account.enrolled and args.reason not in _CLOSES_PASSWORD:
        count = account.google_links
        stay = f". {_links(count)} still {'opens' if count == 1 else 'open'} it" if count else ""
        return Report(account, "nothing_to_do", "this account has no second factor; nothing was changed, and its sessions go "
                                                f"on{stay}. To end them, use --reason {_COMPROMISED}, which also "
                                                f"{'removes every link and ' if count else ''}makes the password unusable")
    if not args.confirm:
        plan = _PLAN.format(links=_links(account.google_links)) + (_PLAN_CLOSING if args.reason in _CLOSES_PASSWORD else "")
        return Report(account, "dry_run", f"nothing was changed. With --confirm this will {plan}")
    # A Ctrl-C must not stop it half way: it ends within the time limits of its stores.
    work = asyncio.ensure_future(_reset(args, tools, account))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        await asyncio.wait({work})
        return work.result()


async def default_service_factory() -> tuple[ResetTools, Callable[[], Awaitable[None]]]:
    """The stores of the running service, and their closer. Refused in every environment when one of them is missing."""
    # As service start-up does: a strict environment refuses unsafe or contradictory settings.
    environment = ServiceConfig().env
    ProductionGuards.assert_startup(environment, service_name=SERVICE_NAME, required_vars=REQUIRED_SECRETS)
    strict = is_strict_environment(environment)
    get_phi_codec(strict=strict)
    settings = UserServiceSettings()  # how long an access token lives, as the service reads it
    url = os.environ.get("REDIS_URL", "").strip()
    if not url:
        raise ResetCliError(EXIT_ERROR, "REDIS_URL is not set: the sessions could not be ended; nothing was changed")
    client = redis_asyncio.from_url(url, decode_responses=True, socket_connect_timeout=REDIS_SOCKET_TIMEOUT_SECONDS,
                                    socket_timeout=REDIS_SOCKET_TIMEOUT_SECONDS)

    async def close() -> None:
        try:
            await client.aclose()
        finally:
            await ConnectionPoolManager.close_all_pools()

    try:
        try:
            await client.ping()
        except Exception as e:
            raise ResetCliError(
                EXIT_ERROR, f"redis, which holds the sessions, does not answer ({type(e).__name__}); nothing was changed",
            ) from None
        access_token_ttl = timedelta(minutes=settings.access_token_expire_minutes)
        security = build_session_security(
            redis_client=client, strict=False,  # the check below holds in every environment
            access_token_ttl=access_token_ttl,
            session_config=SessionConfig(
                secret_key=settings.jwt_secret_key, access_token_expire_minutes=settings.access_token_expire_minutes,
                refresh_token_expire_days=settings.refresh_token_expire_days,
                session_timeout_minutes=settings.service.session_timeout_minutes,
                session_max_age_days=settings.service.session_max_age_days))
        if not isinstance(security.blacklist, RedisTokenBlacklist):
            raise ResetCliError(EXIT_ERROR, "AUTH_BLACKLIST_BACKEND keeps revoked tokens in one process: the access tokens "
                                            "could not be stopped; nothing was changed")
        pool = await ConnectionPoolManager.get_pool("default")
        await audit_runtime.configure_service_audit(SERVICE_NAME, pool, strict=strict)
        # Not ``audit_runtime.audit``: that never raises, and without its row nothing may be deleted.
        writer = audit_runtime._runtime.writer

        async def write_audit(event_type: AuditEventType, **fields: Any) -> None:
            await asyncio.wait_for(writer.write(event_type, **fields), _AUDIT_TIMEOUT_SECONDS)

        return ResetTools(
            users=PostgresUserRepository(), factors=PostgresMFARepository(),
            external_accounts=PostgresOAuthAccountRepository(), reset_links=PostgresPasswordResetTokenStore(),
            account_links=PostgresAccountTokenRepository(), blacklist=security.blacklist,
            sessions=security.session_manager, revoker=security.session_revoker, write_audit=write_audit), close
    except BaseException:
        await close()
        raise


async def _run(args: argparse.Namespace, service_factory: ServiceFactory) -> Report:
    tools, close = await service_factory()
    try:
        return await reset(args, tools)
    finally:
        try:
            await close()
        except (Exception, asyncio.CancelledError) as exc:  # what was done must be reported
            logger.warning("mfa_reset_close_failed", error_type=type(exc).__name__)


def _facts(report: Report) -> str:
    user, account = report.account.user, report.account
    facts = {
        "user_id": user.user_id, "role": user.role.value, "status": user.status.value,
        "on_call": "yes" if user.is_on_call else "no", "second_factor": "yes" if account.enrolled else "no",
        "open_sessions": account.open_sessions, "result": report.result,
    }
    return "\n".join(f"{name}={value}" for name, value in facts.items())


def main(argv: Sequence[str] | None = None, *, service_factory: ServiceFactory | None = None,
         configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
    stdout = sys.stdout
    report: Report | None = None
    try:
        args = _parse(argv)
        # Nothing a library prints may join the facts.
        with contextlib.redirect_stdout(sys.stderr):
            if configure_logging:
                _configure_stderr_logging()
            report = asyncio.run(_run(args, service_factory or default_service_factory))
        code, message = report.exit_code, report.message
    except ResetCliError as exc:
        code, message = exc.exit_code, str(exc)
    except _SAFE_ERRORS as exc:
        code, message = EXIT_ERROR, " ".join(str(exc).split())
    except (KeyboardInterrupt, asyncio.CancelledError):  # before the look-up, or a second Ctrl-C
        code, message = EXIT_ERROR, ("interrupted; with --confirm the reset may be half done: run it again without --confirm; "
                                     f"if it shows second_factor=yes, repeat the command, and if not, {_REPEAT}")
    except Exception as exc:  # the text can quote the input or a connection string: class name only
        code, message = EXIT_ERROR, f"failed ({type(exc).__name__}); nothing was changed"
    if report is not None:
        print(_facts(report), file=stdout, flush=True)
    print(f"reset_mfa: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
