"""Erase accounts for good, for an operator: above all those that a restore brought back (WS-03.F7).

    python -m scripts.erase_accounts (--user-id UUID... | --list FILE) --operator NAME [--confirm]

An operator runs it inside the user-service container: see docs/runbooks/backup-restore.md. It takes ``erased`` of a list of
``scripts.restore_list``. No route does this, or a stolen admin session could erase anybody.

For each account: an audit row with the operator's name; then ``UserService.delete_user`` as a user's own deletion does it, with
``admin_request`` as the reason: this service's data goes, and ``user.deleted`` is stored together with the last step, so that every
other service erases as well; then the sessions end. Without the audit row nothing is erased. The other services erase once they
run, and ``scripts.restore_list --compare`` says when all of them have.

An account that is not there, because it is erased already or the restored database never knew it, is told and is no error:
the command can be repeated. Its sessions end all the same, in case an earlier run could not end them.

Stdout has one line for each account: ``user_id``, ``result`` (``would_erase``, ``erased``, ``erased_sessions_left``,
``no_account``, ``failed``), and ``role`` and ``erasure_request_id`` where there is one. See ``scripts.account_batch`` for the rest
and the exit codes.
"""
from __future__ import annotations

import argparse
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import structlog

from scripts import account_batch, reset_mfa
from scripts.account_batch import Command, Outcome
from scripts.provision_clinician import SERVICE_NAME
from solace_events.service_plane import erase_user_events, start_service_event_plane
from solace_infrastructure.database import ConnectionPoolManager
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.phi_codec import PHIDecryptError
from src.auth import SessionRevoker
from src.domain.service import UserService
from src.infrastructure.oauth_account_repository import PostgresOAuthAccountRepository
from src.infrastructure.postgres_repository import (
    PostgresErasureRequestRepository,
    PostgresUserPreferencesRepository,
)
from src.infrastructure.repository import UserRepository

logger = structlog.get_logger(__name__)

_REASON = "admin_request"  # one of the two that ``user.deleted`` knows


@dataclass(frozen=True)
class EraseTools:
    """What the command works on. ``write_audit`` takes the arguments of ``AuditWriter.write`` and raises when it fails."""

    users: UserRepository
    service: UserService
    revoker: SessionRevoker
    write_audit: Callable[..., Awaitable[Any]]
    publish: Callable[..., Awaitable[Any]] | None = None  # of the event plane; ``scripts.send_test_page`` uses it


async def _role(tools: EraseTools, user_id: UUID) -> str | None:
    """The role of the account, or None when there is none."""
    try:
        user = await tools.users.get_by_id(user_id)
    except PHIDecryptError:  # it is erased like any other
        return "unreadable"
    return None if user is None else user.role.value


async def _erase(user_id: UUID, tools: EraseTools, args: argparse.Namespace) -> Outcome:
    def failed(step: str, exc: Exception | None = None, result: str = "failed", **facts: str) -> Outcome:
        # The text of an error can quote a row or a connection string: class name only.
        return Outcome(result, failed=True, message=step + (f" ({type(exc).__name__})" if exc else ""), facts=facts)

    try:
        role = await _role(tools, user_id)
    except Exception as exc:
        return failed("the account could not be read", exc)
    if not args.confirm:
        return Outcome("no_account") if role is None else Outcome("would_erase", facts={"role": role})
    facts, result = {}, "no_account"
    if role is not None:
        facts["role"] = role
        try:
            await tools.write_audit(
                AuditEventType.ADMIN_ACTION, actor_id=args.operator, actor_type="system", action="erase_account",
                outcome=AuditOutcome.PARTIAL, resource_type="user_account", resource_id=str(user_id),
                subject_user_id=str(user_id), details={"reason_code": _REASON})
        except Exception as exc:
            return failed("the audit row could not be written, and nothing was erased", exc, **facts)
        erased = await tools.service.delete_user(user_id, reason=_REASON)  # never raises; writes the row of the result
        if erased.success:
            facts["erasure_request_id"], result = str(erased.erasure_request_id), "erased"
        elif erased.error_code != "USER_NOT_FOUND":  # else somebody else was faster
            return failed("the account is not erased, or only in part", **facts)
    try:
        await tools.revoker.revoke_all(user_id, reason="account_deleted")
    except Exception as exc:
        return failed("the account is gone, but its sessions could not be ended", exc, f"{result}_sessions_left", **facts)
    return Outcome(result, facts=facts)


COMMAND = Command(
    name="erase_accounts", description="Erase accounts for good, for example those that a restore brought back.",
    listed=lambda listed: [row["user_id"] for row in listed["erased"]], run_one=_erase,
    dry_run="erase each account here and in every other service, for good, and end its sessions",
    done="done here. The other services erase as soon as they run: wait until scripts.restore_list --compare names no erasure")


async def default_service_factory() -> tuple[EraseTools, Callable[[], Awaitable[None]]]:
    """The user service of the running container with its event plane, and the closer. An event plane that would keep the
    events in memory is refused in every environment: no other service would hear of the erasure."""
    tools, close_stores = await reset_mfa.default_service_factory()
    try:
        plane = await start_service_event_plane(
            SERVICE_NAME, pool=await ConnectionPoolManager.get_pool("default"), strict=True)
    except BaseException:
        await close_stores()
        raise

    async def close() -> None:
        try:
            await plane.stop()
        finally:
            await close_stores()

    service = UserService(
        user_repository=tools.users, preferences_repository=PostgresUserPreferencesRepository(),
        account_token_repository=tools.account_links, erasure_request_repository=PostgresErasureRequestRepository(),
        event_plane=plane, erase_events=erase_user_events, oauth_account_repository=PostgresOAuthAccountRepository(),
        mfa_repository=tools.factors, password_reset_store=tools.reset_links, strict=True)
    return EraseTools(users=tools.users, service=service, revoker=tools.revoker, write_audit=tools.write_audit,
                      publish=plane.publish), close


def main(argv: Sequence[str] | None = None, *, service_factory: account_batch.ServiceFactory | None = None,
         configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
    return account_batch.main(COMMAND, argv, service_factory or default_service_factory, configure_logging=configure_logging)


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
