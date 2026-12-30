"""
Solace-AI User Service - the forgotten password (MVP-099).

``POST /auth/password/forgot`` mails a link to the address of an account, and ``POST /auth/password/reset`` turns the token of
that link into a new password. The token works once, for 30 minutes, and only its sha256 is stored. A newer link ends the
older ones. The answer to ``forgot`` is the same for every address and is out before the account is looked up.

The link proves the inbox, so a reset verifies the address and lifts a lockout. It starts no session and ends every one there is.
Whoever goes on sending wrong passwords can lock the account again before its owner has logged in.
It also removes the links to Google accounts, which somebody else may have made (WS-08.F5).

A second factor stays: whoever has the mailbox only still has to give a code. One exception (WS-08.F6): somebody can register the
address of another person, who then opens the verification link, and set a factor up. Nobody had proved the mailbox and held the
account at once. So the factor of a ``user`` ends with the reset unless a used reset link, or a link to a Google account, is older
than the factor. A new password removes the links to Google accounts, so what they prove is kept first, as a reset link that was
used when the account was linked. A clinician or an admin never loses a factor here: that takes an operator
(``scripts/reset_mfa.py``).

``api_auth`` imports this module, so it imports that inside its functions.

Architecture Layer: Presentation, with the service on top of ``PasswordResetTokenStore``
"""
from __future__ import annotations

import asyncio
import hashlib
import secrets
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from ipaddress import IPv6Address, ip_address
from typing import Literal, NamedTuple, Protocol
from urllib.parse import urlencode
from uuid import UUID

import asyncpg
import httpx
import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

from solace_common.request_context import acting_as_user
from solace_infrastructure.database import ConnectionPoolManager
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import bounded
from solace_security.service_auth import service_auth_headers

from .api_deps import identity_backend_or_503, request_ip
from .auth import (
    CANCELLED,
    SessionRevoker,
    audit_auth_event,
    audit_login_refused,
    audit_together,
    audit_unanswered,
)
from .domain.entities import User
from .domain.service import NEUTRAL_GREETING_NAME, ServiceIntegrationSettings
from .domain.value_objects import UserRole
from .infrastructure.jwt_service import IdentityBackendUnavailable, identity_backend
from .infrastructure.mfa_repository import MFARepository
from .infrastructure.oauth_account_repository import OAuthAccountRepository
from .infrastructure.password_service import PasswordService
from .infrastructure.repository import (
    AccountTokenRepository,
    EntityNotFoundError,
    RepositoryError,
    UserRepository,
)

logger = structlog.get_logger(__name__)

PASSWORD_RESET_TTL_MINUTES = 30

_RESET = "POST /api/v1/auth/password/reset"  # the ``action`` of the audit rows (MVP-347)
_BUDGET = "password-reset:"  # of the mails to one address; no address holds a colon
_CLIENT_BUDGET = "password-reset-from:"  # of those that one client asked for
# An hour, for one address (WS-08.F6); one client gets ``_RESEND_THROTTLE_MAX`` of them. Over a budget a mail goes out only while no
# link of the account works: two more an hour at most, since each works for half of it.
_ADDRESS_MAILS_MAX = 10
# The request was out, and the answer never came or cannot be read: the mail may have been sent.
_ANSWER_LOST = (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError, httpx.DecodingError)


def removed_links_details(links: int, *, factor_removed: bool = False) -> dict[str, str] | None:
    """What the audit row of a new password says of the ways in that went with it: the number of links to Google accounts
    (WS-08.F5), and the second factor (WS-08.F6)."""
    removed = (["identity_mfa=1"] if factor_removed else []) + ([f"oauth_accounts={links}"] if links else [])
    return {"stores": ",".join(removed)} if removed else None


def removed_links_hint(links: int, *, factor_removed: bool = False) -> str:
    """For the message of an outage after the new password was stored: no later answer can say it. It names the way in that always
    works: a Google account whose address is not the one of the account cannot be linked again, it opens a new account."""
    hint = " Your second factor was removed: set it up again once you are logged in." if factor_removed else ""
    if links:
        hint += " Log in with the email address of this account and the new password: Google sign-in has to be linked again."
    return hint


def _client_of(address: str | None) -> str:
    """The name of a client in ``_CLIENT_BUDGET``, without a colon. An IPv6 connection has a whole /64 to choose from, so that is
    one client; all callers whose address is not known are one, too."""
    try:
        ip = ip_address(address or "")
    except ValueError:
        return "unknown"
    if not isinstance(ip, IPv6Address):
        return str(ip)
    return str(ip.ipv4_mapped) if ip.ipv4_mapped else f"{int(ip) >> 64:x}/64"


class InvalidResetToken(Exception):
    """The token is unknown, used or expired, or its account has ended. Nobody is told which."""


def hash_reset_token(token: str) -> str:
    """What is stored of a token."""
    return hashlib.sha256(token.encode()).hexdigest()


# --- Stores ---


class ResetResult(NamedTuple):
    """What a reset did: whose it was, how many links to external accounts went, and whether a second factor did."""

    user_id: UUID
    links: int
    factor_removed: bool


class PasswordResetTokenStore(Protocol):
    """One-time reset tokens, by their hash. No method needs a user in the request context."""

    async def issue(
        self, user_id: UUID, token_hash: str, expires_at: datetime, *, only_if_none_works: bool = False,
    ) -> bool:
        """Store a token and mark the user's older unused ones used: only the newest link works. With ``only_if_none_works``
        nothing changes while there is one that works; of calls at once one stores its token. Whether the token was stored.

        Raises:
            EntityNotFoundError: The account does not exist or has ended, as far as the store can tell
        """
        ...

    async def withdraw(self, token_hash: str) -> None:
        """Delete a token whose mail was not sent, unless it was used: nobody has it, so it is no link that works."""
        ...

    async def redeem(self, token_hash: str) -> UUID | None:
        """Use a token up, atomically; its user, or None if it is unknown, used or expired."""
        ...

    async def complete_reset(
        self, token_hash: str, new_hash: str, *, user_repository: UserRepository,
        oauth_account_repository: OAuthAccountRepository, mfa_repository: MFARepository,
    ) -> ResetResult | None:
        """Use a token up, store the password it sets and delete the links to external accounts, all or none; None if the token
        is refused.

        The account changes as in ``UserRepository.reset_password``. The user's other reset links and the unused set-password
        links of an operator end with it. So does an enrollment that waits for its first code, and the second factor of a
        ``user`` that is older than the first proof of the mailbox (see the module). After a failure the token still works.

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        ...

    async def revoke(self, user_id: UUID) -> int:
        """Mark the user's unused tokens used; how many there were.

        For a caller that sets new credentials, and then deletes the links to external accounts: what these prove about the
        mailbox is kept here, for the second factor (see the module).
        """
        ...

    async def delete_for_user(self, user_id: UUID) -> int:
        """Delete every token row of the user, used or not (GDPR erasure); the number of rows."""
        ...


@dataclass
class _Token:
    user_id: UUID
    expires_at: datetime
    used: bool = False
    redeemed_at: datetime | None = None  # not set when it was only ended


class InMemoryPasswordResetTokenStore:
    """One process only: development without Postgres, and tests. It has no accounts, so it cannot see one end."""

    def __init__(
        self, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        *, account_tokens: AccountTokenRepository | None = None, oauth_accounts: OAuthAccountRepository | None = None,
    ) -> None:
        """``account_tokens`` holds the set-password links that a reset ends, ``oauth_accounts`` the links that ``revoke`` asks
        for."""
        self._clock = clock
        self._account_tokens = account_tokens
        self._oauth_accounts = oauth_accounts
        self._tokens: dict[str, _Token] = {}
        self._lock = asyncio.Lock()

    def _live(self, token_hash: str) -> _Token | None:
        token = self._tokens.get(token_hash)
        return None if token is None or token.used or token.expires_at <= self._clock() else token

    def _end_all(self, user_id: UUID) -> int:
        unused = [token for token in self._tokens.values() if token.user_id == user_id and not token.used]
        for token in unused:
            token.used = True
        return len(unused)

    async def _keep_link_proof(self, user_id: UUID, oauth_accounts: OAuthAccountRepository | None) -> None:
        """Keep what a link to an external account proves. The links have no time here: each counts as older than any factor."""
        if oauth_accounts is not None and await oauth_accounts.count_for_user(user_id):
            long_ago = datetime.min.replace(tzinfo=timezone.utc)
            self._tokens[f"linked:{user_id}"] = _Token(user_id, long_ago, used=True, redeemed_at=long_ago)

    async def issue(
        self, user_id: UUID, token_hash: str, expires_at: datetime, *, only_if_none_works: bool = False,
    ) -> bool:
        """Store the token in place of the older ones."""
        async with self._lock:
            if only_if_none_works and any(token.user_id == user_id and self._live(one) for one, token in self._tokens.items()):
                return False
            self._end_all(user_id)
            self._tokens[token_hash] = _Token(user_id, expires_at)
            return True

    async def withdraw(self, token_hash: str) -> None:
        """Delete the token, unless it was used."""
        async with self._lock:
            token = self._tokens.get(token_hash)
            if token is not None and not token.used:
                del self._tokens[token_hash]

    async def redeem(self, token_hash: str) -> UUID | None:
        """Mark the token used under the lock."""
        async with self._lock:
            token = self._live(token_hash)
            if token is None:
                return None
            token.used, token.redeemed_at = True, self._clock()
            return token.user_id

    async def _end_unproved_factor(
        self, user_id: UUID, user_repository: UserRepository, mfa_repository: MFARepository,
    ) -> bool:
        """Delete the factor that the reset ends; whether it was on."""
        factor = await mfa_repository.get_factor(user_id)
        if factor is None:
            return False
        if factor.confirmed_at is not None:
            user = await user_repository.get_by_id(user_id)
            proved = any(token.redeemed_at is not None and token.redeemed_at < factor.confirmed_at
                         for token in self._tokens.values() if token.user_id == user_id)
            if user is None or user.role is not UserRole.USER or proved:
                return False
        await mfa_repository.delete_for_user(user_id)
        return factor.confirmed_at is not None

    async def complete_reset(
        self, token_hash: str, new_hash: str, *, user_repository: UserRepository,
        oauth_account_repository: OAuthAccountRepository, mfa_repository: MFARepository,
    ) -> ResetResult | None:
        """Store the password under the lock, then use the tokens up. Without a transaction the factor and the links go first: no
        new password is stored while one is left."""
        async with self._lock:
            token = self._live(token_hash)
            if token is None:
                return None
            await self._keep_link_proof(token.user_id, oauth_account_repository)
            factor_removed = await self._end_unproved_factor(token.user_id, user_repository, mfa_repository)
            links = await oauth_account_repository.delete_for_user(token.user_id)
            if not await user_repository.reset_password(token.user_id, new_hash):
                return None
            token.redeemed_at = self._clock()
            self._end_all(token.user_id)
            if self._account_tokens is not None:
                await self._account_tokens.revoke(token.user_id, "account_setup")
            return ResetResult(token.user_id, links, factor_removed)

    async def revoke(self, user_id: UUID) -> int:
        """Mark the user's unused tokens used."""
        async with self._lock:
            await self._keep_link_proof(user_id, self._oauth_accounts)
            return self._end_all(user_id)

    async def delete_for_user(self, user_id: UUID) -> int:
        """Delete the user's tokens."""
        async with self._lock:
            mine = [token_hash for token_hash, token in self._tokens.items() if token.user_id == user_id]
            for token_hash in mine:
                del self._tokens[token_hash]
            return len(mine)


class PostgresPasswordResetTokenStore:
    """PostgreSQL implementation on the service's default pool.

    ``password_reset_tokens`` has no row level security (slot 013): a token is looked up before anyone is authenticated. So
    every statement names the user or the hash itself.
    """

    # An account that is ending is waited for, and then nothing is stored. Two links that are asked for at once wait for each
    # other, so the later one ends the earlier: FOR SHARE, which the other inserts of user rows take, would let both live.
    _LOCK_ACCOUNT_SQL = "SELECT id FROM public.users WHERE id = $1 AND deleted_at IS NULL FOR NO KEY UPDATE"
    _INSERT_SQL = "INSERT INTO public.password_reset_tokens (token_hash, user_id, expires_at) VALUES ($1, $2, $3)"
    _WITHDRAW_SQL = "DELETE FROM public.password_reset_tokens WHERE token_hash = $1 AND used_at IS NULL"
    _REDEEM_SQL = """
        UPDATE public.password_reset_tokens SET used_at = now()
        WHERE token_hash = $1 AND used_at IS NULL AND expires_at > now()
        RETURNING user_id
    """
    # A token that is only ended expires as well, so ``used_at < expires_at`` says that somebody used it: they had the mailbox.
    _REVOKE_SQL = """
        UPDATE public.password_reset_tokens SET used_at = now(), expires_at = LEAST(expires_at, now())
        WHERE user_id = $1 AND used_at IS NULL
    """
    _USER_OF_TOKEN_SQL = "SELECT user_id FROM public.password_reset_tokens WHERE token_hash = $1"
    # Locks the account before the token. A call that waited here sees the changed account, but still the unused token: only
    # ``_REDEEM_SQL`` decides who wins.
    _ACCOUNT_OF_TOKEN_SQL = """
        SELECT u.id FROM public.password_reset_tokens t JOIN public.users u ON u.id = t.user_id
        WHERE t.token_hash = $1 AND t.used_at IS NULL AND t.expires_at > now() AND u.deleted_at IS NULL
        FOR NO KEY UPDATE OF u
    """
    # The oldest link to an external account as a token that was used when the account was linked; no hash of a mailed token can
    # be this one. Nothing is stored when an older token says as much already.
    _KEEP_LINK_PROOF_SQL = """
        INSERT INTO public.password_reset_tokens (token_hash, user_id, created_at, expires_at, used_at)
        SELECT $2, $1, linked.at, linked.at + interval '30 minutes', linked.at
        FROM (SELECT min(created_at) AS at FROM public.oauth_accounts WHERE user_id = $1) linked
        WHERE linked.at IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM public.password_reset_tokens t
                          WHERE t.user_id = $1 AND t.used_at < t.expires_at AND t.used_at <= linked.at)
    """
    _WORKING_SQL = """
        SELECT EXISTS (SELECT 1 FROM public.password_reset_tokens
                       WHERE user_id = $1 AND used_at IS NULL AND expires_at > now())
    """
    # The second factor, if there is one: whether it is on, and whether the reset ends it. Only a proof that is older than the
    # factor counts. The links to external accounts are among the used tokens by then (``_KEEP_LINK_PROOF_SQL``).
    _FACTOR_SQL = """
        SELECT f.confirmed_at IS NOT NULL AS confirmed,
               f.confirmed_at IS NULL OR (
                   u.role = 'user'
                   AND NOT EXISTS (SELECT 1 FROM public.password_reset_tokens t WHERE t.user_id = f.user_id
                                   AND t.used_at < t.expires_at AND t.used_at < f.confirmed_at)
               ) AS ends
        FROM public.user_mfa_factors f JOIN public.users u ON u.id = f.user_id
        WHERE f.user_id = $1
    """
    _END_SETUP_LINKS_SQL = """
        UPDATE public.account_tokens SET used_at = now()
        WHERE user_id = $1 AND purpose = 'account_setup' AND used_at IS NULL
    """

    def __init__(self, pool_name: str = "default") -> None:
        self._pool_name = pool_name

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[asyncpg.Connection]:
        """A transaction on the pool; a database error becomes a ``RepositoryError`` without its text."""
        try:
            async with ConnectionPoolManager.transaction(self._pool_name) as conn:
                yield conn
        except (asyncpg.PostgresError, asyncpg.InterfaceError) as e:
            logger.error("password_reset_store_failed", error_type=type(e).__name__)
            # ``from None``: asyncpg's text can quote the whole row or a bind value.
            raise RepositoryError("The password reset could not be stored or read") from None

    async def _keep_link_proof(self, conn: asyncpg.Connection, user_id: UUID) -> None:
        await conn.execute(self._KEEP_LINK_PROOF_SQL, user_id, hash_reset_token(secrets.token_urlsafe(32)))

    async def issue(
        self, user_id: UUID, token_hash: str, expires_at: datetime, *, only_if_none_works: bool = False,
    ) -> bool:
        """Store the token and end the older ones in one transaction."""
        async with self._transaction() as conn:
            if await conn.fetchval(self._LOCK_ACCOUNT_SQL, user_id) is None:
                raise EntityNotFoundError("User", user_id)
            if only_if_none_works and await conn.fetchval(self._WORKING_SQL, user_id):
                return False
            await conn.execute(self._REVOKE_SQL, user_id)
            await conn.execute(self._INSERT_SQL, token_hash, user_id, expires_at)
            return True

    async def withdraw(self, token_hash: str) -> None:
        """Delete the row, unless the token was used."""
        async with self._transaction() as conn:
            await conn.execute(self._WITHDRAW_SQL, token_hash)

    async def redeem(self, token_hash: str) -> UUID | None:
        """One UPDATE, so only one caller can win."""
        async with self._transaction() as conn:
            return await conn.fetchval(self._REDEEM_SQL, token_hash)

    async def complete_reset(
        self, token_hash: str, new_hash: str, *, user_repository: UserRepository,
        oauth_account_repository: OAuthAccountRepository, mfa_repository: MFARepository,
    ) -> ResetResult | None:
        """Use the token up, store the password and end the other links and the factor in one transaction. The account is locked
        first: a link to an external account, or a first code, that is on its way is waited for, and one that comes later finds
        the new password, or no enrollment."""
        async with self._transaction() as conn:
            user_id = await conn.fetchval(self._USER_OF_TOKEN_SQL, token_hash)
        if user_id is None:
            return None
        # As the user: the second factor is under row level security.
        with acting_as_user(user_id):
            async with self._transaction() as conn:
                if await conn.fetchval(self._ACCOUNT_OF_TOKEN_SQL, token_hash) is None:
                    return None
                await self._keep_link_proof(conn, user_id)
                factor = await conn.fetchrow(self._FACTOR_SQL, user_id)
                if await conn.fetchval(self._REDEEM_SQL, token_hash) is None:
                    return None
                if not await user_repository.reset_password(user_id, new_hash, conn=conn):
                    raise EntityNotFoundError("User", user_id)  # cannot happen under the lock; rolls the used token back
                await conn.execute(self._REVOKE_SQL, user_id)
                await conn.execute(self._END_SETUP_LINKS_SQL, user_id)
                ends = factor is not None and factor["ends"]
                if ends:
                    await mfa_repository.delete_for_user(user_id, conn=conn)
                links = await oauth_account_repository.delete_for_user(user_id, conn=conn)
                return ResetResult(user_id, links, ends and factor["confirmed"])

    async def revoke(self, user_id: UUID) -> int:
        """Mark the user's unused tokens used."""
        async with self._transaction() as conn:
            await self._keep_link_proof(conn, user_id)
            return _count(await conn.execute(self._REVOKE_SQL, user_id))

    async def delete_for_user(self, user_id: UUID) -> int:
        """Delete the user's rows."""
        async with self._transaction() as conn:
            return _count(await conn.execute("DELETE FROM public.password_reset_tokens WHERE user_id = $1", user_id))


def _count(command_status: str) -> int:
    return int(command_status.split()[-1])


# --- The mail ---


class PasswordResetMailer:
    """Sends the link through notification-service (IF-09, template ``password_reset``)."""

    def __init__(
        self, *, settings: ServiceIntegrationSettings,
        http_client_factory: Callable[[], AbstractAsyncContextManager[httpx.AsyncClient]],
    ) -> None:
        """``http_client_factory`` gives the client of one mail. It must not build one each time: that holds every other request
        up, and only for an address that has an account."""
        self._settings = settings
        self._http_client_factory = http_client_factory

    async def send(self, user: User, token: str, *, expiry_minutes: int) -> bool | None:
        """Whether the mail was sent; None if nobody knows. Never raises, and logs neither the token nor the address.

        False needs a proof: the request did not get out, or was turned down before the sending (any 4xx, and 503). A 502 is none:
        notification-service gives up after 7 s, also on a mail that the relay has already and only confirms late.

        Anybody can ask for this mail, so it does not carry the stored name: see ``NEUTRAL_GREETING_NAME``.
        """
        payload = {
            "to_email": user.email,
            "template_type": "password_reset",
            "variables": {
                "display_name": NEUTRAL_GREETING_NAME,
                "reset_link": f"{self._settings.frontend_url.rstrip('/')}/reset-password?{urlencode({'token': token})}",
                "expiry_minutes": expiry_minutes,
            },
            "priority": "high",
        }
        try:
            headers = await service_auth_headers("notification-service")
            async with self._http_client_factory() as client:
                response = await client.post(
                    f"{self._settings.notification_service_url}/api/v1/notifications/email", json=payload, headers=headers)
        except Exception as e:
            logger.warning("password_reset_email_failed", error_type=type(e).__name__)
            return None if isinstance(e, _ANSWER_LOST) else False
        if not response.is_success:
            logger.warning("password_reset_email_failed", status=response.status_code)
            return None if response.is_server_error and response.status_code != status.HTTP_503_SERVICE_UNAVAILABLE else False
        return True


class ResetMailer(Protocol):
    """What the service needs of ``PasswordResetMailer``."""

    async def send(self, user: User, token: str, *, expiry_minutes: int) -> bool | None:
        """Whether the mail was sent; None if nobody knows."""
        ...


# --- The service ---


class PasswordResetService:
    """Issues the links and sets the passwords."""

    def __init__(
        self, store: PasswordResetTokenStore, user_repository: UserRepository, password_service: PasswordService,
        session_revoker: SessionRevoker, mailer: ResetMailer, *, oauth_account_repository: OAuthAccountRepository,
        mfa_repository: MFARepository,
    ) -> None:
        self._store = store
        self._users = user_repository
        self._passwords = password_service
        self._revoker = session_revoker
        self._mailer = mailer
        self._oauth_accounts = oauth_account_repository
        self._factors = mfa_repository

    async def request_reset(self, email: str, *, only_if_none_works: bool = False) -> None:
        """Mail a new link to the address, if it has an account. Never raises: the answer is out.

        ``only_if_none_works`` is for a request over the budget: the mail that is out still works, or a new one goes. So a link
        whose mail was certainly not sent does not stay. If nobody knows, it stays: while the mails are slow, every link would else
        be dead on arrival, and each request would send one more.
        """
        user = None
        try:
            user = await self._users.get_by_email(email)
            if user is None:
                logger.info("password_reset_unknown_address")
                return
            token = secrets.token_urlsafe(32)
            token_hash = hash_reset_token(token)
            expires_at = datetime.now(timezone.utc) + timedelta(minutes=PASSWORD_RESET_TTL_MINUTES)
            if not await self._store.issue(user.user_id, token_hash, expires_at, only_if_none_works=only_if_none_works):
                return
            sent = await self._mailer.send(user, token, expiry_minutes=PASSWORD_RESET_TTL_MINUTES)
            logger.info("password_reset_requested", user_id=str(user.user_id), sent=sent)
            if sent is False:
                await self._store.withdraw(token_hash)
        except Exception as e:
            logger.warning("password_reset_request_failed", user_id=None if user is None else str(user.user_id),
                           error_type=type(e).__name__)

    async def reset(self, token: str, new_password: str) -> ResetResult:
        """Set the password that the link allows, remove the links to Google accounts and a second factor that may be somebody
        else's, and end every session.

        The password is hashed before the token is touched, and stored together with the token's use and the end of the links,
        so after a failure of any of them the mailed link still works. The sessions end once the password is stored: a login
        with the old one could start another before that.

        Raises:
            InvalidResetToken: The token is not good (any more)
            HTTPException: 503 when the password could not be stored, or when it was and some sessions may be left
        """
        begun = False
        try:
            with identity_backend_or_503("password_reset", message="Your password could not be reset, try again later"):
                with identity_backend("password_reset_store"):
                    new_hash = await self._passwords.hash_password_async(new_password)
                    begun = True
                    done = await self._store.complete_reset(
                        hash_reset_token(token), new_hash, user_repository=self._users,
                        oauth_account_repository=self._oauth_accounts, mfa_repository=self._factors)
        except HTTPException:  # the password may be reset all the same
            await bounded(audit_auth_event(AuditEventType.AUTH_PASSWORD_RESET, outcome=AuditOutcome.ERROR, action=_RESET,
                                           user_id=None, reason_code="password_reset_unavailable"))
            raise
        except asyncio.CancelledError:
            if begun:  # only the token names the account
                await audit_unanswered(
                    AuditEventType.AUTH_PASSWORD_RESET, action=_RESET, user_id=None, reason_code=CANCELLED)
            raise
        if done is None:
            raise InvalidResetToken
        user_id, links, factor_removed = done
        try:
            with identity_backend_or_503(
                "password_reset", user_id=user_id,
                message="Your password was changed, but your devices could not be logged out. "
                        "Please ask for a new link later and reset it once more."
                        f"{removed_links_hint(links, factor_removed=factor_removed)}",
            ):
                await self._revoker.revoke_all(user_id, reason="password_reset")
        finally:  # the password is changed, whatever became of the sessions
            await audit_together(audit_auth_event(
                AuditEventType.AUTH_PASSWORD_RESET, outcome=AuditOutcome.SUCCESS, action=_RESET, user_id=user_id,
                extra=removed_links_details(links, factor_removed=factor_removed)))
        return done


# --- Routes ---


class ForgotPasswordRequest(BaseModel):
    """The address of the account. As at login any text is taken: a provisioned account can have an address that
    registration would refuse, and an answer of its own would tell nobody anything."""
    email: str = Field(..., min_length=1, max_length=255, description="User email")


class ForgotPasswordResponse(BaseModel):
    """The one answer: it must not tell whether the address has an account."""
    status: Literal["accepted"] = "accepted"


class ResetPasswordRequest(BaseModel):
    """The token of the emailed link and the new password, by the rules of register."""
    token: str = Field(..., min_length=1, max_length=512, description="Token of the emailed link")
    new_password: str = Field(..., min_length=8, max_length=128, description="New password")

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        """Validate new password strength."""
        from .api_auth import validate_password_strength

        return validate_password_strength(v)


class ResetPasswordResponse(BaseModel):
    """The password is set. There is no session: log in next. ``google_link_removed`` is there only when Google sign-in opened
    the account before: it has to be linked again (WS-08.F5). ``second_factor_removed`` is there only when a second factor was on and
    went with the old password: the next login asks for no code, and the user can set a new one up (WS-08.F6)."""
    status: Literal["password_reset"] = "password_reset"
    google_link_removed: Literal[True] | None = None
    second_factor_removed: Literal[True] | None = None


def get_password_reset_service(request: Request) -> PasswordResetService:
    """The wired service; without one nobody can reset a password, so that is an outage."""
    service = getattr(request.app.state.service, "password_reset", None)
    with identity_backend_or_503("password_reset"):
        if service is None:
            raise IdentityBackendUnavailable("password_reset", "NotConfigured")
    return service


def get_password_reset_store(request: Request) -> PasswordResetTokenStore:
    """The wired store, for a password change, which ends the links that are out."""
    store = getattr(request.app.state.service, "password_reset_store", None)
    with identity_backend_or_503("password_change"):
        if store is None:
            raise IdentityBackendUnavailable("password_reset_store", "NotConfigured")
    return store


def get_oauth_account_repository(request: Request) -> OAuthAccountRepository:
    """The wired links to Google accounts, which end with a password change; without them no password changes."""
    links = getattr(request.app.state.service, "oauth_account_repository", None)
    with identity_backend_or_503("password_change"):
        if links is None:
            raise IdentityBackendUnavailable("oauth_account_repository", "NotConfigured")
    return links


password_reset_router = APIRouter()


@password_reset_router.post(
    "/auth/password/forgot",
    response_model=ForgotPasswordResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Authentication"],
)
async def forgot_password(
    request_data: ForgotPasswordRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    service: PasswordResetService = Depends(get_password_reset_service),
) -> ForgotPasswordResponse:
    """Mail a link that sets a new password: 3 an hour to one address for one client, 10 for all of them, and one more whenever
    no link works.

    A stranger who knows an address can lock its account with wrong passwords, and this link is the way back. So what they ask
    for must not use up what its owner may ask for (WS-08.F6). They can still do so from several networks, or from that of the
    owner. So a request over the budget is mailed all the same while no link of the account works: the newest mail that the owner
    has is a way back, or the next request is. That is two more an hour at most. Only when notification-service reports a failed
    delivery or does not answer can a mail that never came hold the next one back, for as long as its link would work.

    The answer is always the same, and the account is looked up after it, so neither its text nor its time tells whether there
    is one. The work after it is not the same: an account gets a token and a mail, which costs the process a millisecond or two
    more. So nothing here may hold the event loop up for longer.
    """
    from .api_auth import _RESEND_THROTTLE_MAX, _login_address, _resend_emails_allowed

    address = _login_address(request_data.email)
    # Both or neither: what one of them refuses must not count for the other.
    within = _resend_emails_allowed({
        f"{_CLIENT_BUDGET}{_client_of(request_ip(request))}:{address}": _RESEND_THROTTLE_MAX,
        _BUDGET + address: _ADDRESS_MAILS_MAX,
    })
    if not within:
        logger.info("password_reset_throttled")
    background_tasks.add_task(service.request_reset, address, only_if_none_works=not within)
    return ForgotPasswordResponse()


@password_reset_router.post(
    "/auth/password/reset",
    response_model=ResetPasswordResponse,
    response_model_exclude_none=True,
    tags=["Authentication"],
)
async def reset_password(
    request_data: ResetPasswordRequest,
    request: Request,
    service: PasswordResetService = Depends(get_password_reset_service),
) -> ResetPasswordResponse:
    """Set a new password with the token of the emailed link, and end every session of the user and every link to a Google
    account.

    The next login asks for the second factor as before, unless the answer says that it was removed. After a 503 that says that
    the password was changed the link is used up: another reset ends the sessions that are left.
    """
    try:
        user_id, links, factor_removed = await service.reset(request_data.token, request_data.new_password)
    except InvalidResetToken:
        await audit_login_refused("password_reset_refused", action=_RESET, user_id=None)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_RESET_TOKEN", "message": "This link is invalid, expired or already used"},
        ) from None
    request.app.state.service.increment_stat("password_changes")
    logger.info("password_reset_completed", user_id=str(user_id), second_factor_removed=factor_removed)
    return ResetPasswordResponse(google_link_removed=True if links else None,
                                 second_factor_removed=True if factor_removed else None)
