"""
Solace-AI User Service - links between accounts and external identities (``oauth_accounts``, MVP-102).

An external identity is named by its provider and the provider's subject, which never changes hands. An address can, so
it is not stored: ``email`` stays NULL. The table has no row level security (migration 004): a link is read before
anyone is authenticated.

A link begins and ends with its account (WS-14.F4): a sign-up stores both in one transaction, and the transaction that
anonymises the account deletes its links. Deleting them earlier would shut out a user whose deletion then fails.

At a sign-in only the second factor stands in the way of a link, not the password. So the links end with the credentials: at
the operator's reset (WS-08.F4), and with every new password that the person sets (WS-08.F5).

Architecture Layer: Infrastructure
"""
from __future__ import annotations

from contextlib import AbstractAsyncContextManager, nullcontext
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID, uuid4

import structlog

from solace_infrastructure.database import ConnectionPoolManager

from .repository import EntityNotFoundError, RepositoryError

if TYPE_CHECKING:
    import asyncpg

logger = structlog.get_logger(__name__)


class OAuthSubjectAlreadyLinked(RepositoryError):
    """The external identity belongs to another account. The text does not name it."""

    def __init__(self) -> None:
        super().__init__("This external identity is linked to another account")


class OAuthAccountRepository(Protocol):
    """Which account an external identity signs in to."""

    async def get_user_id(self, provider: str, subject: str) -> UUID | None:
        """The account of this identity, or None. The account itself can have ended."""
        ...

    async def link(
        self, user_id: UUID, provider: str, subject: str, *, password_hash: str | None = None,
        conn: asyncpg.Connection | None = None,
    ) -> None:
        """Link the identity to the account; linking the same pair again changes nothing.

        Args:
            password_hash: link only while this is still the account's hash. A password change that is stored first
                wins over a link that the old password proved.
            conn: joins the open transaction of the caller.

        Raises:
            OAuthSubjectAlreadyLinked: the identity belongs to another account.
            EntityNotFoundError: the account is deleted, or has another password hash.
        """
        ...

    async def count_for_user(self, user_id: UUID) -> int:
        """How many external identities sign in to the account."""
        ...

    async def delete_for_user(self, user_id: UUID, *, conn: asyncpg.Connection | None = None) -> int:
        """Delete every link of the account; the number of links deleted. ``conn`` joins the caller's transaction."""
        ...


class InMemoryOAuthAccountRepository:
    """One process only: development without Postgres, and tests. It has no accounts to compare ``link`` with."""

    def __init__(self) -> None:
        self._links: dict[tuple[str, str], UUID] = {}

    async def get_user_id(self, provider: str, subject: str) -> UUID | None:
        """The account of this identity, or None."""
        return self._links.get((provider, subject))

    async def link(
        self, user_id: UUID, provider: str, subject: str, *, password_hash: str | None = None, conn: Any = None,
    ) -> None:
        """Link the identity to the account. ``password_hash`` is not checked here, and no transaction is joined."""
        if self._links.setdefault((provider, subject), user_id) != user_id:
            raise OAuthSubjectAlreadyLinked

    async def count_for_user(self, user_id: UUID) -> int:
        """How many external identities sign in to the account."""
        return sum(owner == user_id for owner in self._links.values())

    async def delete_for_user(self, user_id: UUID, *, conn: Any = None) -> int:
        """Delete every link of the account."""
        links = [identity for identity, owner in self._links.items() if owner == user_id]
        for identity in links:
            del self._links[identity]
        return len(links)


class PostgresOAuthAccountRepository:
    """PostgreSQL implementation on the service's default pool."""

    def __init__(self, pool_name: str = "default") -> None:
        self._pool_name = pool_name

    def _connection(self, conn: asyncpg.Connection | None) -> AbstractAsyncContextManager[asyncpg.Connection]:
        """The caller's connection, or one of the pool."""
        return ConnectionPoolManager.acquire(self._pool_name) if conn is None else nullcontext(conn)

    _OWNER_SQL = "SELECT user_id FROM public.oauth_accounts WHERE provider = $1 AND provider_user_id = $2"

    # Reads the live account in the same statement and share-locks it, like the inserts in ``postgres_repository``: the
    # link is stored before an erasure or a password change, or it waits for that and writes nothing.
    _LINK_SQL = """
        INSERT INTO public.oauth_accounts (id, user_id, provider, provider_user_id, email)
        SELECT $1, id, $3, $4, NULL
        FROM public.users WHERE id = $2 AND deleted_at IS NULL AND ($5::text IS NULL OR password_hash = $5)
        FOR SHARE
        ON CONFLICT (provider, provider_user_id) DO NOTHING
    """

    async def get_user_id(self, provider: str, subject: str) -> UUID | None:
        """The account of this identity, or None."""
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            return await conn.fetchval(self._OWNER_SQL, provider, subject)

    async def link(
        self, user_id: UUID, provider: str, subject: str, *, password_hash: str | None = None,
        conn: asyncpg.Connection | None = None,
    ) -> None:
        """Link the identity to the account; the row names no address."""
        async with self._connection(conn) as db:
            stored = await db.execute(self._LINK_SQL, uuid4(), user_id, provider, subject, password_hash)
            # Nothing stored: the identity has an owner, or the account was refused.
            owner = user_id if stored == "INSERT 0 1" else await db.fetchval(self._OWNER_SQL, provider, subject)
        if owner is None:
            raise EntityNotFoundError("User", user_id)
        if owner != user_id:
            raise OAuthSubjectAlreadyLinked
        logger.debug("oauth_account_linked_postgres", user_id=str(user_id), provider=provider)

    async def count_for_user(self, user_id: UUID) -> int:
        """How many external identities sign in to the account."""
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            return await conn.fetchval("SELECT count(*) FROM public.oauth_accounts WHERE user_id = $1", user_id)

    async def delete_for_user(self, user_id: UUID, *, conn: asyncpg.Connection | None = None) -> int:
        """Delete every link of the account."""
        async with self._connection(conn) as db:
            result = await db.execute("DELETE FROM public.oauth_accounts WHERE user_id = $1", user_id)
        return int(result.split()[-1])
