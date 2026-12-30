"""
Solace-AI User Service - the addresses that may register (WS-14.F7).

``registration_admissions`` holds the blind index of each address (``users.email_hash``), who admitted it and when, and never
the address. Only the operator command ``scripts.admissions`` works with this module: row level security shows and gives all
rows only to a transaction that names its operator. The service itself asks for one address, in the statement that stores the
account (``PostgresUserRepository.save_with_preferences``), and an erasure deletes the row of its own account
(``PostgresUserRepository.anonymize``).

Architecture Layer: Infrastructure
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from solace_infrastructure.database import ConnectionPoolManager
from solace_security.phi_codec import get_phi_codec

from .postgres_repository import ADMISSION_WITHDRAWAL_LOCK_SQL, email_search_hash

# Writes the audit row of a change, by its number. It runs inside the transaction: without the row nothing changes.
WriteAudit = Callable[[int], Awaitable[None]]


@dataclass(frozen=True)
class Admission:
    """One row. ``has_account``: a live account has this address. ``changed`` is False when there was nothing to do.

    After a withdrawal that found no row ``number`` is None, and so is ``has_account`` if nobody can tell the address.
    """

    number: int | None
    has_account: bool | None
    changed: bool = True
    admitted_by: str = ""
    admitted_at: datetime | None = None


class PostgresAdmissionRepository:
    """The list of an operator, who is named in every transaction."""

    _ACCOUNT_SQL = "EXISTS (SELECT 1 FROM users u WHERE u.email_hash = a.email_hash AND u.deleted_at IS NULL) AS has_account"

    def __init__(self, operator: str, *, pool_name: str = "default") -> None:
        self._operator = operator
        self._pool_name = pool_name

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[Any]:
        async with ConnectionPoolManager.transaction(self._pool_name) as conn:
            await conn.execute("SELECT set_config('app.admission_operator', $1, true)", self._operator)
            yield conn

    async def _find(self, conn: Any, *, number: int | None = None, email_hash: str | None = None) -> Admission | None:
        row = await conn.fetchrow(
            f"SELECT a.number, {self._ACCOUNT_SQL} FROM registration_admissions a "  # noqa: S608 - a constant
            "WHERE a.number = $1 OR a.email_hash = $2", number, email_hash)
        return None if row is None else Admission(row["number"], row["has_account"])

    async def admit(self, email: str, *, audit: WriteAudit) -> Admission:
        """Put the address on the list; the row that is there already comes back with ``changed`` False."""
        email_hash = email_search_hash(email, get_phi_codec())
        async with self._transaction() as conn:
            if (found := await self._find(conn, email_hash=email_hash)) is not None:
                return Admission(found.number, found.has_account, changed=False)
            number = await conn.fetchval(
                "INSERT INTO registration_admissions (email_hash, admitted_by) VALUES ($1, $2) RETURNING number",
                email_hash, self._operator)
            await audit(number)
            return await self._find(conn, number=number)

    async def withdraw(self, *, number: int | None = None, email: str | None = None, audit: WriteAudit) -> Admission:
        """Take the row of a number or an address off the list; ``changed`` is False if it is not there. No account changes.

        A registration of the address is either finished before, and ``has_account`` counts it, or it waits and is refused.
        """
        email_hash = None if email is None else email_search_hash(email, get_phi_codec())
        async with self._transaction() as conn:
            if email_hash is None:
                email_hash = await conn.fetchval("SELECT email_hash FROM registration_admissions WHERE number = $1", number)
                if email_hash is None:
                    return Admission(None, None, changed=False)
            await conn.execute(ADMISSION_WITHDRAWAL_LOCK_SQL, email_hash)
            # Only now, in statements of their own: what committed during the wait is seen.
            has_account = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM users WHERE email_hash = $1 AND deleted_at IS NULL)", email_hash)
            withdrawn = await conn.fetchval(
                "DELETE FROM registration_admissions WHERE email_hash = $1 AND number = coalesce($2, number) RETURNING number",
                email_hash, number)
            if withdrawn is None:
                return Admission(None, has_account, changed=False)
            await audit(withdrawn)
            return Admission(withdrawn, has_account)

    async def list_all(self) -> list[Admission]:
        """Every row, by number."""
        async with self._transaction() as conn:
            rows = await conn.fetch(
                f"SELECT a.number, a.admitted_by, a.admitted_at, {self._ACCOUNT_SQL} "  # noqa: S608 - a constant
                "FROM registration_admissions a ORDER BY a.number")
        return [Admission(**dict(row)) for row in rows]
