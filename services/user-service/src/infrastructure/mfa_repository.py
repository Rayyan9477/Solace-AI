"""
Solace-AI User Service - second factors (``user_mfa_factors``, ``mfa_recovery_codes``; MVP-344, D-08).

A user has at most one factor. It is pending until a first code confirms it, and only a confirmed one counts at sign-in.
The secret is stored as PHI codec ciphertext and a recovery code as its hash.

Architecture Layer: Infrastructure
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID, uuid4

from solace_common.request_context import acting_as_user
from solace_infrastructure.database import ConnectionPoolManager

if TYPE_CHECKING:
    import asyncpg

# One statement, for the user of the request: anyone else deletes nothing, without an error. It counts the factor only.
# Also what ends the factor with the account (``LATE_ROWS_SQL``).
DELETE_FACTOR_SQL = """
    WITH codes AS (DELETE FROM public.mfa_recovery_codes WHERE user_id = $1)
    DELETE FROM public.user_mfa_factors WHERE user_id = $1
"""


@dataclass
class MFAFactor:
    """A user's TOTP factor. ``last_used_step`` is the time step of the last code that was accepted."""

    user_id: UUID
    secret_ciphertext: str = field(repr=False)
    encryption_key_id: str
    confirmed_at: datetime | None = None
    last_used_step: int | None = None


@dataclass(frozen=True)
class CodeProof:
    """What a user proved themselves with: an unused recovery code, or a code of the app, as its time ``step`` and the
    ciphertext of the secret it was checked against."""

    recovery_hash: str | None = None
    step: int | None = None
    secret_ciphertext: str | None = field(default=None, repr=False)


class MFARepository(Protocol):
    """Second factors and their recovery codes. Every method works without a user in the request context."""

    async def get_factor(self, user_id: UUID) -> MFAFactor | None:
        """The user's factor, confirmed or pending, or None."""
        ...

    async def upsert_pending_factor(self, user_id: UUID, secret_ciphertext: str, key_id: str) -> bool:
        """Store a pending factor in place of an earlier pending one. False, and nothing stored, when the user has a
        confirmed factor or the account has ended."""
        ...

    async def confirm_factor(
        self, user_id: UUID, step: int, recovery_hashes: Sequence[str], *, secret_ciphertext: str,
    ) -> bool:
        """Confirm the pending factor and store its recovery codes: both or neither.

        ``secret_ciphertext`` is what the code was checked against. False when the factor is confirmed already, or when a
        newer one was stored since: the user's app does not know that secret, so it would lock them out.
        """
        ...

    async def advance_last_used_step(self, user_id: UUID, step: int) -> bool:
        """Use up a code of ``step``: atomic, and True only when no code of this or a later step was used before."""
        ...

    async def consume_recovery_code(self, user_id: UUID, code_hash: str) -> bool:
        """Use up a recovery code. True once for each code."""
        ...

    async def replace_recovery_codes(self, user_id: UUID, recovery_hashes: Sequence[str], proof: CodeProof) -> bool:
        """Use ``proof`` up and store these codes in place of all others: both or neither.

        False, and nothing changed, when the code of ``proof`` was used, or belongs to another secret than the one of now,
        or when the user has no confirmed factor (any more).
        """
        ...

    async def has_recovery_code(self, user_id: UUID, code_hash: str) -> bool:
        """Whether this is one of the user's recovery codes of now, used or not."""
        ...

    async def delete_for_user(self, user_id: UUID, *, conn: Any = None) -> int:
        """Delete the factor and its recovery codes; the number of factors deleted. ``conn`` joins the caller's
        transaction, which must run as the user."""
        ...


class InMemoryMFARepository:
    """One process only: development without Postgres, and tests. It has no accounts, so it cannot see one end."""

    def __init__(self) -> None:
        self._factors: dict[UUID, MFAFactor] = {}
        self._recovery: dict[UUID, dict[str, bool]] = {}  # whether each one is unused
        self._lock = asyncio.Lock()

    async def get_factor(self, user_id: UUID) -> MFAFactor | None:
        """A copy of the factor, or None."""
        factor = self._factors.get(user_id)
        return None if factor is None else replace(factor)

    async def upsert_pending_factor(self, user_id: UUID, secret_ciphertext: str, key_id: str) -> bool:
        """Store a pending factor, unless there is a confirmed one."""
        async with self._lock:
            factor = self._factors.get(user_id)
            if factor is not None and factor.confirmed_at is not None:
                return False
            self._factors[user_id] = MFAFactor(user_id, secret_ciphertext, key_id)
            return True

    async def confirm_factor(
        self, user_id: UUID, step: int, recovery_hashes: Sequence[str], *, secret_ciphertext: str,
    ) -> bool:
        """Confirm the pending factor of this secret, with its recovery codes."""
        async with self._lock:
            factor = self._factors.get(user_id)
            if factor is None or factor.confirmed_at is not None or factor.secret_ciphertext != secret_ciphertext:
                return False
            factor.confirmed_at, factor.last_used_step = datetime.now(timezone.utc), step
            self._recovery[user_id] = dict.fromkeys(recovery_hashes, True)
            return True

    def _advance(self, user_id: UUID, step: int) -> bool:
        factor = self._factors.get(user_id)
        if factor is None or factor.confirmed_at is None:
            return False
        if factor.last_used_step is not None and factor.last_used_step >= step:
            return False
        factor.last_used_step = step
        return True

    def _use_code(self, user_id: UUID, code_hash: str) -> bool:
        codes = self._recovery.get(user_id, {})
        if not codes.get(code_hash):
            return False
        codes[code_hash] = False
        return True

    async def advance_last_used_step(self, user_id: UUID, step: int) -> bool:
        """Compare and set under the lock."""
        async with self._lock:
            return self._advance(user_id, step)

    async def consume_recovery_code(self, user_id: UUID, code_hash: str) -> bool:
        """Mark the code used under the lock."""
        async with self._lock:
            return self._use_code(user_id, code_hash)

    async def replace_recovery_codes(self, user_id: UUID, recovery_hashes: Sequence[str], proof: CodeProof) -> bool:
        """Check the proof and replace the codes under one lock."""
        async with self._lock:
            factor = self._factors.get(user_id)
            if factor is None or factor.confirmed_at is None:
                return False
            if proof.recovery_hash is not None:
                proved = self._use_code(user_id, proof.recovery_hash)
            else:
                proved = (proof.step is not None and factor.secret_ciphertext == proof.secret_ciphertext
                          and self._advance(user_id, proof.step))
            if proved:
                self._recovery[user_id] = dict.fromkeys(recovery_hashes, True)
            return proved

    async def has_recovery_code(self, user_id: UUID, code_hash: str) -> bool:
        """Whether the code is stored."""
        return code_hash in self._recovery.get(user_id, {})

    async def delete_for_user(self, user_id: UUID, *, conn: Any = None) -> int:
        """Delete the factor and the codes; no transaction is joined."""
        async with self._lock:
            self._recovery.pop(user_id, None)
            return 0 if self._factors.pop(user_id, None) is None else 1


class PostgresMFARepository:
    """PostgreSQL implementation on the service's default pool.

    Both tables are under row level security, and a sign-in has no user in its context: the lookup would find no factor,
    and the sign-in would go on without one. So every method runs as the user that it is given.
    """

    def __init__(self, pool_name: str = "default") -> None:
        self._pool_name = pool_name

    # Reads the live account in the same statement and share-locks it, like the inserts in ``postgres_repository``: the row
    # is stored before an erasure, or it waits for that and writes nothing.
    _PENDING_SQL = """
        INSERT INTO public.user_mfa_factors AS factor (user_id, secret_ciphertext, encryption_key_id)
        SELECT id, $2, $3 FROM public.users WHERE id = $1 AND deleted_at IS NULL
        FOR SHARE
        ON CONFLICT (user_id) DO UPDATE SET
            secret_ciphertext = EXCLUDED.secret_ciphertext, encryption_key_id = EXCLUDED.encryption_key_id,
            last_used_step = NULL, updated_at = now()
        WHERE factor.confirmed_at IS NULL
        RETURNING user_id
    """
    _LIVE_ACCOUNT_SQL = "SELECT id FROM public.users WHERE id = $1 AND deleted_at IS NULL FOR SHARE"
    _CONFIRM_SQL = """
        UPDATE public.user_mfa_factors SET confirmed_at = now(), last_used_step = $2, updated_at = now()
        WHERE user_id = $1 AND confirmed_at IS NULL AND secret_ciphertext = $3
        RETURNING user_id
    """
    _ADVANCE_SQL = """
        UPDATE public.user_mfa_factors SET last_used_step = $2, updated_at = now()
        WHERE user_id = $1 AND confirmed_at IS NOT NULL AND (last_used_step IS NULL OR last_used_step < $2)
        RETURNING user_id
    """
    _USE_CODE_SQL = """
        UPDATE public.mfa_recovery_codes SET used_at = now()
        WHERE user_id = $1 AND code_hash = $2 AND used_at IS NULL
        RETURNING id
    """

    # Until the end of the transaction, so of two replacements the second one sees what the first one did.
    _LOCK_FACTOR_SQL = """
        SELECT secret_ciphertext FROM public.user_mfa_factors WHERE user_id = $1 AND confirmed_at IS NOT NULL FOR UPDATE
    """
    # An enrollment, or new codes, on their way hold the account (FOR SHARE) and are waited for: the DELETE would not see
    # codes that were stored after it began.
    _WAIT_FOR_WRITERS_SQL = "SELECT id FROM public.users WHERE id = $1 FOR NO KEY UPDATE"

    async def _changed(self, user_id: UUID, sql: str, *params: Any) -> bool:
        """Run a statement for the user; whether it changed, or found, a row."""
        with acting_as_user(user_id):
            async with ConnectionPoolManager.acquire(self._pool_name) as conn:
                return await conn.fetchval(sql, user_id, *params) is not None

    async def get_factor(self, user_id: UUID) -> MFAFactor | None:
        """The user's factor, confirmed or pending, or None."""
        with acting_as_user(user_id):
            async with ConnectionPoolManager.acquire(self._pool_name) as conn:
                row = await conn.fetchrow(
                    "SELECT user_id, secret_ciphertext, encryption_key_id, confirmed_at, last_used_step "
                    "FROM public.user_mfa_factors WHERE user_id = $1", user_id)
        return None if row is None else MFAFactor(**dict(row))

    async def upsert_pending_factor(self, user_id: UUID, secret_ciphertext: str, key_id: str) -> bool:
        """Store a pending factor, unless there is a confirmed one or the account has ended."""
        return await self._changed(user_id, self._PENDING_SQL, secret_ciphertext, key_id)

    async def confirm_factor(
        self, user_id: UUID, step: int, recovery_hashes: Sequence[str], *, secret_ciphertext: str,
    ) -> bool:
        """Confirm the pending factor of this secret and store its recovery codes, in one transaction."""
        with acting_as_user(user_id):
            async with ConnectionPoolManager.transaction(self._pool_name) as conn:
                # First: an erasure then waits for the codes below, or it is over and nothing is stored after it.
                if await conn.fetchval(self._LIVE_ACCOUNT_SQL, user_id) is None:
                    return False
                if await conn.fetchval(self._CONFIRM_SQL, user_id, step, secret_ciphertext) is None:
                    return False
                await self._store_codes(conn, user_id, recovery_hashes)
        return True

    @staticmethod
    async def _store_codes(conn: asyncpg.Connection, user_id: UUID, recovery_hashes: Sequence[str]) -> None:
        """Replace all codes of the user, in the caller's transaction."""
        await conn.execute("DELETE FROM public.mfa_recovery_codes WHERE user_id = $1", user_id)
        await conn.executemany(
            "INSERT INTO public.mfa_recovery_codes (id, user_id, code_hash) VALUES ($1, $2, $3)",
            [(uuid4(), user_id, code_hash) for code_hash in recovery_hashes])

    async def advance_last_used_step(self, user_id: UUID, step: int) -> bool:
        """Compare and set in one statement."""
        return await self._changed(user_id, self._ADVANCE_SQL, step)

    async def consume_recovery_code(self, user_id: UUID, code_hash: str) -> bool:
        """Mark the code used in one statement."""
        return await self._changed(user_id, self._USE_CODE_SQL, code_hash)

    async def replace_recovery_codes(self, user_id: UUID, recovery_hashes: Sequence[str], proof: CodeProof) -> bool:
        """Use the proof up and replace the codes, in one transaction that locks the account as ``confirm_factor`` does."""
        with acting_as_user(user_id):
            async with ConnectionPoolManager.transaction(self._pool_name) as conn:
                if await conn.fetchval(self._LIVE_ACCOUNT_SQL, user_id) is None:
                    return False
                secret_ciphertext = await conn.fetchval(self._LOCK_FACTOR_SQL, user_id)
                if secret_ciphertext is None:
                    return False
                if proof.recovery_hash is not None:
                    proved = await conn.fetchval(self._USE_CODE_SQL, user_id, proof.recovery_hash) is not None
                else:
                    proved = (proof.step is not None and secret_ciphertext == proof.secret_ciphertext
                              and await conn.fetchval(self._ADVANCE_SQL, user_id, proof.step) is not None)
                if proved:
                    await self._store_codes(conn, user_id, recovery_hashes)
        return proved

    async def has_recovery_code(self, user_id: UUID, code_hash: str) -> bool:
        """Whether the code is stored."""
        return await self._changed(
            user_id, "SELECT id FROM public.mfa_recovery_codes WHERE user_id = $1 AND code_hash = $2", code_hash)

    async def delete_for_user(self, user_id: UUID, *, conn: asyncpg.Connection | None = None) -> int:
        """Delete the factor and its recovery codes."""
        if conn is not None:
            return _deleted(await conn.execute(DELETE_FACTOR_SQL, user_id))
        with acting_as_user(user_id):
            async with ConnectionPoolManager.transaction(self._pool_name) as own:
                await own.execute(self._WAIT_FOR_WRITERS_SQL, user_id)
                return _deleted(await own.execute(DELETE_FACTOR_SQL, user_id))


def _deleted(status: str) -> int:
    return int(status.split()[-1])
