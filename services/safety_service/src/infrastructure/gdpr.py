"""GDPR right to erasure for the safety service (REV-17, MVP-089).

The shared orchestrator (``src/solace_infrastructure/gdpr/erasure.py``) runs every registered store and fails loud when
one of them fails. This module registers what safety holds about a user. ``main`` hands the result to the erasure
consumer (IF-16), which runs it as that user on ``user.deleted``.

Crisis records are kept for the duty of care under a pseudonym (D-24); everything else is deleted.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from typing import Any
from uuid import UUID

from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_infrastructure.gdpr import UserDataErasure
from solace_infrastructure.gdpr.erasure import StoreDeleter

from ..domain.escalation import EscalationRepository
from .risk_state_repository import run_as_user

# The names in the erasure report and the audit trail: the table, where the store is one.
STORE_IN_MEMORY_STATE = "safety_in_memory_state"
STORE_RISK_STATE = "safety_user_risk_state"
STORE_SAFETY_ASSESSMENTS = "safety_assessments"
STORE_SAFETY_PLANS = "safety_plans"
STORE_SAFETY_EVENTS = "safety_events"
STORE_CONTRAINDICATION_CHECKS = "contraindication_checks"
STORE_ESCALATIONS = "escalations"


class SafetyClinicalTablesEraser:
    """Deletes a user's rows from the clinical tables of safety. The rows of ``risk_factors`` go with their assessment.

    The tables are under FORCE RLS: in the context of anybody else a DELETE removes nothing and raises nothing, so each
    call acts as the user itself. An id that is not a UUID raises ``ValueError`` before a connection is taken.
    """

    def __init__(self, acquire: Callable[[], AbstractAsyncContextManager[Any]] = ConnectionPoolManager.acquire) -> None:
        self._acquire = acquire

    async def delete_risk_state(self, user_id: UUID | str) -> int:
        """``safety_user_risk_state`` (MVP-175). Its key to ``users`` cascades, but an erased account keeps its row there."""
        return await self._delete(STORE_RISK_STATE, user_id)

    async def delete_assessments(self, user_id: UUID | str) -> int:
        return await self._delete(STORE_SAFETY_ASSESSMENTS, user_id)

    async def delete_plans(self, user_id: UUID | str) -> int:
        return await self._delete(STORE_SAFETY_PLANS, user_id)

    async def delete_events(self, user_id: UUID | str) -> int:
        """``safety_events``. One row left would also keep the account: its key to ``users`` is ON DELETE RESTRICT."""
        return await self._delete(STORE_SAFETY_EVENTS, user_id)

    async def delete_contraindication_checks(self, user_id: UUID | str) -> int:
        """``contraindication_checks``. Its key to ``users`` is ON DELETE RESTRICT too."""
        return await self._delete(STORE_CONTRAINDICATION_CHECKS, user_id)

    async def _delete(self, table: str, user_id: UUID | str) -> int:
        """``table`` is one of the constants above, never input."""
        uid = UUID(str(user_id))
        result = await run_as_user(self._acquire, uid, lambda conn: conn.execute(
            f"DELETE FROM {table} WHERE user_id = $1", uid))  # noqa: S608
        return int(result.split()[-1])


def build_user_data_erasure(
    *,
    escalation_repo: EscalationRepository,
    clinical_tables: SafetyClinicalTablesEraser,
    purge_in_memory: StoreDeleter,
) -> UserDataErasure:
    """The erasure of everything that safety holds about a user, one store per part.

    ``purge_in_memory`` comes first and the escalations come last: it stores the crisis records that are still open, and
    a record that is stored after the pseudonymization would keep the real id. It also ends the save of the risk state that
    runs, so that the row does not come back after its DELETE. ``SafetyService.purge_user``, the last step of the consumer,
    looks for what came later all the same.
    """
    erasure = UserDataErasure()
    erasure.register(STORE_IN_MEMORY_STATE, purge_in_memory)
    erasure.register(STORE_RISK_STATE, clinical_tables.delete_risk_state)
    erasure.register(STORE_SAFETY_ASSESSMENTS, clinical_tables.delete_assessments)
    erasure.register(STORE_SAFETY_PLANS, clinical_tables.delete_plans)
    erasure.register(STORE_SAFETY_EVENTS, clinical_tables.delete_events)
    erasure.register(STORE_CONTRAINDICATION_CHECKS, clinical_tables.delete_contraindication_checks)
    erasure.register(STORE_ESCALATIONS, escalation_repo.pseudonymize_user)
    return erasure
