"""Safety service composition: the escalation store, the risk states and the crisis detector (WS-12.1, MVP-088).

``build_escalation_repository`` decides where crisis escalation records live. Whenever the
runtime has a Postgres pool they go to ``PostgresEscalationRepository``. Without a pool, a strict
environment (staging or production) refuses to start: an escalation held in process memory is
lost on a restart, and an escalated crisis must stay visible to a human. Development and test
fall back to ``InMemoryEscalationRepository`` with one WARNING.

``build_risk_state_repository`` stores the crisis watch of a user whenever there is a pool (MVP-175).

``build_crisis_detector`` loads the crisis lexicon, so a broken lexicon stops the start-up instead of
failing on a crisis message, and takes every threshold from ``CrisisDetectorSettings`` (MVP-083).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

from solace_clinical.lexicon import load_lexicon
from solace_infrastructure.runtime import StartupDependencyError, is_strict_environment

from .crisis_detector import CrisisDetector, CrisisDetectorSettings
from .escalation import (
    EscalationRepository,
    InMemoryEscalationRepository,
    PostgresEscalationRepository,
)

if TYPE_CHECKING:  # pragma: no cover - static typing only
    import asyncpg

    from .risk_state import RiskStateRepository

logger = structlog.get_logger(__name__)

# The dependency a strict start-up is missing when there is no pool (StartupDependencyError.component).
ESCALATION_STORE_DEPENDENCY = "postgres"


def build_escalation_repository(
    pg_pool: asyncpg.Pool | None, *, environment: str
) -> EscalationRepository:
    """The escalation store for this process.

    Args:
        pg_pool: The runtime's Postgres pool (``ServiceRuntime.pg_pool``), or None when the
            runtime started without one (only possible outside strict environments).
        environment: The service's resolved environment.

    Returns:
        ``PostgresEscalationRepository`` on ``pg_pool`` whenever a pool exists, otherwise
        ``InMemoryEscalationRepository()`` (development and test only).

    Raises:
        StartupDependencyError: no pool in a strict environment, that is when ``environment``
            or the bare ``ENVIRONMENT`` is staging or production.
    """
    # The runtime's strictness rule: the service's environment OR the bare ENVIRONMENT
    # (WS121F1-CLO-1), so a blank service environment under a strict deploy stays strict.
    strict = is_strict_environment(environment or "") or is_strict_environment()
    if pg_pool is not None:
        logger.info("escalation_repository_postgres")
        return PostgresEscalationRepository(pg_pool, strict=strict)
    if strict:
        raise StartupDependencyError(
            ESCALATION_STORE_DEPENDENCY,
            "escalation records require Postgres in strict environments",
        )
    logger.warning("escalation_repository_in_memory", environment=environment)
    return InMemoryEscalationRepository()


def build_risk_state_repository(pg_pool: asyncpg.Pool | None) -> RiskStateRepository | None:
    """The store of the risk states, or None without a pool (development and test): then they are only in memory.

    It takes its connections from ``ConnectionPoolManager``, which sets the user for the row level security.
    """
    if pg_pool is None:
        return None
    # Here, because the infrastructure imports the domain.
    from ..infrastructure.risk_state_repository import PostgresRiskStateRepository

    return PostgresRiskStateRepository()


def build_crisis_detector(
    *, llm_assessor: Any | None = None, settings: CrisisDetectorSettings | None = None
) -> CrisisDetector:
    """The crisis detector on the shared lexicon (WS-12.6).

    Args:
        llm_assessor: The LLM signal; None means the lexicon decides without it.
        settings: Thresholds and crisis watch; ``CrisisDetectorSettings()`` (``CRISIS_*``) when None.

    Raises:
        LexiconError: the crisis lexicon file cannot be used.
        ValidationError: a ``CRISIS_*`` setting is out of range or the thresholds are not ordered.
    """
    load_lexicon()
    return CrisisDetector(settings, llm_assessor=llm_assessor)


__all__ = [
    "ESCALATION_STORE_DEPENDENCY",
    "build_crisis_detector",
    "build_escalation_repository",
    "build_risk_state_repository",
]
