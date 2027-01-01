"""
Solace-AI Safety Service - Infrastructure Layer.
Repository implementations and telemetry.
"""
from .repository import (
    RepositoryError,
    EntityNotFoundError,
    DuplicateEntityError,
    SafetyAssessmentRepository,
    SafetyPlanRepository,
    SafetyIncidentRepository,
    UserRiskProfileRepository,
    SafetyRepositoryFactory,
    get_repository_factory,
    reset_repositories,
)

from .risk_state_repository import PostgresRiskStateRepository

from .telemetry import (
    TelemetryConfig,
    Telemetry,
    get_telemetry,
    traced,
    # Backward compatibility alias
    SafetyServiceTelemetry,
)

__all__ = [
    # Repository
    "RepositoryError",
    "EntityNotFoundError",
    "DuplicateEntityError",
    "SafetyAssessmentRepository",
    "SafetyPlanRepository",
    "SafetyIncidentRepository",
    "UserRiskProfileRepository",
    "SafetyRepositoryFactory",
    "get_repository_factory",
    "reset_repositories",
    "PostgresRiskStateRepository",
    # Telemetry
    "TelemetryConfig",
    "Telemetry",
    "SafetyServiceTelemetry",
    "get_telemetry",
    "traced",
]
