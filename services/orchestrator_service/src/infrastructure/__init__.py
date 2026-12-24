"""
Solace-AI Orchestrator Service - Infrastructure Module.
Service clients, the event bridge and the thread registry. Conversation state is checkpointed by LangGraph.
"""
from .clients import (
    BaseServiceClient,
    CircuitBreaker,
    CircuitState,
    ClientConfig,
    DiagnosisServiceClient,
    MemoryServiceClient,
    PersonalityServiceClient,
    ServiceClientFactory,
    ServiceResponse,
    TreatmentServiceClient,
)
from .thread_registry import (
    InMemoryThreadRegistry,
    PostgresThreadRegistry,
    ThreadBinding,
    ThreadNotOwned,
    ThreadRegistry,
    create_thread_registry,
    validate_thread_id,
)

__all__ = [
    # Clients
    "BaseServiceClient",
    "CircuitBreaker",
    "CircuitState",
    "ClientConfig",
    "DiagnosisServiceClient",
    "MemoryServiceClient",
    "PersonalityServiceClient",
    "ServiceClientFactory",
    "ServiceResponse",
    "TreatmentServiceClient",
    # Thread ownership
    "InMemoryThreadRegistry",
    "PostgresThreadRegistry",
    "ThreadBinding",
    "ThreadNotOwned",
    "ThreadRegistry",
    "create_thread_registry",
    "validate_thread_id",
]
