"""
Solace-AI Orchestrator Service - Infrastructure Module.
Service clients, the event bridge and the thread registry. Conversation state is checkpointed by LangGraph.
"""
from .clients import (
    AgentCallTimeout,
    AgentCallUnavailable,
    AgentHttpClient,
    AgentTransportSettings,
    BaseServiceClient,
    CircuitBreaker,
    CircuitState,
    ClientConfig,
    MemoryServiceClient,
    ServiceClientFactory,
    ServiceResponse,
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
    "AgentCallTimeout",
    "AgentCallUnavailable",
    "AgentHttpClient",
    "AgentTransportSettings",
    "BaseServiceClient",
    "CircuitBreaker",
    "CircuitState",
    "ClientConfig",
    "MemoryServiceClient",
    "ServiceClientFactory",
    "ServiceResponse",
    # Thread ownership
    "InMemoryThreadRegistry",
    "PostgresThreadRegistry",
    "ThreadBinding",
    "ThreadNotOwned",
    "ThreadRegistry",
    "create_thread_registry",
    "validate_thread_id",
]
