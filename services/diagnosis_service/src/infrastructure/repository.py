"""
Solace-AI Diagnosis Service - Repository Layer.
Provides persistence abstraction for diagnosis entities.
"""
from __future__ import annotations
import os
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID
import structlog

from ..domain.entities import (
    DiagnosisSessionEntity, SymptomEntity, DiagnosisRecordEntity,
)

if TYPE_CHECKING:
    from solace_events.schemas import BaseEvent
    from solace_security.phi_codec import PHICodec

logger = structlog.get_logger(__name__)


class DiagnosisRepositoryPort(ABC):
    """Abstract port for diagnosis persistence."""

    @abstractmethod
    async def save_session(self, session: DiagnosisSessionEntity) -> None:
        """Save a diagnosis session."""

    @abstractmethod
    async def get_session(self, session_id: UUID) -> DiagnosisSessionEntity | None:
        """Get a session by ID."""

    @abstractmethod
    async def get_session_end(self, session_id: UUID) -> datetime | None:
        """When the stored session ended. None if there is no such row, or if it has not ended."""

    @abstractmethod
    async def get_active_session(self, user_id: UUID) -> DiagnosisSessionEntity | None:
        """Get active session for user."""

    @abstractmethod
    async def list_user_sessions(self, user_id: UUID, limit: int = 10) -> list[DiagnosisSessionEntity]:
        """List sessions for a user."""

    @abstractmethod
    async def delete_session(self, session_id: UUID) -> bool:
        """Delete a session."""

    @abstractmethod
    async def save_record(self, record: DiagnosisRecordEntity) -> None:
        """Save a diagnosis record."""

    @abstractmethod
    async def save_completed_session(
        self, session: DiagnosisSessionEntity, record: DiagnosisRecordEntity | None, *,
        event: BaseEvent | None = None, publish: Callable[..., Awaitable[UUID]] | None = None,
        is_erased: Callable[[UUID], Awaitable[bool]] | None = None,
    ) -> None:
        """Save an ended session with its record, and publish the event, in one transaction. An error saves nothing.

        ``record`` is None for a session without a diagnosis. Raises ``SessionEndSuperseded`` if the stored row has a
        later ``ended_at``, and ``SessionErased`` if ``is_erased`` says so of the user. No ``delete_user_data`` of the
        user runs between that question and the commit, so it finds what was saved, or the question comes after it."""

    @abstractmethod
    async def get_record(self, record_id: UUID) -> DiagnosisRecordEntity | None:
        """Get a diagnosis record by ID."""

    @abstractmethod
    async def list_user_records(self, user_id: UUID, limit: int = 10) -> list[DiagnosisRecordEntity]:
        """List diagnosis records for a user."""

    @abstractmethod
    async def delete_user_data(self, user_id: UUID) -> int:
        """Delete all data for a user (GDPR)."""

    @abstractmethod
    async def get_symptom_history(self, user_id: UUID, symptom_name: str) -> list[SymptomEntity]:
        """Get history of a specific symptom for user."""

    @abstractmethod
    async def get_statistics(self) -> dict[str, Any]:
        """Get repository statistics."""


class RepositoryFactory:
    """Factory for creating repository instances."""

    _instance: DiagnosisRepositoryPort | None = None
    _codec: PHICodec | None = None
    _schema: str = "public"

    @classmethod
    def configure(cls, codec: PHICodec | None = None, schema: str = "public") -> None:
        """Configure the factory for creating repositories. The codec encrypts the PHI columns."""
        cls._codec = codec
        cls._schema = schema
        cls._instance = None  # Reset to pick up new config

    @classmethod
    def create_postgres(cls, codec: PHICodec, schema: str = "public") -> DiagnosisRepositoryPort:
        """Create PostgreSQL repository."""
        from .postgres_repository import PostgresDiagnosisRepository
        return PostgresDiagnosisRepository(codec=codec, schema=schema)

    @classmethod
    def get_default(cls) -> DiagnosisRepositoryPort:
        """Get default repository instance (singleton).

        Requires PostgreSQL configuration and the PHI codec. In-memory repositories are only
        available through test fixtures.
        Uses ConnectionPoolManager for pool management.
        """
        if cls._instance is None:
            env = os.getenv("ENVIRONMENT", "development")
            if env == "test":
                raise RuntimeError(
                    "For tests, use InMemoryDiagnosisRepository from tests/fixtures.py"
                )
            if cls._codec is None:
                raise RuntimeError("the diagnosis repository requires the PHI codec: call configure(codec=...) first")
            cls._instance = cls.create_postgres(cls._codec, schema=cls._schema)
            logger.info("diagnosis_repository_created", type="postgres")
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance."""
        cls._instance = None
        cls._codec = None
        cls._schema = "public"
