"""
Unit tests for Solace-AI Escalation Manager.
Tests how an escalation decision is recorded. Its transaction with the events: test_mvp_085_087_177_179_181_*.
"""
from __future__ import annotations

from uuid import uuid4

import pytest

from services.safety_service.src.domain.escalation import (
    EscalationManager,
    EscalationPriority,
    EscalationResult,
    EscalationSettings,
    InMemoryEscalationRepository,
)
from solace_clinical import crisis_resources


class TestEscalationPriority:
    """Tests for EscalationPriority enum."""

    def test_from_crisis_level_critical(self) -> None:
        """Test CRITICAL crisis maps to CRITICAL priority."""
        assert EscalationPriority.from_crisis_level("CRITICAL") == EscalationPriority.CRITICAL

    def test_from_crisis_level_high(self) -> None:
        """Test HIGH crisis maps to HIGH priority."""
        assert EscalationPriority.from_crisis_level("HIGH") == EscalationPriority.HIGH

    def test_from_crisis_level_elevated(self) -> None:
        """Test ELEVATED crisis maps to MEDIUM priority."""
        assert EscalationPriority.from_crisis_level("ELEVATED") == EscalationPriority.MEDIUM

    def test_from_crisis_level_low(self) -> None:
        """Test LOW crisis maps to LOW priority."""
        assert EscalationPriority.from_crisis_level("LOW") == EscalationPriority.LOW

    def test_from_crisis_level_none(self) -> None:
        """Test NONE crisis maps to LOW priority."""
        assert EscalationPriority.from_crisis_level("NONE") == EscalationPriority.LOW


class TestEscalationManager:
    """Tests for main EscalationManager class."""

    @pytest.fixture
    def manager(self) -> EscalationManager:
        """Create escalation manager."""
        return EscalationManager(EscalationSettings())

    @pytest.mark.asyncio
    async def test_escalate_critical(self, manager: EscalationManager) -> None:
        """Test escalating CRITICAL crisis."""
        user_id = uuid4()
        result = await manager.escalate(
            user_id=user_id,
            session_id=uuid4(),
            crisis_level="CRITICAL",
            reason="Suicidal ideation detected",
        )
        assert result.priority == "CRITICAL"
        # Safety contacts nobody and says so (D-28, MVP-085).
        assert result.assigned_clinician_id is None
        assert result.notification_sent is False
        assert result.status == "PENDING"
        assert result.estimated_response_minutes == 5

    @pytest.mark.asyncio
    async def test_escalate_high(self, manager: EscalationManager) -> None:
        """Test escalating HIGH crisis."""
        result = await manager.escalate(
            user_id=uuid4(),
            session_id=None,
            crisis_level="HIGH",
            reason="Self-harm indicators",
        )
        assert result.priority == "HIGH"
        assert result.estimated_response_minutes == 15

    @pytest.mark.asyncio
    async def test_escalate_with_priority_override(self, manager: EscalationManager) -> None:
        """Test escalation with priority override."""
        result = await manager.escalate(
            user_id=uuid4(),
            session_id=None,
            crisis_level="LOW",
            reason="Test reason",
            priority_override="CRITICAL",
        )
        assert result.priority == "CRITICAL"

    def test_get_crisis_resources(self, manager: EscalationManager) -> None:
        """Test getting crisis resources."""
        resources = manager.get_crisis_resources("CRITICAL")
        assert len(resources) > 0
        assert any("988" in r["contact"] for r in resources)
        assert resources == crisis_resources()

    @pytest.mark.asyncio
    async def test_get_active_escalations(self, manager: EscalationManager) -> None:
        """Test getting active escalations."""
        user_id = uuid4()
        await manager.escalate(user_id=user_id, session_id=None, crisis_level="HIGH", reason="Test")
        active = await manager.get_active_escalations(user_id)
        assert len(active) >= 1

    def test_get_statistics(self, manager: EscalationManager) -> None:
        """Test getting escalation statistics."""
        stats = manager.get_statistics()
        assert "total_active" in stats
        assert "by_priority" in stats
        assert "by_status" in stats
        manager.count_recorded(EscalationPriority.CRITICAL)
        stats = manager.get_statistics()
        assert (stats["total_active"], stats["by_priority"]["CRITICAL"], stats["by_status"]["PENDING"]) == (1, 1, 1)

    @pytest.mark.asyncio
    async def test_an_unknown_level_or_priority_is_refused_and_not_stored(self, manager: EscalationManager) -> None:
        with pytest.raises(ValueError):
            await manager.escalate(uuid4(), None, "SOMETHING", "reason")
        with pytest.raises(ValueError):
            await manager.escalate(uuid4(), None, "HIGH", "reason", priority_override="SOMETHING")
        assert await manager.get_active_escalations() == []

    @pytest.mark.asyncio
    async def test_an_alias_of_a_level_is_stored_as_the_level(self, manager: EscalationManager) -> None:
        await manager.escalate(uuid4(), None, "severe", "reason")
        [record] = await manager.get_active_escalations()
        assert (record.crisis_level, record.reason) == ("CRITICAL", "manual:CRITICAL")


class TestEscalationSettings:
    """Tests for EscalationSettings."""

    def test_default_settings(self) -> None:
        """Test default settings values."""
        settings = EscalationSettings()
        assert settings.auto_escalate_critical is True
        assert settings.critical_response_sla_minutes == 5
        assert settings.high_response_sla_minutes == 15

    def test_custom_sla(self) -> None:
        """Test custom SLA settings."""
        settings = EscalationSettings(
            critical_response_sla_minutes=3,
            high_response_sla_minutes=10,
        )
        assert settings.critical_response_sla_minutes == 3
        assert settings.high_response_sla_minutes == 10


class TestEscalationResult:
    """Tests for EscalationResult model."""

    def test_create_result(self) -> None:
        """Test creating escalation result."""
        result = EscalationResult(
            status="IN_PROGRESS",
            priority="HIGH",
            notification_sent=True,
            actions_taken=["Action 1", "Action 2"],
        )
        assert result.status == "IN_PROGRESS"
        assert result.priority == "HIGH"
        assert len(result.actions_taken) == 2

    def test_default_values(self) -> None:
        """Test default values."""
        result = EscalationResult(priority="LOW")
        assert result.status == "PENDING"
        assert result.notification_sent is False
        assert result.resources_provided is False


class TestEscalationPersistence:
    """REV-05: what the caller is told is what is stored."""

    @pytest.mark.asyncio
    async def test_escalation_persists_what_the_result_says(self) -> None:
        repo = InMemoryEscalationRepository()
        result = await EscalationManager(repository=repo).escalate(
            user_id=uuid4(), session_id=uuid4(), crisis_level="CRITICAL", reason="test")
        record = await repo.get_escalation(result.escalation_id)
        assert record is not None
        assert (record.status.value, record.priority.value, record.actions_taken, record.assigned_clinician_id) == (
            result.status, result.priority, result.actions_taken, result.assigned_clinician_id)

    @pytest.mark.asyncio
    async def test_a_failed_save_reaches_the_caller(self) -> None:
        """It was only logged, and the caller got an id for an escalation that nobody can find."""
        class _Down(InMemoryEscalationRepository):
            async def _insert_or_get(self, record, conn):
                raise ConnectionError("db down")

        with pytest.raises(ConnectionError):
            await EscalationManager(repository=_Down()).escalate(uuid4(), None, "CRITICAL", "test")
