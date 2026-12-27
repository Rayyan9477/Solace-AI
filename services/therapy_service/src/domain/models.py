"""
Solace-AI Therapy Service - Domain Models.
Data classes for therapy operations and results.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from ..schemas import (
    SessionPhase, TherapyModality, RiskLevel, SeverityLevel,
    TechniqueDTO, HomeworkDTO, TreatmentPlanDTO, SessionSummaryDTO,
)


@dataclass
class SessionState:
    """Active therapy session state."""
    session_id: UUID = field(default_factory=uuid4)
    user_id: UUID = field(default_factory=uuid4)
    treatment_plan_id: UUID = field(default_factory=uuid4)
    session_number: int = 1
    current_phase: SessionPhase = SessionPhase.PRE_SESSION
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    mood_rating: int | None = None
    agenda_items: list[str] = field(default_factory=list)
    topics_covered: list[str] = field(default_factory=list)
    skills_practiced: list[str] = field(default_factory=list)
    insights_gained: list[str] = field(default_factory=list)
    techniques_used: list[TechniqueDTO] = field(default_factory=list)
    homework_assigned: list[HomeworkDTO] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    phase_history: list[dict[str, Any]] = field(default_factory=list)
    current_risk: RiskLevel = RiskLevel.NONE
    safety_flags: list[str] = field(default_factory=list)
    # The crisis watch after a HIGH or CRITICAL turn (D-06): it ends when its turns are used up AND its time has passed.
    # ``crisis_watch_until`` stays after the end: it tells an old copy of the session that this watch is over.
    crisis_watch_turns_left: int = 0
    crisis_watch_until: datetime | None = None
    # The time of the safety check-in: the same after a turn at ELEVATED or above. Without an LLM the reply is that
    # check-in until its end. A session at risk without ``checkin_until`` counts as inside.
    checkin_turns_left: int = 0
    checkin_until: datetime | None = None
    # A risk was seen in this session itself, and not only in another one of the person. It then changes the therapy until
    # the session ends, and in every other session until the time of the check-in is over (WS-15.F5).
    risk_seen_here: bool = False
    # Under which id the memory service has the turns of this chat, as the last message said.
    chat_session_id: UUID | None = None
    # Of a person, not of a session: in which of their chats the orchestrator saw a risk that therapy got no message of,
    # and when (WS-15.F6). A session that was there in such a chat is the one in which the risk was seen.
    risk_chats: dict[UUID, datetime] = field(default_factory=dict)
    engagement_score: float = 0.0
    session_rating: float | None = None
    # REV-16 durability: optimistic-concurrency version (bumped on each durable
    # save) + last-write timestamp, used by the Redis write-through CAS to detect
    # and merge concurrent updates to the load-bearing safety fields.
    version: int = 0
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class SessionStartResult:
    """Result from session start."""
    session_id: UUID = field(default_factory=uuid4)
    treatment_plan_id: UUID | None = None  # the plan the session is bound to, not always the requested one
    session_number: int = 1
    initial_message: str = ""
    suggested_agenda: list[str] = field(default_factory=list)
    loaded_context: bool = False
    success: bool = True
    error: str | None = None
    error_code: str | None = None

    @classmethod
    def failure(cls, error: str, error_code: str = "SESSION_START_ERROR") -> SessionStartResult:
        """Create a failure result."""
        return cls(success=False, error=error, error_code=error_code)


@dataclass
class TherapyMessageResult:
    """Result from therapy message processing."""
    response_text: str = ""
    current_phase: SessionPhase = SessionPhase.WORKING
    technique_applied: TechniqueDTO | None = None
    homework_assigned: list[HomeworkDTO] = field(default_factory=list)
    safety_alerts: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    processing_time_ms: int = 0
    # This message's own screen: its level and category codes (solace_clinical.CATEGORIES).
    risk_level: RiskLevel = RiskLevel.NONE
    risk_categories: list[str] = field(default_factory=list)
    # The turn falls into the crisis watch (D-06), or nobody can say that it does not: a failure shows the resources too.
    crisis_watch: bool = False
    # Reason codes of what this reply had to do without.
    degraded: list[str] = field(default_factory=list)
    success: bool = True
    error: str | None = None
    error_code: str | None = None

    @classmethod
    def failure(
        cls,
        error: str,
        error_code: str = "MESSAGE_PROCESSING_ERROR",
        *,
        risk_level: RiskLevel = RiskLevel.NONE,
        risk_categories: list[str] | None = None,
    ) -> TherapyMessageResult:
        """Create a failure result. It still carries the risk that the message was screened at."""
        return cls(success=False, error=error, error_code=error_code,
                   risk_level=risk_level, risk_categories=risk_categories or [])


@dataclass
class SessionEndResult:
    """Result from session end."""
    summary: SessionSummaryDTO | None = None
    duration_minutes: int = 0
    session_number: int = 0
    recommendations: list[str] = field(default_factory=list)
    success: bool = True
    error: str | None = None
    error_code: str | None = None

    @classmethod
    def failure(cls, error: str, error_code: str = "SESSION_END_ERROR") -> SessionEndResult:
        """Create a failure result."""
        return cls(success=False, error=error, error_code=error_code)


@dataclass
class TechniqueSelectionResult:
    """Result from technique selection."""
    selected_technique: TechniqueDTO | None = None
    alternatives: list[TechniqueDTO] = field(default_factory=list)
    reasoning: str = ""
    contraindications_checked: bool = False


@dataclass
class PhaseTransitionResult:
    """Result from phase transition."""
    from_phase: SessionPhase
    to_phase: SessionPhase
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    trigger: str = ""
    criteria_met: list[str] = field(default_factory=list)
    allowed: bool = True
