"""
Solace-AI Therapy Service - API Request/Response Schemas.
Pydantic models for therapy session and intervention operations.
"""
from __future__ import annotations
from datetime import datetime
from decimal import Decimal
from enum import Enum
import json
from typing import Any
from uuid import UUID
from pydantic import AwareDatetime, BaseModel, Field, field_validator
from solace_clinical import CATEGORIES


class SessionPhase(str, Enum):
    """Therapy session phases."""
    PRE_SESSION = "pre_session"
    OPENING = "opening"
    WORKING = "working"
    CLOSING = "closing"
    POST_SESSION = "post_session"
    CRISIS = "crisis"


class TreatmentPhase(str, Enum):
    """Treatment plan phases."""
    FOUNDATION = "foundation"
    ACTIVE_TREATMENT = "active_treatment"
    CONSOLIDATION = "consolidation"
    MAINTENANCE = "maintenance"


class SteppedCareLevel(int, Enum):
    """Stepped care intensity levels (PHQ-9 based)."""
    WELLNESS = 0  # PHQ-9: 0-4
    LOW_INTENSITY = 1  # PHQ-9: 5-9
    MEDIUM_INTENSITY = 2  # PHQ-9: 10-14
    HIGH_INTENSITY = 3  # PHQ-9: 15-19
    INTENSIVE_REFERRAL = 4  # PHQ-9: 20+


class TherapyModality(str, Enum):
    """Evidence-based therapy modalities."""
    CBT = "cbt"
    DBT = "dbt"
    ACT = "act"
    MI = "mi"
    MINDFULNESS = "mindfulness"
    SFBT = "sfbt"
    PSYCHOEDUCATION = "psychoeducation"


class TechniqueCategory(str, Enum):
    """Categories of therapeutic techniques."""
    COGNITIVE_RESTRUCTURING = "cognitive_restructuring"
    BEHAVIORAL_ACTIVATION = "behavioral_activation"
    EXPOSURE = "exposure"
    MINDFULNESS_SKILL = "mindfulness_skill"
    DISTRESS_TOLERANCE = "distress_tolerance"
    EMOTION_REGULATION = "emotion_regulation"
    INTERPERSONAL = "interpersonal"
    VALUES_WORK = "values_work"
    RELAXATION = "relaxation"
    PROBLEM_SOLVING = "problem_solving"
    THOUGHT_RECORDS = "thought_records"
    DEFUSION = "defusion"
    ACCEPTANCE = "acceptance"


from solace_common.enums import SeverityLevel  # noqa: E402


class ResponseStatus(str, Enum):
    """Treatment response status."""
    NOT_STARTED = "not_started"
    RESPONDING = "responding"
    PARTIAL_RESPONSE = "partial_response"
    NON_RESPONSE = "non_response"
    DETERIORATING = "deteriorating"
    REMISSION = "remission"


class HomeworkStatus(str, Enum):
    """Homework completion status."""
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    NOT_COMPLETED = "not_completed"
    SKIPPED = "skipped"


class GoalStatus(str, Enum):
    """Goal tracking status."""
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    ACHIEVED = "achieved"
    MODIFIED = "modified"
    ABANDONED = "abandoned"


class OutcomeInstrument(str, Enum):
    """Validated outcome measurement instruments."""
    PHQ9 = "phq9"
    GAD7 = "gad7"
    PCL5 = "pcl5"
    ORS = "ors"
    SRS = "srs"
    CORE10 = "core10"
    DASS21 = "dass21"


class DifficultyLevel(str, Enum):
    """Technique difficulty levels."""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class DeliveryMode(str, Enum):
    """How techniques are delivered."""
    GUIDED = "guided"
    SELF_GUIDED = "self_guided"
    EXERCISE = "exercise"
    PSYCHOEDUCATION = "psychoeducation"
    PRACTICE = "practice"


from solace_common.enums import CrisisLevel as RiskLevel  # noqa: E402


class TechniqueDTO(BaseModel):
    """Therapeutic technique data transfer object."""
    technique_id: UUID
    name: str
    modality: TherapyModality
    category: str
    description: str
    duration_minutes: int = 10
    requires_homework: bool = False
    contraindications: list[str] = Field(default_factory=list)


class HomeworkDTO(BaseModel):
    """Homework assignment data transfer object."""
    homework_id: UUID
    title: str
    description: str
    technique_id: UUID
    due_date: datetime | None = None
    completed: bool = False
    completion_date: datetime | None = None
    notes: str | None = None


class TreatmentPlanDTO(BaseModel):
    """Treatment plan data transfer object."""
    plan_id: UUID
    user_id: UUID
    primary_diagnosis: str
    severity: SeverityLevel | None = Field(default=None, description="As the caller stated it; null when nobody did")
    stepped_care_level: int = Field(
        default=2, description="SteppedCareLevel, from the PHQ-9 score and the stated severity; 2 when neither is known")
    referral_required: bool = Field(default=False, description="Level 4: a human clinician should lead the care (D-05)")
    primary_modality: TherapyModality
    adjunct_modalities: list[TherapyModality] = Field(default_factory=list)
    current_phase: int = 1
    sessions_completed: int = 0
    skills_acquired: list[str] = Field(default_factory=list)


class SessionStateDTO(BaseModel):
    """Current session state data transfer object."""
    session_id: UUID
    user_id: UUID
    treatment_plan_id: UUID
    session_number: int
    current_phase: SessionPhase
    mood_rating: int | None = None
    agenda_items: list[str] = Field(default_factory=list)
    topics_covered: list[str] = Field(default_factory=list)
    skills_practiced: list[str] = Field(default_factory=list)
    current_risk: RiskLevel = RiskLevel.NONE
    engagement_score: float = 0.0


# Bounds of what a caller may send (MVP-323).
MAX_MESSAGE_LENGTH = 10_000
MAX_HISTORY_ENTRIES = 50
MAX_CONTEXT_BYTES = 8192


class SessionStartRequest(BaseModel):
    """Request to start a therapy session."""
    user_id: UUID
    treatment_plan_id: UUID
    context: dict[str, Any] = Field(default_factory=dict)

    @field_validator("context")
    @classmethod
    def _bounded_context(cls, context: dict[str, Any]) -> dict[str, Any]:
        if len(json.dumps(context).encode()) > MAX_CONTEXT_BYTES:
            raise ValueError(f"the context must not exceed {MAX_CONTEXT_BYTES} bytes as JSON")
        return context


class SessionStartResponse(BaseModel):
    """Response from starting a therapy session."""
    session_id: UUID
    user_id: UUID
    treatment_plan_id: UUID
    session_number: int
    current_phase: SessionPhase
    initial_message: str
    suggested_agenda: list[str] = Field(default_factory=list)


class CrisisWatchReport(BaseModel):
    """The running crisis watch (D-06) of the chat, as its caller keeps it: it can stand for a crisis that the caller
    answered itself, so that therapy never saw the message (WS-15.F5)."""
    level: RiskLevel
    started_at: AwareDatetime
    until: AwareDatetime
    turns_left: int = Field(ge=0, description="The turns of the watch after this message")


class RiskReport(BaseModel):
    """A risk that the orchestrator saw in a message that therapy did not get (WS-15.F6): codes and a time, and never what
    the user wrote."""
    user_id: UUID
    chat_session_id: UUID = Field(description="The id under which the memory service has the turns of the chat")
    level: RiskLevel
    flags: list[str] = Field(
        default_factory=list, max_length=64, description="Category codes (solace_clinical.CATEGORIES); any other is left out")
    message_at: AwareDatetime = Field(description="When the message came, not when it is reported")

    @field_validator("flags")
    @classmethod
    def _only_codes(cls, flags: list[str]) -> list[str]:
        return [flag for flag in dict.fromkeys(flags) if flag in CATEGORIES]


class RiskReportResponse(BaseModel):
    """The risk is in the record of the person."""
    recorded: bool = True


class MessageRequest(BaseModel):
    """Request to process user message in therapy session."""
    session_id: UUID
    user_id: UUID
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    conversation_history: list[dict[str, str]] = Field(default_factory=list, max_length=MAX_HISTORY_ENTRIES)
    locale: str | None = Field(
        default=None, max_length=35,
        description="The user's locale: the relayed token claim from a service, a wish from a direct caller (D-29)",
    )
    risk_level: RiskLevel | None = Field(
        default=None, description="What the safety service found in this message. Therapy goes by the higher of it and its "
                                  "own screen (WS-15.F5)")
    chat_session_id: UUID | None = Field(
        default=None, description="The id under which the memory service has the turns of this chat (WS-15.F5)")
    crisis_watch: CrisisWatchReport | None = Field(
        default=None, description="The crisis watch of this chat while it runs. None: none runs, or the caller does not say")
    crisis_watch_unknown: bool = Field(
        default=False, description="The caller could not read whether a crisis watch of this chat runs. This one message is "
                                   "answered as in a watch after a message at HIGH, the choice of the technique included, "
                                   "and nothing of that goes into a record (WS-15.F5)")

    @field_validator("conversation_history")
    @classmethod
    def _only_the_two_speakers(cls, history: list[dict[str, str]]) -> list[dict[str, str]]:
        """Refuse every other role: the model obeys a system message, and only our own code may write one."""
        if any(entry.get("role", "user") not in ("user", "assistant") for entry in history):
            raise ValueError("a history entry must have the role user or assistant")
        # A long earlier reply is cut, not refused: it would fail every later turn of its thread. Other keys go.
        return [{key: value[:MAX_MESSAGE_LENGTH] for key, value in entry.items() if key in ("role", "content")}
                for entry in history]


class TherapyResponse(BaseModel):
    """Response from therapy message processing."""
    session_id: UUID
    user_id: UUID
    response_text: str
    current_phase: SessionPhase
    technique_applied: TechniqueDTO | None = None
    homework_assigned: list[HomeworkDTO] = Field(default_factory=list)
    safety_alerts: list[str] = Field(
        default_factory=list,
        description="Category codes (solace_clinical.CATEGORIES) of a HIGH or CRITICAL message, never its text",
    )
    next_steps: list[str] = Field(default_factory=list)
    processing_time_ms: int = 0
    risk_level: RiskLevel = Field(
        default=RiskLevel.NONE,
        description="Level at which this message was screened; LOW counts as ELEVATED during the crisis watch (D-06)",
    )
    risk_categories: list[str] = Field(
        default_factory=list, description="Category codes of this message, at every level"
    )
    degraded: list[str] = Field(
        default_factory=list,
        description="Reason codes of what this reply did without, such as crisis_event_publish_failed",
    )


class SessionEndRequest(BaseModel):
    """Request to end a therapy session."""
    session_id: UUID
    user_id: UUID
    generate_summary: bool = True


class SessionSummaryDTO(BaseModel):
    """Session summary data transfer object."""
    session_id: UUID
    user_id: UUID
    session_number: int
    duration_minutes: int
    techniques_used: list[TechniqueDTO] = Field(default_factory=list)
    skills_practiced: list[str] = Field(default_factory=list)
    insights_gained: list[str] = Field(default_factory=list)
    homework_assigned: list[HomeworkDTO] = Field(default_factory=list)
    session_rating: float | None = None
    summary_text: str = ""
    next_session_focus: str = ""


class OutcomeScoreDTO(BaseModel):
    """Outcome measurement score."""
    score_id: UUID
    user_id: UUID
    session_id: UUID | None = None
    instrument: OutcomeInstrument
    total_score: int
    subscale_scores: dict[str, int] = Field(default_factory=dict)
    severity_category: SeverityLevel
    clinically_significant: bool = False
    reliable_change: bool = False
    recorded_at: datetime


class TreatmentGoalDTO(BaseModel):
    """Treatment goal data transfer object."""
    goal_id: UUID
    user_id: UUID
    treatment_plan_id: UUID
    description: str
    goal_type: str = "primary"
    target_outcome: str | None = None
    status: GoalStatus = GoalStatus.NOT_STARTED
    progress_percentage: int = Field(default=0, ge=0, le=100)
    target_date: datetime | None = None
    created_at: datetime
    achieved_at: datetime | None = None


class InterventionDTO(BaseModel):
    """Intervention delivery data transfer object."""
    intervention_id: UUID
    session_id: UUID
    technique: TechniqueDTO
    phase: SessionPhase
    start_time: datetime
    end_time: datetime | None = None
    messages_exchanged: int = 0
    completed: bool = False
    user_engagement_score: Decimal = Field(default=Decimal("0.5"), ge=0, le=1)
    skills_practiced: list[str] = Field(default_factory=list)
    insights_gained: list[str] = Field(default_factory=list)


class ProgressReportDTO(BaseModel):
    """Progress report data transfer object."""
    report_id: UUID
    user_id: UUID
    treatment_plan_id: UUID
    report_period_start: datetime
    report_period_end: datetime
    sessions_attended: int
    homework_completion_rate: Decimal = Field(default=Decimal("0"), ge=0, le=1)
    outcome_trend: str
    outcome_scores: list[OutcomeScoreDTO] = Field(default_factory=list)
    skills_acquired: list[str] = Field(default_factory=list)
    goals_achieved: list[str] = Field(default_factory=list)
    response_status: ResponseStatus
    recommendations: list[str] = Field(default_factory=list)
    generated_at: datetime


class MilestoneDTO(BaseModel):
    """Treatment milestone data transfer object."""
    milestone_id: UUID
    treatment_plan_id: UUID
    name: str
    description: str
    target_session: int | None = None
    target_week: int | None = None
    achieved: bool = False
    achieved_at: datetime | None = None
    evidence: list[str] = Field(default_factory=list)
