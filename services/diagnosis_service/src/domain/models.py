"""
Solace-AI Diagnosis Service - Domain Models.
Data classes for diagnosis operations and results.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from solace_common.enums import CrisisLevel
from ..schemas import (
    DiagnosisPhase, SymptomDTO, HypothesisDTO, DifferentialDTO, ReasoningStepResultDTO,
)

# The phases of a dialogue in their order. CRISIS is not one of them: a session enters and leaves it at any point.
DIALOGUE_PHASES = (DiagnosisPhase.RAPPORT, DiagnosisPhase.HISTORY, DiagnosisPhase.ASSESSMENT, DiagnosisPhase.DIAGNOSIS,
                   DiagnosisPhase.CLOSURE)


class DiagnosisSessionNotFound(LookupError):
    """There is no session with this id: it was never started, or it has ended, expired or been erased.

    ``degraded`` says what the refused turn had to do without: a crisis pages although the turn is refused."""

    def __init__(self, session_id: UUID, degraded: list[str] | None = None) -> None:
        super().__init__(f"diagnosis session not found: {session_id}")
        self.degraded = degraded or []


class DiagnosisSessionForbidden(PermissionError):
    """The session belongs to another user. ``degraded`` as in ``DiagnosisSessionNotFound``."""

    def __init__(self, session_id: UUID, degraded: list[str] | None = None) -> None:
        super().__init__(f"diagnosis session belongs to another user: {session_id}")
        self.degraded = degraded or []


class SessionEndSuperseded(RuntimeError):
    """A later end of the same session is stored already. Nothing was saved, or older data would replace it."""

    def __init__(self, session_id: UUID) -> None:
        super().__init__(f"a later end of the diagnosis session is stored: {session_id}")


class SessionErased(RuntimeError):
    """The user of the session has been erased. Nothing was saved, and nothing of the user may be, for ``refused_for``
    seconds more, if the store has said so."""

    def __init__(self, session_id: UUID, refused_for: float = 0) -> None:
        super().__init__(f"the user of the diagnosis session was erased: {session_id}")
        self.refused_for = refused_for


class DiagnosisHistoryUnavailable(RuntimeError):
    """The stored records of the user could not be read. What this process remembers is no answer either: half a history
    looks like a whole one."""

    def __init__(self) -> None:
        super().__init__("the diagnosis history cannot be read")


@dataclass
class SessionState:
    """Active diagnosis session state."""
    session_id: UUID = field(default_factory=uuid4)
    user_id: UUID = field(default_factory=uuid4)
    session_number: int = 1
    phase: DiagnosisPhase = DiagnosisPhase.RAPPORT
    symptoms: list[SymptomDTO] = field(default_factory=list)
    differential: DifferentialDTO | None = None
    # What the differential was generated from. If the symptoms are others by now (two turns at once), the next turn
    # generates again. None: not known, as in a session that an older version stored; it counts as other symptoms.
    differential_symptoms: list[SymptomDTO] | None = None
    # The highest confidence among the hypotheses that the differential withholds (MVP-130); None if it withholds none.
    withheld_confidence: Decimal | None = None
    # A clinician has to look at the session: something was withheld, or the primary hypothesis is of the LOW tier.
    requires_clinical_review: bool = False
    messages: list[dict[str, str]] = field(default_factory=list)
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    reasoning_history: list[ReasoningStepResultDTO] = field(default_factory=list)
    safety_flags: list[str] = field(default_factory=list)
    # The crisis watch (D-06). It runs while the phase is CRISIS and ends when no turn is left and the time (UTC) has
    # passed. ``crisis_watch_until`` stays after the end: it tells an old copy of the session that this watch is over.
    crisis_watch_turns_left: int = 0
    crisis_watch_until: datetime | None = None
    phase_before_crisis: DiagnosisPhase | None = None
    # The pace of the phases (MVP-048): the turns that have ended in this phase since it began, and whether the
    # differential meets its criteria and has not moved the session on yet. It does so once.
    turns_in_phase: int = 0
    finding_pending: bool = False
    # REV-16 durability: optimistic-concurrency version (bumped on each durable
    # save), used by the Redis write-through CAS to detect and merge concurrent
    # updates to the load-bearing safety_flags.
    version: int = 0
    # Which write this copy comes from: each one has its own random id. A version is not enough, as it is reached again
    # when Redis loses the key or comes back with an older copy of it.
    write_id: str = ""
    # Up to when this copy is known to have everything of the session: its last write, or a later read of the store. A
    # row of the session that ended after that has something that this copy lacks.
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc), compare=False)
    # ``messages`` and ``reasoning_history`` hold the newest turns only (``limit_history``). So many older entries are gone.
    messages_dropped: int = 0
    steps_dropped: int = 0
    # How many of all entries were in the store at the last write or read of this copy: the turns after them are not
    # stored yet. Never stored.
    messages_stored: int = field(default=0, compare=False)
    steps_stored: int = field(default=0, compare=False)
    # A digest of what the store had at the last write or read of this copy (``has_unstored``). Never stored.
    stored_digest: str = field(default="", compare=False)
    # This process has erased the session. A turn may still hold this copy, and it must not bring the stored session
    # back. (After an end the store itself refuses it.) Never stored.
    removed: bool = field(default=False, compare=False)

    @property
    def messages_total(self) -> int:
        """The messages of the whole session, with those that are no longer kept."""
        return self.messages_dropped + len(self.messages)

    @property
    def steps_total(self) -> int:
        """The reasoning steps of the whole session, with those that are no longer kept."""
        return self.steps_dropped + len(self.reasoning_history)

    def snapshot(self) -> SessionState:
        """A copy that no later turn changes. It is equal to the session until something in it changes. Only the lists
        and the messages (a turn may correct its reply) are changed in place; everything else is replaced."""
        return replace(self, symptoms=list(self.symptoms), messages=[dict(m) for m in self.messages],
                       reasoning_history=list(self.reasoning_history), safety_flags=list(self.safety_flags))


@dataclass
class AssessmentResult:
    """Result from diagnostic assessment."""
    assessment_id: UUID = field(default_factory=uuid4)
    phase: DiagnosisPhase = DiagnosisPhase.RAPPORT
    extracted_symptoms: list[SymptomDTO] = field(default_factory=list)
    differential: DifferentialDTO = field(default_factory=DifferentialDTO)
    reasoning_chain: list[ReasoningStepResultDTO] = field(default_factory=list)
    next_question: str | None = None
    response_text: str = ""
    confidence_score: Decimal = Decimal("0.5")
    safety_flags: list[str] = field(default_factory=list)
    processing_time_ms: int = 0
    risk_level: CrisisLevel = CrisisLevel.NONE
    risk_categories: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)  # what the turn had to do without; never a safety flag
    detection_layer: int = 1
    timing: dict[str, str] = field(default_factory=dict)  # what the message states, for the symptoms of the session
    named_again: list[SymptomDTO] = field(default_factory=list)  # known to client and session, and in the message
    # What this turn has generated its differential from. None: the differential is the one that the session had.
    differential_symptoms: list[SymptomDTO] | None = None
    # Of ``differential``: as in ``SessionState``.
    withheld_confidence: Decimal | None = None
    requires_clinical_review: bool = False
    # The turn has no extraction: ``extracted_symptoms`` is the client's list, which may come from another session.
    symptoms_from_client: bool = False


@dataclass
class ExtractionResult:
    """Result from symptom extraction."""
    extraction_id: UUID = field(default_factory=uuid4)
    extracted_symptoms: list[SymptomDTO] = field(default_factory=list)
    updated_symptoms: list[SymptomDTO] = field(default_factory=list)
    temporal_info: dict[str, str] = field(default_factory=dict)
    contextual_factors: list[str] = field(default_factory=list)
    risk_indicators: list[str] = field(default_factory=list)
    extraction_time_ms: int = 0
    risk_level: CrisisLevel = CrisisLevel.NONE
    risk_categories: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)


@dataclass
class DifferentialResult:
    """Result from differential generation."""
    differential_id: UUID = field(default_factory=uuid4)
    differential: DifferentialDTO = field(default_factory=DifferentialDTO)
    hitop_scores: dict[str, Decimal] = field(default_factory=dict)
    recommended_questions: list[str] = field(default_factory=list)
    generation_time_ms: int = 0


@dataclass
class SessionStartResult:
    """Result from session start."""
    session_id: UUID = field(default_factory=uuid4)
    session_number: int = 1
    initial_phase: DiagnosisPhase = DiagnosisPhase.RAPPORT
    greeting: str = ""
    loaded_context: bool = False


@dataclass
class SessionEndResult:
    """Result from session end."""
    duration_minutes: int = 0
    messages_exchanged: int = 0
    final_differential: DifferentialDTO | None = None
    summary: str | None = None
    recommendations: list[str] = field(default_factory=list)


@dataclass
class HistoryResult:
    """Result from history query."""
    sessions: list[dict[str, Any]] = field(default_factory=list)
    symptom_trends: dict[str, Any] = field(default_factory=dict)
    longitudinal_patterns: list[str] = field(default_factory=list)


@dataclass
class ChallengeResult:
    """Result from hypothesis challenge."""
    challenges: list[str] = field(default_factory=list)
    alternatives: list[HypothesisDTO] = field(default_factory=list)
    counter_questions: list[str] = field(default_factory=list)
    bias_flags: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)
