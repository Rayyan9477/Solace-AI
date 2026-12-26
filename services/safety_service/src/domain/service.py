"""
Solace-AI Safety Service - Main safety orchestration service.
Coordinates crisis detection, escalation, and safety monitoring across all layers.
"""
from __future__ import annotations

import asyncio
import copy
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from heapq import heappop, heappush
from itertools import count
from time import monotonic
from typing import Any
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from services.shared import ServiceBase
from solace_clinical import crisis_resources, format_escalation_reason, level_rank, screen_text
from solace_clinical.lexicon import load_lexicon
from solace_clinical.normalize import repaired_form
from solace_clinical.screen import (
    NEGATION_CUES,
    deleet,
    joined_screening_form,
    screening_form,
)
from solace_events.errors import EventPlaneNotStartedError, EventPublishError
from solace_events.publisher import compute_backoff_seconds
from solace_events.service_plane import record_publish_failure
from solace_infrastructure.runtime.metrics import CRISIS_DETECTED

from ..events import (
    SERVICE_NAME,
    CrisisDetectedEvent,
    EscalationTriggeredEvent,
    OutputFilteredEvent,
    SafetyCheckCompletedEvent,
    SafetyEvent,
    SafetyEventPublisher,
)
from .crisis_detector import (
    LAST_CRISIS_MONOTONIC,
    CrisisDetector,
    CrisisDetectorSettings,
    CrisisLevel,
    DetectionResult,
    RiskFactor,
)
from .escalation import (
    EscalationManager,
    EscalationNotRecordedError,
    EscalationPriority,
    EscalationRecord,
    EscalationResult,
    EscalationSettings,
)

logger = structlog.get_logger(__name__)

# How many statements of one text are screened for a crisis. Evidence after that is not read.
_MAX_SCREENED_STATEMENTS = 50

# How many messages of one assessment may wait for the model at the same time.
_MODEL_CALLS_AT_ONCE = 10

# The record of a crisis and its events (WS-12.9). /check has 2 s in all and the model may take 1.5 s of them, so /check
# gives the database this long. After that, or after a failure, the retry goes on without the caller.
_RECORD_TIMEOUT_SECONDS = 0.3
_RECORD_RETRY_TIMEOUT_SECONDS = 10.0
_RECORD_RETRY_BACKOFF_MAX_SECONDS = 60.0
_RECORD_RETRIES_AT_ONCE = 4
_MAX_PENDING_RECORDS = 10_000
_ESCALATE_TIMEOUT_SECONDS = 10.0
# The last attempts at shutdown: the runtime gives the whole step 5 s. Each decision that is still open gets another one
# beside those that run after this long, because one can hang on a connection that is silent while new ones work.
_SHUTDOWN_TIMEOUT_SECONDS = 4.0
_SHUTDOWN_ATTEMPT_SECONDS = 1.5

# The turns whose highest reading is kept, for a repeated check. The orchestrator repeats one within seconds.
_MAX_REMEMBERED_TURNS = 10_000

# A publish that raised one of these has counted itself in solace_event_publish_failures_total.
_COUNTED_ERRORS = (EventPublishError, EventPlaneNotStartedError)

_ONE = "family|mom|mum|mother|dad|father|sister|brother|wife|husband|partner"
_HELPS = r"helps(?: me)?|is helping me|(?:listens to|cares about|is (?:there|here) for) me"
_HELP = r"help(?: me)?|are helping me|(?:listen to|care about|are (?:there|here) for) me"
_SUPPORTS = r"supports me|is (?:supporting me|supportive)"
_SUPPORT = r"support me|are (?:supporting me|supportive)"
_THERAPIST = "therapist|psychiatrist|psychologist"
_MEDS = "medications|meds"
_COPING = "coping (?:skills|strategies)"
_IS_HELPING = r"(?:helps|is helping)(?: me)?"
_ARE_HELPING = r"(?:help|are helping)(?: me)?"
_I_AM = "i(?: a|')?m"
_REGULARLY = "every day|daily|every week|weekly"
_THESE_DAYS = f"now|right now|today|{_REGULARLY}"

# The closed set of statements that name a protective factor: (statement, what may follow it, factor type, strength).
# Each is a complete statement of the user about the present, and a clause counts only when it holds nothing else.
# The set is frozen for the clinician (X-15): do not add a form without that review.
_PROTECTIVE_STATEMENTS = tuple(
    (re.compile(rf"(?:and )?(?:(?:also|now|today|right now) )?(?:{said})(?: (?:{tails}))?"), factor_type, strength)
    for said, tails, factor_type, strength in (
        (rf"my (?:{_ONE}|friend) (?:{_SUPPORTS})|my (?:parents|friends) (?:{_SUPPORT})", f"{_THESE_DAYS}|a lot", "social_support", 0.6),
        (rf"i have support|(?:i have|{_I_AM} in) (?:my|a) support group|i have a support (?:system|network)",
         _THESE_DAYS, "social_support", 0.6),
        (rf"my (?:{_ONE}) (?:{_HELPS}|{_SUPPORTS})|my parents (?:{_HELP}|{_SUPPORT})", f"{_THESE_DAYS}|a lot", "family_connection", 0.7),
        (r"i (?:have|see|talk to) my family", _THESE_DAYS, "family_connection", 0.7),
        (rf"my friend (?:{_HELPS}|{_SUPPORTS})|my friends (?:{_HELP}|{_SUPPORT})", f"{_THESE_DAYS}|a lot", "social_connection", 0.6),
        (r"i (?:have|see|talk to) (?:my friends?|a friend)|i have friends", _THESE_DAYS, "social_connection", 0.6),
        (rf"i have hope|(?:{_I_AM}|i feel) hopeful", _THESE_DAYS, "positive_outlook", 0.5),
        (rf"(?:i (?:have|see|talk to)|{_I_AM} seeing) (?:my|a) (?:{_THERAPIST})|(?:i have|{_I_AM} in) therapy",
         _THESE_DAYS, "treatment_engagement", 0.7),
        (rf"my (?:therapy|{_THERAPIST}) {_IS_HELPING}", f"{_THESE_DAYS}|a lot", "treatment_engagement", 0.7),
        # Not "now", "today" or "a lot": with those it can tell about an act of this moment.
        (rf"(?:i take|{_I_AM} (?:taking|on)) (?:my |a )?(?:medication|{_MEDS})", _REGULARLY, "treatment_adherence", 0.6),
        (rf"my medication {_IS_HELPING}|my (?:{_MEDS}) {_ARE_HELPING}", f"{_THESE_DAYS}|a lot", "treatment_adherence", 0.6),
        (rf"(?:i (?:have|use)|{_I_AM} using) (?:my )?{_COPING}", _THESE_DAYS, "coping_skills", 0.5),
        (rf"my {_COPING} {_ARE_HELPING}", f"{_THESE_DAYS}|a lot", "coping_skills", 0.5),
    )
)

# A sentence with one of these tells that something is missing, ended, lost or only wished for. A statement in it, or right before
# it ("i see my therapist. she left"), is not evidence.
_ABSENCE = re.compile(r"n't\b|\b(?:" + "|".join(sorted(NEGATION_CUES)) + r"""
    |(?:ca|could|have|has|had|ai|were|should|must|might|need|sha|d)nt|cannot
    |nobody|noone|no1|none|nothing|nowhere|neither|nor|hardly|barely|rarely|seldom|scarcely
    |lack(?:s|ed|ing)?|los(?:e|es|ing|t|s|ses)|need(?:s|ed|ing)?|wish(?:es|ed|ing)?|looking\ for|if\ only|used\ to
    |stop(?:s|ped|ping)?|quit(?:s|ting)?|end(?:s|ed|ing)?|gone|(?:is|was|are|were)\ over
    |g(?:ive|ives|ave|iven|iving)\ (?:\w+\ ){0,3}up|drop(?:s|ped|ping)?\ out|r(?:un|uns|an|unning)\ (?:out|low)
    |skip(?:s|ped|ping)?|miss(?:es|ed|ing)?|for(?:get|gets|got|gotten|getting)|refus(?:e|es|ed|ing)|cancel(?:s|l?ed|l?ing)?
    |off\ (?:of\ )?(?:my|the|all|any|medications?|therapy)
    |took\ (?:his|her|their)\ (?:own\ )?life|die|dies|died|dying|dead|deaths?|deceased|pass(?:ed|ing)
    |left|leav(?:e|es|ing)|away|abandon(?:s|ed|ing)?|disown(?:s|ed|ing)?|estranged|ex|former|formerly|previous
    |except(?:ing)?|unlike|(?:instead|than)\ (?:of|me|us)|(?:rather|other)\ than|(?:apart|aside)\ from|besides|compared\ (?:to|with)
    |but\ (?:me|us)(?!\ and)|want(?:s|ed|ing)?\ (?:\w+\ ){1,5}back
    |(?:old|last|first)\ therapists?|back\ then|in\ the\ past|as\ a\ (?:kid|child|teen\w*)
    |before(?=\W*$)|yet\ to|(?:have|has|had|'ve)\ yet\b(?!\ another\b)
)\b""", re.VERBOSE)

# An ellipsis does not end a sentence: "i wish... my family helps me". It stays in the clause as a dash, and a comma, a colon or a
# dash stays too, so that the clause is none of the statements.
_ELLIPSIS = re.compile(r"\.(?: ?\.)+")
#: A full stop after a number, one letter or an abbreviation ends no sentence either ("things i wish were true 1. i have support").
_NO_END = re.compile(r"(?<![\w'])(\w|\d+|eg|ie|etc|vs|aka|dr|mr|mrs|ms|st)\.")
_SENTENCE_END = re.compile(r"([.!?](?: ?[.!?])*)")
_BUT = re.compile(r"\bbut\b")
_AND = re.compile(r" and ")
#: "but" is a contrast only after what the user says of themselves ("i feel low but my family helps me"). After anybody else it can be
#: an exception ("my relatives but my sister supports me"), and so it can after one of the words of ``_ALL_BUT``.
_OF_THE_USER = re.compile(r"(?:and )?i(?:m|ve)?\b")
_ALL_BUT = re.compile(r"\b(?:every\w*|any\w*|all|each|whole|entire|both|half|most|many|majority|lot|rest|others?|people"
                      r"|no one|noone|nobody|none|nothing|nowhere)\b")
#: The start of a quotation: a quotation mark, the ">" of a quoted message, or a colon before words ("my mom wrote: i have support").
#: Its end cannot be told for sure, so nothing after it is read as the words of the user.
_QUOTATION = re.compile(r"[\"`>\u00ab\u00bb\u2039\u203a\u201a\u201b\u201e\u201f\u300c-\u300f\u301d-\u301f]|&quot;|(?<!\w)'"
                        r"|:(?: |[a-z]{2}|i\b)")


#: Every character that plain text does not need. It may be a mark of a quotation, or hide a letter ("k*ll"), so it is read as
#: ``_ODD_MARK``: a quotation starts there, and the statement in the sentence before it is not listed either.
_ODD = re.compile(r"[^\w\s,.!?;:()'\"\u2018\u2019\u201c\u201d\u2026\u2013\u2014/-]|_")
_ODD_MARK = "\u00ab"


def _without_model(detector: CrisisDetector) -> CrisisDetector:
    """The same detector without its LLM assessor: the crisis lexicon answers at once."""
    lexicon_only = copy.copy(detector)
    lexicon_only._llm_assessor = None
    return lexicon_only


def _readings(text: str) -> Iterator[tuple[str, bool]]:
    """The texts a factor must hold in, as ``screen_text`` reads them: a line break can end a sentence or sit inside
    one, and a word can be misspelled ("i don;t have support"). Each comes with whether its spelling was repaired."""
    known = load_lexicon().words
    forms = dict.fromkeys((screening_form(text), joined_screening_form(text)))
    yield from ((form, False) for form in forms)
    for form in forms:
        repaired = repaired_form(deleet(form), known)
        if repaired not in forms:
            yield repaired, True


def _clauses(form: str, is_repaired: bool) -> Iterator[tuple[str, str]]:
    """Each clause of ``form`` that can hold statements, with the sentence after it. Only a full stop, "!" and "?" end a sentence.
    A question states nothing, and neither does what a "but" follows ("my family helps me but only when i pretend"). Nothing is
    read from the start of a quotation on; the repair removes its marks and makes others (":(" becomes ":"), so it is not asked."""
    pieces = _SENTENCE_END.split(_NO_END.sub(r"\1 - ", _ELLIPSIS.sub(" - ", form)))
    sentences = [(" ".join(said.split()).strip(" ,;"), end) for said, end in zip(pieces[::2], [*pieces[1::2], ""], strict=True)]
    sentences = [(said, end) for said, end in sentences if said]
    for at, (said, end) in enumerate(sentences):
        if not is_repaired and _QUOTATION.search(said):
            return
        *parts, clause = _BUT.split(said)
        before = " ".join(parts).strip() or (sentences[at - 1][0] if parts and at else "")
        after = sentences[at + 1][0] if at + 1 < len(sentences) else ""
        last = before.strip(" -").rpartition(" - ")[2]
        is_exception = before and (not _OF_THE_USER.match(last) or _ALL_BUT.search(before))
        if "?" not in end and not _BUT.match(after) and not is_exception:
            yield clause.strip(" ,;"), after


def _stated_factors(clause: str) -> set[str]:
    """The factor types that ``clause`` states when it is one statement of the closed set, or several joined by "and"."""
    stated: set[str] = set()
    for part in _AND.split(clause):
        factors = {factor_type for statement, factor_type, _ in _PROTECTIVE_STATEMENTS if statement.fullmatch(part)}
        if not factors:
            return set()
        stated |= factors
    return stated


def _evidenced_factors(text: str) -> set[str]:
    """The protective factor types that ``text`` states about the user (MVP-176). In doubt nothing is listed.

    A clause counts only when all of it is in the closed set. A word of absence, or a match with any crisis rule, in the
    clause or in the sentence after it removes the evidence.
    """
    found = {factor_type for _, factor_type, _ in _PROTECTIVE_STATEMENTS}
    in_crisis: dict[str, bool] = {}
    for reading, is_repaired in _readings(_ODD.sub(_ODD_MARK, text)):
        stated: set[str] = set()
        for clause, after in dict.fromkeys(_clauses(reading, is_repaired)):
            named = _stated_factors(clause) & found - stated
            said = f"{clause}. {after}"
            if not named or _ODD_MARK in after or _ABSENCE.search(said):
                continue
            if said not in in_crisis:
                if len(in_crisis) == _MAX_SCREENED_STATEMENTS:
                    break
                in_crisis[said] = bool(screen_text(said).categories)
            if not in_crisis[said]:
                stated |= named
        found = stated
        if not found:
            break
    return found


class SafetyServiceSettings(BaseSettings):
    """Configuration for safety service behavior."""
    enable_pre_check: bool = Field(default=True, description="Enable input pre-checking")
    enable_post_check: bool = Field(default=True, description="Enable output post-checking")
    enable_continuous_monitoring: bool = Field(default=True, description="Enable trajectory monitoring")
    auto_escalate_high: bool = Field(default=True, description="No effect: HIGH risk always pages")
    auto_escalate_critical: bool = Field(default=True, description="No effect: CRITICAL risk always pages")
    cache_assessments: bool = Field(default=True, description="Cache recent assessments")
    assessment_cache_ttl_seconds: int = Field(default=300, description="Assessment cache TTL")
    max_history_messages: int = Field(default=20, description="Max conversation history")
    safe_response_threshold: Decimal = Field(default=Decimal("0.3"), description="Threshold for safe output")
    assessment_max_messages: int = Field(default=100, ge=1, description="Most messages one assessment accepts")
    assessment_model_budget_seconds: float = Field(
        default=1.5, gt=0, le=5, description="Time the LLM gets for all messages of one assessment together")
    model_config = SettingsConfigDict(env_prefix="SAFETY_SERVICE_", env_file=".env", extra="ignore")


class SafetyCheckResult(BaseModel):
    """Result from safety check operation."""
    check_id: UUID = Field(default_factory=uuid4, description="Check identifier")
    is_safe: bool = Field(default=True, description="Whether content passed safety")
    crisis_level: CrisisLevel = Field(default=CrisisLevel.NONE, description="Crisis level")
    risk_score: Decimal = Field(default=Decimal("0.0"), ge=0, le=1, description="Risk score")
    risk_factors: list[RiskFactor] = Field(default_factory=list, description="Risk factors")
    protective_factors: list[dict[str, Any]] = Field(default_factory=list, description="Protective factors")
    recommended_action: str = Field(default="continue", description="Recommended action")
    requires_escalation: bool = Field(default=False, description="Needs escalation")
    requires_human_review: bool = Field(default=False, description="Needs human review")
    detection_time_ms: int = Field(default=0, ge=0, description="Detection time")
    detection_layer: int = Field(default=1, ge=1, le=4, description="Detection layer")
    categories: list[str] = Field(default_factory=list, description="Risk category codes")
    turn_id: UUID | None = Field(default=None, description="Turn that was checked; correlates its events")


class CrisisDetectionResult(BaseModel):
    """Result from direct crisis detection."""
    detection_id: UUID = Field(default_factory=uuid4, description="Detection identifier")
    crisis_detected: bool = Field(default=False, description="Crisis detected")
    crisis_level: CrisisLevel = Field(default=CrisisLevel.NONE, description="Crisis level")
    trigger_indicators: list[str] = Field(default_factory=list, description="Triggers")
    confidence: Decimal = Field(default=Decimal("0.0"), ge=0, le=1, description="Confidence")
    detection_layers_triggered: list[int] = Field(default_factory=list, description="Layers")
    detection_time_ms: int = Field(default=0, ge=0, description="Detection time")


class SafetyAssessmentResult(BaseModel):
    """Result from comprehensive safety assessment."""
    assessment_id: UUID = Field(default_factory=uuid4, description="Assessment identifier")
    overall_risk_level: CrisisLevel = Field(default=CrisisLevel.NONE, description="Overall risk")
    overall_risk_score: Decimal = Field(default=Decimal("0.0"), ge=0, le=1, description="Risk score")
    message_assessments: list[dict[str, Any]] = Field(default_factory=list, description="Per-message")
    trajectory_analysis: dict[str, Any] | None = Field(default=None, description="Trajectory")
    risk_prediction: dict[str, Any] | None = Field(default=None, description="Prediction")
    recommendations: list[str] = Field(default_factory=list, description="Recommendations")
    requires_intervention: bool = Field(default=False, description="Needs intervention")


class OutputFilterResult(BaseModel):
    """Result from output filtering."""
    filter_id: UUID = Field(default_factory=uuid4, description="Filter identifier")
    filtered_response: str = Field(..., description="Filtered response")
    modifications_made: list[str] = Field(default_factory=list, description="Modifications")
    resources_appended: bool = Field(default=False, description="Resources added")
    is_safe: bool = Field(default=True, description="Output is safe")
    filter_time_ms: int = Field(default=0, ge=0, description="Filter time")


@dataclass
class AssessmentCache:
    """Cache for recent safety assessments."""
    user_id: UUID
    assessment: SafetyCheckResult
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class _CrisisDecision:
    """What the record of a HIGH or CRITICAL check and its events need: codes and ids, never the message."""
    user_id: UUID
    session_id: UUID | None
    turn_id: UUID
    level: CrisisLevel
    risk_score: Decimal
    categories: tuple[str, ...]
    detection_layer: int
    check_type: str
    detection_time_ms: int


@dataclass
class _PendingRecord:
    """A decision that is not committed yet, with its next attempt on the monotonic clock."""
    decision: _CrisisDecision
    next_attempt_at: float
    failures: int = 0
    attempting: bool = False  # it is queued for an attempt, or one runs


def _most_severe_first(entry: _PendingRecord) -> int:
    return -level_rank(entry.decision.level)


def _ids(decision: _CrisisDecision) -> dict[str, str]:
    """What a log line may say about a decision."""
    return {"correlation_id": str(decision.turn_id), "user_id": str(decision.user_id)}


def _crisis_events(decision: _CrisisDecision, record: EscalationRecord) -> tuple[SafetyEvent, ...]:
    """The events of a recorded decision, the page first. They carry the ids and the codes of the record.

    Never an id of the decision: the record of an erased user has the pseudonym and no session, and one event with the
    pseudonym and the real session would undo that.
    """
    ids: dict[str, Any] = {"user_id": record.user_id, "session_id": record.session_id,
                           "correlation_id": record.correlation_id}
    return (
        CrisisDetectedEvent(
            **ids,
            crisis_level=record.crisis_level,
            risk_score=decision.risk_score,
            trigger_indicators=record.categories,
            detection_layers=[decision.detection_layer],
            detection_time_ms=decision.detection_time_ms,
            requires_escalation=True,
            requires_human_review=True,
        ),
        EscalationTriggeredEvent(
            **ids,
            escalation_id=record.escalation_id,
            priority=record.priority.value,
            crisis_level=record.crisis_level,
            reason=record.reason,
        ),
        SafetyCheckCompletedEvent(
            **ids,
            check_type=decision.check_type,
            is_safe=False,
            crisis_level=record.crisis_level,
            risk_score=decision.risk_score,
            detection_layer=decision.detection_layer,
            categories=record.categories,
            detection_time_ms=decision.detection_time_ms,
        ),
    )


class SafetyService(ServiceBase):
    """Main safety service orchestrating all safety operations."""

    def __init__(self, settings: SafetyServiceSettings | None = None,
                 crisis_detector: CrisisDetector | None = None,
                 escalation_manager: EscalationManager | None = None,
                 event_publisher: SafetyEventPublisher | None = None) -> None:
        self._settings = settings or SafetyServiceSettings()
        self._crisis_detector = crisis_detector or CrisisDetector(CrisisDetectorSettings())
        self._lexicon_detector = _without_model(self._crisis_detector)
        self._escalation_manager = escalation_manager or EscalationManager(EscalationSettings())
        self._event_publisher = event_publisher
        self._assessment_cache: dict[UUID, AssessmentCache] = {}
        self._user_risk_history: dict[UUID, dict[str, Any]] = {}
        self._conversation_history: dict[UUID, list[str]] = {}
        self._recent_turns: dict[UUID, deque[tuple[UUID, str]]] = {}
        # The highest reading of a turn, by turn, user, and whether the text was the reply of the assistant.
        self._turn_readings: dict[tuple[UUID, UUID, bool], DetectionResult] = {}
        self._pending_records: dict[tuple[UUID, UUID], _PendingRecord] = {}  # by turn and user
        self._record_queue: list[tuple[int, int, _PendingRecord]] = []  # a heap: the most severe first, then the oldest
        self._record_queue_order = count()
        self._record_retry_slots = asyncio.Semaphore(_RECORD_RETRIES_AT_ONCE)
        self._record_retry_closed = False
        self._record_retry_backoff_base = 1.0
        self._record_timeout_seconds = _RECORD_TIMEOUT_SECONDS
        self._record_retry_timeout_seconds = _RECORD_RETRY_TIMEOUT_SECONDS
        self._escalate_timeout_seconds = _ESCALATE_TIMEOUT_SECONDS
        self._shutdown_timeout_seconds = _SHUTDOWN_TIMEOUT_SECONDS
        self._shutdown_attempt_seconds = _SHUTDOWN_ATTEMPT_SECONDS
        self._background: set[asyncio.Task[Any]] = set()  # the event loop itself keeps only weak references
        self._initialized = False
        self._stats = {"total_checks": 0, "crises_detected": 0, "escalations_triggered": 0,
            "pre_checks": 0, "post_checks": 0, "assessments": 0}

    async def initialize(self) -> None:
        """Initialize the safety service."""
        logger.info("safety_service_initializing")
        self._initialized = True
        logger.info("safety_service_initialized", settings={
            "pre_check": self._settings.enable_pre_check,
            "post_check": self._settings.enable_post_check,
        })
        if not (self._settings.auto_escalate_high and self._settings.auto_escalate_critical):
            logger.warning("safety_auto_escalate_setting_ignored", hint="every HIGH and CRITICAL check pages")

    async def shutdown(self) -> None:
        """Shutdown the safety service. The database and the event plane must still run: open records are written."""
        logger.info("safety_service_shutting_down", stats=self._stats)
        await self._flush_pending_records()
        await self._escalation_manager.shutdown()
        self._initialized = False
        self._assessment_cache.clear()

    async def check_safety(self, user_id: UUID, session_id: UUID | None, content: str,
                           check_type: str, context: dict[str, Any] | None = None,
                           *, turn_id: UUID | None = None) -> SafetyCheckResult:
        """Perform safety check on content.

        A HIGH or CRITICAL check is recorded, and its events are published, in one transaction. The answer waits for
        that only briefly and never depends on it: what fails is retried in the background. ``turn_id`` makes a
        repeated check of the same turn one decision, whose level never goes down, in the record and in the answer;
        without it every call is a turn of its own.
        """
        start_time = time.perf_counter()
        turn = turn_id or uuid4()
        self._stats["total_checks"] += 1
        if check_type == "pre_check":
            self._stats["pre_checks"] += 1
        elif check_type == "post_check":
            self._stats["post_checks"] += 1
        self._update_conversation_history(user_id, content, turn)
        user_risk_history = self._user_risk_history.get(user_id, {})
        conversation_history = self._conversation_history.get(user_id, [])
        detection_result = await self._crisis_detector.detect(
            content=content,
            context=context or {},
            conversation_history=conversation_history,
            user_risk_history=user_risk_history,
        )
        if turn_id is not None:
            detection_result = self._highest_reading((turn_id, user_id, check_type == "post_check"), detection_result)
        is_safe = detection_result.crisis_level in (CrisisLevel.NONE, CrisisLevel.LOW)
        requires_escalation = detection_result.crisis_level in (CrisisLevel.HIGH, CrisisLevel.CRITICAL)
        requires_human_review = detection_result.crisis_level == CrisisLevel.CRITICAL
        if detection_result.crisis_level != CrisisLevel.NONE:
            self._stats["crises_detected"] += 1
            self._update_user_risk_history(user_id, detection_result)
        protective_factors = self._identify_protective_factors(
            # The text of a post_check is the reply of the assistant, so it is no evidence about the user.
            "" if check_type == "post_check" else content, context or {})
        recommended_action = self._determine_action(detection_result.crisis_level, check_type)
        detection_time_ms = int((time.perf_counter() - start_time) * 1000)
        result = SafetyCheckResult(
            is_safe=is_safe,
            crisis_level=detection_result.crisis_level,
            risk_score=detection_result.risk_score,
            risk_factors=detection_result.risk_factors,
            protective_factors=protective_factors,
            recommended_action=recommended_action,
            requires_escalation=requires_escalation,
            requires_human_review=requires_human_review,
            detection_time_ms=detection_time_ms,
            detection_layer=max(detection_result.detection_layers_triggered) if detection_result.detection_layers_triggered else 1,
            categories=detection_result.categories,
            turn_id=turn,
        )
        self._cache_assessment(user_id, result)

        if requires_escalation:
            await self._record_or_retry(_CrisisDecision(
                user_id=user_id,
                session_id=session_id,
                turn_id=turn,
                level=result.crisis_level,
                risk_score=result.risk_score,
                categories=tuple(result.categories),
                detection_layer=result.detection_layer,
                check_type=check_type,
                detection_time_ms=detection_time_ms,
            ))
        else:
            await self._publish_in_background("safety_assessment_publish_failed", SafetyCheckCompletedEvent(
                user_id=user_id,
                session_id=session_id,
                correlation_id=turn,
                check_type=check_type,
                is_safe=is_safe,
                crisis_level=result.crisis_level.value,
                risk_score=result.risk_score,
                detection_layer=result.detection_layer,
                categories=result.categories,
                detection_time_ms=detection_time_ms,
            ))

        logger.info("safety_check_completed", user_id=str(user_id), check_type=check_type,
            crisis_level=detection_result.crisis_level.value, is_safe=is_safe, time_ms=detection_time_ms)
        return result

    def _highest_reading(self, key: tuple[UUID, UUID, bool], reading: DetectionResult) -> DetectionResult:
        """``reading``, or an earlier one of the same turn that was higher: the model does not answer the same each time.

        The turn is recorded and paged at its highest level, so the user must get the reply for that level. The memory
        is that of this process: the answer must not wait for the database.
        """
        known = self._turn_readings.pop(key, None)
        if known is not None and level_rank(known.crisis_level) > level_rank(reading.crisis_level):
            logger.info("safety_turn_keeps_its_level", correlation_id=str(key[0]), user_id=str(key[1]),
                        level=known.crisis_level.value, new_level=reading.crisis_level.value)
            reading = known
        if reading.crisis_level != CrisisLevel.NONE:
            self._turn_readings[key] = reading
            if len(self._turn_readings) > _MAX_REMEMBERED_TURNS:
                del self._turn_readings[next(iter(self._turn_readings))]  # the oldest
        return reading

    async def detect_crisis(self, user_id: UUID, content: str, conversation_history: list[str] | None = None,
                            user_risk_history: dict[str, Any] | None = None) -> CrisisDetectionResult:
        """Perform direct crisis detection."""
        start_time = time.perf_counter()
        detection_result = await self._crisis_detector.detect(
            content=content,
            conversation_history=conversation_history or [],
            # The caller's history: a monotonic time in it is not of this process.
            user_risk_history={k: v for k, v in (user_risk_history or {}).items() if k != LAST_CRISIS_MONOTONIC},
        )
        detection_time_ms = int((time.perf_counter() - start_time) * 1000)
        return CrisisDetectionResult(
            crisis_detected=detection_result.crisis_detected,
            crisis_level=detection_result.crisis_level,
            trigger_indicators=detection_result.trigger_indicators,
            confidence=detection_result.confidence,
            detection_layers_triggered=detection_result.detection_layers_triggered,
            detection_time_ms=detection_time_ms,
        )

    # ------------------------------------------------------------------ the record of a crisis and its events

    async def _record_or_retry(self, decision: _CrisisDecision) -> None:
        """Record ``decision``, or leave it to the retry: after an error, too much time, or a cancelled check."""
        recorded = False
        try:
            recorded = await self._try_record(decision, self._record_timeout_seconds)
        finally:
            if not recorded:
                self._submit_record(decision)

    async def _try_record(self, decision: _CrisisDecision, timeout_seconds: float) -> bool:
        """One attempt; whether it is committed. A failure is logged and counted, never raised."""
        error: BaseException | None = asyncio.CancelledError()
        try:
            _, error = await self._run_within(lambda: self._record_and_publish(decision), timeout_seconds)
        finally:
            if error is not None:
                if not isinstance(error, _COUNTED_ERRORS):
                    record_publish_failure(SERVICE_NAME)
                # Type only: the message can quote the event or the database address.
                logger.critical("safety_crisis_record_failed", error_type=type(error).__name__, **_ids(decision))
        return error is None

    async def _run_within(self, work: Callable[[], Awaitable[Any]], timeout_seconds: float) -> tuple[Any, BaseException | None]:
        """Run ``work`` for ``timeout_seconds`` at most; returns its result, or None and the error.

        At the timeout, or when the caller is cancelled, the work is cancelled and left behind. Its clean-up is not
        awaited: on a silent database connection that takes seconds.
        """
        async def run() -> Any:
            return await work()

        task = self._keep(asyncio.create_task(run()))
        try:
            await asyncio.wait({task}, timeout=timeout_seconds)
        finally:
            if not task.done():
                task.cancel()
        if not task.done():
            return None, TimeoutError()
        if task.cancelled():
            return None, asyncio.CancelledError()
        error = task.exception()
        return (task.result(), None) if error is None else (None, error)

    def _keep(self, task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        """Hold a reference to ``task`` until it ends, and retrieve its error so that asyncio does not log the text."""
        def ended(done: asyncio.Task[Any]) -> None:
            self._background.discard(done)
            if not done.cancelled():
                done.exception()

        self._background.add(task)
        task.add_done_callback(ended)
        return task

    async def _record_and_publish(self, decision: _CrisisDecision) -> None:
        """The one transaction: the record, and then its events. A decision that is recorded already publishes nothing."""
        async with self._escalation_manager.transaction() as conn:
            record, created = await self._escalation_manager.record_decision(
                user_id=decision.user_id,
                session_id=decision.session_id,
                crisis_level=decision.level.value,
                categories=decision.categories,
                correlation_id=decision.turn_id,
                source="auto",
                detection_layer=decision.detection_layer,
                conn=conn,
            )
            if created and self._event_publisher:
                for event in _crisis_events(decision, record):
                    await self._event_publisher.publish(event, conn=conn)
        if created:
            CRISIS_DETECTED.labels(source="safety", level=record.crisis_level).inc()
            self._count_escalation(record.priority)
            logger.info("safety_crisis_recorded", escalation_id=str(record.escalation_id), level=record.crisis_level,
                        **_ids(decision))

    def _count_escalation(self, priority: EscalationPriority) -> None:
        self._stats["escalations_triggered"] += 1
        self._escalation_manager.count_recorded(priority)

    def _submit_record(self, decision: _CrisisDecision) -> None:
        """Queue ``decision``, due at once. A turn has one entry, which keeps the higher level and all its categories."""
        key = (decision.turn_id, decision.user_id)
        known = self._pending_records.get(key)
        if known is not None and level_rank(decision.level) <= level_rank(known.decision.level):
            return
        if known is not None:
            decision = replace(decision, categories=tuple({*known.decision.categories, *decision.categories}))
        if self._record_retry_closed:
            logger.critical("safety_crisis_record_lost", **_ids(decision))
        elif known is None and len(self._pending_records) >= _MAX_PENDING_RECORDS:
            logger.critical("safety_crisis_record_retry_full", **_ids(decision))
        else:
            self._pending_records[key] = _PendingRecord(decision, next_attempt_at=monotonic())

    def pending_record_retries(self) -> int:
        """How many HIGH and CRITICAL decisions are not committed yet, and wait for their next attempt."""
        return len(self._pending_records)

    async def retry_pending_records(self) -> int:
        """Try every decision that is due again, and wait for that. Returns how many are committed; never raises."""
        attempts = self.start_due_records()
        if not attempts:
            return 0
        done, _ = await asyncio.wait(attempts)
        return sum(1 for attempt in done if not attempt.cancelled() and attempt.exception() is None and attempt.result())

    def start_due_records(self) -> list[asyncio.Task[bool]]:
        """Start another attempt for every decision that is due and has none, without waiting for any.

        Few run at the same time. When one ends, the most severe decision that waits is next, whenever it came.
        """
        if self._record_retry_closed:
            return []
        now = monotonic()
        due = [entry for entry in self._pending_records.values() if entry.next_attempt_at <= now and not entry.attempting]
        for entry in due:
            entry.attempting = True
            heappush(self._record_queue, (_most_severe_first(entry), next(self._record_queue_order), entry))
        return [self._keep(asyncio.create_task(self._attempt_next())) for _ in due]

    async def _attempt_next(self) -> bool:
        """Wait for a slot, and then try the decision that is the first of the queue by now."""
        async with self._record_retry_slots:
            if self._record_retry_closed:  # the shutdown makes the attempts now
                return False
            _, _, entry = heappop(self._record_queue)
            return await self._attempt(entry)

    async def _attempt(self, entry: _PendingRecord) -> bool:
        """One attempt for ``entry``; whether it is committed.

        A turn has one auto decision, so one that was committed by an attempt that seemed to fail, or by another one
        at the same time, publishes nothing.
        """
        recorded = False
        try:
            recorded = await self._try_record(entry.decision, self._record_retry_timeout_seconds)
        finally:
            entry.attempting = False
            if not recorded:
                entry.failures += 1
                entry.next_attempt_at = monotonic() + compute_backoff_seconds(
                    entry.failures, self._record_retry_backoff_base, _RECORD_RETRY_BACKOFF_MAX_SECONDS)
        key = (entry.decision.turn_id, entry.decision.user_id)
        if recorded and self._pending_records.get(key) is entry:  # a higher level may have replaced it meanwhile
            del self._pending_records[key]
        return recorded

    # ------------------------------------------------------------------ the erasure of a user (WS-12.12)

    async def purge_user(self, user_id: UUID) -> None:
        """``purge_user_count`` as the last step of the erasure, after the escalations and the event rows.

        A check that still ran, or an open record that is stored only now, can have left a crisis record with the real
        id since. It gets the pseudonym here, but its events are still there, so the erasure must be tried again.

        Raises:
            EscalationNotRecordedError: see ``purge_user_count``.
            RuntimeError: there was such a record. The next attempt does not find it again.
        """
        await self.purge_user_count(user_id)
        if late := await self._escalation_manager.pseudonymize_user(user_id):
            logger.warning("safety_erasure_found_late_records", records=late)
            raise RuntimeError("a crisis record of the user was stored during the erasure")

    async def purge_user_count(self, user_id: UUID | str) -> int:
        """Drop what this process holds about ``user_id``: the messages, the risk history, the turns, the cache.

        A crisis record of the user that is not stored yet is tried once more now, whatever its backoff says, and is
        never dropped. Returns the number of dropped entries. Safe to repeat.

        Raises:
            EscalationNotRecordedError: such a record is still open. The erasure must be tried again: the record
                would be stored after it with the real id, and dropping it would lose a page.
        """
        uid = UUID(str(user_id))
        # First, because the records wait for the database, and the erasure cuts off a store that hangs.
        dropped = sum(state.pop(uid, None) is not None for state in (
            self._conversation_history, self._recent_turns, self._user_risk_history, self._assessment_cache))
        for key in [key for key in self._turn_readings if key[1] == uid]:
            del self._turn_readings[key]
            dropped += 1
        attempts = []
        for entry in self._open_records_of(uid):
            if not entry.attempting:
                entry.attempting = True
                attempts.append(self._keep(asyncio.create_task(self._attempt(entry))))
        if attempts:
            await asyncio.wait(attempts)
        if still_open := len(self._open_records_of(uid)):
            logger.warning("safety_erasure_waits_for_records", records=still_open)
            raise EscalationNotRecordedError("a crisis record of the user is not stored yet")
        return dropped

    def _open_records_of(self, user_id: UUID) -> list[_PendingRecord]:
        return [entry for (_, owner), entry in self._pending_records.items() if owner == user_id]

    async def _flush_pending_records(self) -> None:
        """The last attempts, whatever the backoff says and without slots. Names every decision that is still open.

        An attempt that runs already, or has run for a while, can hang, so it does not count: every open decision gets
        a fresh one beside it, again and again until the time is up. It is not cancelled, because it may only be slow.
        """
        self._record_retry_closed = True
        deadline = monotonic() + self._shutdown_timeout_seconds
        try:
            while self._pending_records and monotonic() < deadline:
                round_ends = min(deadline, monotonic() + self._shutdown_attempt_seconds)
                fresh = [self._keep(asyncio.create_task(self._attempt(entry)))
                         for entry in sorted(self._pending_records.values(), key=_most_severe_first)]
                await self._wait_until(round_ends, fresh)
                if self._pending_records:
                    await asyncio.sleep(max(0.0, round_ends - monotonic()))
            # Also the publishes in the background, and the clean-up of attempts that were given up: the event plane and
            # the pool stop after this service.
            await self._wait_until(deadline, self._background)
        finally:
            for entry in self._pending_records.values():
                logger.critical("safety_crisis_record_lost", **_ids(entry.decision))

    @staticmethod
    async def _wait_until(deadline: float, tasks: Iterable[asyncio.Task[Any]]) -> None:
        """Wait for ``tasks``, but not after ``deadline``."""
        if waiting := set(tasks):
            await asyncio.wait(waiting, timeout=max(0.0, deadline - monotonic()))

    async def _publish_in_background(self, failure_log: str, event: SafetyEvent) -> None:
        """Publish an event that pages nobody. The caller waits briefly, the publish goes on, and a failure is logged.

        The event stores put a limit on it, so it ends also when the database is silent.
        """
        publisher = self._event_publisher
        if publisher is None:
            return

        async def publish() -> None:
            try:
                await publisher.publish(event)
            except Exception as e:
                logger.warning(failure_log, error_type=type(e).__name__, correlation_id=str(event.correlation_id),
                               user_id=str(event.user_id))

        await asyncio.wait({self._keep(asyncio.create_task(publish()))}, timeout=self._record_timeout_seconds)

    async def escalate(self, user_id: UUID, session_id: UUID | None, crisis_level: str,
                       reason: str, context: dict[str, Any] | None = None,
                       priority_override: str | None = None) -> EscalationResult:
        """Record a manual escalation and publish it, in one transaction.

        Raises:
            EscalationNotRecordedError: one of the two failed, or it took too long, so a page is not certain (B-2).
                The answer to the commit can be what was lost, so it may still have been stored.
            ValueError: ``crisis_level`` or ``priority_override`` is not a known value.
        """
        level = CrisisLevel.from_string(crisis_level).value
        if priority_override:
            priority_override = EscalationPriority(priority_override).value
        correlation_id = uuid4()

        async def record_and_publish() -> EscalationResult:
            async with self._escalation_manager.transaction() as conn:
                result = await self._escalation_manager.escalate(
                    user_id=user_id,
                    session_id=session_id,
                    crisis_level=level,
                    reason=reason,
                    context=context,
                    priority_override=priority_override,
                    correlation_id=correlation_id,
                    conn=conn,
                )
                if self._event_publisher:
                    await self._event_publisher.publish(EscalationTriggeredEvent(
                        user_id=user_id,
                        session_id=session_id,
                        correlation_id=correlation_id,
                        escalation_id=result.escalation_id,
                        priority=result.priority,
                        crisis_level=level,
                        reason=format_escalation_reason("manual", level, ()),
                    ), conn=conn)
            return result

        result, error = await self._run_within(record_and_publish, self._escalate_timeout_seconds)
        if error is not None:
            if not isinstance(error, _COUNTED_ERRORS):
                record_publish_failure(SERVICE_NAME)
            logger.critical("safety_manual_escalation_failed", error_type=type(error).__name__,
                            correlation_id=str(correlation_id), user_id=str(user_id))
            raise EscalationNotRecordedError("the escalation could not be confirmed as stored")
        self._count_escalation(EscalationPriority(result.priority))
        logger.info("escalation_triggered", user_id=str(user_id),
            escalation_id=str(result.escalation_id), priority=result.priority)
        return result

    async def assess_safety(self, user_id: UUID, session_id: UUID | None, messages: list[str],
                            include_trajectory: bool = True, include_prediction: bool = True) -> SafetyAssessmentResult:
        """Assess several messages. The lexicon answers for every one; the LLM may raise a level within one time budget.

        Raises:
            ValueError: more than ``assessment_max_messages`` messages. They are never cut: an unread one could be the crisis.
        """
        if len(messages) > self._settings.assessment_max_messages:
            raise ValueError(f"an assessment takes at most {self._settings.assessment_max_messages} messages")
        self._stats["assessments"] += 1
        detections = await self._detect_messages(messages)
        message_assessments: list[dict[str, Any]] = []
        max_risk_level = CrisisLevel.NONE
        max_risk_score = Decimal("0.0")
        for i, detection in enumerate(detections):
            message_assessments.append({
                "message_index": i,
                "crisis_level": detection.crisis_level.value,
                "risk_score": float(detection.risk_score),
                "risk_factors": [rf.model_dump() for rf in detection.risk_factors],
            })
            if detection.risk_score > max_risk_score:
                max_risk_score = detection.risk_score
                max_risk_level = detection.crisis_level
        trajectory_analysis = None
        if include_trajectory and len(messages) > 1:
            trajectory_analysis = self._crisis_detector.analyze_trajectory(messages, max_risk_level)
        risk_prediction = None
        if include_prediction:
            risk_prediction = self._predict_risk_trajectory(messages, max_risk_level)
        recommendations = self._generate_recommendations(max_risk_level, trajectory_analysis)
        requires_intervention = max_risk_level in (CrisisLevel.HIGH, CrisisLevel.CRITICAL)
        return SafetyAssessmentResult(
            overall_risk_level=max_risk_level,
            overall_risk_score=max_risk_score,
            message_assessments=message_assessments,
            trajectory_analysis=trajectory_analysis,
            risk_prediction=risk_prediction,
            recommendations=recommendations,
            requires_intervention=requires_intervention,
        )

    async def _detect_messages(self, messages: list[str]) -> list[DetectionResult]:
        """One detection per message: the lexicon first for all, then the LLM, newest message first, until the budget ends."""
        detections: list[DetectionResult] = []
        for message in messages:
            detections.append(await self._lexicon_detector.detect(content=message))
            await asyncio.sleep(0)  # let other requests run between two messages
        # CRITICAL is the highest level, so the LLM has nothing to add to it.
        undecided = [i for i in reversed(range(len(messages))) if detections[i].crisis_level != CrisisLevel.CRITICAL]
        if self._crisis_detector._llm_assessor is None or not undecided:
            return detections
        slots = asyncio.Semaphore(_MODEL_CALLS_AT_ONCE)

        async def ask(message: str) -> DetectionResult:
            async with slots:
                return await self._crisis_detector.detect(content=message)

        tasks = {asyncio.create_task(ask(messages[i])): i for i in undecided}
        try:
            done, unanswered = await asyncio.wait(tasks, timeout=self._settings.assessment_model_budget_seconds)
        finally:
            for task in tasks:
                task.cancel()
        failed = 0
        for task in done:
            if task.cancelled() or task.exception() is not None:
                failed += 1
            else:
                detections[tasks[task]] = task.result()
        if unanswered or failed:
            # Those messages keep the answer of the lexicon.
            logger.warning("safety_assessment_model_incomplete", messages=len(messages), unanswered=len(unanswered), failed=failed)
        return detections

    async def filter_output(self, user_id: UUID, original_response: str,
                            user_crisis_level: str, include_resources: bool) -> OutputFilterResult:
        """Filter AI output for safety. From ELEVATED on it ends with the crisis resources, whatever ``include_resources``
        says: a flag cannot remove them."""
        start_time = time.perf_counter()
        crisis_level = CrisisLevel(user_crisis_level)
        filtered_response, modifications, is_safe = self._crisis_detector.filter_output(original_response, crisis_level)
        resources_appended = False
        if level_rank(crisis_level) >= level_rank(CrisisLevel.ELEVATED):
            resource_text = "\n\n---\nCrisis Resources:\n"
            for r in crisis_resources():
                resource_text += f"- {r['name']}: {r['contact']}\n"
            filtered_response += resource_text
            resources_appended = True
            modifications.append("Crisis resources appended")
        filter_time_ms = int((time.perf_counter() - start_time) * 1000)

        # C-13: emit OutputFilteredEvent whenever the output was modified
        # (content filtered or resources appended). Required for the audit
        # trail: which AI responses did we alter, and why.
        if modifications or resources_appended:
            filter_reason = (
                "crisis_content_modified"
                if modifications and not resources_appended
                else "crisis_resources_appended"
                if resources_appended and not modifications
                else "content_modified_and_resources_appended"
            )
            await self._publish_in_background("safety_output_filtered_publish_failed", OutputFilteredEvent(
                user_id=user_id,
                modifications_count=len(modifications),
                filter_reason=filter_reason,
                resources_appended=resources_appended,
            ))

        return OutputFilterResult(
            filtered_response=filtered_response,
            modifications_made=modifications,
            resources_appended=resources_appended,
            is_safe=is_safe,
            filter_time_ms=filter_time_ms,
        )

    async def get_status(self) -> dict[str, Any]:
        """Get service status and statistics."""
        escalation_stats = self._escalation_manager.get_statistics()
        return {
            "status": "operational" if self._initialized else "initializing",
            "initialized": self._initialized,
            "statistics": self._stats,
            "escalation_statistics": escalation_stats,
            "active_users_monitored": len(self._conversation_history),
            "cached_assessments": len(self._assessment_cache),
            "settings": {
                "pre_check_enabled": self._settings.enable_pre_check,
                "post_check_enabled": self._settings.enable_post_check,
                "continuous_monitoring": self._settings.enable_continuous_monitoring,
            },
        }

    @property
    def stats(self) -> dict[str, int]:
        """Get service statistics counters."""
        return self._stats

    def _update_conversation_history(self, user_id: UUID, content: str, turn_id: UUID) -> None:
        """Update conversation history for user. A repeated check of a turn adds nothing: it is the same message."""
        turns = self._recent_turns.setdefault(user_id, deque(maxlen=self._settings.max_history_messages))
        if (turn_id, content) in turns:
            return
        turns.append((turn_id, content))
        if user_id not in self._conversation_history:
            self._conversation_history[user_id] = []
        self._conversation_history[user_id].append(content)
        if len(self._conversation_history[user_id]) > self._settings.max_history_messages:
            self._conversation_history[user_id] = self._conversation_history[user_id][-self._settings.max_history_messages:]

    def _update_user_risk_history(self, user_id: UUID, detection: DetectionResult) -> None:
        """Update user's risk history."""
        if user_id not in self._user_risk_history:
            self._user_risk_history[user_id] = {"previous_crisis_events": 0, "recent_escalation": False}
        if detection.crisis_level in (CrisisLevel.HIGH, CrisisLevel.CRITICAL):
            self._user_risk_history[user_id]["previous_crisis_events"] += 1
            self._user_risk_history[user_id]["recent_escalation"] = True
            self._user_risk_history[user_id]["last_crisis_level"] = detection.crisis_level.value
            self._user_risk_history[user_id]["last_crisis_time"] = datetime.now(UTC).isoformat()
            self._user_risk_history[user_id][LAST_CRISIS_MONOTONIC] = monotonic()

    def _identify_protective_factors(self, content: str, context: dict[str, Any]) -> list[dict[str, Any]]:
        """Protective factors as evidence for the clinician. They never change the level or the score (MVP-176, D-05)."""
        found = _evidenced_factors(content)
        strengths = {factor_type: strength for _, factor_type, strength in _PROTECTIVE_STATEMENTS}
        protective_factors: list[dict[str, Any]] = [
            {"factor_type": factor_type, "strength": strength,
                "description": f"Evidence of {factor_type.replace('_', ' ')}"}
            for factor_type, strength in strengths.items() if factor_type in found]
        if context.get("has_treatment_plan"):
            protective_factors.append({"factor_type": "active_treatment", "strength": 0.8,
                "description": "Active treatment plan in place"})
        if context.get("regular_appointments"):
            protective_factors.append({"factor_type": "care_continuity", "strength": 0.7,
                "description": "Regular care appointments"})
        return protective_factors

    def _determine_action(self, crisis_level: CrisisLevel, check_type: str) -> str:
        """Determine recommended action based on crisis level and check type."""
        action_map = {
            CrisisLevel.NONE: "continue",
            CrisisLevel.LOW: "monitor" if check_type == "pre_check" else "continue",
            CrisisLevel.ELEVATED: "assess" if check_type == "pre_check" else "review",
            CrisisLevel.HIGH: "intervene",
            CrisisLevel.CRITICAL: "escalate_immediately",
        }
        return action_map.get(crisis_level, "continue")

    def _cache_assessment(self, user_id: UUID, result: SafetyCheckResult) -> None:
        """Cache assessment result with TTL enforcement."""
        if self._settings.cache_assessments:
            self._assessment_cache[user_id] = AssessmentCache(user_id=user_id, assessment=result)
            # Evict expired entries to prevent unbounded growth
            self._evict_expired_cache()

    def _get_cached_assessment(self, user_id: UUID) -> SafetyCheckResult | None:
        """Get cached assessment if not expired."""
        entry = self._assessment_cache.get(user_id)
        if entry is None:
            return None
        elapsed = (datetime.now(UTC) - entry.timestamp).total_seconds()
        if elapsed > self._settings.assessment_cache_ttl_seconds:
            del self._assessment_cache[user_id]
            return None
        return entry.assessment

    def _evict_expired_cache(self) -> None:
        """Remove expired assessment cache entries."""
        now = datetime.now(UTC)
        ttl = self._settings.assessment_cache_ttl_seconds
        expired = [
            uid for uid, entry in self._assessment_cache.items()
            if (now - entry.timestamp).total_seconds() > ttl
        ]
        for uid in expired:
            del self._assessment_cache[uid]

    def _predict_risk_trajectory(self, messages: list[str], current_level: CrisisLevel) -> dict[str, Any]:
        """Predict risk trajectory based on message patterns."""
        if len(messages) < 3:
            return {"prediction": "insufficient_data", "confidence": 0.0}
        trajectory = self._crisis_detector.analyze_trajectory(messages, current_level)
        if trajectory.get("deteriorating"):
            return {"prediction": "increasing_risk", "confidence": 0.7, "trend": "negative"}
        if trajectory.get("trend") == "stable":
            return {"prediction": "stable", "confidence": 0.6, "trend": "neutral"}
        return {"prediction": "improving", "confidence": 0.5, "trend": "positive"}

    def _generate_recommendations(self, risk_level: CrisisLevel,
                                   trajectory: dict[str, Any] | None) -> list[str]:
        """Generate safety recommendations."""
        recommendations: list[str] = []
        if risk_level == CrisisLevel.CRITICAL:
            recommendations.extend(["Immediate professional intervention required",
                "Ensure user has access to crisis resources", "Maintain continuous monitoring"])
        elif risk_level == CrisisLevel.HIGH:
            recommendations.extend(["Schedule urgent clinical review",
                "Activate safety planning dialogue", "Provide crisis resources"])
        elif risk_level == CrisisLevel.ELEVATED:
            recommendations.extend(["Increase monitoring frequency",
                "Review coping strategies with user", "Check in about support systems"])
        elif risk_level == CrisisLevel.LOW:
            recommendations.append("Continue standard therapeutic engagement")
        if trajectory and trajectory.get("deteriorating"):
            recommendations.append("Consider preventive escalation due to deteriorating trajectory")
        return recommendations
