"""
Solace-AI Therapy Service - Therapeutic Intervention Orchestration.
Evidence-based hybrid (rules+LLM) therapy with CBT/DBT/ACT/MI/Mindfulness modalities.
"""
from __future__ import annotations
import asyncio
import contextlib
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone, timedelta
from typing import Any, Awaitable, Callable, Coroutine, Iterable, Literal, Mapping, TYPE_CHECKING
from uuid import UUID, uuid4, uuid5
from asyncpg import InsufficientPrivilegeError, UniqueViolationError
from prometheus_client import Counter
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog
from solace_clinical import (
    CATEGORIES, DEFAULT_LOCALE, LEXICON_VERSION, ScreenResult, crisis_resources, level_rank, resolve_locale,
    screen_text, served_locale,
)
from solace_common.request_context import acting_as_user
from solace_events.service_plane import record_publish_failure
from solace_infrastructure.runtime.metrics import CRISIS_DETECTED, LLM_FALLBACK, _metric
from solace_security.phi_codec import PHIDecryptError

from ..events import SERVICE_NAME, build_crisis_detected_event, log_lost_crisis_event, publish_crisis_event
from ..schemas import (
    SessionPhase, TherapyModality, SeverityLevel, RiskLevel, SteppedCareLevel, TreatmentPhase,
    TechniqueDTO, HomeworkDTO, TreatmentPlanDTO, SessionStateDTO, SessionSummaryDTO, CrisisWatchReport,
)
from .entities import TherapySessionEntity, TreatmentGoalEntity, TreatmentPlanEntity
from .models import SessionStartResult, SessionState, TherapyMessageResult, SessionEndResult
from .response_generator import ResponseGenerator
from .session_manager import (
    ERASURE_LOCK_SECONDS, SessionErased, SessionRemoved, count_user_turns, erasure_lock_end,
)
from .technique_selector import HIGH_SUICIDE_RISK
from services.shared import ServiceBase
from services.shared.infrastructure.llm_client import LLMUnavailableError

if TYPE_CHECKING:
    from .technique_selector import TechniqueSelector
    from .session_manager import SessionManager
    from .treatment_planner import TreatmentPlan, TreatmentPlanner
    from .homework import HomeworkManager
    from .progress import ProgressTracker
    from services.shared.infrastructure import UnifiedLLMClient
    from ..events import EventBus
    from ..infrastructure.context_assembler import ContextAssembler
    from ..infrastructure.repository import UnitOfWork
    from solace_events.publish_retry import EventPublishRetrier
    from solace_events.schemas import BaseEvent
    from solace_infrastructure.gdpr.erasure import ErasureReport, UserDataErasure

logger = structlog.get_logger(__name__)

UNSPECIFIED_DIAGNOSIS = "unspecified"
# Rule id reported when the screen itself failed; it is not a lexicon rule.
SCREEN_ERROR_RULE_ID = "screen_error"
# A session with one of these flags counts as at high suicide risk for the choice of technique, at any level (D-05).
SUICIDE_RISK_FLAGS = frozenset({"suicidal_ideation", "suicide_plan", "self_harm", "overdose", "means_access"})
MEMORY_CONTEXT_UNAVAILABLE = "memory_context_unavailable"
CRISIS_EVENT_PUBLISH_FAILED = "crisis_event_publish_failed"
CRISIS_EVENT_UNPUBLISHED = "crisis_event_unpublished"
SESSION_STORE_UNAVAILABLE = "session_store_unavailable"
SESSION_PERSIST_FAILED = "session_persist_failed"
TREATMENT_PLAN_UNAVAILABLE = "treatment_plan_unavailable"
LLM_UNAVAILABLE = "llm_unavailable"
LLM_TIMEOUT = "llm_timeout"
TURN_FAILED = "therapy_turn_failed"

# The crisis watch (D-06): it ends when both have passed. Clinical values, so not settings, as in the orchestrator.
CRISIS_WATCH_TURNS = 3
CRISIS_WATCH_SECONDS = 1800
# What such a turn starts on the session (``<name>_turns_left`` and ``<name>_until``), and from which level.
CRISIS_WINDOWS = {"crisis_watch": RiskLevel.HIGH, "checkin": RiskLevel.ELEVATED}

FAILED_TURNS = _metric(
    Counter,
    "solace_therapy_failed_turns_total",
    "Turns at risk that ended in an unexpected error and got the safe answer, by the level of the message.",
    ("level",),
)
# The alert on it needs every series at 0 from the start: increase() does not see one that first appears at 1 (WS-04.F5).
for _level in RiskLevel:
    FAILED_TURNS.labels(level=_level.value)

# A crisis turn waits this long for one read, and for one write, of the session store: the user waits for
# the reply, and read, publish (2 s) and write have to fit in the orchestrator's 8 s for the hop.
CRISIS_SESSION_STORE_TIMEOUT_SECONDS = 1.0

# What a normal turn keeps of ``max_processing_time_ms`` for its last write: without it, a slow LLM and a
# slow write together pass the 8 s of the hop, and the user loses the whole reply.
FINAL_PERSIST_RESERVE_SECONDS = 1.0

# A turn after a long pause waits this long for the end of the old session. The orchestrator then still has to start the
# next one and to get the reply, all within the 10 s of its agent node.
IDLE_END_SECONDS = 2.0
# How long the event of a delivered intervention may take, its wait for the ones before it included.
INTERVENTION_EVENT_SECONDS = 10.0

# A start waits this long for the number of its session, and then fails.
NUMBER_READ_SECONDS = 2.0

# The hand-over of a risk waits at most this long for the counter of the user's sessions.
HAND_ON_COUNT_SECONDS = 0.25

# The PHQ-9 has nine items of 0 to 3.
MAX_PHQ9_SCORE = 27

# The plans live in ``treatment_plans`` (D-01); the process keeps only the ones used last.
MAX_CACHED_PLANS = 1024

# So many removed sessions, and erased users, does the process remember. That only saves a look at their markers in
# Redis, which have no such limit.
MAX_REMOVAL_MARKS = 4096
MAX_ERASED_USERS = 10_000

# So many crises of sessions that could not be read, or are gone, does the process keep for the next message.
MAX_UNSTORED_CRISES = 1024

# Of so many people does the process know the risk that they brought here, whichever session took it (WS-15.F5).
MAX_USER_RISKS = 10_000

# So many ends whose removal got no reply does the process keep, until it learns whether the session is gone.
MAX_UNANSWERED_ENDS = 1024

# A copy whose session is not in Redis goes on for so long after its last write: the key may have expired, or Redis may
# have lost it. After that nobody can tell any more that another worker has removed the session, because the marker of
# the removal expires (REMOVED_MARKER_TTL_SECONDS). The gap is for two clocks and a slow turn. No turn uses the copy
# then, but it still becomes the record of the session if there is none (``_unrecorded_copy``).
MAX_UNCONFIRMED_COPY_SECONDS = 6600

# A session that no request has used for ``session_timeout_minutes`` and so much longer leaves the memory of the worker,
# where its words are in clear, if Redis has all of it (WS-15.F7). With the pause between two sweeps that is before
# MAX_UNCONFIRMED_COPY_SECONDS: after that nobody can tell whether another worker has removed the session.
MEMORY_MARGIN_SECONDS = 1800
MEMORY_SWEEP_SECONDS = 300

# So many sessions stay in memory. Beyond it the least recently used ones go, but none that a turn can still be using.
MAX_CACHED_SESSIONS = 1024
IN_USE_SECONDS = 60

# So long does the session store keep a session after its last write (its ``session_ttl``). What it does not have any
# more, or never got, is not kept in clear for longer.
MAX_UNSTORED_COPY_SECONDS = 14 * 86400

# So often does an end record the session again because another turn was stored before it could be removed.
MAX_REMOVAL_TRIES = 5

# How long a correction of a record waits before it tries again after a broken call: a write that has landed may have
# lowered the risk, and only the look after it tells.
RECORD_RETRY_PAUSES_SECONDS = (0.0, 0.1, 0.4)

# No try starts later than this after the first one: a call that hangs for the whole time limit of its client (60 s for
# Postgres) is waited for once, not four times.
RECORD_RETRY_SECONDS = 1.0

# The phase of a stored plan, and its number in the DTO.
_PHASE_NUMBERS = {
    TreatmentPhase.FOUNDATION: 1, TreatmentPhase.ACTIVE_TREATMENT: 2,
    TreatmentPhase.CONSOLIDATION: 3, TreatmentPhase.MAINTENANCE: 4,
}

# The running bounded calls, also those that were given up and still clean up: a task needs a strong reference.
_bounded_calls: set[asyncio.Task[Any]] = set()


def _bounded_call_ended(task: asyncio.Task[Any]) -> None:
    _bounded_calls.discard(task)
    if not task.cancelled():
        task.exception()  # retrieved, so that asyncio does not log the error of a given-up call with its text


def _keep_running(call: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
    """Start ``call`` as a task of its own, which also goes on when its caller has no more time."""
    task = asyncio.create_task(call)
    _bounded_calls.add(task)
    task.add_done_callback(_bounded_call_ended)
    return task


async def _within(call: Coroutine[Any, Any, Any], timeout: float) -> Any:
    """Await ``call`` for at most ``timeout`` seconds, then raise ``TimeoutError``. Without time it never starts.

    The late call is cancelled and left behind. ``asyncio.wait_for`` would wait for its clean-up, in which a
    Redis transaction connects again to unwatch its key: many more seconds on a silent server.
    """
    if timeout <= 0:
        call.close()
        raise TimeoutError
    task = _keep_running(call)
    try:
        await asyncio.wait({task}, timeout=timeout)
        if not task.done() or task.cancelled():
            raise TimeoutError
        return task.result()
    finally:
        task.cancel()  # does nothing to a call that has ended


class StoreValueError(Exception):
    """A store or repository call raised a ``ValueError``. Not one itself: this is a 500, never the client's fault."""


# What the read of a stored session raises when nobody can read it, however often it is repeated.
UNREADABLE_SESSION = (KeyError, TypeError, StoreValueError, PHIDecryptError)


class _FlagsNotStored(PHIDecryptError):
    """The record of a session cannot be read. Its risk has gone up, but the flags that this worker knows have no place."""


async def _stored(call: Callable[..., Awaitable[Any]], *args: Any, **kwargs: Any) -> Any:
    """Await a store or repository call. Its ``ValueError`` (a stored value that no longer parses, or an argument
    that the driver refuses) becomes a ``StoreValueError``, without the text: that can quote the value."""
    try:
        return await call(*args, **kwargs)
    except ValueError as e:
        logger.error("store_value_error", error_type=type(e).__name__)
        raise StoreValueError(type(e).__name__) from None


def screen_therapy_message(message: str) -> ScreenResult:
    """Screen a message against the shared crisis lexicon (IF-07); therapy adds no terms of its own.

    Never raises: a message that could not be screened is ELEVATED, not safe. The log carries the
    exception type only, because an exception can quote the message.
    """
    try:
        return screen_text(message)
    except Exception as e:
        logger.critical("crisis_screen_failed", error_type=type(e).__name__)
        return ScreenResult(
            level=RiskLevel.ELEVATED,
            categories=frozenset(),
            rule_ids=(SCREEN_ERROR_RULE_ID,),
            negated_rule_ids=(),
            lexicon_version=LEXICON_VERSION,
        )


def known_risk(level: Any) -> RiskLevel:
    """The session's risk; a value that is not a known level counts as HIGH, never as safe."""
    try:
        return RiskLevel(level)
    except ValueError:
        return RiskLevel.HIGH


def _now() -> datetime:
    return datetime.now(timezone.utc)


def watch_runs(session: SessionState) -> bool:
    """Whether the crisis watch of ``session`` runs. It ends when its turns AND its time have passed (as in WS-10.6)."""
    return session.crisis_watch_until is not None and (session.crisis_watch_turns_left > 0 or watch_has_time(session))


def watch_has_time(session: SessionState) -> bool:
    """Whether the time of the crisis watch has not passed. That alone ends the watch of a session that is gone: none
    of its turns can be counted any more."""
    return session.crisis_watch_until is not None and _now() < session.crisis_watch_until


def has_suicide_risk(session: Any) -> bool:
    """Whether a session, or its record, counts as at high suicide risk (D-05): by its level or by a flag."""
    return (level_rank(known_risk(session.current_risk)) >= level_rank(RiskLevel.ELEVATED)
            or not SUICIDE_RISK_FLAGS.isdisjoint(session.safety_flags))


def checkin_runs(session: SessionState) -> bool:
    """Whether the time of the check-in runs: its turns or its time are left, or nobody knows when the risk was."""
    return session.checkin_until is None or session.checkin_turns_left > 0 or _now() < session.checkin_until


def risk_runs(session: SessionState) -> bool:
    """Whether the session has a risk that all sessions of its user have to know of."""
    return has_suicide_risk(session) and checkin_runs(session)


def risk_changes_therapy(session: SessionState) -> bool:
    """Whether the risk that the session may have still changes its prompt and its techniques (WS-15.F5): until the end
    of the session in which it was seen, and in any other for the time of the check-in. The risk itself stays: D-06
    knows no permanent lock, and no forgetting either."""
    return session.risk_seen_here or checkin_runs(session)


def opened_windows(screen: ScreenResult) -> list[str]:
    """What a turn with this screen starts, or starts again. A flag that forbids exposure at a lower level gets a time as
    well: without one the ban could never end."""
    return [name for name, level in CRISIS_WINDOWS.items() if level_rank(screen.level) >= level_rank(level)
            or (name == "checkin" and not SUICIDE_RISK_FLAGS.isdisjoint(screen.categories))]


def window_end() -> datetime:
    """The end of the time of a window that starts now."""
    return _now() + timedelta(seconds=CRISIS_WATCH_SECONDS)


def open_windows(session: SessionState, names: Iterable[str], until: datetime | None = None,
                 turns: int = CRISIS_WATCH_TURNS) -> None:
    until = until or window_end()
    for name in names:
        setattr(session, f"{name}_turns_left", turns)
        setattr(session, f"{name}_until", until)


def risk_of_watch(user_id: UUID, watch: CrisisWatchReport) -> SessionState:
    """The risk of the person that the crisis watch of the caller stands for (WS-15.F5). Its end is that of the caller, so
    the same watch with the next message starts nothing again, but it is never later than that of a watch from now. The
    caller has counted this message already and this service counts it as well, so it still has one turn more here."""
    from ..infrastructure.redis_session_repository import max_risk
    person = SessionState(user_id=user_id, current_risk=max_risk(RiskLevel.ELEVATED, watch.level))
    open_windows(person, CRISIS_WINDOWS, min(watch.until, window_end()), min(watch.turns_left + 1, CRISIS_WATCH_TURNS))
    return person


@dataclass
class _Turn:
    """What is known of a turn at every moment, so that it can be answered at risk whatever fails."""
    screen: ScreenResult
    reported: RiskLevel = RiskLevel.NONE  # what the safety service found in the message, at ELEVATED or above
    degraded: list[str] = field(default_factory=list)
    paged: bool = False  # the page of a crisis was sent, or was tried
    watched: bool = False  # the turn falls into the crisis watch
    # Nobody can say whether it does. The turn is then as strict as in a watch after a crisis, but that goes into no
    # record: a short fault must not become a lasting risk of the person.
    unknown: bool = False
    windows: set[datetime | None] = field(default_factory=set)  # the ends of the windows that the turn counts for
    # What the caller's own crisis watch of the chat says of the person, and since when it runs.
    told: SessionState | None = None
    told_since: datetime | None = None
    sharing: list[asyncio.Task[Any]] = field(default_factory=list)  # each brings the risk of the turn to its user
    # The end of the windows that the turn starts: the same wherever it is recorded, or it would count as two risks.
    until: datetime = field(default_factory=window_end)

    @property
    def in_watch(self) -> bool:
        return self.watched or self.unknown

    @property
    def level(self) -> RiskLevel:
        """The level that the reply goes by. The answer names that of the screen, and so does the record."""
        if self.unknown and level_rank(self.screen.level) < level_rank(RiskLevel.ELEVATED):
            return RiskLevel.ELEVATED
        return self.screen.level

    @property
    def risk(self) -> ScreenResult:
        """What the session takes from the turn: the screen, at the level of the safety service when that is higher. The
        answer and the page go by the screen alone: the caller knows what the safety service found."""
        if level_rank(self.reported) <= level_rank(self.screen.level):
            return self.screen
        return replace(self.screen, level=self.reported)


def shown_locale(claim: object, requested: object = None) -> str:
    """The locale whose crisis resources the user is shown (D-29); ``und`` stands for the generic fallback."""
    return served_locale(resolve_locale(claim, requested=requested))


def _keep_latest(entries: OrderedDict[Any, Any], key: Any, value: Any, limit: int) -> None:
    """Put ``value`` last in ``entries``, and drop the first ones above ``limit``."""
    entries[key] = value
    entries.move_to_end(key)
    while len(entries) > limit:
        entries.popitem(last=False)


def _stated_diagnosis(context: dict[str, Any]) -> str:
    """The diagnosis the caller stated; therapy never invents one (D-30)."""
    diagnosis = context.get("diagnosis")
    if isinstance(diagnosis, str) and diagnosis.strip():
        return diagnosis
    return UNSPECIFIED_DIAGNOSIS


def _stated_severity(context: dict[str, Any]) -> SeverityLevel | None:
    """The severity the caller stated, or None: a default would read as a finding. No error text quotes a value."""
    severity = context.get("severity")
    if severity is None:
        return None
    if isinstance(severity, str):
        with contextlib.suppress(ValueError):
            return SeverityLevel.from_string(severity)
    raise ValueError("severity must name a severity level")


def _stated_phq9(context: dict[str, Any]) -> int | None:
    """The PHQ-9 score the caller stated, or None."""
    score = context.get("phq9_score")
    if score is not None and (type(score) is not int or not 0 <= score <= MAX_PHQ9_SCORE):  # a bool is an int too
        raise ValueError(f"phq9_score must be a whole number from 0 to {MAX_PHQ9_SCORE}")
    return score


def _stated_modality(context: dict[str, Any]) -> TherapyModality:
    """The modality the caller stated, or else CBT."""
    modality = context.get("modality")
    try:
        return TherapyModality.CBT if modality is None else TherapyModality(modality)
    except ValueError:
        raise ValueError("modality must name a therapy modality") from None


def _take_stated(plan: TreatmentPlanEntity, severity: SeverityLevel | None, phq9_score: int | None) -> bool:
    """Bring what the caller of a later start stated into the plan; whether that changed it (D-05).

    The level of care and the severity only go up: a lower score alone ends no referral."""
    from .treatment_planner import TreatmentPlanner
    known = [value for value in (plan.severity, severity) if value is not None]
    highest = max(known, key=lambda value: TreatmentPlanner.care_level(value, None), default=None)
    latest = plan.latest_phq9 if phq9_score is None else phq9_score
    level = max(plan.stepped_care_level, TreatmentPlanner.care_level(severity, phq9_score))
    if (highest, latest, level) == (plan.severity, plan.latest_phq9, plan.stepped_care_level):
        return False
    plan.severity, plan.latest_phq9 = highest, latest
    if plan.update_stepped_care(level):
        plan.session_frequency_per_week = TreatmentPlanner.session_frequency(level)
    else:
        plan.updated_at, plan.version = _now(), plan.version + 1
    return True


def _entity_from_planner(plan: TreatmentPlan, plan_id: UUID) -> TreatmentPlanEntity:
    """The planner's plan as the row to store, under ``plan_id`` and not under the planner's own id."""
    values = asdict(plan)
    values.update(plan_id=plan_id, goals=[TreatmentGoalEntity(**goal) for goal in values["goals"]])
    return TreatmentPlanEntity(**values)


def _entity_from_dto(plan: TreatmentPlanDTO) -> TreatmentPlanEntity:
    """A plan of which only the DTO is known as the row to store."""
    return TreatmentPlanEntity(
        plan_id=plan.plan_id,
        user_id=plan.user_id,
        primary_diagnosis=plan.primary_diagnosis,
        severity=plan.severity,
        stepped_care_level=SteppedCareLevel(plan.stepped_care_level),
        primary_modality=plan.primary_modality,
        adjunct_modalities=list(plan.adjunct_modalities),
        current_phase=next(phase for phase, number in _PHASE_NUMBERS.items() if number == plan.current_phase),
        total_sessions_completed=plan.sessions_completed,
        skills_acquired=list(plan.skills_acquired),
    )


class TherapyOrchestratorSettings(BaseSettings):
    """Therapy orchestrator configuration."""
    max_processing_time_ms: int = Field(default=7000)
    enable_homework_assignment: bool = Field(default=True)
    # So long after its last turn is a session ended, and the next message starts a new one. Never 0: that would end
    # the session that was just started for the message.
    session_timeout_minutes: int = Field(default=60, ge=1)
    enable_outcome_tracking: bool = Field(default=True)
    # Enable context assembly from Memory Service
    enable_context_assembly: bool = Field(default=True)
    context_assembly_timeout_ms: int = Field(default=1500)
    model_config = SettingsConfigDict(env_prefix="THERAPY_ORCHESTRATOR_", env_file=".env", extra="ignore")


class TherapyOrchestrator(ServiceBase):
    """
    Main orchestrator for therapeutic interventions.

    Coordinates session management, technique selection, intervention delivery,
    safety monitoring, and outcome tracking across evidence-based modalities.
    """

    def __init__(
        self,
        settings: TherapyOrchestratorSettings | None = None,
        technique_selector: TechniqueSelector | None = None,
        session_manager: SessionManager | None = None,
        llm_client: UnifiedLLMClient | None = None,
        event_bus: "EventBus | None" = None,
        context_assembler: "ContextAssembler | None" = None,
        unit_of_work: "UnitOfWork | None" = None,
        treatment_planner: "TreatmentPlanner | None" = None,
        homework_manager: "HomeworkManager | None" = None,
        progress_tracker: "ProgressTracker | None" = None,
        user_data_erasure: "UserDataErasure | None" = None,
        session_store: Any = None,
        crisis_publisher: "Callable[[BaseEvent], Awaitable[UUID]] | None" = None,
        crisis_retrier: "EventPublishRetrier | None" = None,
        erase_events: Callable[[UUID], Awaitable[int]] | None = None,
    ) -> None:
        self._settings = settings or TherapyOrchestratorSettings()
        self._technique_selector = technique_selector
        self._session_manager = session_manager
        self._llm_client = llm_client
        self._event_bus = event_bus
        self._context_assembler = context_assembler
        self._unit_of_work = unit_of_work
        self._treatment_planner = treatment_planner
        self._homework_manager = homework_manager
        self._progress_tracker = progress_tracker
        self._user_data_erasure = user_data_erasure
        self._session_store = session_store  # REV-16 durable Redis store (optional)
        self._crisis_publisher = crisis_publisher  # the event plane's publish: pages a clinician
        self._crisis_retrier = crisis_retrier  # goes on with a page whose first publish failed
        self._erase_events = erase_events  # deletes the event rows of a user
        self._intervention_events = asyncio.Lock()  # one at a time: the page of a crisis needs a connection too
        self._treatment_plans: OrderedDict[UUID, TreatmentPlanDTO] = OrderedDict()  # least recently used first
        # The sessions of which this process has seen the removal marker; without a store, the ones that it has removed.
        self._removed_sessions: OrderedDict[UUID, None] = OrderedDict()
        # The sessions that this process does not count on their plan any more: counted, being counted, or deleted.
        self._counted_sessions: OrderedDict[UUID, None] = OrderedDict()
        # The users whose erasure this process knows of: what they began before that time is erased (``_erased_since``).
        self._erased_users: OrderedDict[UUID, datetime] = OrderedDict()
        # The crises that no session could take, by session and user: a copy with nothing but the risk and the watch.
        self._unstored_crises: OrderedDict[tuple[UUID, UUID], SessionState] = OrderedDict()
        # The risk of a person over all their sessions here, as the store keeps it for all workers (``_share_risk``).
        self._user_risks: OrderedDict[UUID, SessionState] = OrderedDict()
        # The idle ends whose removal was sent, with their time: nobody has heard yet whether it was carried out.
        self._unanswered_ends: OrderedDict[UUID, tuple[SessionState, datetime]] = OrderedDict()
        self._sweeping = False  # ``drop_unused_sessions`` runs
        self._initialized = False
        self._stats = {
            "sessions_started": 0,
            "sessions_ended": 0,
            "messages_processed": 0,
            "techniques_applied": 0,
            "crisis_interventions": 0,
            "homework_assigned": 0,
            "llm_responses": 0,
            "llm_fallbacks": 0,
            "context_assembly_success": 0,
            "context_assembly_fallback": 0,
        }

    async def initialize(self) -> None:
        """Initialize the therapy orchestrator."""
        logger.info("therapy_orchestrator_initializing")
        self._initialized = True
        logger.info("therapy_orchestrator_initialized", settings={
            "homework_enabled": self._settings.enable_homework_assignment,
            "llm_enabled": self._llm_client is not None,
        })

    async def shutdown(self) -> None:
        """Shutdown the therapy orchestrator."""
        logger.info("therapy_orchestrator_shutting_down", stats=self._stats)
        self._initialized = False

    async def _load_session(self, session_id: UUID, *, timeout: float | None = None):
        """Fetch a session, reconciling it with the durable store (REV-16).

        When no store is configured this is exactly the in-memory lookup, so
        behavior is unchanged for the non-durable path. With a store:
          * cache MISS -> recover from the durable store (read-through) and
            hydrate the working cache;
          * cache HIT  -> ask whether the cached copy is the last write (MVP-320), and
            else re-read the durable copy and ADOPT it when it is
            strictly newer (``durable.version > cached.version``). P1-5 (Phase C
            gate): another worker may have advanced the session since this worker
            cached it, so acting on the stale (possibly risk-DOWNGRADED) cached
            copy could silently drop a concurrent escalation. ``_load_session``
            runs once at request entry, so replacing the cached object here is
            safe for in-flight mutations. The cached safety fields are merged into
            the adopted copy: they may hold an escalation that could not be stored.
            A durable copy that is not newer still gives its safety fields to the
            cached one: a re-created key starts its versions again (MVP-192).
          * session REMOVED (ended, deleted or erased, by any worker) -> None. The copy of an erased user
            is dropped with everything that this process holds of them. When this
            process removes it during the read, the caller gets the copy that it has, so that a
            running turn is still answered; that copy is neither stored nor cached.
          * cached copy that nobody can CONFIRM any more (``MAX_UNCONFIRMED_COPY_SECONDS``) -> None, but it
            stays cached and is not marked as removed: it can hold a risk that no record has.

        ``timeout`` bounds the store read in seconds; a read that fails or takes too
        long raises and leaves the cache as it was.
        """
        session = self._session_manager.get_session(session_id)
        if self._session_store is None:
            return session
        if session_id in self._removed_sessions:
            return None
        began = datetime.now(timezone.utc)
        read = self._read_stored(session_id)
        durable, removed = await (read if timeout is None else _within(read, timeout))
        # A concurrent request may have cached or replaced the session during the read.
        session = self._session_manager.get_session(session_id) or session
        known = session or durable
        if known is not None and (session_id in self._removed_sessions or self._erased_during(known.user_id, began)):
            return known
        if removed:
            self._mark_removed(session_id)
            return None
        if session is None:
            session = durable
            if session is not None:
                # Hydrate the working cache so subsequent in-request mutations
                # alias this same object.
                self._session_manager.put_session(session)
            return session
        # Cache HIT: reconcile against the durable copy so we never act on a
        # stale session another worker has advanced.
        if durable is not None:
            return self._reconcile(session, durable)
        return None if self._is_unconfirmed(session) else session

    async def run_memory_sweep(self) -> None:
        """Take unused sessions out of memory for as long as the service runs."""
        while True:
            await asyncio.sleep(MEMORY_SWEEP_SECONDS)
            try:
                await self.drop_unused_sessions()
            except Exception as e:
                logger.error("therapy_memory_sweep_failed", error_type=type(e).__name__)

    def _make_room(self) -> None:
        """Start a sweep when there are more sessions than ``MAX_CACHED_SESSIONS``; nobody waits for it."""
        if (self._session_store is not None and self._session_manager is not None and not self._sweeping
                and self._session_manager.get_active_session_count() > MAX_CACHED_SESSIONS):
            _keep_running(self.drop_unused_sessions())

    async def drop_unused_sessions(self) -> int:
        """Take the sessions out of memory that nobody has used for the pause that ends a session plus
        ``MEMORY_MARGIN_SECONDS``, and the least recently used ones beyond ``MAX_CACHED_SESSIONS``. Returns how many went.

        The next request brings a session back from the store. So one that the store does not have as it is here stays,
        or is stored first when there are too many (:meth:`_let_go`), and without a store, which only a development start
        lacks, every one stays. While the store does not answer only the limit holds, and only for sessions without a risk."""
        if self._session_store is None or self._session_manager is None or self._sweeping:
            return 0
        self._sweeping, dropped, answers = True, 0, True
        pause = self._settings.session_timeout_minutes * 60 + MEMORY_MARGIN_SECONDS
        beyond = self._session_manager.get_active_session_count() - MAX_CACHED_SESSIONS
        try:
            for session in self._session_manager.least_used_first():
                used, stored, removed = self._session_manager.last_used(session.session_id), None, False
                readable = True
                if used is None:
                    continue
                if time.monotonic() - used < (IN_USE_SECONDS if dropped < beyond else pause):
                    break  # the others were used later
                if answers:
                    try:
                        stored, removed = await _within(
                            self._read_unused(session), CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
                    except UNREADABLE_SESSION as e:  # this copy is all that anybody can read
                        readable = False
                        logger.warning("therapy_unused_session_unreadable", error_type=type(e).__name__)
                    except Exception as e:
                        logger.warning("therapy_memory_sweep_without_store", error_type=type(e).__name__)
                        answers = False  # the others would only wait for it as well
                if not answers and dropped >= beyond:
                    break
                if self._session_manager.last_used(session.session_id) == used:  # else in use again, or erased
                    with acting_as_user(session.user_id):
                        dropped += await self._let_go(session, stored, removed, answers=answers, readable=readable,
                                                      beyond_limit=dropped < beyond)
        finally:
            self._sweeping = False
        if dropped:
            logger.info("therapy_unused_sessions_dropped", count=dropped)
        return dropped

    async def _let_go(
        self, session: SessionState, stored: SessionState | None, removed: bool, *, answers: bool, readable: bool,
        beyond_limit: bool,
    ) -> bool:
        """Take one unused session out of memory, if nothing is lost with it; whether it went.

        It goes when the store has all of it. When another worker has ended or deleted it, its record first gets the risk
        that only this copy may know. Any other copy with a risk stays, however old: it may be the only one. A calm one
        goes when the store would have dropped it by now; until then an end can still make its record. After that time a
        copy that stays loses its words. ``beyond_limit`` a calm one goes at once, but it is stored first
        (:meth:`_store_unused`): what is lost is only what the store cannot take, or has lost for so long that it may have
        been removed (:meth:`_is_unconfirmed`). One whose stored copy is not
        ``readable`` stays, because nobody could bring it back. Without ``answers`` of the store nobody knows any of that,
        and only the limit counts."""
        from ..infrastructure.redis_session_repository import has_all_of
        session_id = session.session_id
        if removed or session_id in self._removed_sessions:
            try:
                await self._record_late_risk(session, CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
            except Exception as e:  # the copy still has the risk, and a later sweep tries again
                logger.error("session_record_not_corrected", session_id=str(session_id), error_type=type(e).__name__)
                return False
            return True

        def calm() -> bool:
            return known_risk(session.current_risk) == RiskLevel.NONE and not session.safety_flags

        def drop() -> bool:
            self._unanswered_ends.pop(session_id, None)  # it holds the whole session as well
            self._session_manager.drop_session(session_id)
            return True

        expired = answers and _now() - session.updated_at > timedelta(seconds=MAX_UNSTORED_COPY_SECONDS)
        if stored is not None or expired:  # its removal was not carried out, or nobody will ever confirm it
            self._unanswered_ends.pop(session_id, None)
        if (stored is not None and has_all_of(stored, session)) or (calm() and expired):
            return drop()
        if calm() and beyond_limit and readable:
            # A stored session was not removed, however old this copy is. Without one nobody could tell.
            if answers and (stored is not None or not self._is_unconfirmed(session)):
                session = session if stored is None else self._reconcile(session, stored)
                if not await self._store_unused(session):
                    return self._session_manager.last_used(session_id) is None  # removed meanwhile, or in use again
            if calm():
                return drop()
        if expired:
            session.messages.clear()
        return False

    async def _store_unused(self, session: SessionState) -> bool:
        """Store a session that is to leave the memory, if the store can take it. False when it may not be dropped any
        more: a request has used it meanwhile, or another worker has removed it."""
        used = self._session_manager.last_used(session.session_id)
        await self._persist_session(session, timeout=CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
        return self._session_manager.last_used(session.session_id) == used is not None

    async def _read_unused(self, session: SessionState) -> tuple[Any, bool]:
        """What is stored of a session, and whether a worker has removed it. Forgets a user whom another worker has erased.
        Unlike :meth:`_read_stored` always the blob: a copy that is current can still have more than was stored."""
        if await self._is_erased(session.user_id, session.started_at):
            return None, False
        stored = await _stored(self._session_store.get_session, session.session_id)
        return stored, stored is None and await self._session_store.is_removed(session.session_id)

    async def _newest_copy(self, session: Any, *, timeout: float) -> Any:
        """The session as another request, on any worker, has left it while this turn waited; ``session`` when nobody
        has a newer one, or the store does not answer within ``timeout`` seconds."""
        try:
            newest = await self._load_session(session.session_id, timeout=timeout)
        except Exception as e:
            logger.warning("session_not_read_again", session_id=str(session.session_id), error_type=type(e).__name__)
            newest = None
        return newest or self._session_manager.get_session(session.session_id) or session

    async def _read_stored(self, session_id: UUID) -> tuple[Any, bool]:
        """The stored copy of a session, and whether a worker has removed it or erased its user. The cached copy stands
        for the stored one when that has nothing more."""
        durable = self._session_manager.get_session(session_id)
        is_current = getattr(self._session_store, "is_current", None)
        if durable is None or is_current is None or not await _stored(is_current, durable):
            durable = await _stored(self._session_store.get_session, session_id)
        cached = self._session_manager.get_session(session_id)
        known = durable or cached
        if known is not None and await self._is_erased(known.user_id, known.started_at):
            return durable, True  # also what an incomplete erasure has left
        if durable is not None:
            return durable, False
        return None, await self._session_store.is_removed(session_id)

    @staticmethod
    def _is_unconfirmed(cached: Any) -> bool:
        """Whether a copy without a stored session is so old that the marker of a removal may have expired."""
        age = datetime.now(timezone.utc) - cached.updated_at
        return cached.version > 0 and age.total_seconds() > MAX_UNCONFIRMED_COPY_SECONDS

    async def _unrecorded_copy(self, session_id: UUID, user_id: UUID) -> Any:
        """The user's cached copy of a session that :meth:`_load_session` does not confirm, if there is no record of it.

        Its key has expired, or Redis has lost it, and nobody has ended the session: this copy is all that is left of
        it. With a record it was ended, by a worker whose marker has expired, and counts as removed from here on."""
        cached = self._session_manager.get_session(session_id)
        if cached is None or cached.user_id != user_id or self._is_removed(cached):
            return None
        if self._unit_of_work and await _stored(self._unit_of_work.sessions.get, session_id) is not None:
            self._mark_removed(session_id)
            return None
        return cached

    def _reconcile(self, session: Any, durable: Any) -> Any:
        """The newer one of the cached session and its durable copy, now cached, with the safety fields of both."""
        from ..infrastructure.redis_session_repository import merge_safety_fields
        if durable.version > session.version:
            merge_safety_fields(durable, session)
            self._session_manager.put_session(durable)
            return durable
        merge_safety_fields(session, durable)
        session.updated_at = max(session.updated_at, durable.updated_at)  # a re-created key can have the same version
        return session

    async def _persist_session(self, session, *, crisis: bool = False, timeout: float | None = None) -> bool:
        """Durably write-through the session with CAS-merge on the load-bearing
        safety fields (REV-16). No-op when no store is configured. False when the
        session could not be stored. A session that was removed, by any worker, is not stored, which is no
        failure: its risk goes into the record of the session instead, if it has one.

        On the NORMAL (best-effort) path no store failure fails the turn: it is
        logged, and the in-memory working copy is authoritative for the current
        request; the next turn re-persists. ``timeout`` bounds the write in seconds.

        On the CRISIS path (``crisis=True``) the write is given up after
        ``CRISIS_SESSION_STORE_TIMEOUT_SECONDS`` and every failure is raised: ``_handle_crisis``
        is the one place that turns it into ``session_persist_failed``.

        A write that broke, or whose caller went away, never leaves a raised version on the cached
        session, whatever the store did to it. With a version that Redis does not have, the next
        save would overwrite another worker's write of that same version without a merge. A version
        that is too low is safe: it leads to an adoption or a conflict, and both merge."""
        if session is None or self._erased_since(session.user_id, session.started_at):
            return True
        version, began = session.version, time.perf_counter()
        try:
            save = self._save(session)
            if crisis:
                timeout = CRISIS_SESSION_STORE_TIMEOUT_SECONDS
            try:
                await (save if timeout is None else _within(save, timeout))
            except SessionErased as e:
                self._refuse_user(session.user_id, e.until)
            except SessionRemoved:
                limit = CRISIS_SESSION_STORE_TIMEOUT_SECONDS
                if timeout is not None and not crisis:
                    limit = min(limit, timeout - (time.perf_counter() - began))
                await self._record_late_risk(session, limit)
        except BaseException as e:
            # The lower of the two: the store may have rebased the session, down or up, before the write broke.
            session.version = min(session.version, version)
            if crisis or not isinstance(e, Exception):
                raise
            logger.error("session_persist_failed", session_id=str(session.session_id), error_type=type(e).__name__)
            return False
        return True

    async def _save(self, session: Any) -> None:
        """Write the session; ``SessionRemoved`` when any worker has removed it, ``SessionErased`` when its user is erased."""
        if session.session_id in self._removed_sessions:
            raise SessionRemoved(session.session_id)
        if self._session_store is None:
            session.updated_at = _now()  # as the store does: the pause after the last turn counts from here
            return
        await self._session_store.save_session_cas_merge(session)
        self._unanswered_ends.pop(session.session_id, None)  # the session is there, and its next end sends the event

    def _is_removed(self, session: Any) -> bool:
        """True when this process knows that the session has been ended, deleted or erased."""
        return (session.session_id in self._removed_sessions
                or self._erased_since(session.user_id, session.started_at))

    def _erased_since(self, user_id: UUID, moment: datetime) -> bool:
        """Whether this process knows that what the user began at ``moment`` is erased: everything from before the
        erasure, and all that comes in the ``ERASURE_LOCK_SECONDS`` after it."""
        until = self._erased_users.get(user_id)
        return until is not None and moment < until

    def _erased_during(self, user_id: UUID, began: datetime) -> bool:
        """Whether the user was erased after ``began``."""
        return self._erased_since(user_id, began + timedelta(seconds=ERASURE_LOCK_SECONDS))

    async def _is_erased(self, user_id: UUID, moment: datetime) -> bool:
        """:meth:`_erased_since`, for an erasure by any worker. The event of an erasure reaches one worker only; the
        others learn of it here, or from a refused write. Raises the error of a store that does not answer."""
        if self._session_store is not None and not self._erased_since(user_id, moment):
            until = await _stored(self._session_store.erased_until, user_id)
            if until is not None:
                self._refuse_user(user_id, until)
        return self._erased_since(user_id, moment)

    async def _is_known_erased(self, user_id: UUID) -> bool:
        """Whether the user is refused now. False when nobody can say: the writes ask again."""
        now = datetime.now(timezone.utc)
        try:
            return await _within(self._is_erased(user_id, now), CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
        except Exception as e:
            logger.warning("therapy_erasure_marker_not_read", error_type=type(e).__name__)
            return self._erased_since(user_id, now)

    async def _publish(self, event: Any) -> bool:
        """Publish a domain event. False when its user was erased before that was done, by any worker: the erasure may
        have deleted their event rows before this one was stored, so they are deleted once more."""
        await self._event_bus.publish(event)
        if not await self._is_known_erased(event.user_id):
            return True
        await self._erase_event_rows(event.user_id)
        return False

    async def _erase_event_rows(self, user_id: UUID) -> None:
        if self._erase_events is not None:
            try:
                with acting_as_user(user_id):
                    await self._erase_events(user_id)
            except Exception as e:  # a repeated erasure deletes them
                logger.error("therapy_event_rows_not_erased", error_type=type(e).__name__)

    async def _tell_intervention(self, event: Any) -> None:
        """Publish the event of a delivered intervention, which analytics counts (WS-11.F7). Nobody waits for it, and one
        that takes too long is lost."""
        async def in_turn() -> None:
            async with self._intervention_events:
                if not self._erased_since(event.user_id, event.timestamp):
                    await self._publish(event)

        try:
            await _within(in_turn(), INTERVENTION_EVENT_SECONDS)
        except Exception as e:
            logger.warning("therapy_intervention_event_lost", error_type=type(e).__name__)
            if await self._is_known_erased(event.user_id):  # by any worker, and it may be stored all the same
                await self._erase_event_rows(event.user_id)
        finally:
            self._forget_refused(event.user_id)  # the request is over: the bus must not remember an erased user

    def _refuse_user(self, user_id: UUID, until: datetime) -> None:
        """Take note of an erasure, and forget the user if it is news: later on they may have a new session."""
        known = self._erased_users.get(user_id)
        if known is None or known < until:
            _keep_latest(self._erased_users, user_id, until, MAX_ERASED_USERS)
            self._forget_user(user_id, until)

    def _forget_refused(self, user_id: UUID) -> None:
        """At the end of a request: what it has put into memory after its user was erased goes as well."""
        until = self._erased_users.get(user_id)
        if until is not None and datetime.now(timezone.utc) < until:
            self._forget_user(user_id, until)

    def _forget_user(self, user_id: UUID, before: datetime) -> None:
        """Drop everything that this process holds of an erased user; of the sessions those that began ``before``."""
        if self._session_manager:
            self._session_manager.purge_user(user_id, before)
        for plan_id in [pid for pid, plan in self._treatment_plans.items() if plan.user_id == user_id]:
            del self._treatment_plans[plan_id]
        for key in [key for key in self._unstored_crises if key[1] == user_id]:
            del self._unstored_crises[key]
        self._user_risks.pop(user_id, None)
        for session_id in [sid for sid, (session, _) in self._unanswered_ends.items() if session.user_id == user_id]:
            del self._unanswered_ends[session_id]
        for part in (self._treatment_planner, self._homework_manager, self._technique_selector,
                     self._progress_tracker, self._event_bus):
            if part is not None:
                part.purge_user(user_id)
        if self._context_assembler is not None:
            self._context_assembler.clear_cache(user_id=user_id)  # also keeps a request under way from filling it

    async def purge_user_caches(self, user_id: UUID) -> None:
        """Forget an erased user, and take nothing of them for ``ERASURE_LOCK_SECONDS``. Safe to repeat.

        The ``purge_caches`` of the erasure consumer (IF-16). A crisis page that is under way goes on."""
        self._refuse_user(user_id, erasure_lock_end())

    def _mark_removed(self, session_id: UUID) -> asyncio.Task[Any] | None:
        """Take note that a session is gone. The first note of an idle end that this worker has sent is followed by
        :meth:`_follow_idle_end`, however late it comes; that task is returned."""
        _keep_latest(self._removed_sessions, session_id, None, MAX_REMOVAL_MARKS)
        ended = self._unanswered_ends.pop(session_id, None)
        return _keep_running(self._follow_idle_end(*ended)) if ended is not None else None

    async def _look_for_removal(self, session_id: UUID) -> None:
        """Ask whether the removal of an idle session was carried out, when its reply did not come. Never raises:
        without an answer the next request for the session finds out."""
        try:
            if await _within(self._session_store.is_removed(session_id), CRISIS_SESSION_STORE_TIMEOUT_SECONDS):
                self._mark_removed(session_id)
        except Exception as e:
            logger.warning("therapy_idle_end_not_confirmed", session_id=str(session_id), error_type=type(e).__name__)

    def _forget(self, session_id: UUID) -> None:
        """Drop the cached copy of a removed session, once nothing in it is missing in the record."""
        self._mark_removed(session_id)
        if self._session_manager:
            self._session_manager.delete_session(session_id)

    async def _record_late_risk(self, session: Any, timeout: float) -> None:
        """Take what a turn knows of a removed session into its record, within ``timeout`` seconds.

        When that fails, the cached session keeps it for the next request on this worker."""
        self._mark_removed(session.session_id)
        cached = self._session_manager.get_session(session.session_id) or session
        if any(s.safety_flags or known_risk(s.current_risk) != RiskLevel.NONE for s in (session, cached)):
            await _within(self._raise_record(
                session.session_id, session.current_risk, session.safety_flags, copy=session), timeout)
        self._forget(session.session_id)

    async def _raise_record(
        self, session_id: UUID, risk: Any = RiskLevel.NONE, flags: Iterable[str] = (), *, removed: bool = True,
        caller: UUID | None = None, copy: SessionState | None = None,
    ) -> bool:
        """:meth:`_raise_record_once`, a few times more when a call breaks: another writer can have finished between its
        read and its write, so the record can be too low until the look after the write has succeeded.

        Only calls that break soon are tried again (``RECORD_RETRY_SECONDS``): ends and deletes have no other limit."""
        began = time.perf_counter()
        for pause in RECORD_RETRY_PAUSES_SECONDS:
            try:
                return await self._raise_record_once(
                    session_id, risk, flags, removed=removed, caller=caller, copy=copy)
            except _FlagsNotStored:  # another try reads no more
                raise
            except Exception as e:
                if time.perf_counter() - began + pause > RECORD_RETRY_SECONDS:
                    raise
                logger.warning("session_record_retry", session_id=str(session_id), error_type=type(e).__name__)
                await asyncio.sleep(pause)
        return await self._raise_record_once(session_id, risk, flags, removed=removed, caller=caller, copy=copy)

    async def _correct_failed_end(self, session_id: UUID) -> None:
        """An end has failed, maybe after a write of its record that has lowered the risk; never raises.

        When Redis answers, the marker tells what the record needs. Otherwise only the cached copy may know of a turn
        that has raised the risk since. The session stays live unless it has been removed."""
        for removed in (True, False):
            try:
                await _within(self._raise_record(session_id, removed=removed), CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
                return
            except Exception as e:  # the caller gets the error of the end
                logger.error("session_record_not_corrected", session_id=str(session_id), error_type=type(e).__name__)

    async def _raise_record_once(
        self, session_id: UUID, risk: Any, flags: Iterable[str], *, removed: bool, caller: UUID | None,
        copy: SessionState | None,
    ) -> bool:
        """Raise the record of a session to ``risk`` and ``flags`` and to those of the cached copy; never create a
        record, and never write one after an erasure. False when the session was erased, or its user.

        Several workers can write the record at the same time, and the last write wins. So each of them first raises
        the marker in Redis to what it knows, then reads the record, and repeats this after its write until the record
        has all that the marker holds. Without ``removed`` there may be no marker, and no Redis either. A ``caller``
        who may not be the owner of the session changes nothing, unless the marker or the record says that they are.
        The marker also gets the crisis watch of ``copy`` and of the cached copy: the stored one need not have had it."""
        from ..infrastructure.redis_session_repository import max_risk
        if caller is not None:
            owner = await self._session_store.is_owner(session_id, caller) if self._session_store is not None else None
            if owner is None and self._unit_of_work is not None:
                record = await _stored(self._unit_of_work.sessions.get, session_id)
                owner = record is not None and record.user_id == caller
            if not owner:
                return True
        while True:
            cached = self._session_manager.get_session(session_id) if self._session_manager else None
            if cached is not None:
                risk, flags = max_risk(risk, cached.current_risk), [*flags, *cached.safety_flags]
            risk, flags = known_risk(risk), [flag for flag in dict.fromkeys(flags) if flag in CATEGORIES]
            if removed and self._session_store is not None:
                marked = await self._session_store.raise_removed(
                    session_id, risk, flags, [known for known in (copy, cached) if known is not None])
                if marked is None:
                    return False
                risk, flags = marked
            if self._unit_of_work is None or (risk == RiskLevel.NONE and not flags):
                return True
            try:
                record = await _stored(self._unit_of_work.sessions.get, session_id)
            except UNREADABLE_SESSION as e:  # without its key only the risk, which is in clear text, can go up
                logger.error("session_record_unreadable", session_id=str(session_id), error_type=type(e).__name__,
                             flags_not_stored=len(flags))
                try:
                    await _stored(self._unit_of_work.sessions.raise_risk, session_id, risk)
                except SessionErased as erased:
                    if cached is not None:
                        self._refuse_user(cached.user_id, erased.until)
                    return False
                if flags:
                    raise _FlagsNotStored("the record of the session cannot be decrypted") from e
                return True
            if record is None or self._erased_since(record.user_id, record.started_at):
                return True
            raised = replace(record, current_risk=max_risk(record.current_risk, risk),
                             safety_flags=[*record.safety_flags, *(f for f in flags if f not in record.safety_flags)])
            if raised.next_session_focus and has_suicide_risk(raised):
                raised.next_session_focus = self._next_focus(raised)  # it may name a skill
            if raised == record:
                return True
            try:
                await _stored(self._unit_of_work.sessions.save, raised)
            except SessionErased as e:
                self._refuse_user(raised.user_id, e.until)
                return False
            risk, flags = raised.current_risk, raised.safety_flags

    def _cached_plan(self, plan_id: UUID, user_id: UUID) -> TreatmentPlanDTO | None:
        """The cached plan, if it is the user's own: row level security does not cover the cache."""
        plan = self._treatment_plans.get(plan_id)
        if plan is None or plan.user_id != user_id:
            return None
        self._treatment_plans.move_to_end(plan_id)
        return plan

    def _cache_plan(self, plan: TreatmentPlanDTO) -> None:
        _keep_latest(self._treatment_plans, plan.plan_id, plan, MAX_CACHED_PLANS)

    async def _get_plan(
        self, plan_id: UUID, user_id: UUID, *, timeout: float | None = None, newest: bool = False
    ) -> TreatmentPlanDTO | None:
        """The user's treatment plan, from the cache or else from the repository (MVP-190).

        None when there is no such plan or it belongs to another user. ``timeout`` bounds the repository
        read in seconds; a read that fails or takes too long raises, because the plan may well exist.
        ``newest`` asks the repository first: another worker may have counted a session on the plan.
        """
        plan = self._cached_plan(plan_id, user_id)
        if self._unit_of_work is None or (plan is not None and not newest):
            return plan
        began = datetime.now(timezone.utc)
        read = _stored(self._unit_of_work.treatment_plans.get, plan_id)
        entity = await (read if timeout is None else _within(read, timeout))
        if entity is None:
            return plan
        plan = self._treatment_plan_to_dto(entity, plan_id)
        if not self._erased_since(plan.user_id, began):
            self._cache_plan(plan)
        # Only the dev store, without row level security, returns another user's plan: cached, its id is taken.
        return plan if plan.user_id == user_id else None

    async def _plan_to_start_on(self, plan_id: UUID, user_id: UUID) -> TreatmentPlanDTO | None:
        """The user's plan as it is stored now: another worker may have raised its level of care. A start goes on with
        the cached one when the repository does not answer."""
        if self._cached_plan(plan_id, user_id) is None:
            return await self._get_plan(plan_id, user_id)
        try:
            return await self._get_plan(
                plan_id, user_id, timeout=CRISIS_SESSION_STORE_TIMEOUT_SECONDS, newest=True)
        except Exception as e:
            logger.warning("treatment_plan_not_read_again", plan_id=str(plan_id), error_type=type(e).__name__)
            return self._cached_plan(plan_id, user_id)

    async def _change_plan(
        self, plan_id: UUID, change: Callable[[TreatmentPlanEntity], bool], *, ended_session: UUID | None = None
    ) -> TreatmentPlanEntity | None:
        """Let ``change`` alter the stored plan, and store it if that returns True. Returns the plan as it is then, None
        when it has no row.

        Postgres does it under a lock of the row, so that no other change is lost, and only once for an
        ``ended_session``, whichever worker asks. The memory repositories have one process, and ``_counted_sessions``."""
        plans = self._unit_of_work.treatment_plans
        if hasattr(plans, "change"):
            return await _stored(plans.change, plan_id, change, ended_session=ended_session)
        plan = await _stored(plans.get, plan_id)
        if plan is not None and change(plan):
            await _stored(plans.save, plan)
        return plan

    async def _plan_with_stated(
        self, plan: TreatmentPlanDTO, severity: SeverityLevel | None, phq9_score: int | None, began: datetime
    ) -> TreatmentPlanDTO:
        """The plan of a start that ``began`` then, with the severity and the score that its caller stated, also when it
        was made long before. Raises when that cannot be stored, as for a new plan: a referral must not be lost."""
        def change(entity: TreatmentPlanEntity) -> bool:
            return (entity.user_id == plan.user_id and not self._erased_since(plan.user_id, began)
                    and _take_stated(entity, severity, phq9_score))

        entity = await self._change_plan(plan.plan_id, change) if self._unit_of_work else None
        if entity is None or entity.user_id != plan.user_id:
            entity = _entity_from_dto(plan)
            change(entity)
        stated = self._treatment_plan_to_dto(entity, plan.plan_id)
        if stated.stepped_care_level > plan.stepped_care_level:
            logger.info("therapy_care_level_raised", plan_id=str(plan.plan_id), old=plan.stepped_care_level,
                        new=stated.stepped_care_level)
        return stated

    async def _newest_plan(self, user_id: UUID) -> TreatmentPlanDTO | None:
        """The user's newest active plan in the repository."""
        if self._unit_of_work is None:
            return None
        began = datetime.now(timezone.utc)
        entities = await _stored(self._unit_of_work.treatment_plans.get_active_by_user, user_id)
        if not entities:
            return None
        newest = max(entities, key=lambda entity: entity.created_at)
        plan = self._treatment_plan_to_dto(newest, newest.plan_id)
        if not self._erased_since(user_id, began):
            self._cache_plan(plan)
        return plan

    def _is_taken(self, plan_id: UUID, user_id: UUID) -> bool:
        """True when the cache holds another user's plan under this id: a new one would replace it."""
        cached = self._treatment_plans.get(plan_id)
        return cached is not None and cached.user_id != user_id

    async def _plan_for_taken_id(self, taken_id: UUID, user_id: UUID) -> tuple[TreatmentPlanDTO | None, UUID]:
        """The user's own plan to use when ``taken_id`` is another user's, if there is one, and the id for a new one.

        That id is made from both ids: simultaneous starts then write one row, as they do under a free id. It is
        random only when it is taken as well.
        """
        second_id = uuid5(taken_id, str(user_id))
        plan = await self._newest_plan(user_id) or await self._get_plan(second_id, user_id)
        return plan, uuid4() if self._is_taken(second_id, user_id) else second_id

    async def _add_plan(self, entity: TreatmentPlanEntity) -> TreatmentPlanEntity:
        """Store a plan that has no row, and return it, or the user's plan that got this id meanwhile: a simultaneous
        start can have stored it, with a referral. Raises ``UniqueViolationError`` when the id is another user's."""
        plans = self._unit_of_work.treatment_plans
        if hasattr(plans, "add"):
            return await _stored(plans.add, entity)
        stored = await _stored(plans.get, entity.plan_id)
        if stored is None:
            return await _stored(plans.save, entity)
        if stored.user_id != entity.user_id:
            raise UniqueViolationError("the id of the plan is taken")
        return stored

    async def _store_new_plan(
        self, plan: TreatmentPlanDTO, entity: TreatmentPlanEntity, requested_id: UUID, began: datetime
    ) -> TreatmentPlanDTO:
        """Store a new plan and return the user's plan to use: another one when the id is taken (MVP-193), or when a
        simultaneous start was faster.

        Row level security hides another user's row, so only the refused insert shows that its id is taken. The
        same refusal under a random id has another cause (no RLS user, no grant), and raises. Nothing more is stored
        for a user who was erased after the start ``began``: the caller refuses the plan.
        """
        second_id = uuid5(requested_id, str(entity.user_id))
        while True:
            try:
                stored = await self._add_plan(entity)
                return plan if stored is entity else self._treatment_plan_to_dto(stored, stored.plan_id)
            except (InsufficientPrivilegeError, UniqueViolationError):
                if entity.plan_id not in (requested_id, second_id):
                    raise
            own, new_id = await self._plan_for_taken_id(requested_id, entity.user_id)
            if own is not None or self._erased_since(entity.user_id, began):
                return own or plan
            if entity.plan_id == second_id:
                new_id = uuid4()
            plan, entity = plan.model_copy(update={"plan_id": new_id}), replace(entity, plan_id=new_id)

    async def start_session(self, user_id: UUID, treatment_plan_id: UUID, context: dict[str, Any]) -> SessionStartResult:
        """Start new therapy session, on the requested treatment plan or, when that id is another user's, on a plan
        of the caller's own: the result carries the id of the plan in use. Fails for an erased user, also when the
        erasure comes meanwhile, and leaves nothing of them."""
        try:
            return await self._start_session(user_id, treatment_plan_id, context)
        finally:
            self._forget_refused(user_id)
            self._make_room()

    async def _start_session(self, user_id: UUID, treatment_plan_id: UUID, context: dict[str, Any]) -> SessionStartResult:
        from ..infrastructure.redis_session_repository import take_risk
        self._stats["sessions_started"] += 1
        start_time = time.perf_counter()
        if not self._session_manager:
            return SessionStartResult.failure("Session manager not initialized", "SESSION_MANAGER_NOT_INITIALIZED")
        severity, phq9_score, modality = _stated_severity(context), _stated_phq9(context), _stated_modality(context)
        plan_id, began = treatment_plan_id, datetime.now(timezone.utc)
        if await self._is_known_erased(user_id):
            return SessionStartResult.failure("The user was erased", "SESSION_NOT_FOUND")
        treatment_plan = await self._plan_to_start_on(plan_id, user_id)
        if not treatment_plan and self._is_taken(plan_id, user_id):
            treatment_plan, plan_id = await self._plan_for_taken_id(plan_id, user_id)
        if not treatment_plan and not self._erased_since(user_id, began):
            if self._treatment_planner:
                plan = self._treatment_planner.create_plan(
                    user_id=user_id,
                    diagnosis=_stated_diagnosis(context),
                    severity=severity,
                    modality=modality,
                    phq9_score=phq9_score,
                    initial_goals=context.get("initial_goals"),
                )
                treatment_plan = self._treatment_plan_to_dto(plan, plan_id)
                entity = _entity_from_planner(plan, plan_id)
            else:
                treatment_plan = self._create_mock_treatment_plan(user_id, plan_id, context)
                entity = replace(_entity_from_dto(treatment_plan), baseline_phq9=phq9_score, latest_phq9=phq9_score)
            # Stored before the session starts: the record of the session has a foreign key to it, so a
            # plan that cannot be stored fails the start and not, much later, the end.
            if self._unit_of_work:
                try:
                    treatment_plan = await self._store_new_plan(treatment_plan, entity, treatment_plan_id, began)
                except SessionErased as e:
                    self._refuse_user(user_id, e.until)
        if (severity is not None or phq9_score is not None) and not self._erased_since(user_id, began):
            # Also after a new plan was stored: the start may have got another one, which was there before.
            try:
                treatment_plan = await self._plan_with_stated(treatment_plan, severity, phq9_score, began)
            except SessionErased as e:
                self._refuse_user(user_id, e.until)
        recorded = await self._number_after_records(user_id)
        person = SessionState(user_id=user_id)
        sharing = _keep_running(self._share_risk(person))  # next to the counter, so that a silent store costs no more
        number = max(recorded, await self._number_after_counter(user_id, CRISIS_SESSION_STORE_TIMEOUT_SECONDS))
        await sharing
        handed_on = await self._handed_on_sessions(user_id)  # last: nothing may wait between this and the session
        erased = SessionStartResult.failure("Treatment plan erased during the start", "TREATMENT_PLAN_NOT_FOUND")
        if self._erased_since(user_id, began):
            # The erasure deletes the plan's row: a session on it could answer no turn and could never be ended.
            return erased
        self._cache_plan(treatment_plan)
        session_id, session = (
            self._take_handed_on(handed_on, treatment_plan.plan_id, recorded, number)
            or self._session_manager.create_session(
                user_id=user_id, treatment_plan_id=treatment_plan.plan_id, context=context, session_number=number))
        for other in (*handed_on, person):
            if other is not session:
                take_risk(session, other)
        if treatment_plan.plan_id != treatment_plan_id:
            logger.warning("treatment_plan_id_taken", session_id=str(session_id))
        initial_message = ResponseGenerator.generate_initial_message(session.session_number, treatment_plan)
        suggested_agenda = ResponseGenerator.generate_suggested_agenda(treatment_plan, session.session_number)
        self._session_manager.transition_phase(session_id=session_id, target_phase=SessionPhase.OPENING, trigger="session_start")
        session.agenda_items = list(suggested_agenda)
        # REV-16: persist the new session durably so a later message on any worker
        # (or after a restart) recovers it via read-through.
        await self._persist_session(session)
        if self._erased_since(user_id, began):
            return erased
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        logger.info("session_start_completed", session_id=str(session_id), duration_ms=duration_ms)

        # Publish session started event
        if self._event_bus:
            from ..events import SessionStartedEvent
            event = SessionStartedEvent.create(
                session_id=session_id,
                user_id=user_id,
                treatment_plan_id=treatment_plan.plan_id,
                session_number=session.session_number,
            )
            if not await self._publish(event):
                return erased

        return SessionStartResult(
            session_id=session_id, treatment_plan_id=treatment_plan.plan_id, session_number=session.session_number,
            initial_message=initial_message, suggested_agenda=suggested_agenda, loaded_context=True,
        )

    async def _number_after_records(self, user_id: UUID) -> int:
        """The number after the highest one in the user's records (MVP-318). Raises when they cannot be read within
        ``NUMBER_READ_SECONDS``."""
        if self._unit_of_work is None:
            return 1
        return await _within(_stored(self._unit_of_work.sessions.next_session_number, user_id), NUMBER_READ_SECONDS)

    async def _number_after_counter(self, user_id: UUID, timeout: float) -> int:
        """The number after the counter of the session store, which also knows the live sessions; 1 when it does not
        answer within ``timeout`` seconds. Never raises."""
        if not hasattr(self._session_store, "get_session_count"):
            return 1
        try:
            return 1 + await _within(self._session_store.get_session_count(user_id), timeout)
        except Exception as e:
            logger.warning("therapy_session_count_not_read", error_type=type(e).__name__)
            return 1

    async def process_message(
        self,
        session_id: UUID,
        user_id: UUID,
        message: str,
        conversation_history: list[dict[str, str]],
        *,
        turn_id: UUID | None = None,
        outbound_headers: Mapping[str, str] | None = None,
        locale: str | None = None,
        reported_risk: RiskLevel | None = None,
        chat_session_id: UUID | None = None,
        reported_watch: CrisisWatchReport | None = None,
        watch_unknown: bool = False,
    ) -> TherapyMessageResult:
        """
        Process user message in therapy session.

        Args:
            session_id: Session identifier
            user_id: User identifier
            message: User message
            conversation_history: Conversation context
            turn_id: Correlation id of the turn's crisis event; a new one when missing
            outbound_headers: Headers for the call to the memory service; without ``Authorization`` it is not made
            locale: Locale of the user's access token (D-29); None means en-US
            reported_risk: The level that the safety service found in the message; None when the caller did not say
            chat_session_id: The id under which the memory service has the turns of this chat; None when the caller
                did not say. The memory service then hears of no session at all: it does not know the one of therapy
            reported_watch: The crisis watch of this chat while it runs, also after a crisis that therapy never saw
            watch_unknown: The caller could not read whether a watch runs. Only this turn is then as strict as in one

        Returns:
            TherapyMessageResult with response and state updates. A turn whose user is erased meanwhile is still
            answered, but nothing of it stays. An unexpected error is raised only for a turn below ELEVATED that
            falls into no crisis watch; any other gets a safe answer with the crisis resources (D-06)
        """
        # The screen runs before any I/O, and every result carries what it found.
        turn = _Turn(screen_therapy_message(message), unknown=watch_unknown)
        if level_rank(known_risk(reported_risk or RiskLevel.NONE)) >= level_rank(RiskLevel.ELEVATED):
            turn.reported = known_risk(reported_risk)
        if reported_watch is not None:
            turn.told, turn.told_since = risk_of_watch(user_id, reported_watch), reported_watch.started_at
        turn_id, start_time = turn_id or uuid4(), time.perf_counter()
        if opened_windows(turn.risk) or turn.told is not None:
            turn.sharing.append(_keep_running(self._share_turn_risk(user_id, turn)))
        try:
            return await self._process_message(
                session_id, user_id, message, conversation_history, turn_id=turn_id,
                outbound_headers=outbound_headers, locale=locale, turn=turn, chat_session_id=chat_session_id)
        except Exception as e:
            if not turn.watched and level_rank(turn.level) < level_rank(RiskLevel.ELEVATED):
                raise
            logger.error("therapy_turn_failed", session_id=str(session_id), error_type=type(e).__name__)
            FAILED_TURNS.labels(level=turn.screen.level.value).inc()
            return await self._answer_failed_turn(session_id, user_id, turn, turn_id, shown_locale(locale), start_time)
        finally:
            for sharing in turn.sharing:
                await asyncio.shield(sharing)
            self._forget_refused(user_id)
            self._make_room()

    async def take_risk_report(
        self, user_id: UUID, chat_session_id: UUID, level: RiskLevel, flags: Iterable[str], message_at: datetime,
    ) -> Literal["recorded", "erased", "not_stored"]:
        """
        Take a risk that the orchestrator saw in a message that therapy did not get (WS-15.F6).

        It goes into the risk of the person as a message of ``message_at`` would, so a late or a repeated report starts
        nothing again. A therapy session of that chat that was there at that time is the one in which the risk was seen
        (:meth:`_take_risk_of_person`), as with the watch that comes with a message. It makes no session and pages nobody.

        Args:
            user_id: The person
            chat_session_id: The id under which the memory service has the turns of the chat
            level: What the orchestrator found in the message
            flags: Its category codes
            message_at: The time of the message; one in the future counts as now

        Returns:
            ``erased`` when the user was erased since: nothing of the report stays. ``not_stored`` when the store does
            not answer: this worker goes by the report all the same, and the caller has to send it again
        """
        moment = min(message_at, _now())
        try:
            erased = await _within(self._is_erased(user_id, moment), CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
        except Exception as e:
            logger.warning("therapy_erasure_marker_not_read", error_type=type(e).__name__)
            erased = self._erased_since(user_id, moment)
        if erased:
            return "erased"
        screen = ScreenResult(level=level, categories=frozenset(flags), rule_ids=(), negated_rule_ids=(),
                              lexicon_version=LEXICON_VERSION)
        if not opened_windows(screen):
            return "recorded"  # neither the level nor a flag changes the therapy
        try:
            person = SessionState(user_id=user_id, started_at=moment, risk_chats={chat_session_id: moment})
            self._apply_screen(person, screen, moment + timedelta(seconds=CRISIS_WATCH_SECONDS))
            stored = await self._share_risk(person)
            if self._erased_since(user_id, moment):
                return "erased"
            return "recorded" if stored else "not_stored"
        finally:
            self._forget_refused(user_id)

    async def _process_message(
        self, session_id: UUID, user_id: UUID, message: str, conversation_history: list[dict[str, str]], *,
        turn_id: UUID, outbound_headers: Mapping[str, str] | None, locale: str | None, turn: _Turn,
        chat_session_id: UUID | None,
    ) -> TherapyMessageResult:
        self._stats["messages_processed"] += 1
        start_time = time.perf_counter()
        resolved_locale = shown_locale(locale)
        # A normal turn answers by ``deadline``, whatever the store, memory and the LLM do. Everything up to
        # the reply of the LLM ends ``reserve`` earlier (half of the time, when a setting allows under 2 s).
        time_allowed = self._settings.max_processing_time_ms / 1000
        deadline = start_time + time_allowed
        reserve = min(FINAL_PERSIST_RESERVE_SECONDS, time_allowed / 2)

        def time_left() -> float:
            return deadline - reserve - time.perf_counter()

        screen, degraded = turn.screen, turn.degraded
        risk_categories = sorted(screen.categories)
        is_crisis = screen.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
        # The cached session knows of the risk at once: it can end while this turn waits for its page.
        cached = self._session_manager.get_session(session_id) if self._session_manager else None
        kept = self._unstored_crises.get((session_id, user_id))
        for known in (cached, kept, self._user_risks.get(user_id), turn.told):
            if known is not None and known.user_id == user_id:
                turn.watched = turn.watched or watch_runs(known)
                turn.windows |= {known.crisis_watch_until, known.checkin_until}
        if cached is not None and cached.user_id == user_id:
            self._apply_screen(cached, turn.risk, turn.until)
        # The page goes out before the session checks: none of them may lose it.
        turn.paged = True
        degraded += await self._publish_crisis(user_id, session_id, screen, turn_id)

        def failure(error: str, error_code: str) -> TherapyMessageResult:
            if turn.watched:
                self._raise_low(user_id, turn)
            result = TherapyMessageResult.failure(
                error, error_code, risk_level=turn.screen.level, risk_categories=risk_categories
            )
            result.degraded, result.crisis_watch = degraded, turn.in_watch
            return result

        if not self._session_manager:
            return failure("Session manager not initialized", "SESSION_MANAGER_NOT_INITIALIZED")

        try:
            session = await self._load_session(
                session_id, timeout=CRISIS_SESSION_STORE_TIMEOUT_SECONDS if is_crisis else time_left()
            )
        except Exception as e:
            logger.error("session_store_unavailable", session_id=str(session_id), error_type=type(e).__name__)
            session = self._session_manager.get_session(session_id)
            unknown = session is None and session_id not in self._removed_sessions
            unreadable = isinstance(e, UNREADABLE_SESSION)
            degraded.append(SESSION_STORE_UNAVAILABLE)
            if unknown and not is_crisis and not unreadable:
                raise
            if unknown and not is_crisis:
                turn.unknown = True  # nobody can read what it holds
                # Its key is lost, or it has a value that this release does not know (WS-15.F7). The next message would
                # fail in the same way for as long as the key in Redis lives. So the caller is told to start another
                # session; what is stored stays as it is, and the next one gets the risk of the person as after any end.
                await self._hand_on_risk_of_person(user_id, timeout=min(IDLE_END_SECONDS, time_left()))
                return failure(f"Session {session_id} cannot be read", "SESSION_NOT_FOUND")
            if unknown:
                # The session may well exist. The crisis reply needs nothing from it.
                return await self._handle_crisis(
                    session_id, None, screen, degraded, resolved_locale, start_time, user_id=user_id)
        if not session:
            # This worker may still hold something else of a user whom another worker has erased.
            erased = await self._is_known_erased(user_id)
            # A copy that is still cached was removed, or nobody can confirm it.
            removed = (session_id in self._removed_sessions
                       or self._session_manager.get_session(session_id) is not None)
            waits = (session_id, user_id) in self._unstored_crises  # its record can outlive the marker of its removal
            recorded = erased or not (removed or waits) or await self._record_refused_turn(session_id, user_id, screen)
            if not recorded:
                degraded.append(SESSION_PERSIST_FAILED)
            if is_crisis and (removed or erased):
                # The session was taken away, maybe during this turn. The crisis reply needs nothing from it. The
                # reply is the same for every caller, so the owner does not matter.
                return await self._handle_crisis(
                    session_id, None, screen, degraded, resolved_locale, start_time, user_id=user_id)
            kept = self._unstored_crises.get((session_id, user_id))
            # What came while the record was written waits for the next message.
            if (kept is not None and recorded and not watch_has_time(kept)
                    and kept.checkin_until in turn.windows):
                del self._unstored_crises[session_id, user_id]
            if erased:  # nobody can say any more whether a watch was running
                turn.watched, turn.unknown = False, True
            else:
                await self._look_for_watch(session_id, user_id, turn, timeout=None if is_crisis else time_left())
            return failure(f"Session {session_id} not found", "SESSION_NOT_FOUND")

        if session.user_id != user_id:
            await self._look_for_watch(session_id, user_id, turn, timeout=None if is_crisis else time_left())
            return failure("User ID mismatch for session", "USER_ID_MISMATCH")

        self._take_unstored_crisis(session)
        session.chat_session_id = chat_session_id or session.chat_session_id
        # A crisis starts its own watch. Any other message is judged by what the person has said in any of their sessions:
        # by what this worker knows of it, also when the store has just failed, and by what the store knows.
        self._take_user_risk(session)
        risk_known = is_crisis or (SESSION_STORE_UNAVAILABLE not in degraded and await self._share_risk(
            session, timeout=min(CRISIS_SESSION_STORE_TIMEOUT_SECONDS, time_left())))
        screen = self._screen_session(session, turn)  # before an end: the caller may not get as far as to send it again
        # A crisis is answered at once, in the session that is there: it is in use again.
        if not is_crisis and SESSION_STORE_UNAVAILABLE not in degraded and self._is_idle(session):
            if await self._end_idle_session(session_id, user_id, timeout=min(IDLE_END_SECONDS, time_left())):
                # The caller starts the next session, which has the risk and the watch, and sends the message again.
                return failure(f"Session {session_id} has ended after a pause", "SESSION_NOT_FOUND")
            session = self._session_manager.get_session(session_id) or session
            screen = self._screen_session(session, turn)
        turn.windows |= {session.crisis_watch_until, session.checkin_until}
        self._session_manager.update_state(session_id, {"messages": {"role": "user", "content": message}})

        if is_crisis:
            return await self._handle_crisis(session_id, session, screen, degraded, resolved_locale, start_time)
        if session.current_phase == SessionPhase.POST_SESSION or (
                session.current_phase == SessionPhase.CLOSING and not turn.in_watch):
            # The user goes on. Only a crisis keeps the session in CLOSING, as long as its watch runs.
            self._session_manager.transition_phase(session_id, SessionPhase.WORKING, trigger="user_goes_on")
        # Store the screened turn now: what follows can end the turn early, or wait while a
        # concurrent request replaces the cached session, and either would lose the risk.
        stored = await self._persist_session(session, timeout=time_left())
        if not stored:
            degraded.append(SESSION_PERSIST_FAILED)

        # Assemble context from Memory Service if enabled; the turn goes on without it
        pinned_context: list[dict[str, str]] = []
        if self._settings.enable_context_assembly and self._context_assembler:
            try:
                memory_context = await _within(
                    self._context_assembler.assemble(
                        user_id=user_id, session_id=chat_session_id, current_message=message, headers=outbound_headers
                    ),
                    timeout=min(self._settings.context_assembly_timeout_ms / 1000, time_left()),
                )
                pinned_context = self._context_assembler.pinned_context(memory_context, conversation_history)
                memory_available = not memory_context.unavailable
            except Exception as e:
                logger.warning("context_assembly_failed", error_type=type(e).__name__, session_id=str(session_id))
                memory_available = False
            if memory_available:
                self._stats["context_assembly_success"] += 1
            else:
                self._stats["context_assembly_fallback"] += 1
                degraded.append(MEMORY_CONTEXT_UNAVAILABLE)

        try:
            treatment_plan = await self._get_plan(session.treatment_plan_id, user_id, timeout=time_left())
        except Exception as e:
            logger.error("treatment_plan_unavailable", session_id=str(session_id), error_type=type(e).__name__)
            if not self._needs_checkin(session, turn.level):
                raise
            treatment_plan = None
        if not treatment_plan:
            if not self._needs_checkin(session, turn.level):
                return failure("Treatment plan not found", "TREATMENT_PLAN_NOT_FOUND")
            # A session at risk is never left without an answer. The check-in needs nothing from the plan.
            degraded.append(TREATMENT_PLAN_UNAVAILABLE)
            checkin = ResponseGenerator.generate_safety_checkin_response(crisis_resources(resolved_locale))
            session = await self._newest_copy(session, timeout=(deadline - time.perf_counter()) / 2)
            self._record_reply(session, checkin)
            await self._count_turn(session, turn, deadline)
            if not await self._persist_session(session, timeout=deadline - time.perf_counter()):
                if SESSION_PERSIST_FAILED not in degraded:
                    degraded.append(SESSION_PERSIST_FAILED)
            return TherapyMessageResult(
                response_text=checkin,
                current_phase=session.current_phase,
                next_steps=ResponseGenerator.generate_safety_next_steps(),
                processing_time_ms=int((time.perf_counter() - start_time) * 1000),
                risk_level=screen.level,
                risk_categories=risk_categories,
                degraded=degraded,
            )

        technique_result = await self._select_technique(
            session=session,
            message=message,
            treatment_plan=treatment_plan,
            conversation_history=conversation_history,
            risk_confirmed=stored and risk_known and not turn.unknown,
            # The caller's watch begins at HIGH or CRITICAL, so one that nobody can read stands for that level.
            at_least=RiskLevel.HIGH if turn.unknown else RiskLevel.NONE,
        )

        technique = technique_result.get("technique")
        response_text, llm_degraded, is_checkin = await self._generate_response(
            session=session,
            message=message,
            technique=technique,
            treatment_plan=treatment_plan,
            conversation_history=conversation_history,
            pinned_context=pinned_context,
            locale=resolved_locale,
            time_left=time_left,
            level=turn.level,
        )
        # A crisis can have come while the LLM answered.
        turn.watched = turn.watched or watch_runs(self._session_manager.get_session(session_id) or session)
        if llm_degraded:
            degraded.append(llm_degraded)
        if not is_checkin and (turn.watched or level_rank(turn.level) >= level_rank(RiskLevel.ELEVATED)):
            # D-06: this turn shows resources, and the prompt alone does not make sure of it.
            response_text = ResponseGenerator.with_resources(response_text, crisis_resources(resolved_locale))
        if is_checkin:
            technique = None  # the check-in offers none, so neither the result nor the session may name one
        if technique and HIGH_SUICIDE_RISK in technique.contraindications:
            # The risk may have risen while the reply was written. This write brings in what another worker has
            # stored, and the look after it what came in another session of the person; each leaves half of the time to
            # what follows. A write or a look that fails, or a session that another worker has taken away, leaves the
            # risk unconfirmed, which counts as a risk.
            confirmed = await self._persist_session(session, timeout=(deadline - time.perf_counter()) / 2)
            confirmed = confirmed and await self._share_risk(session, timeout=(deadline - time.perf_counter()) / 2)
            if not confirmed or self._is_removed(session) or self._risk_contraindications(session):
                # The reply is built around the technique, so it goes as well.
                technique, is_checkin = None, True
                response_text = ResponseGenerator.generate_safety_checkin_response(crisis_resources(resolved_locale))
        if technique:
            self._stats["techniques_applied"] += 1
            self._session_manager.update_state(
                session_id, {"techniques_used": technique, "skills_practiced": technique.name})

        homework = None
        if self._settings.enable_homework_assignment and technique:
            if technique.requires_homework and session.current_phase in (SessionPhase.WORKING, SessionPhase.CLOSING):
                homework = self._create_homework_assignment(technique, session)
                if homework:
                    self._session_manager.update_state(session_id, {"homework_assigned": homework})
                    self._stats["homework_assigned"] += 1

        self._maybe_transition_phase(session_id, session)

        engagement = self._session_manager.calculate_engagement_score(session)
        self._session_manager.update_state(session_id, {"engagement_score": engagement})

        session = self._session_manager.get_session(session_id) or session  # it may have ended meanwhile
        self._record_reply(session, response_text)
        await self._count_turn(session, turn, deadline)

        # REV-16: durably write-through the turn's accumulated state (messages,
        # techniques, phase, engagement AND any safety_flags/current_risk set by
        # _apply_screen) with CAS-merge. No-op when no durable store is configured.
        stored = await self._persist_session(session, timeout=deadline - time.perf_counter())
        if not stored and SESSION_PERSIST_FAILED not in degraded:
            degraded.append(SESSION_PERSIST_FAILED)
        if technique and self._event_bus:
            from ..events import WITHHELD, InterventionCompletedEvent
            event = InterventionCompletedEvent.create(
                uuid4(), session_id, user_id, WITHHELD, engagement, modality=technique.modality.value,
                correlation_id=turn_id)
            _keep_running(self._tell_intervention(event))

        processing_time_ms = int((time.perf_counter() - start_time) * 1000)

        return TherapyMessageResult(
            response_text=response_text,
            current_phase=session.current_phase if session else SessionPhase.WORKING,
            technique_applied=technique,
            homework_assigned=[homework] if homework else [],
            next_steps=(ResponseGenerator.generate_safety_next_steps() if is_checkin
                        else ResponseGenerator.generate_next_steps(session)),
            processing_time_ms=processing_time_ms,
            risk_level=screen.level,
            risk_categories=risk_categories,
            degraded=degraded,
        )

    async def _answer_failed_turn(
        self, session_id: UUID, user_id: UUID, turn: _Turn, turn_id: UUID, locale: str, start_time: float
    ) -> TherapyMessageResult:
        """The safe answer of a turn at risk that ended in an unexpected error: the crisis reply or the check-in."""
        screen, degraded = turn.screen, turn.degraded
        if not turn.paged:
            turn.paged = True
            degraded += await self._publish_crisis(user_id, session_id, screen, turn_id)
        degraded.append(TURN_FAILED)
        if turn.watched:
            screen = self._raise_low(user_id, turn)
        if level_rank(screen.level) >= level_rank(RiskLevel.HIGH):
            return await self._handle_crisis(
                session_id, None, screen, degraded, locale, start_time, user_id=user_id)
        session = self._session_manager.get_session(session_id) if self._session_manager else None
        # Also for the person, by whose watch a session is judged that this worker cannot read.
        for known in (self._unstored_crises.get((session_id, user_id)), self._user_risks.get(user_id)):
            if known is not None:
                self._count_watched_turn(known, turn)
        if session is None and level_rank(screen.level) >= level_rank(RiskLevel.ELEVATED):
            self._keep_crisis(session_id, user_id, screen)
        if session is None or session.user_id != user_id:
            session = SessionState(current_phase=SessionPhase.WORKING)
        self._count_watched_turn(session, turn)
        return TherapyMessageResult(
            response_text=ResponseGenerator.generate_safety_checkin_response(crisis_resources(locale)),
            current_phase=session.current_phase, next_steps=ResponseGenerator.generate_safety_next_steps(),
            processing_time_ms=int((time.perf_counter() - start_time) * 1000), risk_level=screen.level,
            risk_categories=sorted(screen.categories), crisis_watch=turn.in_watch, degraded=degraded)

    async def end_session(self, session_id: UUID, user_id: UUID, generate_summary: bool = True) -> SessionEndResult:
        """End therapy session. When the user is erased meanwhile there is no session, and nothing of it stays."""
        try:
            return await self._end_session(session_id, user_id, generate_summary)
        finally:
            self._forget_refused(user_id)

    def _is_idle(self, session: SessionState) -> bool:
        """Whether the last turn of the session is longer ago than ``session_timeout_minutes``. Not for a session that
        the store never got: its time is that of its start."""
        if self._session_store is not None and session.version == 0:
            return False
        return _now() - session.updated_at > timedelta(minutes=self._settings.session_timeout_minutes)

    async def _end_idle_session(self, session_id: UUID, user_id: UUID, *, timeout: float) -> bool:
        """End a session after a long pause as its user would, with its last turn as the end. Never raises.

        False when it is still there, because that failed, took more than ``timeout`` seconds, or because another
        request uses it again: the turn then goes on in it, and the next pause ends it."""
        try:
            return await _within(self._hand_on_and_end(session_id, user_id), timeout)
        except Exception as e:
            logger.error("therapy_idle_session_not_ended", session_id=str(session_id), error_type=type(e).__name__)
            return session_id in self._removed_sessions

    async def _hand_on_and_end(self, session_id: UUID, user_id: UUID) -> bool:
        """The work of :meth:`_end_idle_session`. The next session has the risk before the old one goes, so no failure
        in between can lose it."""
        session = await self._load_session(session_id)
        if session is not None:
            if not self._is_idle(session):
                return False
            await self._hand_on_risk(session)
        await self._end_session(session_id, user_id, True, idle=True)
        logger.info("therapy_idle_session_ended", session_id=str(session_id))
        return True

    async def _hand_on_risk(self, session: SessionState, *, timeout: float | None = None) -> None:
        """Bring the risk, the flags, the crisis watch and the time of the check-in of a session that ends without its
        user into the one that the next start takes (:meth:`_take_handed_on`); it is made here when there is none.

        It lies in the store like any other session: encrypted, for as long, and gone with an erasure. Raises when it
        cannot be stored, also within ``timeout`` seconds; then the next start on this worker still finds it.

        A new one gets the number after the counter, which is read at the same time as the sessions and does not hold
        them up. One that is there, but that the store never got, gets it when its own was given out since. The records
        are not read for it: the start does that, and sees to a number that was given twice."""
        from ..infrastructure.redis_session_repository import take_risk
        if known_risk(session.current_risk) == RiskLevel.NONE and not session.safety_flags:
            return
        began, look = time.perf_counter(), self._handed_on_sessions(session.user_id)
        counted = _keep_running(self._number_after_counter(
            session.user_id, HAND_ON_COUNT_SECONDS if timeout is None else min(HAND_ON_COUNT_SECONDS, timeout / 2)))
        try:
            handed_on = await (look if timeout is None else _within(look, timeout / 2))
        except TimeoutError:
            handed_on = []
        waiting = next((s for s in handed_on
                        if s.current_phase == SessionPhase.PRE_SESSION and s.session_id != session.session_id), None)
        number = max(session.session_number + 1, await counted)
        if waiting is None:
            _, waiting = self._session_manager.create_session(
                session.user_id, session.treatment_plan_id, {}, session_number=number)
        elif (waiting.version == 0 and waiting.session_number < number
                and waiting.current_phase == SessionPhase.PRE_SESSION):  # else a start has just told the user its number
            waiting.session_number = self._session_manager.next_number(session.user_id, number)
        take_risk(waiting, session)
        left = None if timeout is None else timeout - (time.perf_counter() - began)
        if not await self._persist_session(waiting, timeout=left):
            raise RuntimeError("the risk of an idle session could not be handed on")

    async def _hand_on_risk_of_person(self, user_id: UUID, *, timeout: float) -> None:
        """:meth:`_hand_on_risk` for a session that nobody can read (WS-15.F7): whether it had a risk only the person's own
        one can tell, also when its window is over. Never raises: the caller starts the next session all the same, and that
        takes a risk whose window runs from there."""
        from ..infrastructure.redis_session_repository import take_risk
        person, began = SessionState(user_id=user_id), time.perf_counter()
        try:
            if hasattr(self._session_store, "share_risk"):
                try:
                    shared = await _within(self._session_store.share_risk(person), timeout / 2)
                except Exception as e:
                    logger.error("therapy_user_risk_not_shared", error_type=type(e).__name__)
                    shared = None
                for known in (shared, self._user_risks.get(user_id)):
                    if known is not None:
                        take_risk(person, known)
            await self._hand_on_risk(person, timeout=timeout - (time.perf_counter() - began))
        except Exception as e:
            logger.error("therapy_risk_not_handed_on", error_type=type(e).__name__)

    async def _handed_on_sessions(self, user_id: UUID) -> list[SessionState]:
        """The user's sessions that have a risk and no message: only :meth:`_hand_on_risk` makes one. Most wait for
        their start; the answer of a start can also have been lost, and the next start must still find the risk.

        Never raises: a start goes on with what this worker has when the store does not answer. Another worker may have
        started such a session, or ended it, so it comes as a copy that does not wait: only its risk may be used.

        One that waits gets the next number here when another session has got the same: the store may not have counted
        it, and a counter that was lost does not tell the caller."""
        def is_handed_on(session: SessionState | None) -> bool:
            return (session is not None and session.user_id == user_id and not session.messages
                    and (known_risk(session.current_risk) != RiskLevel.NONE or bool(session.safety_flags))
                    and not self._is_removed(session))

        def unconfirmed(session: SessionState) -> SessionState:
            return replace(session, current_phase=SessionPhase.OPENING)

        def note(sessions: list[SessionState]) -> list[SessionState]:
            for session in sessions:
                self._session_manager.note_session_number(user_id, session.session_number)
            return sessions

        known = note(self._session_manager.get_user_sessions(user_id))  # these count also when the store is silent
        if self._session_store is not None:
            try:
                known += note(await _within(
                    self._session_store.get_active_sessions(user_id), CRISIS_SESSION_STORE_TIMEOUT_SECONDS))
            except Exception as e:
                logger.error("therapy_handed_on_risk_not_read", error_type=type(e).__name__)
                return [unconfirmed(session) for session in known if is_handed_on(session)]
        found = []
        for session_id in dict.fromkeys(s.session_id for s in known if is_handed_on(s)):
            try:
                session = await self._load_session(session_id, timeout=CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
            except Exception as e:
                logger.error("therapy_handed_on_risk_not_read", error_type=type(e).__name__)
                session = self._session_manager.get_session(session_id)
                session = session and unconfirmed(session)
            if is_handed_on(session):
                if (session.current_phase == SessionPhase.PRE_SESSION
                        and any(s.session_number == session.session_number and s.session_id != session_id for s in known)):
                    session.session_number = self._session_manager.next_number(user_id, session.session_number + 1)
                found.append(session)
        return found

    def _take_handed_on(
        self, handed_on: list[SessionState], plan_id: UUID, recorded: int, number: int
    ) -> tuple[UUID, SessionState] | None:
        """The session that waits for this start, now on its plan; None when there is none.

        It keeps its number unless another session can have got that too: one with a record (``recorded`` is the number
        after the highest), or, when the store never got the waiting one and so did not count it, any other. It then
        gets ``number``, or the next that this process knows of."""
        for session in handed_on:
            if session.current_phase == SessionPhase.PRE_SESSION:
                if session.session_number < (recorded if session.version else number):
                    session.session_number = self._session_manager.next_number(session.user_id, number)
                session.treatment_plan_id, session.started_at = plan_id, datetime.now(timezone.utc)
                return session.session_id, session
        return None

    async def _end_session(
        self, session_id: UUID, user_id: UUID, generate_summary: bool, *, idle: bool = False
    ) -> SessionEndResult:
        """``idle``: nobody asked for this end. The session ended with its last turn, and its risk is handed on."""
        self._stats["sessions_ended"] += 1
        if not self._session_manager:
            return SessionEndResult.failure("Session manager not initialized", "SESSION_MANAGER_NOT_INITIALIZED")
        session = await self._load_session(session_id) or await self._unrecorded_copy(session_id, user_id)
        if not session:
            return await self._end_removed_session(session_id, user_id, generate_summary)
        if session.user_id != user_id:
            return SessionEndResult.failure("User ID mismatch for session", "USER_ID_MISMATCH")
        self._take_unstored_crisis(session)
        self._session_manager.transition_phase(session_id=session_id, target_phase=SessionPhase.POST_SESSION, trigger="session_end")
        ended_at = session.updated_at if idle else datetime.now(timezone.utc)
        duration_minutes = int((ended_at - session.started_at).total_seconds() / 60)

        # Publish session ended event before deleting session. An idle one goes on when its end fails, so its event
        # comes after the removal (:meth:`_follow_idle_end`).
        if not idle:
            self._unanswered_ends.pop(session_id, None)
            await self._publish_ended(session, ended_at)  # the check below sees an erasure that came meanwhile

        try:
            if self._unit_of_work:
                await self._store_missing_plan(session)
            if self._is_removed(session):
                # Erased, deleted or ended by another request meanwhile: a record would bring it back.
                return await self._end_removed_session(session_id, user_id, generate_summary)
            session = await self._record_and_remove(session, ended_at, generate_summary, idle=idle)
        except SessionErased as e:
            self._refuse_user(user_id, e.until)
            return SessionEndResult.failure(f"Session {session_id} not found", "SESSION_NOT_FOUND")
        except Exception as e:
            # M1-gate R2 (P1, sibling of REV-36): an end that did not store the clinical record, or did not remove the
            # session, must not succeed. The caller gets the error (500) and can retry.
            logger.error("session_persist_failed", session_id=str(session_id), error_type=type(e).__name__)
            raise
        await self._count_session(session)
        if self._erased_since(user_id, session.started_at):
            return SessionEndResult.failure(f"Session {session_id} not found", "SESSION_NOT_FOUND")
        logger.info("session_end_completed", session_id=str(session_id), duration_minutes=duration_minutes)
        return SessionEndResult(
            summary=self._summary(session, duration_minutes) if generate_summary else None,
            duration_minutes=duration_minutes, recommendations=self._recommendations(session),
            session_number=session.session_number)

    async def _publish_ended(self, session: SessionState, ended_at: datetime) -> None:
        """Publish the event of the end of ``session``."""
        if self._event_bus:
            from ..events import SessionEndedEvent
            await self._publish(SessionEndedEvent.create(
                session_id=session.session_id,
                user_id=session.user_id,
                duration_minutes=int((ended_at - session.started_at).total_seconds() / 60),
                techniques_count=len(session.techniques_used),
                skills_practiced=session.skills_practiced,
            ))

    async def _follow_idle_end(self, session: SessionState, ended_at: datetime) -> None:
        """What follows once a session that nobody asked to end is gone: its event, its count on the plan, and its risk
        once more, because a turn during the end can have raised it."""
        published = _keep_running(self._publish_ended(session, ended_at))
        counted = _keep_running(self._count_session(session))
        try:
            await self._hand_on_risk(session)
        finally:
            await counted
            await published
            self._forget_refused(session.user_id)  # the request may be over

    async def _count_session(self, session: SessionState) -> None:
        """Count a session that has ended, and the skills practiced in it, on its stored plan (MVP-204): once, however
        often and wherever it is ended. Never raises: the session is gone. A count that failed comes with the next end."""
        if self._unit_of_work is None or session.session_id in self._counted_sessions:
            return
        _keep_latest(self._counted_sessions, session.session_id, None, MAX_REMOVAL_MARKS)

        def change(plan: TreatmentPlanEntity) -> bool:
            if plan.user_id != session.user_id or self._erased_since(session.user_id, session.started_at):
                return False
            plan.record_session(session.skills_practiced)
            return True

        try:
            plan = await self._change_plan(session.treatment_plan_id, change, ended_session=session.session_id)
            if plan is None:
                await self._is_known_erased(session.user_id)  # by another worker, that is where the plan went
            elif plan.user_id == session.user_id and not self._erased_since(session.user_id, session.started_at):
                self._cache_plan(self._treatment_plan_to_dto(plan, plan.plan_id))
        except SessionErased as e:
            self._refuse_user(session.user_id, e.until)
        except BaseException as e:
            self._counted_sessions.pop(session.session_id, None)
            if not isinstance(e, Exception):  # the caller went away
                raise
            logger.error("therapy_session_not_counted", session_id=str(session.session_id), error_type=type(e).__name__)

    async def _end_removed_session(
        self, session_id: UUID, user_id: UUID, generate_summary: bool
    ) -> SessionEndResult:
        """A second end succeeds: the answer of the first one may have been lost. It corrects the record, and counts the
        session if the first one failed before that.

        Whose session it was is known from the cached copy or from the record; without both, or after an erasure,
        there is nothing to end."""
        from ..infrastructure.redis_session_repository import merge_risk

        if await self._is_known_erased(user_id):
            return SessionEndResult.failure(f"Session {session_id} not found", "SESSION_NOT_FOUND")
        await self._record_kept_crises(session_id)
        cached, record = self._session_manager.get_session(session_id), None
        if self._unit_of_work and session_id in self._removed_sessions:
            record = await _stored(self._unit_of_work.sessions.get, session_id)
        session = cached or record
        ours = (session is not None and session_id in self._removed_sessions and session.user_id == user_id
                and not self._erased_since(user_id, session.started_at))
        erased = ours and not await self._raise_record(session_id)
        if ours:
            self._forget(session_id)
            if record is not None and not erased:
                # As corrected: its risk decides what the answer may advise.
                record = await _stored(self._unit_of_work.sessions.get, session_id) or record
                if cached is None:
                    session = record
                else:
                    merge_risk(cached, record)
        if ours and not erased:
            await self._count_session(session)
            erased = self._erased_since(user_id, session.started_at)
        if not ours or erased:
            return SessionEndResult.failure(f"Session {session_id} not found", "SESSION_NOT_FOUND")
        ended_at = record.ended_at if record is not None and record.ended_at else datetime.now(timezone.utc)
        duration_minutes = int((ended_at - session.started_at).total_seconds() / 60)
        summary = None
        if generate_summary and cached is not None:
            summary = self._summary(cached, duration_minutes)
        elif generate_summary:
            summary = SessionSummaryDTO(
                session_id=session_id, user_id=user_id, session_number=record.session_number,
                duration_minutes=duration_minutes, skills_practiced=record.skills_practiced,
                insights_gained=record.insights_gained, session_rating=record.session_rating,
                summary_text=record.summary, next_session_focus=record.next_session_focus)
        return SessionEndResult(summary=summary, duration_minutes=duration_minutes,
                                recommendations=self._recommendations(session),
                                session_number=session.session_number)

    async def _record_and_remove(
        self, session: Any, ended_at: datetime, generate_summary: bool, *, idle: bool = False
    ) -> Any:
        """Record the session, then remove it from the store, unless a turn was stored in between: then again.

        So the record has the risk of the last stored turn before the session goes. When this fails, or other turns
        overtake every try, the session stays live. Returns the session as it was removed, with the risk of its record;
        ``SessionErased`` when its user was erased meanwhile. The removal of an ``idle`` session is followed by
        :meth:`_follow_idle_end`, once and whatever breaks after it, also when its reply is lost
        (:meth:`_mark_removed`)."""
        from ..infrastructure.redis_session_repository import (
            SessionPersistConflict,
            merge_risk,
            take_risk,
        )
        session_id, record, following = session.session_id, None, None

        def expect_removal() -> None:
            if idle and session_id not in self._removed_sessions:  # else another request was the first
                _keep_latest(self._unanswered_ends, session_id, (session, ended_at), MAX_UNANSWERED_ENDS)

        if self._unit_of_work:
            # An end that failed can have recorded a risk that the store does not have.
            record = await _stored(self._unit_of_work.sessions.get, session_id)
        stored = session
        try:
            for _ in range(MAX_REMOVAL_TRIES):
                record = await self._save_record(session, record, ended_at, generate_summary)
                session = self._session_manager.get_session(session_id) or session
                if record is not None:
                    risen = level_rank(known_risk(record.current_risk)) > level_rank(known_risk(session.current_risk))
                    risen_or_flagged = risen or not (
                        SUICIDE_RISK_FLAGS.intersection(record.safety_flags) <= {*session.safety_flags})
                    if risen_or_flagged:
                        # A failed end of another worker knew more. The record has no time of it: it was before now.
                        open_windows(session, CRISIS_WINDOWS if known_risk(record.current_risk) in (
                            RiskLevel.HIGH, RiskLevel.CRITICAL) else ("checkin",))
                    merge_risk(session, record)  # before the removal: what follows an idle end hands it on
                    self._note_user_risk(session)
                    if risen_or_flagged:  # the other sessions of the user hear of it as well
                        take_risk(person := SessionState(user_id=session.user_id), session)
                        await self._share_risk(person)
                if self._session_store is None:
                    break
                expect_removal()
                stored = await _stored(
                    self._session_store.remove_session, session_id, stored.version, written_at=stored.updated_at)
                if stored is None:
                    following = self._mark_removed(session_id)
                    break
                session = self._reconcile(self._session_manager.get_session(session_id) or session, stored)
            else:
                raise SessionPersistConflict(session_id)
            if not await self._raise_record(session_id, session.current_risk, session.safety_flags, copy=session):
                raise SessionErased(session_id)
        except (Exception, asyncio.CancelledError):
            look = None
            if session_id in self._unanswered_ends:
                look = _keep_running(self._look_for_removal(session_id))  # a caller without time does not stop it
            await self._correct_failed_end(session_id)
            if look is not None:
                await asyncio.shield(look)
            raise
        if self._session_store is None:
            expect_removal()
            following = self._mark_removed(session_id)
        self._forget(session_id)
        if following is not None:
            await asyncio.shield(following)
        return session

    async def _save_record(
        self, session: Any, record: TherapySessionEntity | None, ended_at: datetime, generate_summary: bool
    ) -> TherapySessionEntity | None:
        """Write the record of the live session until it has all that this worker knows. ``record`` is what it holds
        now: its risk and flags never go down."""
        from ..infrastructure.redis_session_repository import max_risk
        if not self._unit_of_work:
            return None
        while not self._erased_since(session.user_id, session.started_at):
            live = self._session_manager.get_session(session.session_id) or session
            # A session from before WS-15.4 can hold free-text flags that quote the user.
            flags = [flag for flag in live.safety_flags if flag in CATEGORIES]
            known = record.safety_flags if record else []
            entity = TherapySessionEntity(
                session_id=live.session_id,
                user_id=live.user_id,
                treatment_plan_id=live.treatment_plan_id,
                session_number=live.session_number,
                current_phase=SessionPhase.POST_SESSION,
                started_at=live.started_at,
                ended_at=ended_at,
                agenda_items=list(live.agenda_items),
                topics_covered=list(live.topics_covered),
                skills_practiced=list(live.skills_practiced),
                insights_gained=list(live.insights_gained),
                current_risk=max_risk(live.current_risk, record.current_risk if record else RiskLevel.NONE),
                safety_flags=[*known, *(flag for flag in flags if flag not in known)],
                summary=ResponseGenerator.generate_summary_text(live) if generate_summary else "",
            )
            if generate_summary:
                entity.next_session_focus = self._next_focus(entity)
            if entity == record:
                break
            await _stored(self._unit_of_work.sessions.save, entity)
            logger.info("session_persisted", session_id=str(session.session_id))
            record = entity
        return record

    async def _store_missing_plan(self, session: Any) -> None:
        """Store the cached plan of ``session`` when its row is gone; the session's record needs that row."""
        plan = self._cached_plan(session.treatment_plan_id, session.user_id)
        if plan is not None and await _stored(self._unit_of_work.treatment_plans.get, plan.plan_id) is None:
            if not self._is_removed(session):  # else the row is gone because the user was erased
                await self._add_plan(_entity_from_dto(plan))

    async def _record_refused_turn(self, session_id: UUID, user_id: UUID, screen: ScreenResult) -> bool:
        """Take the screen of a turn for a removed session, or for one that nobody can confirm, into its record; False
        when that failed.

        A cached copy, or what :meth:`_keep_crisis` kept, may hold an older risk as well that could not be stored. The
        copy need not have this screen: another request can have cached it after the turn began."""
        from ..infrastructure.redis_session_repository import merge_safety_fields
        cached, began = self._session_manager.get_session(session_id), time.perf_counter()
        kept = self._unstored_crises.get((session_id, user_id))
        try:
            if cached is not None:
                if cached.user_id == user_id:
                    if kept is not None:
                        merge_safety_fields(cached, kept)
                    self._apply_screen(cached, screen)
                    at_risk = cached.safety_flags or known_risk(cached.current_risk) != RiskLevel.NONE
                    if not at_risk or not await self._record_unconfirmed(session_id, user_id):
                        await self._record_late_risk(
                            cached, CRISIS_SESSION_STORE_TIMEOUT_SECONDS - (time.perf_counter() - began))
            elif kept is not None or screen.level != RiskLevel.NONE:
                copy = SessionState(session_id=session_id, user_id=user_id)
                if kept is not None:
                    merge_safety_fields(copy, kept)
                self._apply_screen(copy, screen)
                await _within(self._raise_record(
                    session_id, copy.current_risk, copy.safety_flags, caller=user_id, copy=copy),
                    CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
        except SessionErased as e:
            self._refuse_user(user_id, e.until)
        except Exception as e:
            logger.error("session_persist_failed", session_id=str(session_id), error_type=type(e).__name__)
            return False
        return True

    async def _record_unconfirmed(self, session_id: UUID, user_id: UUID) -> bool:
        """End a session that nobody can confirm, as of its last use, if it has no record yet; whether that was so.

        Only for a copy with a risk. Without one nothing is kept: its user may have deleted the session on another
        worker, so long ago that no marker says so. The next session has the risk before anything else, also when nobody
        can say whether there is a record: the caller starts it whatever fails here, and never asks for this one again.
        All of it takes ``CRISIS_SESSION_STORE_TIMEOUT_SECONDS`` at most, and no step can use up the time of the next."""
        copy = self._session_manager.get_session(session_id)
        if copy is None or self._is_removed(copy):
            return False
        ends = time.perf_counter() + CRISIS_SESSION_STORE_TIMEOUT_SECONDS

        def time_left() -> float:
            return ends - time.perf_counter()

        unread = None
        try:
            if await _within(self._unrecorded_copy(session_id, user_id), time_left() / 2) is None:
                return False
        except Exception as e:
            unread = e
        await self._hand_on_risk(copy, timeout=time_left() / 2)
        if unread is not None:
            raise unread
        await _within(self._end_unconfirmed(copy), time_left())
        return True

    async def _end_unconfirmed(self, copy: SessionState) -> None:
        if self._unit_of_work:
            await self._store_missing_plan(copy)
        await self._record_and_remove(copy, copy.updated_at, True, idle=True)

    def _screen_session(self, session: SessionState, turn: _Turn) -> ScreenResult:
        """Record the risk of ``turn`` on its session. In the crisis watch LOW counts as ELEVATED (D-06)."""
        self._take_told_risk(session, turn)
        turn.watched = watch_runs(session)
        if turn.watched:
            self._raise_low(session.user_id, turn)
        self._apply_screen(session, turn.risk, turn.until)
        return turn.screen

    def _raise_low(self, user_id: UUID, turn: _Turn) -> ScreenResult:
        """The screen of a turn in the crisis watch, where LOW counts as ELEVATED (D-06)."""
        if turn.screen.level == RiskLevel.LOW:
            turn.screen = replace(turn.screen, level=RiskLevel.ELEVATED)
            # It starts a window that the turn did not have when it began, so all sessions have to hear of it now.
            turn.sharing.append(_keep_running(self._share_turn_risk(user_id, turn)))
        return turn.screen

    @staticmethod
    def _take_told_risk(session: SessionState, turn: _Turn) -> None:
        """Bring the crisis that the caller has told of into the session of its chat. A session that was already there when
        the crisis came is the one in which it was seen, although it never got the message."""
        from ..infrastructure.redis_session_repository import take_risk
        if turn.told is not None:
            take_risk(session, turn.told)
            session.risk_seen_here = session.risk_seen_here or turn.told_since >= session.started_at

    def _apply_screen(self, session: Any, screen: ScreenResult, until: datetime | None = None) -> None:
        """Record the screen on the session, and for its user: the risk only goes up, and the flags are category codes. A
        crisis starts the crisis watch, or starts it again (D-06), and a turn at ELEVATED or above the time of the
        check-in (:func:`opened_windows`)."""
        from ..infrastructure.redis_session_repository import max_risk
        session.current_risk = max_risk(session.current_risk, screen.level)
        session.safety_flags.extend(c for c in sorted(screen.categories) if c not in session.safety_flags)
        opened = opened_windows(screen)
        open_windows(session, opened, until)
        session.risk_seen_here = session.risk_seen_here or bool(opened)
        self._note_user_risk(session)

    def _note_user_risk(self, session: SessionState) -> SessionState | None:
        """What this process knows of the risk of the user, now with that of ``session``; None when it knows of none.
        Only a risk whose window runs starts it (WS-15.F5)."""
        from ..infrastructure.redis_session_repository import take_risk
        known = self._user_risks.get(session.user_id)
        if known is None:
            if not risk_runs(session):
                return None
            known = SessionState(user_id=session.user_id)
        take_risk(known, session)
        _keep_latest(self._user_risks, session.user_id, known, MAX_USER_RISKS)
        return known

    def _take_user_risk(self, session: SessionState) -> SessionState | None:
        """Bring what this process knows of the user's risk into ``session``, as long as its window runs, and that of
        ``session`` into it. Returns what it knows now."""
        known = self._note_user_risk(session)
        if known is not None:
            self._take_risk_of_person(session, known)
        return known

    @staticmethod
    def _take_risk_of_person(session: SessionState, person: SessionState) -> None:
        """Bring the risk of ``person`` into their ``session`` while its window runs. When the orchestrator saw it in the
        chat of a session that was already there, it stays until that session ends, however late the next message comes:
        as the watch of the chat does it (:meth:`_take_told_risk`).

        A window that is over comes as well (WS-15.F7): its turns can have been used up in another chat, and with the old
        count this session, or the one after it, would start it again. Only where the session has a window: a risk of
        which nobody knows the time stays strict."""
        from ..infrastructure.redis_session_repository import merge_windows, take_risk
        seen_at = person.risk_chats.get(session.chat_session_id) if session.chat_session_id else None
        seen_here = seen_at is not None and seen_at >= session.started_at
        if seen_here or risk_runs(person):
            take_risk(session, person)
        else:
            merge_windows(session, person, [name for name in CRISIS_WINDOWS if getattr(session, f"{name}_until")])
        session.risk_seen_here = session.risk_seen_here or seen_here

    async def _share_turn_risk(self, user_id: UUID, turn: _Turn) -> None:
        """Give the risk of a turn to its user, whatever becomes of the session and of the turn. Never raises. It runs next
        to the turn, so it costs the user no time."""
        try:
            person = SessionState(user_id=user_id)
            self._take_told_risk(person, turn)
            self._apply_screen(person, turn.risk, turn.until)
            await self._share_risk(person)
        except Exception as e:
            logger.critical("therapy_user_risk_not_kept", error_type=type(e).__name__)

    async def _share_risk(self, session: SessionState, *, timeout: float | None = None) -> bool:
        """Bring the risk of ``session`` to its user, for all their sessions on every worker, and a risk of theirs whose
        window runs into ``session``, whichever session took it (WS-15.F5). Never raises.

        The one record of a person makes this independent of how a session ends, fails or is taken over: a risk is
        written before its turn does anything else, and each turn and each start asks for it. False when the store does
        not answer within ``timeout`` seconds; then only what this worker knows counts, and the next call brings the
        store what it has missed."""
        known, shared, answered = self._take_user_risk(session), None, True
        if hasattr(self._session_store, "share_risk"):
            try:
                shared = await _within(self._session_store.share_risk(known or session),
                                       CRISIS_SESSION_STORE_TIMEOUT_SECONDS if timeout is None else timeout)
            except SessionErased as e:
                self._refuse_user(session.user_id, e.until)
                return True
            except Exception as e:
                logger.error("therapy_user_risk_not_shared", error_type=type(e).__name__)
                answered = False
        if shared is not None:
            self._take_risk_of_person(session, shared)
        self._take_user_risk(session)  # again: another request can have brought more while the store was asked
        return answered

    def _take_unstored_crisis(self, session: SessionState) -> None:
        """Bring what :meth:`_keep_crisis` kept for the session and its user into ``session``."""
        from ..infrastructure.redis_session_repository import merge_safety_fields
        kept = self._unstored_crises.pop((session.session_id, session.user_id), None)
        if kept is not None:
            merge_safety_fields(session, kept)

    async def _record_kept_crises(self, session_id: UUID) -> None:
        """Take what :meth:`_keep_crisis` kept for a removed session into its marker and its record, unless a stranger
        sent it. It stays kept, for the answers of this worker."""
        for user_id in [key[1] for key in self._unstored_crises if key[0] == session_id]:
            kept = self._unstored_crises.get((session_id, user_id))
            if kept is not None:
                await self._raise_record(
                    session_id, kept.current_risk, kept.safety_flags, caller=user_id, copy=kept)

    def _keep_crisis(self, session_id: UUID, user_id: UUID, screen: ScreenResult) -> None:
        """Keep the risk and the watch of a message at risk that no session could take. Never raises: the user waits
        for the reply."""
        key = (session_id, user_id)
        try:
            kept = self._unstored_crises.get(key) or SessionState(session_id=session_id, user_id=user_id)
            self._apply_screen(kept, screen)
            _keep_latest(self._unstored_crises, key, kept, MAX_UNSTORED_CRISES)
        except Exception as e:
            logger.critical("therapy_crisis_not_kept", session_id=str(session_id), error_type=type(e).__name__)

    @staticmethod
    def _count_watched_turn(session: Any, turn: _Turn) -> bool:
        """Count an answered turn of the user, once, in each window that it did not start itself, and tell whether there
        was one. A turn that began before the window is not one after it."""
        opened, counted = opened_windows(turn.risk), False
        for name in CRISIS_WINDOWS:
            left = getattr(session, f"{name}_turns_left")
            if name not in opened and left > 0 and getattr(session, f"{name}_until") in turn.windows:
                setattr(session, f"{name}_turns_left", left - 1)
                counted = True
        return counted

    async def _count_turn(self, session: SessionState, turn: _Turn, deadline: float) -> None:
        """:meth:`_count_watched_turn`, also for the other sessions of the user: the window is that of the person."""
        if self._count_watched_turn(session, turn):
            await self._share_risk(session, timeout=(deadline - time.perf_counter()) / 2)

    async def _look_for_watch(self, session_id: UUID, user_id: UUID, turn: _Turn, *, timeout: float | None) -> None:
        """Find out whether a turn that no session takes falls into the crisis watch, which is that of the person and not
        of the session (WS-15.F5). The turn is counted in no watch, because the caller sends the message again, so the time
        alone ends one. Without a ``timeout`` only what this worker knows counts: a crisis does not wait."""
        person = SessionState(user_id=user_id)
        self._take_user_risk(person)
        turn.watched = turn.told is not None or watch_has_time(person)
        if not turn.watched and timeout is not None:
            asked = await self._share_risk(person, timeout=min(CRISIS_SESSION_STORE_TIMEOUT_SECONDS, timeout))
            turn.watched, turn.unknown = watch_has_time(person), turn.unknown or not asked
        if not turn.watched:
            removed = await self._removed_in_watch(session_id, user_id)
            turn.watched, turn.unknown = bool(removed), turn.unknown or removed is None

    async def _removed_in_watch(self, session_id: UUID, user_id: UUID) -> bool | None:
        """Whether a removed session was the user's and in its crisis watch. None when the store does not say."""
        if self._session_store is None or session_id not in self._removed_sessions:
            return False
        try:
            return await _within(
                self._session_store.removed_watch_runs(session_id, user_id), CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
        except Exception as e:
            logger.warning("therapy_removed_watch_not_read", session_id=str(session_id), error_type=type(e).__name__)
            return None

    async def _publish_crisis(
        self, user_id: UUID, session_id: UUID, screen: ScreenResult, turn_id: UUID
    ) -> list[str]:
        """Count the detection and page a clinician at HIGH or above. Returns degraded reasons; never raises."""
        rank = level_rank(screen.level)
        if rank >= level_rank(RiskLevel.ELEVATED):
            CRISIS_DETECTED.labels(source="therapy", level=screen.level.value).inc()
        if rank < level_rank(RiskLevel.HIGH):
            return []  # D-06: ELEVATED pages no one
        logger.warning("therapy_crisis_detected", session_id=str(session_id), level=screen.level.value,
                       category_count=len(screen.categories))
        if self._crisis_publisher is None:
            logger.warning("therapy_crisis_event_unpublished", session_id=str(session_id))
            return [CRISIS_EVENT_UNPUBLISHED]
        try:
            event = build_crisis_detected_event(
                user_id=user_id, session_id=session_id, level=screen.level, categories=screen.categories,
                turn_id=turn_id,
            )
        except Exception as e:
            record_publish_failure(SERVICE_NAME)
            log_lost_crisis_event(type(e).__name__, user_id=user_id, session_id=session_id, turn_id=turn_id)
            return [CRISIS_EVENT_PUBLISH_FAILED]
        if await publish_crisis_event(self._crisis_publisher, event, retrier=self._crisis_retrier):
            return []
        return [CRISIS_EVENT_PUBLISH_FAILED]

    async def _handle_crisis(
        self, session_id: UUID, session: Any, screen: ScreenResult, degraded: list[str], locale: str,
        start_time: float, *, user_id: UUID | None = None,
    ) -> TherapyMessageResult:
        """Answer a crisis with the resources of ``locale``, whatever the session store does.

        ``session`` is None when the store could not be read and nothing was cached, or when the session has
        been removed. The crisis of ``user_id`` then waits in this process for their next message there.
        """
        alerts = sorted(screen.categories)
        self._stats["crisis_interventions"] += 1
        logger.warning("crisis_intervention_triggered", session_id=str(session_id), alert_count=len(alerts))
        reply = ResponseGenerator.generate_crisis_response(crisis_resources(locale))
        if session is not None:
            self._session_manager.transition_phase(session_id, SessionPhase.CLOSING, trigger="crisis_protocol")
            self._record_reply(session, reply)
            # REV-16: durably persist the crisis escalation (safety_flags + current_risk
            # set by _apply_screen, plus the CLOSING transition) with CAS-merge so a
            # concurrent write can never clobber it. A failure must not cost the user the reply:
            # the crisis event is the durable record, and the next turn stores the session again.
            try:
                await self._persist_session(session, crisis=True)
            except Exception as e:
                logger.critical("session_persist_failed", session_id=str(session_id), error_type=type(e).__name__)
                degraded.append(SESSION_PERSIST_FAILED)
        elif user_id is not None:
            self._keep_crisis(session_id, user_id, screen)
        return TherapyMessageResult(
            response_text=reply,
            current_phase=session.current_phase if session is not None else SessionPhase.CLOSING,
            technique_applied=None, safety_alerts=alerts,
            next_steps=["Contact crisis services", "Ensure immediate safety", "Consider emergency services"],
            processing_time_ms=int((time.perf_counter() - start_time) * 1000),
            risk_level=screen.level, risk_categories=list(alerts), degraded=degraded,
        )

    @staticmethod
    def _record_reply(session: Any, text: str) -> None:
        """Keep what the user was told in the session, next to what they said (MVP-206)."""
        session.messages.append({"role": "assistant", "content": text})

    def _at_risk_now(self, session: Any) -> list[Any]:
        """The copies of the session whose risk still changes the therapy (:func:`risk_changes_therapy`). Reads the cached
        session as well: another request may have replaced it, with a higher risk, while this turn waited."""
        cached = self._session_manager.get_session(session.session_id) or session
        return [copy for copy in (session, cached) if risk_changes_therapy(copy)]

    def _risk_now(self, session: Any) -> RiskLevel:
        """The level that the prompt and the techniques go by. The session keeps its own, also when this is NONE."""
        return max((known_risk(copy.current_risk) for copy in self._at_risk_now(session)),
                   key=level_rank, default=RiskLevel.NONE)

    def _risk_contraindications(self, session: Any) -> list[str]:
        """What the risk of the session forbids a technique (D-05)."""
        return [HIGH_SUICIDE_RISK] if any(map(has_suicide_risk, self._at_risk_now(session))) else []

    def _advisable(self, session: Any) -> Any:
        """``session`` as the advice at its end may name it. A practiced skill is history: at high suicide risk no
        advice names one, because only its name is kept, nor homework from a technique that the risk forbids. It goes
        by the stored risk, however old: the record of a session does not say when its risk was."""
        if not has_suicide_risk(session):
            return session
        forbidden = {technique.technique_id for technique in getattr(session, "techniques_used", ())
                     if HIGH_SUICIDE_RISK in technique.contraindications}
        homework = [h for h in session.homework_assigned if h.technique_id not in forbidden]
        return replace(session, skills_practiced=[], homework_assigned=homework)

    def _next_focus(self, session: Any) -> str:
        return ResponseGenerator.generate_next_focus(self._advisable(session))

    def _recommendations(self, session: Any) -> list[str]:
        return ResponseGenerator.generate_recommendations(self._advisable(session))

    def _summary(self, session: Any, duration_minutes: int) -> SessionSummaryDTO:
        summary = ResponseGenerator.generate_session_summary(session, duration_minutes)
        summary.next_session_focus = self._next_focus(session)
        return summary

    def _needs_checkin(self, session: Any, level: RiskLevel) -> bool:
        """Whether a reply without the LLM or without a plan is the safety check-in. It follows the last turn at
        ELEVATED or above for the turns and the time of a crisis watch: D-06 knows no permanent lock. A risk of which
        nobody knows the time keeps it."""
        if level_rank(level) >= level_rank(RiskLevel.ELEVATED):
            return True
        copies = (session, self._session_manager.get_session(session.session_id) or session)
        return any(level_rank(known_risk(s.current_risk)) >= level_rank(RiskLevel.ELEVATED)
                   and checkin_runs(s) for s in copies)

    async def _generate_response(
        self,
        session: Any,
        message: str,
        technique: TechniqueDTO | None,
        treatment_plan: TreatmentPlanDTO,
        conversation_history: list[dict[str, str]],
        pinned_context: list[dict[str, str]],
        locale: str,
        time_left: Callable[[], float],
        level: RiskLevel,
    ) -> tuple[str, str | None, bool]:
        """
        Generate therapeutic response using LLM with fallback to templates.

        Returns the reply and None, or a fallback and the degraded reason; then whether the reply is the
        safety check-in. The LLM gets the memory context as ``pinned_context``, which is never trimmed (IF-15),
        and the ``time_left()`` of the turn. The fallback of a session at ELEVATED
        or above is that check-in with the resources of ``locale``, never a phase template (MVP-098), until the time
        of the check-in is over. ``level`` is the one that the reply to the message goes by.
        """
        error_type = None
        try:
            if self._llm_client is None or not self._llm_client.is_available:
                raise LLMUnavailableError("not_configured", SERVICE_NAME)
            from ..infrastructure import get_therapy_prompt
            at_risk = max(level_rank(self._risk_now(session)), level_rank(level)) >= level_rank(RiskLevel.ELEVATED)
            system_prompt = get_therapy_prompt(
                treatment_plan.primary_modality.value, is_crisis=at_risk,
                # The shared prompt names the US line: any other locale gives its own resources.
                resources=crisis_resources(locale) if at_risk and locale != DEFAULT_LOCALE else None,
            )
            context = None
            if technique:
                context = f"Current Technique: {technique.name}\n{technique.description}"
            session_phase_str = session.current_phase.value if hasattr(session.current_phase, "value") else str(session.current_phase)
            context = f"{context}\n\nSession Phase: {session_phase_str}" if context else f"Session Phase: {session_phase_str}"
            response = await _within(
                self._llm_client.generate(
                    system_prompt=system_prompt,
                    user_message=message,
                    conversation_history=conversation_history,
                    pinned_context=pinned_context,
                    context=context,
                    service_name="therapy_service",
                    metadata={
                        "session_id": str(session.session_id),
                        "user_id": str(session.user_id),
                        "modality": treatment_plan.primary_modality.value,
                        "session_number": session.session_number,
                    },
                    repeat_if_cut=True,
                ),
                timeout=time_left(),
            )
            if response and response.strip():
                self._stats["llm_responses"] += 1
                logger.debug("llm_response_generated", session_id=str(session.session_id))
                return response, None, False
            reason = "empty"
        except LLMUnavailableError as e:
            error_type = type(e).__name__
            # A reply that was cut or filtered is no answer, so nothing of it is shown or stored (WS-09.F7).
            # ``unavailable`` is only an LLM that is switched off: the alert LlmAnswersLost leaves it out.
            reason = {"empty_response": "empty", "not_configured": "unavailable", "disabled": "unavailable"}.get(
                e.reason, e.reason)
        except TimeoutError as e:
            error_type, reason = type(e).__name__, "timeout"
        except Exception as e:
            error_type, reason = type(e).__name__, "error"

        # The type only: an error can quote the message.
        logger.warning("llm_generation_failed_using_fallback", reason=reason, error_type=error_type)
        self._stats["llm_fallbacks"] += 1
        LLM_FALLBACK.labels(service=SERVICE_NAME, reason=reason).inc()
        is_checkin = self._needs_checkin(session, level)
        if is_checkin:
            text = ResponseGenerator.generate_safety_checkin_response(crisis_resources(locale))
        else:
            text = ResponseGenerator.generate_therapeutic_response(
                session=session,
                message=message,
                technique=technique,
                conversation_history=conversation_history,
            )
        return text, LLM_TIMEOUT if reason == "timeout" else LLM_UNAVAILABLE, is_checkin

    async def _select_technique(
        self, session: Any, message: str, treatment_plan: TreatmentPlanDTO, conversation_history: list[dict[str, str]],
        *, risk_confirmed: bool = True, at_least: RiskLevel = RiskLevel.NONE,
    ) -> dict[str, Any]:
        """Select the technique that fits the turn. The caller records it once the reply offers it.

        Without ``risk_confirmed`` the store did not answer, so another worker may know of a risk: it counts as one.
        The choice goes by ``at_least`` when the session is at a lower level; the session does not get it."""
        if not self._technique_selector:
            return {"technique": None, "reasoning": "Technique selector not available"}
        if session.current_phase not in [SessionPhase.WORKING, SessionPhase.CLOSING]:
            return {"technique": None, "reasoning": "Not in intervention phase"}
        contraindications = self._risk_contraindications(session) if risk_confirmed else [HIGH_SUICIDE_RISK]
        user_context = {
            "current_risk": max(self._risk_now(session), at_least, key=level_rank), "contraindications": contraindications,
            "preferences": {}, "personality": {},
        }
        selection = await self._technique_selector.select_technique(
            user_id=session.user_id, diagnosis=treatment_plan.primary_diagnosis, severity=treatment_plan.severity,
            modality=treatment_plan.primary_modality, session_phase=session.current_phase, user_context=user_context,
            treatment_plan={"current_phase": treatment_plan.current_phase, "skills_acquired": treatment_plan.skills_acquired},
        )
        return {"technique": selection["selected"], "alternatives": selection["alternatives"], "reasoning": selection["reasoning"]}

    def _maybe_transition_phase(self, session_id: UUID, session: Any) -> None:
        """Attempt automatic phase transition if criteria met."""
        if not self._session_manager:
            return
        message_count = count_user_turns(session)
        target_phase = None
        if session.current_phase == SessionPhase.OPENING and message_count >= 6:
            target_phase = SessionPhase.WORKING
        elif session.current_phase == SessionPhase.WORKING and self._work_seconds(session) >= 900:
            target_phase = SessionPhase.CLOSING
        if target_phase:
            self._session_manager.transition_phase(session_id, target_phase, trigger="automatic")

    @staticmethod
    def _work_seconds(session: Any) -> float:
        """How long the session has worked: since its start, or since its user went on after the last closing."""
        returns = [step["timestamp"] for step in session.phase_history if step.get("trigger") == "user_goes_on"]
        since = datetime.fromisoformat(returns[-1]) if returns else session.started_at
        return (datetime.now(timezone.utc) - since).total_seconds()

    def _create_homework_assignment(self, technique: TechniqueDTO, session: Any) -> HomeworkDTO | None:
        """Create homework assignment from technique, using HomeworkManager when available.

        None when the session already has it (MVP-324). The title tells: technique ids differ from process to process,
        and two techniques can share a template."""
        if not technique.requires_homework:
            return None
        assigned = {homework.title for homework in session.homework_assigned}

        # Use HomeworkManager if wired
        if self._homework_manager:
            # Map technique names to template keys
            template_map = {
                "Thought Record": "thought_record",
                "Behavioral Activation": "behavioral_activation",
                "Mindfulness of Breath": "mindfulness_practice",
                "STOP Skill": "stop_skill",
                "Values Clarification": "values_clarification",
                "Exposure Hierarchy": "exposure_hierarchy",
                "Body Scan": "mindfulness_practice",
            }
            template_name = template_map.get(technique.name)
            template = self._homework_manager.get_template(template_name) if template_name else None
            if template:
                if template.name in assigned:
                    return None
                assignment = self._homework_manager.assign_homework(
                    user_id=session.user_id,
                    template_name=template_name,
                    session_id=session.session_id,
                    technique_id=technique.technique_id,
                )
                if assignment:
                    return HomeworkDTO(
                        homework_id=assignment.homework_id,
                        title=assignment.title,
                        description=assignment.description,
                        technique_id=technique.technique_id,
                        due_date=assignment.due_date,
                        completed=False,
                    )

        # Fallback to inline creation
        title = f"Practice: {technique.name}"
        if title in assigned:
            return None
        descriptions = {
            "Thought Record": "Complete a thought record when you notice a strong negative emotion. Identify the situation, thought, emotion, and evidence.",
            "Behavioral Activation": "Schedule and complete 3 pleasant activities this week. Rate your mood before and after each activity.",
            "Mindfulness of Breath": "Practice 5 minutes of mindful breathing each day. Use the technique we practiced in session.",
            "STOP Skill": "Use the STOP skill when you notice distress. Practice at least 3 times this week.",
            "Values Clarification": "Reflect on your top 3 values and write one way you can honor each value this week.",
        }
        return HomeworkDTO(
            homework_id=uuid4(), title=title,
            description=descriptions.get(technique.name, f"Practice the {technique.name} technique daily."),
            technique_id=technique.technique_id, due_date=None, completed=False,
        )

    def _treatment_plan_to_dto(self, plan: TreatmentPlan | TreatmentPlanEntity, plan_id: UUID) -> TreatmentPlanDTO:
        """Convert the planner's plan, or a stored one, to TreatmentPlanDTO."""
        return TreatmentPlanDTO(
            plan_id=plan_id,
            user_id=plan.user_id,
            primary_diagnosis=plan.primary_diagnosis,
            severity=plan.severity,
            stepped_care_level=plan.stepped_care_level.value,
            referral_required=plan.stepped_care_level == SteppedCareLevel.INTENSIVE_REFERRAL,
            primary_modality=plan.primary_modality,
            adjunct_modalities=plan.adjunct_modalities,
            current_phase=_PHASE_NUMBERS[plan.current_phase],
            sessions_completed=plan.total_sessions_completed,
            skills_acquired=plan.skills_acquired,
        )

    def _create_mock_treatment_plan(
        self,
        user_id: UUID,
        plan_id: UUID,
        context: dict[str, Any],
    ) -> TreatmentPlanDTO:
        """Create the treatment plan of a service without a planner, from what the caller stated."""
        from .treatment_planner import TreatmentPlanner
        severity, modality = _stated_severity(context), _stated_modality(context)
        level = TreatmentPlanner.care_level(severity, _stated_phq9(context))
        return TreatmentPlanDTO(
            plan_id=plan_id,
            user_id=user_id,
            primary_diagnosis=_stated_diagnosis(context),
            severity=severity,
            stepped_care_level=level.value,
            referral_required=level == SteppedCareLevel.INTENSIVE_REFERRAL,
            primary_modality=modality,
            adjunct_modalities=[] if modality == TherapyModality.MINDFULNESS else [TherapyModality.MINDFULNESS],
            current_phase=1,
            sessions_completed=0,
            skills_acquired=[],
        )

    async def get_session_state(self, session_id: UUID) -> SessionStateDTO | None:
        """Get current session state as DTO."""
        if not self._session_manager:
            return None

        session = await self._load_session(session_id)
        if not session:
            return None

        return SessionStateDTO(
            session_id=session.session_id,
            user_id=session.user_id,
            treatment_plan_id=session.treatment_plan_id,
            session_number=session.session_number,
            current_phase=session.current_phase,
            mood_rating=session.mood_rating,
            agenda_items=session.agenda_items,
            topics_covered=session.topics_covered,
            skills_practiced=session.skills_practiced,
            current_risk=session.current_risk,
            engagement_score=session.engagement_score,
        )

    async def get_session_owner(self, session_id: UUID) -> UUID | None:
        """Whose session it is; None when there is none. Also of a session that this service holds but does not show:
        its stored copy cannot be read, or nobody can confirm the cached one. Its user may still delete it."""
        if not self._session_manager:
            return None
        try:
            session, stored_owner = await self._load_session(session_id), None
        except UNREADABLE_SESSION:
            session, stored_owner = None, await self._session_store.get_owner(session_id)
        if session is None and session_id not in self._removed_sessions:
            session = self._session_manager.get_session(session_id)
        return session.user_id if session is not None else stored_owner

    async def get_treatment_plan(self, session_id: UUID) -> TreatmentPlanDTO | None:
        """Get treatment plan for session."""
        if not self._session_manager:
            return None

        session = await self._load_session(session_id)
        if not session:
            return None

        return await self._get_plan(session.treatment_plan_id, session.user_id, newest=True)

    async def assign_homework(
        self, session_id: UUID, homework: HomeworkDTO, user_id: UUID | None = None
    ) -> bool:
        """Manually assign homework to session.

        ``user_id`` is the authenticated caller; when provided it is checked
        against the session owner (REV-07 IDOR guard).
        """
        if not self._session_manager:
            return False

        session = await self._load_session(session_id)
        if not session:
            return False

        # IDOR guard (REV-07): only the session owner may have homework assigned.
        if user_id is not None and str(session.user_id) != str(user_id):
            logger.warning("assign_homework_owner_mismatch", session_id=str(session_id))
            return False

        self._session_manager.update_state(session_id, {"homework_assigned": homework})
        await self._persist_session(self._session_manager.get_session(session_id))
        return True

    async def list_techniques(self, modality: TherapyModality | None = None) -> list[TechniqueDTO]:
        """List available techniques."""
        if not self._technique_selector:
            return []
        return self._technique_selector.get_techniques_by_modality(modality)

    async def delete_session(self, session_id: UUID) -> None:
        """Delete session data, and send nothing more of it. An end that failed can have left a record: that gets the
        last risk of the session.

        As in an end, the record has it before the session goes, and a turn in between starts the removal again. A session
        stays while its flags have no place, unless nobody can read the session either: then its user can still delete it."""
        self._unanswered_ends.pop(session_id, None)
        try:
            readable = self._session_store is None or await self._remove_stored(session_id)
        except (Exception, asyncio.CancelledError):
            await self._look_for_removal(session_id)  # it can be gone although the reply was lost
            if session_id in self._removed_sessions:
                await self._leave_uncounted(session_id)
            raise
        await self._leave_uncounted(session_id)
        try:
            await self._record_kept_crises(session_id)
            await self._raise_record(session_id)
        except _FlagsNotStored:
            if readable:
                raise
        self._forget(session_id)

    async def _leave_uncounted(self, session_id: UUID) -> None:
        """A deleted session never counts on its plan, on no worker, although the record of a failed end lets a later end
        succeed. Never raises: the delete does not depend on it."""
        _keep_latest(self._counted_sessions, session_id, None, MAX_REMOVAL_MARKS)
        mark = getattr(self._unit_of_work and self._unit_of_work.sessions, "leave_uncounted", None)
        if mark is None:  # the memory repositories have one process
            return
        try:
            await _stored(mark, session_id)
        except Exception as e:
            logger.error("therapy_deleted_session_not_marked", session_id=str(session_id), error_type=type(e).__name__)

    async def _remove_stored(self, session_id: UUID) -> bool:
        """Remove a session from the store, once a record that it may have holds the risk of the stored copy. False when
        nobody could read that copy."""
        from ..infrastructure.redis_session_repository import SessionPersistConflict
        try:
            stored = await _stored(self._session_store.get_session, session_id)
        except UNREADABLE_SESSION:  # what nobody can read can still be deleted; its risk may have been high
            with contextlib.suppress(_FlagsNotStored):
                await self._raise_record(session_id, RiskLevel.HIGH, removed=False)
            await self._session_store.remove_session(session_id)
            return False
        for _ in range(MAX_REMOVAL_TRIES):
            if stored is None:
                await self._raise_record(session_id)
                version, written_at = -1, None  # no copy has it, so one that is stored meanwhile is not overlooked
            else:
                await self._raise_record(session_id, stored.current_risk, stored.safety_flags)
                version, written_at = stored.version, stored.updated_at
            stored = await _stored(
                self._session_store.remove_session, session_id, version, written_at=written_at)
            if stored is None:
                return True
        raise SessionPersistConflict(session_id)

    async def erase_user_data(
        self, user_id: UUID, *, audit_emit: Any = None
    ) -> "ErasureReport":
        """GDPR right-to-erasure (REV-17): erase ALL of a user's therapy PHI.

        Drives the service's :class:`UserDataErasure` across every registered
        store (therapy_redis, therapy_sessions, treatment_plans,
        outcome_measures). Raises ``RuntimeError`` if erasure was not wired, and —
        via the orchestrator's fail-loud contract — ``ErasureIncomplete`` if any
        store fails, so a partial erasure is never reported complete.
        """
        if self._user_data_erasure is None:
            raise RuntimeError("user data erasure is not configured")
        # P1-2 (Phase C gate) / C.2 RLS: scope the per-user GUC to the TARGET user
        # for the erase. The therapy Postgres tables (treatment_plans,
        # therapy_sessions, outcome_measures) are RLS-protected, so an
        # admin-triggered erasure (request GUC = admin) would be RLS-filtered to the
        # admin's own rows and silently delete NOTHING while attesting the erasure
        # complete.
        with acting_as_user(user_id):
            # Before and after: a turn that runs during the erasure must not store the user's data again from memory.
            await self.purge_user_caches(user_id)
            try:
                return await self._user_data_erasure.erase(
                    str(user_id), audit_emit=audit_emit
                )
            finally:
                await self.purge_user_caches(user_id)

    async def get_user_progress(self, user_id: UUID) -> dict[str, Any]:
        """
        Get user's therapy progress summary.

        Returns session statistics, techniques used, and engagement metrics.

        Parameters
        ----------
        user_id : UUID
            The user identifier.

        Returns
        -------
        dict[str, Any]
            Progress summary including:
            - total_sessions: Total completed sessions
            - completed_homework: Number of completed homework assignments
            - techniques_used: List of techniques practiced
            - total_minutes: Total therapy time in minutes
            - streak_days: Consecutive days with sessions
            - last_session: ISO timestamp of last session
            - mood_trend: Overall mood trajectory
            - engagement_score: Average engagement across sessions
        """
        await self._is_known_erased(user_id)  # what this process still holds of an erased user goes first

        # Get session history from session manager
        completed_sessions = 0
        total_minutes = 0
        techniques_used: set[str] = set()
        last_session = None
        total_engagement = 0.0
        completed_homework = 0
        session_dates: list[datetime] = []
        mood_ratings: list[int] = []

        # Query completed sessions from repository (H-18)
        if self._unit_of_work:
            try:
                persisted_sessions = await self._unit_of_work.sessions.get_by_user(user_id)
                for ps in persisted_sessions:
                    completed_sessions += 1
                    if hasattr(ps, "started_at") and hasattr(ps, "ended_at"):
                        if ps.started_at and ps.ended_at:
                            duration = (ps.ended_at - ps.started_at).total_seconds() / 60
                            total_minutes += int(duration)
                    if hasattr(ps, "skills_practiced"):
                        techniques_used.update(ps.skills_practiced or [])
                    if hasattr(ps, "started_at") and ps.started_at:
                        session_dates.append(ps.started_at)
                        if last_session is None or ps.started_at > last_session:
                            last_session = ps.started_at
            except PHIDecryptError:
                raise  # the history exists and cannot be read: it is not empty
            except Exception as e:
                logger.warning("progress_repository_query_failed", error_type=type(e).__name__)

        if self._session_manager:
            # Get user's active session history
            user_sessions = await self._running_sessions(user_id)
            completed_sessions += len(user_sessions)

            for session in user_sessions:
                # Calculate session duration (H-19: fix start_time -> started_at)
                if hasattr(session, "started_at") and session.started_at:
                    end_time = getattr(session, "ended_at", None) or datetime.now(timezone.utc)
                    duration = (end_time - session.started_at).total_seconds() / 60
                    total_minutes += int(duration)

                # Collect techniques used
                if hasattr(session, "skills_practiced"):
                    techniques_used.update(session.skills_practiced or [])

                # Track last session and collect dates for streak calculation (H-19: fix start_time -> started_at)
                if hasattr(session, "started_at") and session.started_at:
                    session_dates.append(session.started_at)
                    if last_session is None or session.started_at > last_session:
                        last_session = session.started_at

                # Accumulate engagement scores
                if hasattr(session, "engagement_score"):
                    total_engagement += session.engagement_score or 0.0

                # Count completed homework
                if hasattr(session, "homework_assigned"):
                    for hw in session.homework_assigned or []:
                        if hasattr(hw, "completed") and hw.completed:
                            completed_homework += 1

                # Collect mood ratings for trend calculation
                if hasattr(session, "mood_rating") and session.mood_rating is not None:
                    mood_ratings.append(session.mood_rating)

        avg_engagement = total_engagement / max(completed_sessions, 1)

        # Calculate streak days (consecutive days with sessions)
        streak_days = self._calculate_streak_days(session_dates)

        # Calculate mood trend
        mood_trend = self._calculate_mood_trend(mood_ratings)

        return {
            "user_id": str(user_id),
            "total_sessions": completed_sessions,
            "completed_homework": completed_homework,
            "techniques_used": list(techniques_used),
            "total_minutes": total_minutes,
            "streak_days": streak_days,
            "last_session": last_session.isoformat() if last_session else None,
            "mood_trend": mood_trend,
            "engagement_score": round(avg_engagement, 2),
        }

    async def _running_sessions(self, user_id: UUID) -> list[SessionState]:
        """The user's sessions that have not ended: those in memory, and those that only the store has any more. Never
        raises: without an answer of the store the ones in memory count."""
        running = self._session_manager.get_user_sessions(user_id)
        if not hasattr(self._session_store, "get_active_sessions"):
            return running
        try:
            stored = await _within(
                self._session_store.get_active_sessions(user_id), CRISIS_SESSION_STORE_TIMEOUT_SECONDS)
        except Exception as e:
            logger.warning("therapy_running_sessions_not_read", error_type=type(e).__name__)
            return running
        known = {session.session_id for session in running}
        return running + [s for s in stored if s.session_id not in known and not self._is_removed(s)]

    def _calculate_streak_days(self, session_dates: list[datetime]) -> int:
        """Calculate consecutive days with sessions ending at today or yesterday."""
        if not session_dates:
            return 0

        # Get unique dates (just the date part)
        unique_dates = sorted(set(d.date() for d in session_dates), reverse=True)
        if not unique_dates:
            return 0

        # Check if streak is current (includes today or yesterday)
        today = datetime.now(timezone.utc).date()
        if unique_dates[0] < today - timedelta(days=1):
            return 0  # Streak broken

        # Count consecutive days
        streak = 1
        for i in range(1, len(unique_dates)):
            if unique_dates[i - 1] - unique_dates[i] == timedelta(days=1):
                streak += 1
            else:
                break

        return streak

    def _calculate_mood_trend(self, mood_ratings: list[int]) -> str:
        """Calculate mood trend from recent ratings."""
        if len(mood_ratings) < 2:
            return "stable"

        # Use last 5 ratings for trend
        recent = mood_ratings[-5:]
        if len(recent) < 2:
            return "stable"

        # Calculate simple linear regression slope
        n = len(recent)
        sum_x = sum(range(n))
        sum_y = sum(recent)
        sum_xy = sum(i * r for i, r in enumerate(recent))
        sum_xx = sum(i * i for i in range(n))

        denominator = n * sum_xx - sum_x * sum_x
        if denominator == 0:
            return "stable"

        slope = (n * sum_xy - sum_x * sum_y) / denominator

        # Classify trend based on slope
        if slope > 0.3:
            return "improving"
        elif slope < -0.3:
            return "declining"
        else:
            return "stable"

    async def get_status(self) -> dict[str, Any]:
        """Get service status."""
        active_sessions = self._session_manager.get_active_session_count() if self._session_manager else 0
        return {
            "status": "operational" if self._initialized else "initializing",
            "initialized": self._initialized,
            "statistics": self._stats,
            "active_sessions": active_sessions,
            "treatment_plans_loaded": len(self._treatment_plans),
        }

    @property
    def stats(self) -> dict[str, int]:
        """Get service statistics counters."""
        return self._stats
