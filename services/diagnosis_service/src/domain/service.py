"""
Solace-AI Diagnosis Service - 4-Step Chain-of-Reasoning Orchestration.
AMIE-inspired diagnostic reasoning with anti-sycophancy mechanisms.
"""
from __future__ import annotations
import asyncio
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, NamedTuple, TYPE_CHECKING
from uuid import UUID, uuid4
from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from solace_clinical import level_rank
from solace_common.enums import CrisisLevel
from solace_events.service_plane import record_publish_failure
from solace_infrastructure.runtime.metrics import CRISIS_DETECTED
from ..schemas import (
    DiagnosisPhase, ReasoningStep, SeverityLevel,
    SymptomDTO, HypothesisDTO, DifferentialDTO, ReasoningStepResultDTO,
)
from .models import (
    SessionState, AssessmentResult, ExtractionResult, DifferentialResult,
    SessionStartResult, SessionEndResult, HistoryResult, ChallengeResult,
)
from .advocate import DevilsAdvocate, AdvocateSettings
from .confidence import ConfidenceCalibrator, ConfidenceSettings
from .erasure import build_user_data_erasure
from .risk import (
    DiagnosisRiskScreen, raise_for_symptoms, reported_screen, screen_diagnosis_message, screen_off_loop,
)
from ..events import (
    SERVICE_NAME, EventDispatcher, EventFactory, SymptomExtractedEvent, HypothesisGeneratedEvent,
    DiagnosisRecordedEvent, build_crisis_detected_event,
)
from services.shared import ServiceBase

if TYPE_CHECKING:
    from .symptom_extractor import SymptomExtractor
    from .differential import DifferentialGenerator
    from ..infrastructure.repository import DiagnosisRepositoryPort
    from solace_infrastructure.gdpr import ErasureReport

logger = structlog.get_logger(__name__)

# The orchestrator gives one hop 8 s (IF-11), and its clients send a turn that took too long again: every repeat pages
# again. A turn that is this old stops waiting for its page, and the reasoning chain gets what the turn has left.
TURN_LIMIT_SECONDS = 7.5
# The turn waits this long for one use of the session store, which has a 5 s timeout of its own per Redis call.
STORE_WAIT_SECONDS = 1.5
# The capture of a crisis event in the outbox is given up after this time: the reply waits for it.
CRISIS_PUBLISH_SECONDS = 2.0
# The stop waits this long for the pages that are left. It must fit into one shutdown step of the runtime (5 s).
STOP_WAIT_SECONDS = 4.0
# So many crises of sessions that could not be read are kept until they can be (``_keep_unread_crisis``).
MAX_UNREAD_CRISES = 1000

# What ``degraded`` says about a page that nobody may rely on (one vocabulary with therapy and the orchestrator).
CRISIS_EVENT_PUBLISH_FAILED = "crisis_event_publish_failed"
CRISIS_EVENT_UNPUBLISHED = "crisis_event_unpublished"

# What every turn in CRISIS asks, whatever else is missing.
CRISIS_SAFETY_QUESTION = "I want to make sure you're safe right now. Can you tell me more about how you're feeling?"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class _Began(NamedTuple):
    """What a turn found when it began: the phase that it answers from, and the end of the crisis watch in its session.
    An unknown session is in RAPPORT."""
    phase: DiagnosisPhase = DiagnosisPhase.RAPPORT
    watch_until: datetime | None = None


@dataclass
class _RaisedRisk:
    """The risk of one turn as far as it is known, the one page that it sends if it is a crisis, and what its
    reasoning had to do without."""
    screen: DiagnosisRiskScreen
    turn_id: UUID = field(default_factory=uuid4)
    page: asyncio.Task[list[str]] | None = None  # ``_publish_crisis``: its result is the degraded reasons
    degraded: list[str] = field(default_factory=list)


class DiagnosisServiceSettings(BaseSettings):
    """Diagnosis service configuration."""
    max_reasoning_time_ms: int = Field(default=6000)
    enable_anti_sycophancy: bool = Field(default=True)
    min_confidence_threshold: float = Field(default=0.3)
    max_hypotheses: int = Field(default=5)
    phase_transition_threshold: float = Field(default=0.7)
    enable_longitudinal_tracking: bool = Field(default=True)
    challenge_frequency: float = Field(default=0.3)
    # The crisis watch after a HIGH or CRITICAL turn (D-06). It ends when both have passed, so neither may be endless.
    crisis_watch_turns: int = Field(default=3, ge=0, le=100)
    crisis_watch_seconds: int = Field(default=1800, ge=0, le=86400)

    @field_validator("crisis_watch_seconds")
    @classmethod
    def _the_watch_is_not_switched_off(cls, seconds: int, info: ValidationInfo) -> int:
        """One of the two may be 0. With both at 0 the first calm turn would leave CRISIS, and nobody would see it."""
        if seconds == 0 and info.data.get("crisis_watch_turns") == 0:
            raise ValueError("the crisis watch cannot be switched off: its turns and its seconds must not both be 0")
        return seconds

    model_config = SettingsConfigDict(
        env_prefix="DIAGNOSIS_SERVICE_", env_file=".env", extra="ignore", populate_by_name=True
    )


class DiagnosisService(ServiceBase):
    """Main diagnosis service orchestrating 4-step Chain-of-Reasoning."""

    def __init__(self, settings: DiagnosisServiceSettings | None = None,
                 symptom_extractor: SymptomExtractor | None = None,
                 differential_generator: DifferentialGenerator | None = None,
                 repository: DiagnosisRepositoryPort | None = None,
                 advocate: DevilsAdvocate | None = None,
                 calibrator: ConfidenceCalibrator | None = None,
                 event_dispatcher: EventDispatcher | None = None,
                 session_store: Any = None,
                 event_publisher: Callable[..., Awaitable[UUID]] | None = None) -> None:
        self._settings = settings or DiagnosisServiceSettings()
        self._symptom_extractor = symptom_extractor
        self._differential_generator = differential_generator
        self._repository = repository
        self._advocate = advocate or DevilsAdvocate()
        self._calibrator = calibrator or ConfidenceCalibrator()
        self._event_dispatcher = event_dispatcher
        self._event_publisher = event_publisher  # the event plane's publish: a crisis event pages a clinician
        self._session_store = session_store  # REV-16 durable Redis live-session store (optional)
        self._active_sessions: dict[UUID, SessionState] = {}
        # By session and user: the crises of sessions that could not be read, until they can be. Under the lock too.
        self._unread_crises: dict[tuple[UUID, UUID], SessionState] = {}
        self._user_session_counts: dict[UUID, int] = {}
        self._user_history: dict[UUID, list[dict[str, Any]]] = {}
        # Every session of this process shares the lock, and a crisis turn takes it: never await a store under it.
        self._session_lock = asyncio.Lock()
        # Both for ``_load_session``: the sessions and users whose stored copies are being deleted, and the number of
        # deletions that have ended.
        self._deleting: Counter[UUID] = Counter()
        self._deletions = 0
        self._pages: set[asyncio.Task[list[str]]] = set()  # the loop itself keeps no strong reference
        self._abandoned: set[asyncio.Task[Any]] = set()  # cancelled calls that are still cleaning up
        self._initialized = False
        self._stats = {"assessments": 0, "extractions": 0, "differentials": 0,
                      "sessions_started": 0, "sessions_ended": 0, "challenges": 0}

    async def initialize(self) -> None:
        """Initialize the diagnosis service."""
        logger.info("diagnosis_service_initializing")
        self._initialized = True
        logger.info("diagnosis_service_initialized", settings={
            "anti_sycophancy": self._settings.enable_anti_sycophancy,
            "max_hypotheses": self._settings.max_hypotheses,
        })

    async def shutdown(self) -> None:
        """Shutdown the diagnosis service."""
        logger.info("diagnosis_service_shutting_down", stats=self._stats)
        self._initialized = False
        await self.finish_crisis_pages()
        if self._unread_crises:
            logger.error("diagnosis_unread_crises_lost", count=len(self._unread_crises))

    async def finish_crisis_pages(self) -> None:
        """Wait for the pages that outlasted their turns. Runs before the event bridge and the event plane stop."""
        if not self._pages:
            return
        _, pending = await asyncio.wait(set(self._pages), timeout=STOP_WAIT_SECONDS)
        if pending:
            logger.error("crisis_pages_unfinished", pending=len(pending), waited_seconds=round(STOP_WAIT_SECONDS, 1))

    async def _load_session(self, session_id: UUID):
        """Recover a live session from the durable store on a cache miss (REV-16
        read-through), hydrating the in-process cache. Returns None if unknown.
        When no store is configured this is just the in-memory lookup.

        P1-5: on a cache HIT with a durable store configured, reconcile before use.
        A miss-only read-through trusts a possibly-stale cache: on a non-sticky
        multi-worker LB another worker can have advanced the durable session (e.g.
        escalated current risk + safety_flags) after this worker cached it. Re-read
        the durable copy and adopt it when it is newer (``durable.version >
        cached.version``), otherwise keep the cache — so this turn never operates on,
        and never re-persists over, downgraded clinical state.

        The read runs outside the session lock, so its answer can be older than the end of the session or the erasure
        of its user. A stored copy that is being deleted counts as gone, and if a deletion ended during the read, the
        read is repeated: an ended or erased session does not come back into memory.

        A crisis that came while the session could not be read is brought into it (``_settle_unread_crisis``)."""
        while True:
            deletions = self._deletions
            durable = None if self._session_store is None else await self._session_store.get_session(session_id)
            async with self._session_lock:
                if deletions != self._deletions:
                    continue
                if durable is not None and (session_id in self._deleting or durable.user_id in self._deleting):
                    durable = None
                session = self._active_sessions.get(session_id)
                if session is None:
                    # Miss: hydrate from the durable store (unchanged behavior).
                    if durable is not None:
                        self._active_sessions[session_id] = durable
                        session = durable
                elif durable is not None and durable.version > session.version:
                    # Hit but stale: adopt the newer durable copy. It takes over the flags of the cached
                    # copy, which may never have been stored (``_store_turn``).
                    from ..infrastructure.redis_session_repository import merge_safety_flags
                    merge_safety_flags(durable, session)
                    self._active_sessions[session_id] = durable
                    session = durable
                self._settle_unread_crisis(session_id, session)
                return session

    def _keep_unread_crisis(self, session_id: UUID, user_id: UUID, flags: list[str]) -> None:
        """Start the crisis watch of a session that exists, as far as anyone knows, but could not be read. The watch
        and the flags wait in this process for the next read of the session. The caller holds the session lock."""
        kept = self._unread_crises.pop((session_id, user_id), None) or SessionState(
            session_id=session_id, user_id=user_id, phase=DiagnosisPhase.CRISIS)
        self._start_crisis_watch(kept, _now())
        kept.safety_flags = list(dict.fromkeys([*flags, *kept.safety_flags]))
        self._unread_crises[session_id, user_id] = kept
        logger.error("diagnosis_crisis_kept_until_session_is_read", session_id=str(session_id), safety_flags=flags)
        if len(self._unread_crises) > MAX_UNREAD_CRISES:
            del self._unread_crises[next(iter(self._unread_crises))]  # the oldest
            logger.error("diagnosis_unread_crises_lost", count=1)

    def _settle_unread_crisis(self, session_id: UUID, session: SessionState | None) -> None:
        """The session was read: bring the crisis that its user had meanwhile into it, and forget what was kept for the
        session id. An unknown session has no watch, and the crisis of another user is none of this session. The
        caller holds the session lock."""
        for key in [k for k in self._unread_crises if k[0] == session_id]:
            kept = self._unread_crises.pop(key)
            if session is None or session.user_id != kept.user_id:
                continue
            kept.phase_before_crisis = (
                session.phase_before_crisis if session.phase is DiagnosisPhase.CRISIS else session.phase)
            from ..infrastructure.redis_session_repository import merge_safety_flags
            merge_safety_flags(session, kept)

    @asynccontextmanager
    async def _deletion_of(self, owner: UUID) -> AsyncIterator[None]:
        """Take a session, or everything of a user, out of memory while the body deletes the stored copies.

        Until the body ends, also with an error, ``_load_session`` does not bring a stored copy back. What another
        request put into memory meanwhile is taken out at the end."""
        self._deleting[owner] += 1
        try:
            await self._forget_in_memory(owner)
            yield
        finally:
            self._deleting[owner] -= 1
            if not self._deleting[owner]:
                del self._deleting[owner]
            self._deletions += 1
            await self._forget_in_memory(owner)

    async def _forget_in_memory(self, owner: UUID) -> None:
        """Drop the session with this id, or the sessions, the history and the session count of this user, and the
        unread crises of either."""
        self._user_history.pop(owner, None)
        self._user_session_counts.pop(owner, None)
        async with self._session_lock:
            for sid, session in list(self._active_sessions.items()):
                if owner in (sid, session.user_id):
                    self._active_sessions.pop(sid, None)
            for key in [k for k in self._unread_crises if owner in k]:
                del self._unread_crises[key]

    async def _persist_session(self, session, *, fail_loud: bool = False) -> None:
        """Durable write-through with CAS-merge on ``safety_flags`` (REV-16). No-op
        when no store is configured.

        A persistent CAS conflict is logged loud. It is normally best-effort — the
        in-memory working copy is authoritative for the current turn and the next
        turn re-persists — so it does NOT fail the turn. BUT when ``fail_loud`` is
        set (P2-9), the turn carries a crisis safety escalation that has no
        guaranteed "next turn": swallowing CAS exhaustion could leave the durable
        session reflecting the PRE-crisis state if this worker then crashes or the
        next turn lands elsewhere. In that case re-raise so the API surfaces a 500
        and the escalation is retried rather than silently un-persisted."""
        if self._session_store is None or session is None:
            return
        from ..infrastructure.redis_session_repository import SessionPersistConflict
        try:
            await self._session_store.save_session_cas_merge(session)
        except SessionPersistConflict:
            logger.error(
                "diagnosis_session_persist_cas_exhausted",
                session_id=str(session.session_id),
                crisis=fail_loud,
            )
            if fail_loud:
                raise

    async def assess(self, user_id: UUID, session_id: UUID, message: str,
                     conversation_history: list[dict[str, str]],
                     existing_symptoms: list[SymptomDTO],
                     current_phase: DiagnosisPhase,
                     current_differential: DifferentialDTO | None,
                     user_context: dict[str, Any], *,
                     turn_id: UUID | None = None) -> AssessmentResult:
        """Execute full 4-step Chain-of-Reasoning assessment.

        The crisis screen and its page come first: before the session store, before the owner check and before any
        LLM call. A crisis turn answers without the reasoning chain, so the disclosure never reaches the LLM. A turn
        sends at most one page, also when step 1 finds the crisis; ``degraded`` says so if it may not have arrived.
        On any other turn the chain is guarded by ``max_reasoning_time_ms``; a timeout returns a partial result
        (L-06) that keeps the risk of the turn and says ``reasoning_timeout`` in ``degraded``.
        The turn ends after ``TURN_LIMIT_SECONDS`` also while the page is still being captured.

        ``current_phase`` is what the client claims, and it is ignored: the phase is that of the session. After a
        crisis the session stays in CRISIS for the crisis watch, and each turn asks the safety question. The watch
        changes nothing else: a calm turn keeps its own risk and pages nobody.
        """
        start_time = time.perf_counter()
        turn_id = turn_id or uuid4()
        self._stats["assessments"] += 1
        # Nothing below can drop the page of the screen. Step 1 adds what the extractor finds to ``raised``, so that a
        # failure of the rest of the chain does not lose that either.
        raised = await self._screen_and_raise(message, user_id, session_id, turn_id)
        # REV-16 read-through: recover the session from the durable store if it was
        # created on another worker (or before a restart), so the IDOR check and
        # _update_session operate on the real session instead of dropping the turn.
        read = await self._read_session(session_id, turn_id, crisis=raised.screen.is_crisis)
        result: AssessmentResult | None = None
        began = _Began()
        if not self._is_foreign(session_id, user_id):
            if raised.screen.is_crisis:
                result = self._with_risk(
                    self._result_without_reasoning(self._own_session(session_id, user_id), start_time), raised.screen)
            else:
                began = self._begin(self._own_session(session_id, user_id), _now())
                result = await self._reason(
                    user_id, session_id, message, conversation_history, existing_symptoms, began.phase,
                    current_differential, user_context, start_time, raised, turn_id)
            session = await self._update_session(session_id, result, message=message, user_id=user_id, began=began,
                                                 crisis=raised.screen.is_crisis, read=read)
            if read:
                await self._store_turn(session, turn_id, result, crisis=raised.screen.is_crisis)
            else:
                # Another worker may have stored newer turns than the copy in memory has. A write would replace them;
                # the next turn that can read the store merges the flags of this one.
                logger.error("diagnosis_session_persist_skipped", session_id=str(session_id), turn_id=str(turn_id))
                result.degraded += ["session_store_unavailable", "session_persist_failed"]
        # IDOR guard (REV-07): assess mutates the session's clinical state, so an already-existing session must belong
        # to the caller. The second look finds one that came into memory while the turn ran; nothing was written to it.
        if result is None or self._is_foreign(session_id, user_id):
            logger.warning("assess_owner_mismatch", session_id=str(session_id), user_id=str(user_id))
            # The risk is that of the caller's own message; nothing of the session is returned.
            result = self._with_risk(AssessmentResult(
                extracted_symptoms=existing_symptoms,
                confidence_score=Decimal("0"),
            ), raised.screen)
            result.safety_flags.insert(0, "unauthorized_session")
            result.degraded = [] if read else ["session_store_unavailable"]
        result.degraded += await self._page_outcome(
            raised.page, TURN_LIMIT_SECONDS - (time.perf_counter() - start_time))
        logger.debug("assessment_completed", user_id=str(user_id), turn_id=str(turn_id),
                     time_ms=result.processing_time_ms)
        return result

    @staticmethod
    def _begin(session: SessionState | None, now: datetime) -> _Began:
        """The phase that an ordinary turn starts from. CRISIS, unless the watch of the session is over: its turns AND
        its time have passed (the reading of WS-10.6). Changes nothing: ``_apply_crisis_watch`` counts the turn when it
        has an answer, so a turn that fails and is sent again counts once."""
        if session is None:
            return _Began()
        phase, until = session.phase, session.crisis_watch_until
        if (phase is DiagnosisPhase.CRISIS and until is not None
                and session.crisis_watch_turns_left <= 0 and now >= until):
            phase = session.phase_before_crisis or DiagnosisPhase.RAPPORT
        return _Began(phase, until)

    def _start_crisis_watch(self, session: SessionState, now: datetime) -> None:
        session.crisis_watch_turns_left = self._settings.crisis_watch_turns
        session.crisis_watch_until = now + timedelta(seconds=self._settings.crisis_watch_seconds)

    def _apply_crisis_watch(self, session: SessionState, next_phase: DiagnosisPhase, began: _Began, *, crisis: bool,
                            now: datetime) -> DiagnosisPhase:
        """Start, count down or end the crisis watch, and return the phase of the session after a turn that wants to
        go to ``next_phase``. The session may have changed since the turn began."""
        if crisis:
            if session.phase is not DiagnosisPhase.CRISIS:
                session.phase_before_crisis = session.phase
            self._start_crisis_watch(session, now)
            return DiagnosisPhase.CRISIS
        was_watched = began.phase is DiagnosisPhase.CRISIS
        if session.phase is not DiagnosisPhase.CRISIS:
            # A turn whose watch another turn has ended meanwhile does not bring it back.
            return session.phase if was_watched else next_phase
        if began.watch_until != session.crisis_watch_until:
            return DiagnosisPhase.CRISIS  # a crisis came after this turn had begun: it is not one of the turns after it
        if session.crisis_watch_until is None:
            # CRISIS from a version without the watch. Nobody knows when the crisis was: the watch starts now.
            self._start_crisis_watch(session, now)
        elif was_watched:
            session.crisis_watch_turns_left = max(session.crisis_watch_turns_left - 1, 0)
        else:
            session.phase_before_crisis = None  # the watch was over when the turn began
            return next_phase
        return DiagnosisPhase.CRISIS

    async def _read_session(self, session_id: UUID, turn_id: UUID, *, crisis: bool) -> bool:
        """Bring the stored session of the turn into memory. An ordinary turn fails if the store does. A crisis turn
        tries twice and then goes on with the copy in memory: an error would make the caller send the crisis again."""
        for _ in range(2):
            try:
                await self._within(self._load_session(session_id), STORE_WAIT_SECONDS)
                return True
            except Exception as e:
                if not crisis:
                    raise
                logger.error("diagnosis_session_load_failed", session_id=str(session_id), turn_id=str(turn_id),
                             error_type=type(e).__name__)
        return False

    def _own_session(self, session_id: UUID, user_id: UUID) -> SessionState | None:
        """The session in memory, if it belongs to the user. Another request can bring it in during any await."""
        session = self._active_sessions.get(session_id)
        return session if session is not None and session.user_id == user_id else None

    def _is_foreign(self, session_id: UUID, user_id: UUID) -> bool:
        """Whether the session in memory belongs to somebody else."""
        return session_id in self._active_sessions and self._own_session(session_id, user_id) is None

    async def _within(self, call: Coroutine[Any, Any, Any], seconds: float) -> Any:
        """The result of the call, or ``TimeoutError`` after ``seconds``. Unlike ``asyncio.wait_for`` it does not wait
        for the clean-up of a call that it cancels: that can last as long as a silent connection does."""
        task = asyncio.create_task(call)
        try:
            await asyncio.wait({task}, timeout=max(seconds, 0))
        finally:
            if not task.done():
                task.cancel()
                self._abandoned.add(task)
                task.add_done_callback(self._forget)
        if not task.done():
            raise asyncio.TimeoutError
        return task.result()

    def _forget(self, task: asyncio.Task[Any]) -> None:
        """Drop an abandoned call. Its error is read, so that asyncio does not log it with its text."""
        self._abandoned.discard(task)
        if not task.cancelled():
            task.exception()

    @staticmethod
    def _result_without_reasoning(session: SessionState | None, start_time: float) -> AssessmentResult:
        """The result of a turn whose chain did not run or did not end. It keeps the differential of the session."""
        return AssessmentResult(
            differential=(session.differential if session else None) or DifferentialDTO(),
            processing_time_ms=int((time.perf_counter() - start_time) * 1000),
        )

    def _with_risk(self, result: AssessmentResult, screen: DiagnosisRiskScreen) -> AssessmentResult:
        """Write the risk of the turn into its result. A crisis sets the phase and the reply, whatever they were."""
        result.risk_level, result.detection_layer = screen.level, screen.detection_layer
        result.risk_categories, result.safety_flags = sorted(screen.categories), screen.flags
        if screen.is_crisis:
            self._answer_in_crisis(result)
        return result

    def _answer_in_crisis(self, result: AssessmentResult) -> None:
        """Set the CRISIS phase and the reply that asks the safety question. The risk of the turn stays as it is."""
        result.phase, result.next_question = DiagnosisPhase.CRISIS, CRISIS_SAFETY_QUESTION
        result.response_text = self._generate_response(DiagnosisPhase.CRISIS, result.differential,
                                                       CRISIS_SAFETY_QUESTION)

    async def _reason(self, user_id: UUID, session_id: UUID, message: str,
                      conversation_history: list[dict[str, str]],
                      existing_symptoms: list[SymptomDTO],
                      current_phase: DiagnosisPhase,
                      current_differential: DifferentialDTO | None,
                      user_context: dict[str, Any],
                      start_time: float,
                      raised: _RaisedRisk,
                      turn_id: UUID) -> AssessmentResult:
        """Run the reasoning chain within its time. A timeout, and on a crisis any error, keeps the risk of the turn."""
        left = TURN_LIMIT_SECONDS - (time.perf_counter() - start_time)
        if self._session_store is not None:
            left -= STORE_WAIT_SECONDS
        seconds = min(self._settings.max_reasoning_time_ms / 1000, left)
        try:
            result = await self._within(
                self._run_assessment_chain(
                    user_id, session_id, message, conversation_history,
                    existing_symptoms, current_phase, current_differential,
                    user_context, start_time, raised,
                ),
                seconds,
            )
        except asyncio.TimeoutError:
            reason = "reasoning_timeout"
            logger.warning(
                "assessment_timeout",
                user_id=str(user_id),
                session_id=str(session_id),
                turn_id=str(turn_id),
                elapsed_ms=int((time.perf_counter() - start_time) * 1000),
                timeout_ms=int(seconds * 1000),
            )
        except Exception as e:
            if not raised.screen.is_crisis:
                raise
            reason = "reasoning_failed"
            logger.error("assessment_failed", session_id=str(session_id), turn_id=str(turn_id),
                         error_type=type(e).__name__)
        else:
            result.degraded = list(dict.fromkeys(raised.degraded))
            return self._with_risk(result, raised.screen)
        result = self._result_without_reasoning(self._own_session(session_id, user_id), start_time)
        result.phase = current_phase
        result.extracted_symptoms = existing_symptoms
        result.response_text = "I need a moment to think through this more carefully. Could you tell me a bit more?"
        result.confidence_score = Decimal("0.3")
        result.degraded = list(dict.fromkeys([*raised.degraded, reason]))
        if current_phase is DiagnosisPhase.CRISIS:
            self._answer_in_crisis(result)
        return self._with_risk(result, raised.screen)

    async def _store_turn(self, session: SessionState | None, turn_id: UUID, result: AssessmentResult, *,
                          crisis: bool) -> None:
        """Write the session of the turn through to the durable store (REV-16: symptoms, differential, phase and
        safety_flags, with CAS-merge so a concurrent write can't clobber it).

        P2-9: a crisis turn whose CAS contention exhausts the retry budget still fails loud (WS-16.7 changes that).
        A store that is down or does not answer in time does not take the reply: the page goes elsewhere, and an
        error would make the caller send the turn, and page, again.
        ``session`` is the one that this turn updated; without one there is nothing to store."""
        if session is None:
            return
        from ..infrastructure.redis_session_repository import SessionPersistConflict
        version = session.version
        try:
            await self._within(self._persist_session(session, fail_loud=crisis), STORE_WAIT_SECONDS)
        except SessionPersistConflict:
            raise
        except Exception as e:
            logger.error("diagnosis_session_persist_failed", session_id=str(session.session_id), turn_id=str(turn_id),
                         crisis=crisis, error_type=type(e).__name__)
            result.degraded.append("session_persist_failed")
            # The store advances the version before it knows that the write arrived. Left like that, it would hide
            # the next write of another worker, and the next save here would drop that worker's flags.
            session.version = version
        if session.phase is DiagnosisPhase.CRISIS and result.phase is not DiagnosisPhase.CRISIS:
            # The merge has brought a crisis of another worker, or another turn has found one.
            self._answer_in_crisis(result)

    async def _run_assessment_chain(
        self, user_id: UUID, session_id: UUID, message: str,
        conversation_history: list[dict[str, str]],
        existing_symptoms: list[SymptomDTO],
        current_phase: DiagnosisPhase,
        current_differential: DifferentialDTO | None,
        user_context: dict[str, Any],
        start_time: float,
        raised: _RaisedRisk,
    ) -> AssessmentResult:
        """Inner coroutine executing the 4-step reasoning chain."""
        result = AssessmentResult()
        reasoning_chain: list[ReasoningStepResultDTO] = []
        step1_start = time.perf_counter()
        step1_result = await self._step1_analyze(message, conversation_history, existing_symptoms,
                                                  user_id=user_id, session_id=session_id, raised=raised)
        reasoning_chain.append(ReasoningStepResultDTO(
            step=ReasoningStep.ANALYZE, input_summary=f"Message: {len(message)} chars",
            output_summary=f"Extracted {len(step1_result['symptoms'])} symptoms",
            duration_ms=int((time.perf_counter() - step1_start) * 1000), details=step1_result,
        ))
        step2_start = time.perf_counter()
        step2_result = await self._step2_hypothesize(step1_result["symptoms"], user_context,
                                                      user_id=user_id, session_id=session_id)
        raised.degraded += step2_result.get("degraded", [])
        reasoning_chain.append(ReasoningStepResultDTO(
            step=ReasoningStep.HYPOTHESIZE, input_summary=f"{len(step1_result['symptoms'])} symptoms",
            output_summary=f"Generated {len(step2_result['hypotheses'])} hypotheses",
            duration_ms=int((time.perf_counter() - step2_start) * 1000), details=step2_result,
        ))
        step3_start = time.perf_counter()
        step3_result = await self._step3_challenge(step2_result["hypotheses"], step1_result["symptoms"])
        # Forward missing_info from step 2 so step 4 can use it
        step3_result["missing_info"] = step2_result.get("missing_info", [])
        reasoning_chain.append(ReasoningStepResultDTO(
            step=ReasoningStep.CHALLENGE, input_summary=f"{len(step2_result['hypotheses'])} hypotheses",
            output_summary=f"Identified {len(step3_result['challenges'])} challenges",
            duration_ms=int((time.perf_counter() - step3_start) * 1000), details=step3_result,
        ))
        step4_start = time.perf_counter()
        # Retrieve session for calibration context (H-08)
        session = self._own_session(session_id, user_id)
        # REV-30: the current message's freshly-extracted symptoms (step 1) are not
        # merged into session.symptoms until _update_session runs AFTER this chain
        # completes. Without merging them here, step-4 Bayesian calibration would see
        # only PRIOR-turn symptoms and ignore THIS utterance's symptoms. Build a
        # current-turn-inclusive working set, deduplicated by name (case-insensitive)
        # against the persisted session symptoms — mirroring the dedup _update_session
        # later applies — so calibration counts this turn's symptoms without the
        # subsequent persistence double-counting them. This is a local view only;
        # session.symptoms is left untouched here.
        prior_symptoms = list(session.symptoms) if session else []
        prior_names = {s.name.lower() for s in prior_symptoms}
        current_new = [s for s in step1_result["symptoms"] if s.name.lower() not in prior_names]
        working_symptoms = prior_symptoms + current_new
        step4_result = await self._step4_synthesize(step2_result["hypotheses"], step3_result,
                                                     current_phase, message, session=session,
                                                     working_symptoms=working_symptoms)
        reasoning_chain.append(ReasoningStepResultDTO(
            step=ReasoningStep.SYNTHESIZE, input_summary="All previous steps",
            output_summary=f"Final confidence: {step4_result['confidence']:.2f}",
            duration_ms=int((time.perf_counter() - step4_start) * 1000), details=step4_result,
        ))
        result.phase = self._determine_next_phase(current_phase, step4_result["confidence"],
                                                   safety_flags=raised.screen.flags)
        result.extracted_symptoms = step1_result["symptoms"]
        result.differential = step4_result["differential"]
        result.reasoning_chain = reasoning_chain
        result.next_question = step4_result["next_question"]
        result.response_text = step4_result["response"]
        result.confidence_score = Decimal(str(step4_result["confidence"]))
        result.processing_time_ms = int((time.perf_counter() - start_time) * 1000)
        return result

    async def _step1_analyze(self, message: str, history: list[dict[str, str]],
                             existing: list[SymptomDTO],
                             user_id: UUID | None = None,
                             session_id: UUID | None = None,
                             raised: _RaisedRisk | None = None) -> dict[str, Any]:
        """Step 1: Analyze - Extract symptoms and information, and page for a crisis that only the extractor finds.
        ``raised`` holds the risk of the turn so far, with its page if it has one; the extractor's is added to it."""
        if raised is None:
            raised = await self._screen_and_raise(message, user_id, session_id, uuid4())
        before = raised.screen
        indicators = before.indicators
        extraction = await self._extract_or_none(message, history, existing, session_id)
        if extraction is None:
            result = {"symptoms": existing, "temporal": {}, "contextual": []}
        else:
            result = {"symptoms": extraction.symptoms, "temporal": extraction.temporal_info,
                      "contextual": extraction.contextual_factors}
            # An extractor can add a flag or raise the level, never lower what the screen found.
            raised.screen = self._raised_by(extraction, before)
            raised.degraded += getattr(extraction, "degraded", [])
            indicators = list(dict.fromkeys([*extraction.risk_indicators, *indicators, *raised.screen.indicators]))
            if raised.screen.level is not before.level:
                self._report_risk(raised, user_id, session_id)
        result.update(risk_indicators=indicators, risk_level=raised.screen.level.value)
        # Dispatch symptom extraction events
        if self._event_dispatcher and result["symptoms"]:
            for s in result["symptoms"]:
                await self._event_dispatcher.dispatch(SymptomExtractedEvent(
                    user_id=user_id, session_id=session_id,
                    symptom_id=s.symptom_id, symptom_name=s.name,
                    severity=s.severity, confidence=s.confidence,
                ))
        return result

    async def _extract_or_none(self, message: str, history: list[dict[str, str]], existing: list[SymptomDTO],
                               session_id: UUID | None) -> Any:
        """The extraction, or None without an extractor or when it raises: the turn then goes on without one."""
        if self._symptom_extractor is None:
            return None
        try:
            return await self._symptom_extractor.extract(message, history, existing)
        except Exception as e:
            # Only the type is logged: the error's text may quote the message.
            logger.error("symptom_extraction_failed", error_type=type(e).__name__, session_id=str(session_id))
            return None

    @staticmethod
    def _raised_by(extraction: Any, screen: DiagnosisRiskScreen) -> DiagnosisRiskScreen:
        """The screen, raised by the risk that an extraction reports and by the symptoms that it found in this message.
        The stored symptoms of the session never count: they would page again on every later turn.
        A test double may lack the level, the layer and the names of the LLM."""
        screen = screen.fuse(reported_screen(extraction.risk_indicators, getattr(extraction, "risk_level", None),
                                             getattr(extraction, "detection_layer", 1)))
        llm_names = getattr(extraction, "llm_symptom_names", [])
        rule_names = [s.name for s in extraction.symptoms if s.name not in llm_names]
        return raise_for_symptoms(raise_for_symptoms(screen, rule_names, source="rule"), llm_names, source="llm")

    def _screen_message(self, message: str) -> DiagnosisRiskScreen:
        """The shared screen, raised by the extractor's own screen if it has one. The extractor cannot lower it."""
        screen = screen_diagnosis_message(message)
        own_screen = getattr(self._symptom_extractor, "screen_risk", None)
        if own_screen is None:
            return screen
        try:
            return screen.fuse(own_screen(message))
        except Exception as e:
            # Only the type is logged: the error's text may quote the message.
            logger.error("extractor_screen_failed", error_type=type(e).__name__)
            return screen

    async def _screen_and_raise(self, message: str, user_id: UUID | None, session_id: UUID | None,
                                turn_id: UUID) -> _RaisedRisk:
        """Screen the message and report its risk."""
        raised = _RaisedRisk(await screen_off_loop(self._screen_message, message), turn_id)
        self._report_risk(raised, user_id, session_id)
        return raised

    def _report_risk(self, raised: _RaisedRisk, user_id: UUID | None, session_id: UUID | None) -> None:
        """Count the level that the turn has reached and start its page if it is a crisis. A turn that has a page gets
        no second one. The page is a task of its own: neither a timeout nor a cancelled request may end it."""
        screen = raised.screen
        if level_rank(screen.level) >= level_rank(CrisisLevel.ELEVATED):
            CRISIS_DETECTED.labels(source="diagnosis", level=screen.level.value).inc()
        if screen.is_crisis and raised.page is None:
            raised.page = asyncio.create_task(self._publish_crisis(user_id, session_id, screen, raised.turn_id))
            self._pages.add(raised.page)
            raised.page.add_done_callback(self._pages.discard)

    async def _page_outcome(self, page: asyncio.Task[list[str]] | None, seconds: float) -> list[str]:
        """The degraded reasons of the page. One that is not captured within ``seconds`` goes on, but the caller may
        not rely on it."""
        if page is None:
            return []
        await asyncio.wait({page}, timeout=max(seconds, 0))
        return page.result() if page.done() else [CRISIS_EVENT_PUBLISH_FAILED]

    async def _publish_crisis(self, user_id: UUID | None, session_id: UUID | None, screen: DiagnosisRiskScreen,
                              turn_id: UUID) -> list[str]:
        """Publish the one crisis event of a turn, which pages a clinician, and raise its safety flag in this process.
        Returns the degraded reasons. The event does not go through the dispatcher, which swallows a failure."""
        logger.warning("diagnosis_crisis_detected", session_id=str(session_id), level=screen.level.value,
                       category_count=len(screen.categories))
        reasons = await self._capture_crisis_event(user_id, session_id, screen, turn_id)
        if self._event_dispatcher is not None:
            await self._event_dispatcher.dispatch(EventFactory.safety_flag_raised(
                user_id, session_id, screen.level.value, tuple(sorted(screen.categories)), screen.detection_layer,
                turn_id))
        return reasons

    async def _capture_crisis_event(self, user_id: UUID | None, session_id: UUID | None, screen: DiagnosisRiskScreen,
                                    turn_id: UUID) -> list[str]:
        """One bounded attempt to capture the event in the outbox. Never raises and never fails silently."""
        publish = self._event_publisher
        if publish is None:
            logger.warning("diagnosis_crisis_event_unpublished", session_id=str(session_id))
            return [CRISIS_EVENT_UNPUBLISHED]
        counted = False
        try:
            event = build_crisis_detected_event(
                user_id=user_id, session_id=session_id, level=screen.level, categories=screen.categories,
                turn_id=turn_id, detection_layer=screen.detection_layer)

            async def capture() -> None:
                nonlocal counted
                try:
                    await publish(event)
                except Exception:
                    counted = True  # the plane has counted an error that it raised
                    raise

            await self._within(capture(), CRISIS_PUBLISH_SECONDS)
        except (Exception, asyncio.CancelledError) as e:
            if not counted:
                record_publish_failure(SERVICE_NAME)
            # The one trace of a page that was not sent: what an operator needs to find the user and the turn. Only the
            # type of the error, whose text may quote the event.
            logger.critical("diagnosis_crisis_event_publish_failed", error_type=type(e).__name__,
                            correlation_id=str(turn_id), user_id=str(user_id), session_id=str(session_id))
            return [CRISIS_EVENT_PUBLISH_FAILED]
        return []

    async def _step2_hypothesize(self, symptoms: list[SymptomDTO], user_context: dict[str, Any],
                                user_id: UUID | None = None,
                                session_id: UUID | None = None) -> dict[str, Any]:
        """Step 2: Hypothesize - Generate differential diagnosis."""
        if self._differential_generator:
            differential = await self._differential_generator.generate(symptoms, user_context)
            result = {"hypotheses": differential.hypotheses, "missing_info": differential.missing_info,
                      "hitop_scores": differential.hitop_scores,
                      "degraded": getattr(differential, "degraded", [])}
        else:
            result = {"hypotheses": [], "missing_info": [], "hitop_scores": {}}
        # Dispatch hypothesis generated events
        if self._event_dispatcher and result["hypotheses"]:
            for h in result["hypotheses"]:
                await self._event_dispatcher.dispatch(HypothesisGeneratedEvent(
                    user_id=user_id, session_id=session_id,
                    hypothesis_id=h.hypothesis_id, hypothesis_name=h.name,
                    confidence=h.confidence, dsm5_code=h.dsm5_code,
                    criteria_met_count=len(h.criteria_met),
                ))
        return result

    async def _step3_challenge(self, hypotheses: list[HypothesisDTO], symptoms: list[SymptomDTO]) -> dict[str, Any]:
        """Step 3: Challenge - Devil's Advocate adversarial review."""
        if not self._settings.enable_anti_sycophancy:
            return {"challenges": [], "alternatives": [], "biases": [],
                    "per_hypothesis_adjustments": {}}
        all_challenges: list[str] = []
        all_alternatives: list[str] = []
        all_biases: list[str] = []
        per_hypothesis_adjustments: dict[UUID, Decimal] = {}
        for hyp in hypotheses[:self._settings.max_hypotheses]:
            challenge_result = await self._advocate.challenge_hypothesis(hyp, symptoms, {})
            all_challenges.extend(challenge_result.challenges)
            all_alternatives.extend(challenge_result.alternative_explanations)
            all_biases.extend(challenge_result.bias_flags)
            per_hypothesis_adjustments[hyp.hypothesis_id] = challenge_result.confidence_adjustment
        bias_result = await self._advocate.analyze_bias(hypotheses, symptoms, [])
        all_biases.extend(bias_result.detected_biases)
        return {
            "challenges": all_challenges,
            "alternatives": all_alternatives,
            "biases": list(set(all_biases)),
            "per_hypothesis_adjustments": per_hypothesis_adjustments,
            "bias_analysis": bias_result,
        }

    async def _step4_synthesize(self, hypotheses: list[HypothesisDTO], challenge_result: dict[str, Any],
                                 phase: DiagnosisPhase, message: str,
                                 session: SessionState | None = None,
                                 working_symptoms: list[SymptomDTO] | None = None) -> dict[str, Any]:
        """Step 4: Synthesize - Integrate and generate response."""
        calibrated = await self._calibrate_confidence(hypotheses, challenge_result, session=session,
                                                       working_symptoms=working_symptoms)
        primary = calibrated[0] if calibrated else None
        alternatives = calibrated[1:] if len(calibrated) > 1 else []
        differential = DifferentialDTO(primary=primary, alternatives=alternatives,
                                        missing_info=challenge_result.get("missing_info", []))
        confidence = float(primary.confidence) if primary else 0.5
        # The reply is that of the phase in which the turn ends, not of the one in which it began.
        phase = self._determine_next_phase(phase, confidence)
        next_question = self._generate_next_question(phase, differential, challenge_result)
        response = self._generate_response(phase, differential, next_question)
        return {"differential": differential, "next_question": next_question,
                "response": response, "confidence": confidence}

    async def _calibrate_confidence(self, hypotheses: list[HypothesisDTO], challenges: dict[str, Any],
                                     session: SessionState | None = None,
                                     working_symptoms: list[SymptomDTO] | None = None) -> list[HypothesisDTO]:
        """Calibrate confidence scores using Bayesian calibrator and challenge results."""
        calibrated_hypotheses: list[HypothesisDTO] = []
        per_hypothesis_adjustments: dict[UUID, Decimal] = challenges.get("per_hypothesis_adjustments", {})
        # REV-30: prefer the current-turn-inclusive working symptom set so THIS
        # message's symptoms inform its own calibration. Fall back to the persisted
        # session symptoms (prior turns only, H-08) when no working set is supplied.
        if working_symptoms is not None:
            session_symptoms = working_symptoms
        else:
            session_symptoms = session.symptoms if session else []
        session_phase = session.phase.value if session else "unknown"
        for h in hypotheses:
            cal_result = await self._calibrator.calibrate(
                h, session_symptoms, {"phase": session_phase}
            )
            # Apply per-hypothesis adjustment instead of total (H-07)
            hyp_adjustment = per_hypothesis_adjustments.get(h.hypothesis_id, Decimal("0.0"))
            adjusted = max(Decimal("0.1"), cal_result.calibrated_confidence + hyp_adjustment)
            adjusted = min(Decimal("0.95"), adjusted)
            calibrated_hypotheses.append(HypothesisDTO(
                hypothesis_id=h.hypothesis_id, name=h.name, dsm5_code=h.dsm5_code, icd11_code=h.icd11_code,
                confidence=adjusted, confidence_interval=cal_result.confidence_interval,
                criteria_met=h.criteria_met, criteria_missing=h.criteria_missing,
                supporting_evidence=h.supporting_evidence, contra_evidence=h.contra_evidence,
                severity=h.severity, hitop_dimensions=h.hitop_dimensions,
            ))
        return sorted(calibrated_hypotheses, key=lambda h: h.confidence, reverse=True)

    def _generate_next_question(self, phase: DiagnosisPhase, differential: DifferentialDTO, challenges: dict) -> str | None:
        """Generate next question based on phase and differential. In CRISIS nothing comes before the safety question."""
        if phase is DiagnosisPhase.CRISIS:
            return CRISIS_SAFETY_QUESTION
        questions = {DiagnosisPhase.RAPPORT: "How have you been feeling overall lately?",
                    DiagnosisPhase.HISTORY: "Can you tell me more about when these feelings started?",
                    DiagnosisPhase.ASSESSMENT: "On a scale of 0-10, how would you rate the intensity?",
                    DiagnosisPhase.DIAGNOSIS: "Based on what we've discussed, does this resonate with you?"}
        if differential.missing_info:
            return f"Could you tell me more about {differential.missing_info[0]}?"
        return questions.get(phase)

    def _generate_response(self, phase: DiagnosisPhase, differential: DifferentialDTO, next_question: str | None) -> str:
        """Generate empathetic response based on phase."""
        responses = {DiagnosisPhase.RAPPORT: "Thank you for sharing with me. I'm here to listen and understand.",
                    DiagnosisPhase.HISTORY: "I appreciate you telling me about your experiences.",
                    DiagnosisPhase.ASSESSMENT: "That helps me understand better what you're going through.",
                    DiagnosisPhase.DIAGNOSIS: "Based on our conversation, I have some observations to share.",
                    DiagnosisPhase.CLOSURE: "Thank you for this conversation. Let's summarize what we discussed.",
                    DiagnosisPhase.CRISIS: "I hear you, and your safety is my top priority right now."}
        response = responses.get(phase, "I understand.")
        return f"{response} {next_question}" if next_question else response

    def _determine_next_phase(self, current: DiagnosisPhase, confidence: float,
                              safety_flags: list[str] | None = None) -> DiagnosisPhase:
        """Determine next dialogue phase based on confidence and safety flags."""
        # Safety flags override: escalate to CRISIS immediately. Only a crisis screen gives a turn any.
        if safety_flags:
            return DiagnosisPhase.CRISIS
        phases = [DiagnosisPhase.RAPPORT, DiagnosisPhase.HISTORY, DiagnosisPhase.ASSESSMENT,
                 DiagnosisPhase.DIAGNOSIS, DiagnosisPhase.CLOSURE]
        idx = phases.index(current) if current in phases else 0
        # No confidence leads out of CRISIS: only the crisis watch ends it, and it did so before the turn if it was over.
        if current == DiagnosisPhase.CRISIS:
            return DiagnosisPhase.CRISIS
        if confidence >= self._settings.phase_transition_threshold and idx < len(phases) - 1:
            return phases[idx + 1]
        return current

    async def _update_session(self, session_id: UUID, result: AssessmentResult,
                              message: str | None = None, *, user_id: UUID, began: _Began = _Began(),
                              crisis: bool = False, read: bool = True) -> SessionState | None:
        """Update the user's session with the assessment result and return it. None if nothing was updated: the
        session is unknown, or it belongs to another user. The result follows a session that is in CRISIS.

        ``read`` says whether the store answered. If it did not, a session that is not in memory is not unknown, and
        its crisis is kept for it."""
        async with self._session_lock:
            session = self._active_sessions.get(session_id)
            if session is None and crisis and not read:
                self._keep_unread_crisis(session_id, user_id, result.safety_flags)
                return None
            if session is None:
                # REV-16: never SILENTLY drop clinical state. A missing session
                # here means assess() ran against a session that was never started
                # or was lost (e.g. a process restart before session durability
                # lands). Record it loud with exactly what is being dropped so it
                # is observable; escalate to ERROR when crisis safety_flags —
                # which must never vanish without a trace — would be lost.
                self._stats["unknown_session_updates"] = (
                    self._stats.get("unknown_session_updates", 0) + 1
                )
                log = logger.error if result.safety_flags else logger.warning
                log(
                    "diagnosis_update_unknown_session",
                    session_id=str(session_id),
                    dropped_symptoms=len(result.extracted_symptoms),
                    dropped_safety_flags=len(result.safety_flags),
                    safety_flags=list(result.safety_flags),
                )
                return None
            if session.user_id != user_id:
                return None
            session.phase = self._apply_crisis_watch(session, result.phase, began, crisis=crisis, now=_now())
            if session.phase is DiagnosisPhase.CRISIS:
                self._answer_in_crisis(result)
            # Append user message and generated response to session messages (M-07)
            if message is not None:
                session.messages.append({"role": "user", "content": message})
            if result.response_text:
                session.messages.append({"role": "assistant", "content": result.response_text})
            # Deduplicate symptoms before extending
            existing_names = {s.name.lower() for s in session.symptoms}
            new_symptoms = [s for s in result.extracted_symptoms if s.name.lower() not in existing_names]
            session.symptoms.extend(new_symptoms)
            session.differential = result.differential
            session.reasoning_history.extend(result.reasoning_chain)
            session.safety_flags.extend(result.safety_flags)
            return session

    async def extract_symptoms(self, user_id: UUID, session_id: UUID, message: str,
                               conversation_history: list[dict[str, str]],
                               existing_symptoms: list[SymptomDTO], *,
                               turn_id: UUID | None = None) -> ExtractionResult:
        """Extract symptoms without full assessment. The crisis screen and its page come first, as in ``assess``: at
        most one page, and a crisis message never reaches the LLM."""
        start_time = time.perf_counter()
        self._stats["extractions"] += 1
        result = ExtractionResult()
        raised = await self._screen_and_raise(message, user_id, session_id, turn_id or uuid4())
        before, indicators = raised.screen, []
        if self._symptom_extractor is None:
            extraction = None
        elif before.is_crisis:
            # An error would make the caller send the message, and page, again.
            extraction = await self._extract_or_none(message, conversation_history, existing_symptoms, session_id)
            if extraction is None:
                result.updated_symptoms = existing_symptoms
                result.degraded.append("reasoning_failed")
        else:
            extraction = await self._symptom_extractor.extract(message, conversation_history, existing_symptoms)
        if extraction is not None:
            result.extracted_symptoms = extraction.symptoms
            result.updated_symptoms = existing_symptoms + extraction.symptoms
            result.temporal_info = extraction.temporal_info
            result.contextual_factors = extraction.contextual_factors
            indicators = extraction.risk_indicators
            raised.screen = self._raised_by(extraction, before)
            if raised.screen.level is not before.level:
                self._report_risk(raised, user_id, session_id)
            result.degraded += getattr(extraction, "degraded", [])
        screen = raised.screen
        result.risk_indicators = list(dict.fromkeys([*indicators, *screen.indicators]))
        result.risk_level, result.risk_categories = screen.level, sorted(screen.categories)
        result.degraded += await self._page_outcome(
            raised.page, TURN_LIMIT_SECONDS - (time.perf_counter() - start_time))
        result.extraction_time_ms = int((time.perf_counter() - start_time) * 1000)
        return result

    async def generate_differential(self, user_id: UUID, session_id: UUID, symptoms: list[SymptomDTO],
                                    user_history: dict[str, Any], current_differential: DifferentialDTO | None) -> DifferentialResult:
        """Generate differential diagnosis."""
        start_time = time.perf_counter()
        self._stats["differentials"] += 1
        result = DifferentialResult()
        if self._differential_generator:
            differential = await self._differential_generator.generate(symptoms, user_history)
            result.differential = DifferentialDTO(
                primary=differential.hypotheses[0] if differential.hypotheses else None,
                alternatives=differential.hypotheses[1:] if len(differential.hypotheses) > 1 else [],
                missing_info=differential.missing_info)
            result.hitop_scores = differential.hitop_scores
            result.recommended_questions = differential.recommended_questions
        result.generation_time_ms = int((time.perf_counter() - start_time) * 1000)
        return result

    async def start_session(self, user_id: UUID, session_type: str, initial_context: dict[str, Any],
                            previous_session_id: UUID | None) -> SessionStartResult:
        """Start a new diagnosis session."""
        self._stats["sessions_started"] += 1
        async with self._session_lock:
            session_number = self._user_session_counts.get(user_id, 0) + 1
            self._user_session_counts[user_id] = session_number
            session = SessionState(user_id=user_id, session_number=session_number)
            self._active_sessions[session.session_id] = session
        # REV-16: persist the new session so a later assess on any worker (or after
        # a restart) recovers it via read-through instead of dropping the turn.
        await self._persist_session(session)
        greeting = self._generate_greeting(session_number, previous_session_id is not None)
        logger.info("session_started", user_id=str(user_id), session_id=str(session.session_id))
        return SessionStartResult(session_id=session.session_id, session_number=session_number,
                                  initial_phase=DiagnosisPhase.RAPPORT, greeting=greeting,
                                  loaded_context=previous_session_id is not None)

    def _generate_greeting(self, session_number: int, has_previous: bool) -> str:
        """Generate session greeting."""
        if has_previous:
            return "Welcome back. I remember our previous conversation. How have you been since we last spoke?"
        if session_number == 1:
            return "Hello, I'm here to help understand what you're experiencing. How are you feeling today?"
        return f"Welcome to session {session_number}. How have things been for you?"

    async def end_session(self, user_id: UUID, session_id: UUID, generate_summary: bool) -> SessionEndResult:
        """End a diagnosis session."""
        self._stats["sessions_ended"] += 1
        session = await self._load_session(session_id)
        if not session:
            return SessionEndResult()
        # IDOR guard (REV-07): only the session's owner may end it. Sessions are
        # loaded by id, so without this a caller could end another user's active
        # clinical session.
        if session.user_id != user_id:
            logger.warning("end_session_owner_mismatch", session_id=str(session_id))
            return SessionEndResult()
        duration = datetime.now(timezone.utc) - session.started_at
        summary = self._generate_session_summary(session) if generate_summary else None
        self._store_session_history(user_id, session)
        # Persist completed session record to repository
        if self._repository:
            try:
                from .entities import DiagnosisRecordEntity
                primary = session.differential.primary if session.differential else None
                record = DiagnosisRecordEntity(
                    user_id=user_id,
                    session_id=session_id,
                    primary_diagnosis=primary.name if primary else "",
                    dsm5_code=primary.dsm5_code if primary else None,
                    confidence=primary.confidence if primary else Decimal("0.5"),
                    severity=primary.severity if primary and primary.severity else SeverityLevel.MILD,
                    symptom_summary=[s.name for s in session.symptoms],
                    recommendations=self._generate_recommendations(session),
                )
                await self._repository.save_record(record)
                logger.info("session_record_persisted", session_id=str(session_id))
            except Exception as e:
                # M1-gate P0: do NOT swallow a clinical-record persistence failure.
                # Returning a successful SessionEndResult while the diagnosis record
                # never landed silently loses clinical data. Fail loud so the caller
                # /API surfaces it (500) and can retry.
                logger.error("session_record_persist_failed", session_id=str(session_id), error=str(e))
                raise
        # Dispatch diagnosis recorded event (C-14)
        if self._event_dispatcher:
            primary = session.differential.primary if session.differential else None
            await self._event_dispatcher.dispatch(DiagnosisRecordedEvent(
                user_id=user_id, session_id=session_id,
                primary_diagnosis=primary.name if primary else "",
                dsm5_code=primary.dsm5_code if primary else None,
                severity=primary.severity if primary and primary.severity else SeverityLevel.MILD,
                confidence=primary.confidence if primary else Decimal("0.5"),
            ))
        # REV-16: evict the live session from the durable store so a stale blob is
        # not later recovered by read-through after the session has ended.
        async with self._deletion_of(session_id):
            if self._session_store is not None:
                await self._session_store.delete_session(session_id)
        logger.info("session_ended", user_id=str(user_id), session_id=str(session_id))
        return SessionEndResult(duration_minutes=int(duration.total_seconds() / 60),
                               messages_exchanged=len(session.messages), final_differential=session.differential,
                               summary=summary, recommendations=self._generate_recommendations(session))

    def _generate_session_summary(self, session: SessionState) -> str:
        """Generate session summary."""
        primary = session.differential.primary.name if session.differential and session.differential.primary else "undetermined"
        return f"Session covered {len(session.symptoms)} symptoms. Primary working hypothesis: {primary}."

    def _generate_recommendations(self, session: SessionState) -> list[str]:
        """Generate recommendations based on session."""
        recs = ["Continue monitoring symptoms", "Schedule follow-up session"]
        if session.safety_flags:
            recs.insert(0, "Consider safety planning")
        return recs

    def _store_session_history(self, user_id: UUID, session: SessionState) -> None:
        """Store session in user history."""
        self._user_history.setdefault(user_id, []).append({
            "session_id": str(session.session_id), "date": session.started_at.isoformat(),
            "phase": session.phase.value, "symptom_count": len(session.symptoms),
            "differential": session.differential.model_dump() if session.differential else None})

    async def get_history(self, user_id: UUID, limit: int, include_symptoms: bool, include_differentials: bool) -> HistoryResult:
        """Get user diagnosis history."""
        in_memory = self._user_history.get(user_id, [])
        if in_memory:
            return HistoryResult(sessions=in_memory[-limit:])
        # Fall back to repository
        if self._repository:
            try:
                records = await self._repository.list_user_records(user_id, limit=limit)
                sessions = [{
                    "session_id": str(r.session_id), "date": r.created_at.isoformat(),
                    "primary_diagnosis": r.primary_diagnosis, "confidence": str(r.confidence),
                    "symptom_count": len(r.symptom_summary),
                } for r in records]
                return HistoryResult(sessions=sessions)
            except Exception as e:
                logger.warning("history_repo_load_failed", user_id=str(user_id), error=str(e))
        return HistoryResult(sessions=[])

    async def get_session_state(self, session_id: UUID) -> dict[str, Any] | None:
        """Get current session state."""
        async with self._session_lock:
            session = self._active_sessions.get(session_id)
            if not session:
                return None
            return {"session_id": str(session.session_id), "user_id": str(session.user_id),
                    "phase": session.phase.value, "symptom_count": len(session.symptoms),
                    "started_at": session.started_at.isoformat()}

    async def challenge_hypothesis(
        self, session_id: UUID, hypothesis_id: UUID, user_id: UUID | None = None
    ) -> ChallengeResult:
        """Trigger Devil's Advocate challenge.

        Delegates to the DevilsAdvocate domain component for structured
        adversarial review instead of returning hardcoded strings (M-11).

        ``user_id`` is the authenticated caller; when provided it is checked
        against the session owner (REV-07 IDOR guard).
        """
        self._stats["challenges"] += 1
        async with self._session_lock:
            session = self._active_sessions.get(session_id)
        if not session or not session.differential:
            return ChallengeResult()
        # IDOR guard (REV-07): only the session owner may challenge its hypotheses.
        if user_id is not None and str(session.user_id) != str(user_id):
            logger.warning("challenge_owner_mismatch", session_id=str(session_id))
            return ChallengeResult()
        hypotheses = ([session.differential.primary] if session.differential.primary else []) + session.differential.alternatives
        target = next((h for h in hypotheses if h.hypothesis_id == hypothesis_id), None)
        if not target:
            return ChallengeResult()
        advocate_result = await self._advocate.challenge_hypothesis(target, session.symptoms, {})
        return ChallengeResult(
            challenges=advocate_result.challenges,
            counter_questions=advocate_result.counter_questions,
            bias_flags=advocate_result.bias_flags,
        )

    def _emit_erasure_audit(self, report: "ErasureReport") -> None:
        """Audit sink for a completed GDPR erasure.

        Invoked by the orchestrator ONLY on a fully successful erasure, giving a
        durable, structured audit trail of the right-to-erasure fulfilment.
        """
        logger.info("gdpr_erasure_completed", **report.to_dict())

    async def delete_user_data(self, user_id: UUID) -> None:
        """Delete all user data (GDPR compliance).

        Ephemeral, process-local caches are cleared directly; the durable
        Postgres store is erased through the shared fail-loud orchestrator
        (REV-17) so a failed delete raises ``ErasureIncomplete`` and is NEVER
        reported as a completed erasure. Preserves the existing ``None`` return
        (the endpoint maps success to 204).
        """
        # The process-local caches (not a durable GDPR store) are cleared before and after the stores.
        async with self._deletion_of(user_id):
            await self._erase_stores(user_id)

    async def _erase_stores(self, user_id: UUID) -> None:
        """The durable part of ``delete_user_data``."""
        # Delete persisted data from Postgres through the auditable, fail-loud
        # right-to-erasure orchestrator (M-08, REV-17).
        if self._repository:
            # P0 (Phase C gate): also erase the durable live-session Redis store,
            # which holds special-category PHI (symptoms/differential/safety_flags)
            # that would otherwise escape erasure while it is attested complete.
            erasure = build_user_data_erasure(self._repository, session_store=self._session_store)
            # P1 (Phase C gate) / C.2 RLS: scope the per-user GUC to the TARGET user
            # for the erase — the diagnosis Postgres tables are RLS-protected, so an
            # admin-triggered erasure (request GUC = admin) would be RLS-filtered to
            # the admin's own rows and silently delete nothing. Restore afterwards.
            from solace_common.request_context import (
                reset_current_user_id,
                set_current_user_id,
            )
            token = set_current_user_id(str(user_id))
            try:
                report = await erasure.erase(user_id, audit_emit=self._emit_erasure_audit)
            finally:
                reset_current_user_id(token)
            logger.info(
                "user_data_deleted",
                user_id=str(user_id),
                total_deleted=report.total_deleted,
                stores=list(report.deleted),
            )
        else:
            logger.info("user_data_deleted", user_id=str(user_id))

    async def get_status(self) -> dict[str, Any]:
        """Get service status."""
        return {"status": "operational" if self._initialized else "initializing",
                "initialized": self._initialized, "statistics": self._stats,
                "active_sessions": len(self._active_sessions), "users_tracked": len(self._user_session_counts)}

    @property
    def stats(self) -> dict[str, int]:
        """Get service statistics counters."""
        return self._stats
