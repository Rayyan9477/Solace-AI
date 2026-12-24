"""
Solace-AI Therapy Service - Therapeutic Intervention Orchestration.
Evidence-based hybrid (rules+LLM) therapy with CBT/DBT/ACT/MI/Mindfulness modalities.
"""
from __future__ import annotations
import asyncio
import time
from datetime import datetime, timezone, timedelta
from typing import Any, Awaitable, Callable, Coroutine, Mapping, TYPE_CHECKING
from uuid import UUID, uuid4
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog
from solace_clinical import (
    LEXICON_VERSION, ScreenResult, crisis_resources, level_rank, resolve_locale, screen_text,
)
from solace_events.service_plane import record_publish_failure
from solace_infrastructure.runtime.metrics import CRISIS_DETECTED, LLM_FALLBACK

from ..events import SERVICE_NAME, build_crisis_detected_event, log_lost_crisis_event, publish_crisis_event
from ..schemas import (
    SessionPhase, TherapyModality, SeverityLevel, RiskLevel,
    TechniqueDTO, HomeworkDTO, TreatmentPlanDTO, SessionStateDTO, SessionSummaryDTO,
)
from .models import SessionStartResult, TherapyMessageResult, SessionEndResult
from .response_generator import ResponseGenerator
from services.shared import ServiceBase
from services.shared.infrastructure.llm_client import LLMUnavailableError

if TYPE_CHECKING:
    from .technique_selector import TechniqueSelector
    from .session_manager import SessionManager
    from .treatment_planner import TreatmentPlanner
    from .homework import HomeworkManager
    from .progress import ProgressTracker
    from services.shared.infrastructure import UnifiedLLMClient
    from ..events import EventBus
    from ..infrastructure.context_assembler import ContextAssembler
    from ..infrastructure.repository import UnitOfWork
    from solace_events.schemas import BaseEvent
    from solace_infrastructure.gdpr.erasure import ErasureReport, UserDataErasure

logger = structlog.get_logger(__name__)

UNSPECIFIED_DIAGNOSIS = "unspecified"
# Rule id reported when the screen itself failed; it is not a lexicon rule.
SCREEN_ERROR_RULE_ID = "screen_error"
MEMORY_CONTEXT_UNAVAILABLE = "memory_context_unavailable"
CRISIS_EVENT_PUBLISH_FAILED = "crisis_event_publish_failed"
CRISIS_EVENT_UNPUBLISHED = "crisis_event_unpublished"
SESSION_STORE_UNAVAILABLE = "session_store_unavailable"
SESSION_PERSIST_FAILED = "session_persist_failed"
LLM_UNAVAILABLE = "llm_unavailable"
LLM_TIMEOUT = "llm_timeout"

# A crisis turn waits this long for one read, and for one write, of the session store: the user waits for
# the reply, and read, publish (2 s) and write have to fit in the orchestrator's 8 s for the hop.
CRISIS_SESSION_STORE_TIMEOUT_SECONDS = 1.0

# What a normal turn keeps of ``max_processing_time_ms`` for its last write: without it, a slow LLM and a
# slow write together pass the 8 s of the hop, and the user loses the whole reply.
FINAL_PERSIST_RESERVE_SECONDS = 1.0

# The running bounded calls, also those that were given up and still clean up: a task needs a strong reference.
_bounded_calls: set[asyncio.Task[Any]] = set()


def _bounded_call_ended(task: asyncio.Task[Any]) -> None:
    _bounded_calls.discard(task)
    if not task.cancelled():
        task.exception()  # retrieved, so that asyncio does not log the error of a given-up call with its text


async def _within(call: Coroutine[Any, Any, Any], timeout: float) -> Any:
    """Await ``call`` for at most ``timeout`` seconds, then raise ``TimeoutError``. Without time it never starts.

    The late call is cancelled and left behind. ``asyncio.wait_for`` would wait for its clean-up, in which a
    Redis transaction connects again to unwatch its key: many more seconds on a silent server.
    """
    if timeout <= 0:
        call.close()
        raise TimeoutError
    task = asyncio.create_task(call)
    _bounded_calls.add(task)
    task.add_done_callback(_bounded_call_ended)
    try:
        await asyncio.wait({task}, timeout=timeout)
        if not task.done() or task.cancelled():
            raise TimeoutError
        return task.result()
    finally:
        task.cancel()  # does nothing to a call that has ended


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


def _known_risk(level: Any) -> RiskLevel:
    """The session's risk; a value that is not a known level counts as HIGH, never as safe."""
    try:
        return RiskLevel(level)
    except ValueError:
        return RiskLevel.HIGH


def _stated_diagnosis(context: dict[str, Any]) -> str:
    """The diagnosis the caller stated; therapy never invents one (D-30)."""
    diagnosis = context.get("diagnosis")
    if isinstance(diagnosis, str) and diagnosis.strip():
        return diagnosis
    return UNSPECIFIED_DIAGNOSIS


class TherapyOrchestratorSettings(BaseSettings):
    """Therapy orchestrator configuration."""
    max_processing_time_ms: int = Field(default=7000)
    enable_homework_assignment: bool = Field(default=True)
    session_timeout_minutes: int = Field(default=60)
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
        self._treatment_plans: dict[UUID, TreatmentPlanDTO] = {}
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
          * cache HIT  -> re-read the durable copy and ADOPT it when it is
            strictly newer (``durable.version > cached.version``). P1-5 (Phase C
            gate): another worker may have advanced the session since this worker
            cached it, so acting on the stale (possibly risk-DOWNGRADED) cached
            copy could silently drop a concurrent escalation. ``_load_session``
            runs once at request entry, so replacing the cached object here is
            safe for in-flight mutations. The cached safety fields are merged into
            the adopted copy: they may hold an escalation that could not be stored.

        ``timeout`` bounds the store read in seconds; a read that fails or takes too
        long raises and leaves the cache as it was.
        """
        session = self._session_manager.get_session(session_id)
        if self._session_store is None:
            return session
        read = self._session_store.get_session(session_id)
        durable = await (read if timeout is None else _within(read, timeout))
        if session is None:
            session = durable
            if session is not None:
                # Hydrate the working cache so subsequent in-request mutations
                # alias this same object.
                self._session_manager.put_session(session)
            return session
        # Cache HIT: reconcile against the durable copy so we never act on a
        # stale session another worker has advanced.
        if durable is not None and durable.version > session.version:
            from ..infrastructure.redis_session_repository import merge_safety_fields
            merge_safety_fields(durable, session)
            self._session_manager.put_session(durable)
            session = durable
        return session

    async def _persist_session(self, session, *, crisis: bool = False, timeout: float | None = None) -> bool:
        """Durably write-through the session with CAS-merge on the load-bearing
        safety fields (REV-16). No-op when no store is configured. False when the
        session could not be stored.

        On the NORMAL (best-effort) path no store failure fails the turn: it is
        logged, and the in-memory working copy is authoritative for the current
        request; the next turn re-persists. ``timeout`` bounds the write in seconds.

        On the CRISIS path (``crisis=True``) the write is given up after
        ``CRISIS_SESSION_STORE_TIMEOUT_SECONDS`` and every failure is raised: ``_handle_crisis``
        is the one place that turns it into ``session_persist_failed``.

        A write that broke, or whose caller went away, takes the cached version back: the store
        raises it before the write is confirmed. With a version that Redis does not have, the next
        save would overwrite another worker's write of that same version without a merge. A version
        that is too low is safe: it leads to an adoption or a conflict, and both merge."""
        if self._session_store is None or session is None:
            return True
        version = session.version
        try:
            save = self._session_store.save_session_cas_merge(session)
            if crisis:
                timeout = CRISIS_SESSION_STORE_TIMEOUT_SECONDS
            await (save if timeout is None else _within(save, timeout))
        except BaseException as e:
            # The lower of the two: ``version`` itself may hold the raise of a concurrent write that broke first.
            session.version = min(session.version, version)
            if crisis or not isinstance(e, Exception):
                raise
            logger.error("session_persist_failed", session_id=str(session.session_id), error_type=type(e).__name__)
            return False
        return True

    async def start_session(self, user_id: UUID, treatment_plan_id: UUID, context: dict[str, Any]) -> SessionStartResult:
        """Start new therapy session."""
        self._stats["sessions_started"] += 1
        start_time = time.perf_counter()
        if not self._session_manager:
            return SessionStartResult.failure("Session manager not initialized", "SESSION_MANAGER_NOT_INITIALIZED")
        treatment_plan = self._treatment_plans.get(treatment_plan_id)
        if not treatment_plan:
            if self._treatment_planner:
                plan = self._treatment_planner.create_plan(
                    user_id=user_id,
                    diagnosis=_stated_diagnosis(context),
                    severity=SeverityLevel(context.get("severity", SeverityLevel.MODERATE.value)) if isinstance(context.get("severity"), str) else context.get("severity", SeverityLevel.MODERATE),
                    modality=TherapyModality(context.get("modality", TherapyModality.CBT.value)) if isinstance(context.get("modality"), str) else context.get("modality", TherapyModality.CBT),
                    phq9_score=context.get("phq9_score"),
                    initial_goals=context.get("initial_goals"),
                )
                treatment_plan = self._treatment_plan_to_dto(plan, treatment_plan_id)
            else:
                treatment_plan = self._create_mock_treatment_plan(user_id, treatment_plan_id, context)
            self._treatment_plans[treatment_plan_id] = treatment_plan
        session_id, session = self._session_manager.create_session(user_id=user_id, treatment_plan_id=treatment_plan_id, context=context)
        initial_message = ResponseGenerator.generate_initial_message(session.session_number, treatment_plan)
        suggested_agenda = ResponseGenerator.generate_suggested_agenda(treatment_plan, session.session_number)
        self._session_manager.transition_phase(session_id=session_id, target_phase=SessionPhase.OPENING, trigger="session_start")
        # REV-16: persist the new session durably so a later message on any worker
        # (or after a restart) recovers it via read-through.
        await self._persist_session(session)
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        logger.info("session_start_completed", session_id=str(session_id), duration_ms=duration_ms)

        # Publish session started event
        if self._event_bus:
            from ..events import SessionStartedEvent
            event = SessionStartedEvent.create(
                session_id=session_id,
                user_id=user_id,
                treatment_plan_id=treatment_plan_id,
                session_number=session.session_number,
            )
            await self._event_bus.publish(event)

        return SessionStartResult(
            session_id=session_id, session_number=session.session_number, initial_message=initial_message,
            suggested_agenda=suggested_agenda, loaded_context=True,
        )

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
    ) -> TherapyMessageResult:
        """
        Process user message in therapy session.

        Args:
            session_id: Session identifier
            user_id: User identifier
            message: User message
            conversation_history: Conversation context
            turn_id: Correlation id of the turn's crisis event; a new one when missing
            outbound_headers: Headers for calls to other services (not used before WS-15.10)
            locale: Locale of the user's access token (D-29); None means en-US

        Returns:
            TherapyMessageResult with response and state updates
        """
        self._stats["messages_processed"] += 1
        start_time = time.perf_counter()
        resolved_locale = resolve_locale(locale)
        # A normal turn answers by ``deadline``, whatever the store, memory and the LLM do. Everything before
        # the last write ends ``reserve`` earlier (half of the time, when a setting allows under 2 s).
        time_allowed = self._settings.max_processing_time_ms / 1000
        deadline = start_time + time_allowed
        reserve = min(FINAL_PERSIST_RESERVE_SECONDS, time_allowed / 2)

        def time_left() -> float:
            return deadline - reserve - time.perf_counter()

        # The screen runs before any I/O, and every result carries what it found.
        screen = screen_therapy_message(message)
        risk_categories = sorted(screen.categories)
        is_crisis = screen.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
        # The page goes out before the session checks: none of them may lose it.
        degraded = await self._publish_crisis(user_id, session_id, screen, turn_id or uuid4())

        def failure(error: str, error_code: str) -> TherapyMessageResult:
            result = TherapyMessageResult.failure(
                error, error_code, risk_level=screen.level, risk_categories=risk_categories
            )
            result.degraded = degraded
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
            if session is None and not is_crisis:
                raise
            degraded.append(SESSION_STORE_UNAVAILABLE)
            if session is None:
                # The session may well exist. The crisis reply needs nothing from it.
                return await self._handle_crisis(session_id, None, screen, degraded, resolved_locale, start_time)
        if not session:
            return failure(f"Session {session_id} not found", "SESSION_NOT_FOUND")

        if session.user_id != user_id:
            return failure("User ID mismatch for session", "USER_ID_MISMATCH")

        self._session_manager.update_state(session_id, {"messages": {"role": "user", "content": message}})

        self._apply_screen(session, screen)
        if is_crisis:
            return await self._handle_crisis(session_id, session, screen, degraded, resolved_locale, start_time)
        # Store the screened turn now: what follows can end the turn early, or wait while a
        # concurrent request replaces the cached session, and either would lose the risk.
        if not await self._persist_session(session, timeout=time_left()):
            degraded.append(SESSION_PERSIST_FAILED)

        # Assemble context from Memory Service if enabled
        enriched_history = conversation_history
        if self._settings.enable_context_assembly and self._context_assembler:
            try:
                enriched_history = await _within(
                    self._assemble_history(session_id, user_id, message, conversation_history),
                    timeout=min(self._settings.context_assembly_timeout_ms / 1000, time_left()),
                )
                self._stats["context_assembly_success"] += 1
            except Exception as e:
                logger.warning("context_assembly_failed", error_type=type(e).__name__, session_id=str(session_id))
                self._stats["context_assembly_fallback"] += 1
                degraded.append(MEMORY_CONTEXT_UNAVAILABLE)
                # Continue with original conversation history

        treatment_plan = self._treatment_plans.get(session.treatment_plan_id)
        if not treatment_plan:
            return failure("Treatment plan not found", "TREATMENT_PLAN_NOT_FOUND")

        technique_result = await self._select_technique(
            session=session,
            message=message,
            treatment_plan=treatment_plan,
            conversation_history=enriched_history,
        )

        technique = technique_result.get("technique")
        response_text, llm_degraded, is_checkin = await self._generate_response(
            session=session,
            message=message,
            technique=technique,
            treatment_plan=treatment_plan,
            conversation_history=enriched_history,
            locale=resolved_locale,
            time_left=time_left,
        )
        if llm_degraded:
            degraded.append(llm_degraded)
        elif level_rank(screen.level) >= level_rank(RiskLevel.ELEVATED):
            # D-06: this turn shows resources, and the prompt alone does not make sure of it.
            response_text = ResponseGenerator.with_resources(response_text, crisis_resources(resolved_locale))
        if is_checkin:
            technique = None  # the check-in offers none, so neither the result nor the session may name one
        if technique:
            self._stats["techniques_applied"] += 1
            self._session_manager.update_state(session_id, {"techniques_used": technique})

        homework = None
        if self._settings.enable_homework_assignment and technique:
            if technique.requires_homework and session.current_phase in (SessionPhase.WORKING, SessionPhase.CLOSING):
                homework = self._create_homework_assignment(technique, session_id)
                if homework:
                    self._session_manager.update_state(session_id, {"homework_assigned": homework})
                    self._stats["homework_assigned"] += 1

        self._maybe_transition_phase(session_id, session)

        engagement = self._session_manager.calculate_engagement_score(session)
        self._session_manager.update_state(session_id, {"engagement_score": engagement})

        session = self._session_manager.get_session(session_id)

        # REV-16: durably write-through the turn's accumulated state (messages,
        # techniques, phase, engagement AND any safety_flags/current_risk set by
        # _apply_screen) with CAS-merge. No-op when no durable store is configured.
        stored = await self._persist_session(session, timeout=deadline - time.perf_counter())
        if not stored and SESSION_PERSIST_FAILED not in degraded:
            degraded.append(SESSION_PERSIST_FAILED)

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

    async def end_session(self, session_id: UUID, user_id: UUID, generate_summary: bool = True) -> SessionEndResult:
        """End therapy session."""
        self._stats["sessions_ended"] += 1
        if not self._session_manager:
            return SessionEndResult.failure("Session manager not initialized", "SESSION_MANAGER_NOT_INITIALIZED")
        session = await self._load_session(session_id)
        if not session:
            return SessionEndResult.failure(f"Session {session_id} not found", "SESSION_NOT_FOUND")
        if session.user_id != user_id:
            return SessionEndResult.failure("User ID mismatch for session", "USER_ID_MISMATCH")
        self._session_manager.transition_phase(session_id=session_id, target_phase=SessionPhase.POST_SESSION, trigger="session_end")
        duration = datetime.now(timezone.utc) - session.started_at
        duration_minutes = int(duration.total_seconds() / 60)
        summary = ResponseGenerator.generate_session_summary(session, duration_minutes) if generate_summary else None
        recommendations = ResponseGenerator.generate_recommendations(session)

        # Publish session ended event before deleting session
        if self._event_bus:
            from ..events import SessionEndedEvent
            techniques_count = len(session.techniques_used) if hasattr(session, 'techniques_used') else 0
            skills_practiced = session.skills_practiced if hasattr(session, 'skills_practiced') else []
            event = SessionEndedEvent.create(
                session_id=session_id,
                user_id=user_id,
                duration_minutes=duration_minutes,
                techniques_count=techniques_count,
                skills_practiced=skills_practiced,
            )
            await self._event_bus.publish(event)

        # Persist session to repository before deleting from memory
        if self._unit_of_work:
            try:
                from .entities import TherapySessionEntity
                entity = TherapySessionEntity(
                    session_id=session_id,
                    user_id=user_id,
                    treatment_plan_id=session.treatment_plan_id,
                    session_number=session.session_number,
                    current_phase=SessionPhase.POST_SESSION,
                    started_at=session.started_at,
                    ended_at=datetime.now(timezone.utc),
                    skills_practiced=session.skills_practiced if hasattr(session, "skills_practiced") else [],
                )
                await self._unit_of_work.sessions.save(entity)
                logger.info("session_persisted", session_id=str(session_id))
            except Exception as e:
                # M1-gate R2 (P1, sibling of REV-36): do NOT swallow a clinical-record
                # persistence failure. Returning a successful SessionEndResult and
                # deleting the in-memory session while the therapy record never
                # persisted silently loses clinical data. Fail loud so the caller/API
                # surfaces it (500) and can retry; keep the in-memory session.
                logger.error("session_persist_failed", session_id=str(session_id), error=str(e))
                raise

        self._session_manager.delete_session(session_id)
        # REV-16: also evict from the durable store so a stale live-session blob is
        # not later recovered by read-through after the session has ended.
        if self._session_store is not None:
            await self._session_store.delete_session(session_id)
        logger.info("session_end_completed", session_id=str(session_id), duration_minutes=duration_minutes)
        return SessionEndResult(summary=summary, duration_minutes=duration_minutes, recommendations=recommendations)

    def _apply_screen(self, session: Any, screen: ScreenResult) -> None:
        """Record the screen on the session: the risk only goes up, and the flags are category codes."""
        from ..infrastructure.redis_session_repository import max_risk
        session.current_risk = max_risk(_known_risk(session.current_risk), screen.level)
        for category in sorted(screen.categories):
            self._session_manager.update_state(session.session_id, {"safety_flags": category})

    async def _assemble_history(
        self,
        session_id: UUID,
        user_id: UUID,
        message: str,
        conversation_history: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Fetch the memory context and return the history enriched with it (the caller bounds the time)."""
        memory_context = await self._context_assembler.assemble(
            user_id=user_id,
            session_id=session_id,
            current_message=message,
        )
        enriched_history = await self._context_assembler.enrich_conversation_history(
            user_id=user_id,
            session_id=session_id,
            conversation_history=conversation_history,
            current_message=message,
        )
        logger.debug(
            "context_assembled_for_message",
            session_id=str(session_id),
            total_tokens=memory_context.total_tokens if memory_context else 0,
            assembly_time_ms=memory_context.assembly_time_ms if memory_context else 0,
        )
        return enriched_history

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
        if await publish_crisis_event(self._crisis_publisher, event):
            return []
        return [CRISIS_EVENT_PUBLISH_FAILED]

    async def _handle_crisis(
        self, session_id: UUID, session: Any, screen: ScreenResult, degraded: list[str], locale: str,
        start_time: float,
    ) -> TherapyMessageResult:
        """Answer a crisis with the resources of ``locale``, whatever the session store does.

        ``session`` is None when the store could not be read and nothing was cached.
        """
        alerts = sorted(screen.categories)
        self._stats["crisis_interventions"] += 1
        logger.warning("crisis_intervention_triggered", session_id=str(session_id), alerts=alerts)
        if session is not None:
            self._session_manager.transition_phase(session_id, SessionPhase.CLOSING, trigger="crisis_protocol")
            # REV-16: durably persist the crisis escalation (safety_flags + current_risk
            # set by _apply_screen, plus the CLOSING transition) with CAS-merge so a
            # concurrent write can never clobber it. A failure must not cost the user the reply:
            # the crisis event is the durable record, and the next turn stores the session again.
            try:
                await self._persist_session(session, crisis=True)
            except Exception as e:
                logger.critical("session_persist_failed", session_id=str(session_id), error_type=type(e).__name__)
                degraded.append(SESSION_PERSIST_FAILED)
        return TherapyMessageResult(
            response_text=ResponseGenerator.generate_crisis_response(crisis_resources(locale)),
            current_phase=session.current_phase if session is not None else SessionPhase.CLOSING,
            technique_applied=None, safety_alerts=alerts,
            next_steps=["Contact crisis services", "Ensure immediate safety", "Consider emergency services"],
            processing_time_ms=int((time.perf_counter() - start_time) * 1000),
            risk_level=screen.level, risk_categories=list(alerts), degraded=degraded,
        )

    def _is_at_risk(self, session: Any) -> bool:
        """True when the session stands at ELEVATED or above. Reads the cached session as well: another request
        may have replaced it, with a higher risk, while this turn waited."""
        cached = self._session_manager.get_session(session.session_id) or session
        return any(level_rank(_known_risk(s.current_risk)) >= level_rank(RiskLevel.ELEVATED) for s in (session, cached))

    async def _generate_response(
        self,
        session: Any,
        message: str,
        technique: TechniqueDTO | None,
        treatment_plan: TreatmentPlanDTO,
        conversation_history: list[dict[str, str]],
        locale: str,
        time_left: Callable[[], float],
    ) -> tuple[str, str | None, bool]:
        """
        Generate therapeutic response using LLM with fallback to templates.

        Returns the reply and None, or a fallback and the degraded reason; then whether the reply is the
        safety check-in. The LLM gets the ``time_left()`` of the turn. The fallback of a session at ELEVATED
        or above is that check-in with the resources of ``locale``, never a phase template (MVP-098).
        """
        error_type = None
        try:
            if self._llm_client is None or not self._llm_client.is_available:
                raise LLMUnavailableError("not_configured", SERVICE_NAME)
            from ..infrastructure import get_therapy_prompt
            system_prompt = get_therapy_prompt(
                treatment_plan.primary_modality.value, is_crisis=self._is_at_risk(session)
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
                    context=context,
                    service_name="therapy_service",
                    metadata={
                        "session_id": str(session.session_id),
                        "user_id": str(session.user_id),
                        "modality": treatment_plan.primary_modality.value,
                        "session_number": session.session_number,
                    },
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
            reason = {"timeout": "timeout", "empty_response": "empty"}.get(e.reason, "unavailable")
        except TimeoutError as e:
            error_type, reason = type(e).__name__, "timeout"
        except Exception as e:
            error_type, reason = type(e).__name__, "unavailable"

        # The type only: an error can quote the message.
        logger.warning("llm_generation_failed_using_fallback", reason=reason, error_type=error_type)
        self._stats["llm_fallbacks"] += 1
        LLM_FALLBACK.labels(service=SERVICE_NAME, reason=reason).inc()
        is_checkin = self._is_at_risk(session)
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
        self, session: Any, message: str, treatment_plan: TreatmentPlanDTO, conversation_history: list[dict[str, str]]
    ) -> dict[str, Any]:
        """Select the technique that fits the turn. The caller records it once the reply offers it."""
        if not self._technique_selector:
            return {"technique": None, "reasoning": "Technique selector not available"}
        if session.current_phase not in [SessionPhase.WORKING, SessionPhase.CLOSING]:
            return {"technique": None, "reasoning": "Not in intervention phase"}
        user_context = {"current_risk": session.current_risk, "contraindications": [], "preferences": {}, "personality": {}}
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
        message_count = len(session.messages)
        duration_sec = (datetime.now(timezone.utc) - session.started_at).total_seconds()
        target_phase = None
        if session.current_phase == SessionPhase.OPENING and message_count >= 6:
            target_phase = SessionPhase.WORKING
        elif session.current_phase == SessionPhase.WORKING and duration_sec >= 900:
            target_phase = SessionPhase.CLOSING
        if target_phase:
            self._session_manager.transition_phase(session_id, target_phase, trigger="automatic")

    def _create_homework_assignment(self, technique: TechniqueDTO, session_id: UUID) -> HomeworkDTO | None:
        """Create homework assignment from technique, using HomeworkManager when available."""
        if not technique.requires_homework:
            return None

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
            if template_name:
                # Get user_id from the session
                session = self._session_manager.get_session(session_id) if self._session_manager else None
                user_id = session.user_id if session else uuid4()
                assignment = self._homework_manager.assign_homework(
                    user_id=user_id,
                    template_name=template_name,
                    session_id=session_id,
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
        descriptions = {
            "Thought Record": "Complete a thought record when you notice a strong negative emotion. Identify the situation, thought, emotion, and evidence.",
            "Behavioral Activation": "Schedule and complete 3 pleasant activities this week. Rate your mood before and after each activity.",
            "Mindfulness of Breath": "Practice 5 minutes of mindful breathing each day. Use the technique we practiced in session.",
            "STOP Skill": "Use the STOP skill when you notice distress. Practice at least 3 times this week.",
            "Values Clarification": "Reflect on your top 3 values and write one way you can honor each value this week.",
        }
        return HomeworkDTO(
            homework_id=uuid4(), title=f"Practice: {technique.name}",
            description=descriptions.get(technique.name, f"Practice the {technique.name} technique daily."),
            technique_id=technique.technique_id, due_date=None, completed=False,
        )

    def _treatment_plan_to_dto(self, plan: Any, plan_id: UUID) -> TreatmentPlanDTO:
        """Convert TreatmentPlanner's TreatmentPlan dataclass to TreatmentPlanDTO."""
        # Map TreatmentPhase enum to integer phase number
        phase_map = {"foundation": 1, "active_treatment": 2, "consolidation": 3, "maintenance": 4}
        phase_value = plan.current_phase.value if hasattr(plan.current_phase, "value") else str(plan.current_phase)
        current_phase_int = phase_map.get(phase_value, 1)
        return TreatmentPlanDTO(
            plan_id=plan_id,
            user_id=plan.user_id,
            primary_diagnosis=plan.primary_diagnosis,
            severity=plan.severity,
            primary_modality=plan.primary_modality,
            adjunct_modalities=plan.adjunct_modalities,
            current_phase=current_phase_int,
            sessions_completed=plan.total_sessions_completed,
            skills_acquired=plan.skills_acquired,
        )

    def _create_mock_treatment_plan(
        self,
        user_id: UUID,
        plan_id: UUID,
        context: dict[str, Any],
    ) -> TreatmentPlanDTO:
        """Create mock treatment plan for demonstration."""
        return TreatmentPlanDTO(
            plan_id=plan_id,
            user_id=user_id,
            primary_diagnosis=_stated_diagnosis(context),
            severity=SeverityLevel.MODERATE,
            primary_modality=TherapyModality.CBT,
            adjunct_modalities=[TherapyModality.MINDFULNESS],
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

    async def get_treatment_plan(self, session_id: UUID) -> TreatmentPlanDTO | None:
        """Get treatment plan for session."""
        if not self._session_manager:
            return None

        session = await self._load_session(session_id)
        if not session:
            return None

        return self._treatment_plans.get(session.treatment_plan_id)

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
        """Delete session data."""
        if self._session_manager:
            self._session_manager.delete_session(session_id)
        if self._session_store is not None:
            await self._session_store.delete_session(session_id)

    async def erase_user_data(
        self, user_id: UUID, *, audit_emit: Any = None
    ) -> "ErasureReport":
        """GDPR right-to-erasure (REV-17): erase ALL of a user's therapy PHI.

        Drives the service's :class:`UserDataErasure` across every registered
        store (treatment_plans, therapy_sessions, outcome_measures,
        therapy_redis). Raises ``RuntimeError`` if erasure was not wired, and —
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
        # complete. Set the GUC to the target for the duration of the erase, then
        # restore the caller's context (finally, even on failure).
        from solace_common.request_context import (
            reset_current_user_id,
            set_current_user_id,
        )
        token = set_current_user_id(str(user_id))
        try:
            return await self._user_data_erasure.erase(
                str(user_id), audit_emit=audit_emit
            )
        finally:
            reset_current_user_id(token)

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
            except Exception as e:
                logger.warning("progress_repository_query_failed", error=str(e))

        if self._session_manager:
            # Get user's active session history
            user_sessions = self._session_manager.get_user_sessions(user_id)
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
