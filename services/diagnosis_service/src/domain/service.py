"""
Solace-AI Diagnosis Service - 4-Step Chain-of-Reasoning Orchestration.
AMIE-inspired diagnostic reasoning with anti-sycophancy mechanisms.
"""
from __future__ import annotations
import asyncio
import time
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from itertools import islice
from typing import Any, NamedTuple, NoReturn, TYPE_CHECKING
from uuid import UUID, uuid4, uuid5
from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from solace_clinical import level_rank
from solace_common.enums import CrisisLevel
from solace_common.request_context import acting_as_user
from solace_events.service_plane import record_publish_failure
from solace_infrastructure.runtime.metrics import CRISIS_DETECTED
from solace_security.phi_codec import PHIDecryptError
from ..schemas import (
    ConfidenceLevel, DiagnosisPhase, ReasoningStep, SeverityLevel,
    SymptomDTO, HypothesisDTO, DifferentialDTO, ReasoningStepResultDTO,
)
from .differential import ranked, without_residual
from .models import (
    DIALOGUE_PHASES, SessionState, AssessmentResult, ExtractionResult, DifferentialResult,
    SessionStartResult, SessionEndResult, HistoryResult, ChallengeResult,
    DiagnosisHistoryUnavailable, DiagnosisSessionForbidden, DiagnosisSessionNotFound, SessionEndSuperseded, SessionErased,
)
from .advocate import DevilsAdvocate, AdvocateSettings
from .confidence import (
    ConfidenceCalibrator, ConfidenceSettings, is_same_disorder, level_of, without_escalated, without_free_text,
    without_names,
)
from .entities import DiagnosisRecordEntity, DiagnosisSessionEntity, HypothesisEntity, SymptomEntity
from .erasure import ERASED_MARKER_TTL_SECONDS, build_user_data_erasure
from .risk import (
    DiagnosisRiskScreen, raise_for_symptoms, reported_screen, screen_diagnosis_message, screen_off_loop,
)
from .symptom_extractor import fill_in, is_worse, restate
from ..events import (
    SERVICE_NAME, EventDispatcher, EventFactory, SymptomExtractedEvent, HypothesisGeneratedEvent,
    DiagnosisRecordedEvent, build_crisis_detected_event, to_kafka_event,
)
from services.shared import ServiceBase

if TYPE_CHECKING:
    from .symptom_extractor import SymptomExtractor
    from .differential import DifferentialGenerator
    from ..infrastructure.repository import DiagnosisRepositoryPort
    from solace_events.publish_retry import EventPublishRetrier
    from solace_infrastructure.gdpr import ErasureReport, UserDataErasure

logger = structlog.get_logger(__name__)

# The orchestrator gives one hop 8 s (IF-11), and its clients send a turn that took too long again: every repeat pages
# again. A turn that is this old stops waiting for its page, and the reasoning chain gets what the turn has left.
TURN_LIMIT_SECONDS = 7.0
# The turn waits this long for one use of the session store, which has a 5 s timeout of its own per Redis call.
STORE_WAIT_SECONDS = 1.5
# The records of a history are read for so long. With the erasure marker before them this stays below the 8 s of a hop.
HISTORY_WAIT_SECONDS = 5.0
# The capture of a crisis event in the outbox is given up after this time: the reply waits for it.
CRISIS_PUBLISH_SECONDS = 2.0
# The stop waits this long for the pages that are left. It must fit into one shutdown step of the runtime (5 s).
STOP_WAIT_SECONDS = 4.0
# An end saves the session again if a turn has changed it meanwhile. After so many times it gives up, with an error.
MAX_END_SAVES = 5
# So many crises of sessions that could not be read are kept until they can be (``_keep_unread_crisis``).
MAX_UNREAD_CRISES = 1000
# So many erased users are remembered in this process (``_erased_here``). The marker in Redis has no such limit.
MAX_ERASED_USERS = 10_000
# What this process remembers of ended sessions: the newest entries of a user, and the users who were here last (MVP-255).
MAX_HISTORY_ENTRIES = 20
MAX_REMEMBERED_USERS = 1024
# A session that no request has used for so long leaves the memory of the worker, where its words are in clear, if the store
# has all of it: the pause that ends a therapy session, and a margin (WS-15.F7). And how often the service looks for them.
UNUSED_SESSION_SECONDS = 5400
MEMORY_SWEEP_SECONDS = 300

# With this for ``before``, ``_forget_user`` forgets everything.
_EVER = datetime.max.replace(tzinfo=timezone.utc)

# What ``degraded`` says about a page that nobody may rely on (one vocabulary with therapy and the orchestrator).
CRISIS_EVENT_PUBLISH_FAILED = "crisis_event_publish_failed"
CRISIS_EVENT_UNPUBLISHED = "crisis_event_unpublished"

# The diagnosis of a record whose findings were all withheld (MVP-130). It names no withheld hypothesis.
UNDETERMINED = "undetermined"

# What every turn in CRISIS asks, whatever else is missing.
CRISIS_SAFETY_QUESTION = "I want to make sure you're safe right now. Can you tell me more about how you're feeling?"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _remember(users: dict[UUID, Any], user_id: UUID, value: Any) -> None:
    """Set the value of the user, and forget the users who were here longest ago."""
    users.pop(user_id, None)
    users[user_id] = value
    while len(users) > MAX_REMEMBERED_USERS:
        del users[next(iter(users))]


class _Began(NamedTuple):
    """What a turn found when it began: the phase that it answers from, the end of the crisis watch in its session, and
    the turns that the session has spent in that phase. An unknown session is in RAPPORT."""
    phase: DiagnosisPhase = DiagnosisPhase.RAPPORT
    watch_until: datetime | None = None
    turns_in_phase: int = 0


@dataclass
class _RaisedRisk:
    """The risk of one turn as far as it is known, the one page that it sends if it is a crisis, what its
    reasoning had to do without, and what step 1 has found, which holds also when a later step is too slow or fails."""
    screen: DiagnosisRiskScreen
    turn_id: UUID = field(default_factory=uuid4)
    page: asyncio.Task[list[str]] | None = None  # ``_publish_crisis``: its result is the degraded reasons
    degraded: list[str] = field(default_factory=list)
    found: AssessmentResult | None = None


class DiagnosisServiceSettings(BaseSettings):
    """Diagnosis service configuration."""
    max_reasoning_time_ms: int = Field(default=6000)
    enable_anti_sycophancy: bool = Field(default=True)
    min_confidence_threshold: float = Field(default=0.3)
    max_hypotheses: int = Field(default=5)
    # The dialogue moves one phase on when a finding meets its criteria, and after so many turns in a phase (MVP-048).
    min_turns_per_phase: int = Field(default=2, ge=1, le=20)
    enable_longitudinal_tracking: bool = Field(default=True)
    challenge_frequency: float = Field(default=0.3)
    # The crisis watch after a HIGH or CRITICAL turn (D-06). It ends when both have passed, so neither may be endless.
    crisis_watch_turns: int = Field(default=3, ge=0, le=100)
    crisis_watch_seconds: int = Field(default=1800, ge=0, le=86400)
    # So many live sessions stay in the memory of the process; the store has the others (MVP-255). Those of the turns that
    # are running stay beyond it.
    max_cached_sessions: int = Field(default=1024, ge=1)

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
                 event_publisher: Callable[..., Awaitable[UUID]] | None = None,
                 crisis_retrier: EventPublishRetrier | None = None) -> None:
        self._settings = settings or DiagnosisServiceSettings()
        self._symptom_extractor = symptom_extractor
        self._differential_generator = differential_generator
        self._repository = repository
        self._advocate = advocate or DevilsAdvocate()
        self._calibrator = calibrator or ConfidenceCalibrator()
        self._event_dispatcher = event_dispatcher
        self._event_publisher = event_publisher  # the event plane's publish: a crisis event pages a clinician
        self._crisis_retrier = crisis_retrier  # goes on with a page whose first publish failed
        self._session_store = session_store  # REV-16 durable Redis live-session store (optional)
        from ..infrastructure.redis_session_repository import DiagnosisSessionRedisSettings
        # How much of a session is kept, in memory as in the store.
        self._history_limits = getattr(session_store, "settings", None) or DiagnosisSessionRedisSettings()
        # The session that was used last is the last one (``_evict_sessions``).
        self._active_sessions: dict[UUID, SessionState] = {}
        self._in_use: Counter[UUID] = Counter()  # the calls that need the copy in memory of a session (``_using``)
        # By session and user: the crises of sessions that could not be read, until they can be. Under the lock too.
        self._unread_crises: dict[tuple[UUID, UUID], SessionState] = {}
        self._user_session_counts: dict[UUID, int] = {}
        self._user_history: dict[UUID, list[dict[str, Any]]] = {}
        # The users that this process has erased, the oldest first, each with the end of its mark (monotonic).
        self._erased_users: OrderedDict[UUID, float] = OrderedDict()
        # Every session of this process shares the lock, and a crisis turn takes it: never await a store under it.
        self._session_lock = asyncio.Lock()
        # Both for ``_load_session``: the sessions and users whose stored copies are being deleted, and the number of
        # deletions that have ended, here or as far as this process has seen elsewhere (``_drop_ended``).
        self._deleting: Counter[UUID] = Counter()
        self._deletions = 0
        # The sessions that ended and whose stored copies are being deleted (``_remove_ended``).
        self._ending: dict[UUID, SessionState] = {}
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
        the durable copy and adopt it when it comes from another write than the
        cached copy, otherwise keep the cache — so this
        turn never operates on, and never re-persists over, downgraded clinical state. The
        cached object itself takes it over, and keeps the turns that could not be stored: a
        session has one object in this process, and ``removed`` reaches every turn that holds it.

        The read runs outside the session lock, so its answer can be older than the end of the session or the erasure
        of its user. A stored copy that is being deleted counts as gone, and if a deletion ended during the read, the
        read is repeated: an ended or erased session does not come back into memory. It is also repeated if the copy in
        memory was stored, replaced or dropped meanwhile, as the answer can be older than that.

        A copy in memory whose session another worker has ended is dropped (``_has_ended``). If the session is only
        gone from the store, the copy goes on: it has expired, or Redis has lost it.

        A session whose user was erased, here or on another worker, is unknown: its copies are dropped (``_is_erased``).
        So is one from before an erasure that is long over.

        A crisis that came while the session could not be read is brought into it (``_settle_unread_crisis``)."""
        while True:
            # The copy that this returns has what was stored when the store was asked, not when its answer came.
            asked = _now()
            deletions, before = self._deletions, self._write_id_in_memory(session_id)
            durable = None if self._session_store is None else await self._session_store.get_session(session_id)
            held = self._active_sessions.get(session_id)
            known = durable or held
            if known is not None and await self._is_erased(known.user_id, known.started_at):
                async with self._session_lock:
                    self._settle_unread_crisis(session_id, None)
                return None
            ended = (durable is None and self._session_store is not None and held is not None
                     and (await self._session_store.has_ended(session_id) or await self._has_ended(held)))
            async with self._session_lock:
                if (deletions != self._deletions or before != self._write_id_in_memory(session_id)
                        or held is not self._active_sessions.get(session_id)
                        or (known is not None and self._erased_here(known.user_id))):
                    continue
                if ended:
                    self._drop_ended(session_id)
                if durable is not None and (session_id in self._deleting or durable.user_id in self._deleting):
                    durable = None
                session = self._active_sessions.get(session_id)
                if session is None:
                    # Miss: hydrate from the durable store (unchanged behavior).
                    if durable is not None:
                        self._active_sessions[session_id] = durable
                        session = durable
                elif durable is not None:
                    from ..infrastructure.redis_session_repository import adopt_stored_copy, is_other_write
                    if is_other_write(durable, session):
                        adopt_stored_copy(session, durable)
                if session is not None and (durable is not None or not session.write_id):
                    # Of a session that was never stored, or without a store, this is the only copy.
                    session.updated_at = max(session.updated_at, asked)
                self._settle_unread_crisis(session_id, session)
                if session is not None:
                    self._active_sessions[session_id] = self._active_sessions.pop(session_id)  # used last
                    self._evict_sessions()
                return session

    @contextmanager
    def _using(self, session_id: UUID) -> Iterator[None]:
        """Keep the session in memory while the body runs, if it is there or comes meanwhile. A turn that reasons has
        written nothing to it yet, and one that could not read the store has only this copy: ``_evict_sessions`` could
        not see either. An end or an erasure takes it out all the same."""
        self._in_use[session_id] += 1
        try:
            yield
        finally:
            self._in_use[session_id] -= 1
            if not self._in_use[session_id]:
                del self._in_use[session_id]

    def _evict_sessions(self) -> None:
        """Take the sessions that were used least recently out of memory, beyond the ``max_cached_sessions`` that were used
        last. The next read brings them back from the store. So a session stays that the store does not have as it is
        here, as this may be the only copy of a crisis, and without a store every session stays. One that a call is using
        stays too (``_using``). The caller holds the session lock."""
        over = len(self._active_sessions) - self._settings.max_cached_sessions
        if over <= 0 or self._session_store is None:
            return
        if kept := self._take_out(list(islice(self._active_sessions.items(), over))):
            logger.error("diagnosis_unstored_sessions_over_limit", count=kept)

    def _take_out(self, sessions: list[tuple[UUID, SessionState]]) -> int:
        """Take these out of memory, but for those that a call is using or that the store does not have as they are here.
        Returns the number of the latter. The caller holds the session lock."""
        from ..infrastructure.redis_session_repository import has_unstored
        kept = 0
        for session_id, session in sessions:
            if session_id in self._in_use:
                continue
            # ``has_unstored`` reads the whole session. While the store is down, the numbers alone say it for nearly all.
            if (not session.write_id or session.messages_total != session.messages_stored
                    or has_unstored(session, self._history_limits)):
                kept += 1
            else:
                del self._active_sessions[session_id]  # not ``removed``: it has neither ended nor been erased
        return kept

    async def drop_unused_sessions(self) -> None:
        """Take the sessions out of memory that nobody has used for ``UNUSED_SESSION_SECONDS``, as beyond the limit
        (:meth:`_evict_sessions`): one that the store does not have as it is here stays."""
        if self._session_store is None:
            return
        before = _now() - timedelta(seconds=UNUSED_SESSION_SECONDS)
        async with self._session_lock:
            self._take_out([(sid, session) for sid, session in self._active_sessions.items() if session.updated_at < before])

    async def run_memory_sweep(self) -> None:
        """:meth:`drop_unused_sessions` again and again, for as long as the service runs."""
        while True:
            await asyncio.sleep(MEMORY_SWEEP_SECONDS)
            try:
                await self.drop_unused_sessions()
            except Exception as e:
                logger.error("diagnosis_memory_sweep_failed", error_type=type(e).__name__)

    async def _has_ended(self, session: SessionState) -> bool:
        """Whether the row of an end is stored that is later than this copy of the session (``updated_at``). The store
        forgets an end after a while, and when Redis loses its data; a copy in memory has no such limit. An error of
        the repository is raised: nobody may take the copy for the session then."""
        if self._repository is None:
            return False
        with acting_as_user(session.user_id):
            ended_at = await self._repository.get_session_end(session.session_id)
        return ended_at is not None and ended_at > session.updated_at

    def _drop_ended(self, session_id: UUID) -> None:
        """Another worker has ended the session: forget the copy in memory. The caller holds the session lock."""
        session = self._active_sessions.pop(session_id)
        self._deletions += 1  # another request may have read the stored copy before the end
        logger.warning("session_ended_elsewhere", session_id=str(session_id),
                       unstored_messages=session.messages_total - session.messages_stored)

    def _write_id_in_memory(self, session_id: UUID) -> str | None:
        session = self._active_sessions.get(session_id)
        return None if session is None else session.write_id

    def _keep_unread_crisis(self, session_id: UUID, user_id: UUID, flags: list[str]) -> None:
        """Start the crisis watch of a session that exists, as far as anyone knows, but could not be read. The watch
        and the flags wait in this process for the next read of the session. The caller holds the session lock."""
        kept = self._unread_crises.pop((session_id, user_id), None) or SessionState(
            session_id=session_id, user_id=user_id, phase=DiagnosisPhase.CRISIS)
        self._start_crisis_watch(kept, _now())
        kept.safety_flags = list(dict.fromkeys([*flags, *kept.safety_flags]))
        self._unread_crises[session_id, user_id] = kept
        logger.error("diagnosis_crisis_kept_until_session_is_read", session_id=str(session_id), flag_count=len(flags))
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
        """Take everything of a user out of memory while the body deletes the stored copies.

        Until the body ends, also with an error, ``_load_session`` does not bring a stored copy back. What another
        request put into memory meanwhile is taken out at the end."""
        self._deleting[owner] += 1
        try:
            await self.purge_user_caches(owner)
            yield
        finally:
            self._deletion_ended(owner)
            await self.purge_user_caches(owner)

    async def purge_user_caches(self, user_id: UUID) -> None:
        """Forget an erased user: everything that this process holds of them. For ``ERASED_MARKER_TTL_SECONDS`` it also
        takes nothing new of them. Safe to repeat. A crisis page that is under way goes on: a clinician must get it."""
        self._refuse_user(user_id, ERASED_MARKER_TTL_SECONDS)
        await self._forget_user(user_id)

    def _refuse_user(self, user_id: UUID, seconds: float) -> None:
        """Take nothing of the user for so long. The caller then forgets what there is (``_forget_user``): in this
        order, what is still under way leaves nothing either."""
        if seconds <= 0:
            return
        self._erased_users[user_id] = max(self._erased_users.get(user_id, 0.0), time.monotonic() + seconds)
        self._erased_users.move_to_end(user_id)
        while len(self._erased_users) > MAX_ERASED_USERS:
            self._erased_users.popitem(last=False)

    async def _forget_user(self, user_id: UUID, before: datetime = _EVER) -> None:
        """Forget the user, or only what is from ``before``."""
        await self._forget_in_memory(user_id, before)
        if self._event_dispatcher is not None:
            self._event_dispatcher.purge_user(user_id, before)

    def _erased_here(self, user_id: UUID | None) -> bool:
        """Whether this process refuses the user: it has erased them, or it has met the marker of a worker that has."""
        return self._erased_users.get(user_id, 0.0) > time.monotonic()

    async def _erased_before(self, user_id: UUID, seconds: float | None = None) -> datetime | None:
        """What of the user is erased, by any worker: everything while the user is refused (``_erased_here``), later on
        what is from before this time. None if nothing is. Raises the error of a store that does not answer within
        ``seconds``, or ``STORE_WAIT_SECONDS`` if that is less."""
        if not self._erased_here(user_id) and self._session_store is not None:
            wait = STORE_WAIT_SECONDS if seconds is None else min(seconds, STORE_WAIT_SECONDS)
            erasure = await self._within(self._session_store.get_erasure(user_id), wait)
            if erasure is None:
                return None
            self._refuse_user(user_id, erasure.refused_for)
            if not self._erased_here(user_id):
                return erasure.before
        return _EVER if self._erased_here(user_id) else None

    async def _marked_erased(self, user_id: UUID) -> bool:
        """Whether any worker has erased the user, or is doing so. Raises the error of a store that does not answer."""
        return await self._erased_before(user_id) == _EVER

    async def _is_erased(self, user_id: UUID, started_at: datetime = _EVER, *, seconds: float | None = None) -> bool:
        """Whether the user is refused, or a session of theirs that began at ``started_at`` was erased. This process
        forgets what was erased: the event of the erasure reaches one worker only. Not under the session lock, which
        it takes."""
        before = await self._erased_before(user_id, seconds)
        if before is None:
            return False
        await self._forget_user(user_id, before)
        return before == _EVER or started_at < before

    async def _is_known_erased(self, user_id: UUID, seconds: float | None = None, started_at: datetime = _EVER) -> bool:
        """As ``_is_erased`` for a call that goes on if nobody can say: it stores nothing, or its write asks again."""
        try:
            return await self._is_erased(user_id, started_at, seconds=seconds)
        except Exception as e:
            logger.warning("diagnosis_erasure_marker_not_read", error_type=type(e).__name__)
            return False

    async def is_erased(self, user_id: UUID, *, must_know: bool = False) -> bool:
        """Whether the user was erased, by any worker; this one then forgets them. For a route that has asked for a session
        without its owner. If nobody can say: False, as in every other call that stores nothing, or with ``must_know`` the
        error of the store."""
        return await (self._is_erased(user_id) if must_know else self._is_known_erased(user_id))

    async def _dispatch(self, event: Any) -> None:
        """Dispatch an event inside this process. One of a user who was erased meanwhile does not stay in the log."""
        await self._event_dispatcher.dispatch(event)
        if self._erased_here(event.user_id):
            self._event_dispatcher.purge_user(event.user_id)

    def _deletion_ended(self, owner: UUID) -> None:
        self._deleting[owner] -= 1
        if not self._deleting[owner]:
            del self._deleting[owner]
        self._deletions += 1

    async def _forget_in_memory(self, owner: UUID, before: datetime = _EVER) -> None:
        """Drop the session with this id, or the sessions, the history and the session count of this user, and the
        unread crises of either: only what began ``before``, and the count then goes on from the sessions that stay."""
        history = [entry for entry in self._user_history.pop(owner, [])
                   if datetime.fromisoformat(entry["date"]) >= before]
        if history:
            self._user_history[owner] = history
        async with self._session_lock:
            for sid, session in list(self._active_sessions.items()):
                if owner in (sid, session.user_id) and session.started_at < before:
                    session.removed = True  # a turn that still holds it does not bring the stored copy back
                    self._active_sessions.pop(sid, None)
            for sid in [s for s, session in self._ending.items()
                        if session.user_id == owner and session.started_at < before]:
                self._ending.pop(sid).removed = True  # erased: the end does not put it back
            for key in [k for k, kept in self._unread_crises.items() if owner in k and kept.started_at < before]:
                del self._unread_crises[key]
            if owner in self._user_session_counts:
                held = [*self._active_sessions.values(), *self._ending.values()]
                stay = {str(s.session_id) for s in held if s.user_id == owner}
                stay |= {entry["session_id"] for entry in self._user_history.get(owner, [])}
                count = min(self._user_session_counts.pop(owner), len(stay))
                if count:
                    self._user_session_counts[owner] = count

    async def _persist_session(self, session: SessionState | None, *, turn_id: UUID | None = None,
                               crisis: bool = False, seconds: float | None = None) -> bool:
        """Durable write-through with CAS-merge (REV-16), within ``seconds`` (``STORE_WAIT_SECONDS`` by default).
        True without a store or a session.

        A write of a user whom any worker has erased returns False too, and this process forgets the user: the session
        is then ``removed``.

        Never raises: a write that fails is logged and returns False, and the caller says so in ``degraded``. That
        holds for a crisis turn too (it reverses P2-9): its page is in the outbox already, and an error would make the
        caller send the message, and page, again. The copy in memory keeps the turn, and the next one stores it, also
        if another worker has stored turns in between (``_load_session``)."""
        if self._session_store is None or session is None:
            return True
        from ..infrastructure.redis_session_repository import SessionPersistConflict
        version, write_id = session.version, session.write_id
        try:
            await self._within(self._session_store.save_session_cas_merge(session, has_ended=self._has_ended),
                               STORE_WAIT_SECONDS if seconds is None else seconds)
            return True
        except SessionErased as e:
            logger.info("diagnosis_session_of_an_erased_user_not_stored", session_id=str(session.session_id))
            self._refuse_user(session.user_id, e.refused_for)
            await self._forget_user(session.user_id)
            return False
        except Exception as e:
            # Only the type is logged: the error's text may quote the session.
            logger.error("diagnosis_session_persist_failed", session_id=str(session.session_id), crisis=crisis,
                         turn_id=str(turn_id) if turn_id else None, error_type=type(e).__name__)
            if not isinstance(e, SessionPersistConflict):
                # Nobody knows whether the write arrived. A version that is too old is merged with the stored one; one
                # that is too new would hide the next write of another worker, and drop its flags.
                session.version, session.write_id = version, write_id
            return False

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
        Raises ``DiagnosisSessionNotFound`` or ``DiagnosisSessionForbidden`` for a session that does not exist or that
        belongs to another user: after the page, and without a trace in that session. An erased user has no session,
        also if the erasure comes while the turn reasons. A crisis turn then keeps its reply, stores nothing and says
        ``session_persist_failed``; so does a turn whose erasure comes later, during its write.

        ``current_phase`` is what the client claims, and it is ignored: the phase is that of the session. After a
        crisis the session stays in CRISIS for the crisis watch, and each turn asks the safety question. The watch
        changes nothing else: a calm turn keeps its own risk and pages nobody.
        """
        start_time = time.perf_counter()
        turn_id = turn_id or uuid4()
        self._stats["assessments"] += 1
        with self._using(session_id):
            # Nothing below can drop the page of the screen. Step 1 adds what the extractor finds to ``raised``, so that a
            # failure of the rest of the chain does not lose that either.
            raised = await self._screen_and_raise(message, user_id, session_id, turn_id)
            if self._erased_here(user_id):  # also when the store does not answer
                await self._refuse_turn(session_id, user_id, raised, start_time)
            # REV-16 read-through: recover the session from the durable store if it was
            # created on another worker (or before a restart), so the IDOR check and
            # _update_session operate on the real session instead of dropping the turn.
            read = await self._read_session(session_id, turn_id, crisis=raised.screen.is_crisis)
            session = self._own_session(session_id, user_id)
            began, asking = _Began(), 0.0
            # Only a store that answered can say that there is no such session.
            if session is None and (read or self._is_foreign(session_id, user_id)):
                await self._refuse_turn(session_id, user_id, raised, start_time)
            if raised.screen.is_crisis:
                result = self._with_risk(self._result_without_reasoning(session, start_time), raised.screen)
            else:
                began = self._begin(session, _now())
                failure: Exception | None = None
                try:
                    result = await self._reason(
                        user_id, session_id, message, conversation_history, existing_symptoms, began,
                        current_differential, user_context, start_time, raised, turn_id)
                except Exception as e:  # never of a crisis turn
                    failure = e
                if not raised.screen.is_crisis:
                    # The user may have been erased meanwhile. The write asks again, in what is left of the store's
                    # time.
                    asked = time.perf_counter()
                    started_at = session.started_at if session is not None else _EVER
                    if await self._is_known_erased(user_id, STORE_WAIT_SECONDS / 2, started_at):
                        await self._refuse_turn(session_id, user_id, raised, start_time)
                    asking = time.perf_counter() - asked
                if failure is not None:
                    raise failure
            session = await self._update_session(session_id, result, message=message, user_id=user_id, began=began,
                                                 crisis=raised.screen.is_crisis, read=read)
            if self._is_foreign(session_id, user_id):
                # It came into memory while the turn ran. Nothing was written to it.
                await self._refuse_turn(session_id, user_id, raised, start_time)
            if read:
                await self._store_turn(session, turn_id, result, crisis=raised.screen.is_crisis,
                                       seconds=STORE_WAIT_SECONDS - asking)
            else:
                # Another worker may have stored newer turns than the copy in memory has. A write would replace them;
                # the next turn that can read the store merges this one.
                logger.error("diagnosis_session_persist_skipped", session_id=str(session_id), turn_id=str(turn_id))
                result.degraded += ["session_store_unavailable", "session_persist_failed"]
            if "session_persist_failed" in result.degraded:
                result.degraded += await self._unstored_turn_outcome(user_id, raised, start_time)
            else:
                result.degraded += await self._page_outcome(
                    raised.page, TURN_LIMIT_SECONDS - (time.perf_counter() - start_time))
            logger.debug("assessment_completed", user_id=str(user_id), turn_id=str(turn_id),
                         time_ms=result.processing_time_ms)
            return result

    async def _unstored_turn_outcome(self, user_id: UUID, raised: _RaisedRisk, start_time: float) -> list[str]:
        """``_page_outcome`` of a turn that was not stored. No write has met the marker of an erased user, so this asks
        for it: else what the turn left in this process, also in its event log, would stay. It asks while the page is
        under way, so that neither takes the time of the other; the log does not keep a page that ends later."""
        left = TURN_LIMIT_SECONDS - (time.perf_counter() - start_time)
        degraded, _ = await asyncio.gather(
            self._page_outcome(raised.page, left), self._is_known_erased(user_id, left))
        return degraded

    async def _refuse_turn(self, session_id: UUID, user_id: UUID, raised: _RaisedRisk, start_time: float) -> NoReturn:
        """End a turn whose session is not one of the user (REV-07). Its page, if it has one, was sent for the user and
        is awaited as in any other turn, so that the error can say if it was lost. An erased user has no session, and
        learns nothing of the one of somebody else."""
        foreign = self._is_foreign(session_id, user_id)
        degraded = await self._unstored_turn_outcome(user_id, raised, start_time)
        if foreign and not self._erased_here(user_id):
            logger.warning("assess_owner_mismatch", session_id=str(session_id), user_id=str(user_id))
            raise DiagnosisSessionForbidden(session_id, degraded)
        logger.warning("assess_unknown_session", session_id=str(session_id), user_id=str(user_id))
        raise DiagnosisSessionNotFound(session_id, degraded)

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
            # The turns of the watch are no turns of the phase to which the session goes back.
            return _Began(session.phase_before_crisis or DiagnosisPhase.RAPPORT, until)
        return _Began(phase, until, session.turns_in_phase)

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
            # If another turn has meanwhile ended the watch or moved the session on, this one does not take that back.
            return next_phase if session.phase is began.phase else session.phase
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

    async def _read_session(self, session_id: UUID, turn_id: UUID | None = None, *, crisis: bool = False) -> bool:
        """Bring the stored session into memory. False if the store did not answer or holds something unreadable: the
        caller then goes on with the copy in memory and says ``session_store_unavailable``. Without such a copy this
        raises the error of the store, as nobody knows whether the session exists. A crisis turn tries twice and never
        fails: an error would make the caller send the crisis again."""
        for _ in range(2 if crisis else 1):
            try:
                await self._within(self._load_session(session_id), STORE_WAIT_SECONDS)
                return True
            except Exception as e:
                logger.error("diagnosis_session_load_failed", session_id=str(session_id),
                             turn_id=str(turn_id) if turn_id else None, error_type=type(e).__name__)
                if not crisis and session_id not in self._active_sessions:
                    raise
        return False

    def _own_session(self, session_id: UUID, user_id: UUID) -> SessionState | None:
        """The session in memory, if it belongs to the user. Another request can bring it in during any await."""
        session = self._active_sessions.get(session_id)
        return session if session is not None and session.user_id == user_id else None

    def _is_foreign(self, session_id: UUID, user_id: UUID) -> bool:
        """Whether the session in memory belongs to somebody else."""
        return session_id in self._active_sessions and self._own_session(session_id, user_id) is None

    async def _checked(self, session: SessionState | None, session_id: UUID, user_id: UUID | None,
                       action: str) -> SessionState:
        """The session, if it exists and belongs to the user (IDOR guard, REV-07). ``user_id`` None checks no owner.
        An erased user has none. Without a session of the user nothing has asked for their marker yet."""
        if user_id is not None and (session is None or str(session.user_id) != str(user_id)):
            await self._is_known_erased(user_id)
        if session is None or self._erased_here(user_id):
            raise DiagnosisSessionNotFound(session_id)
        if user_id is not None and str(session.user_id) != str(user_id):
            logger.warning(f"{action}_owner_mismatch", session_id=str(session_id))
            raise DiagnosisSessionForbidden(session_id)
        return session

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
                      began: _Began,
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
                    existing_symptoms, began, current_differential,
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
        result.phase = began.phase
        if raised.found is not None:
            result.extracted_symptoms, result.timing = raised.found.extracted_symptoms, raised.found.timing
            result.named_again = raised.found.named_again
            result.symptoms_from_client = raised.found.symptoms_from_client
        else:
            result.extracted_symptoms, result.symptoms_from_client = existing_symptoms, True
        result.response_text = "I need a moment to think through this more carefully. Could you tell me a bit more?"
        result.confidence_score = Decimal("0.3")
        result.degraded = list(dict.fromkeys([*raised.degraded, reason]))
        if began.phase is DiagnosisPhase.CRISIS:
            self._answer_in_crisis(result)
        return self._with_risk(result, raised.screen)

    async def _store_turn(self, session: SessionState | None, turn_id: UUID, result: AssessmentResult, *,
                          crisis: bool, seconds: float) -> None:
        """Write the session of the turn through to the durable store (REV-16: messages, symptoms, differential, phase
        and safety_flags, with CAS-merge so a concurrent write can't clobber it), within ``seconds``. A failure is in
        ``degraded``.
        ``session`` is the one that this turn updated; None if it ended or was erased while the turn ran. The reply
        gets the differential that the session holds after the merge."""
        if session is None:
            result.degraded.append("session_persist_failed")
            return
        began = time.perf_counter()
        reply = session.messages[-1] if result.response_text and session.messages else None
        stored = await self._persist_session(session, turn_id=turn_id, crisis=crisis, seconds=seconds)
        if session.phase is DiagnosisPhase.CRISIS and result.phase is not DiagnosisPhase.CRISIS:
            # The merge has brought a crisis of another worker, or another turn has found one. The history gets the
            # reply that the caller gets.
            self._answer_in_crisis(result)
            if reply is not None:
                reply["content"] = result.response_text
                stored = stored and await self._persist_session(
                    session, turn_id=turn_id, crisis=crisis,
                    seconds=seconds - (time.perf_counter() - began))
        self._answer_with_held(session, result)
        if not stored:
            result.degraded.append("session_persist_failed")

    async def _run_assessment_chain(
        self, user_id: UUID, session_id: UUID, message: str,
        conversation_history: list[dict[str, str]],
        existing_symptoms: list[SymptomDTO],
        began: _Began,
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
        timing, named_again = step1_result.pop("timing", {}), step1_result.pop("named_again", [])
        result.symptoms_from_client = step1_result.pop("failed", False)
        result.extracted_symptoms = existing_symptoms if result.symptoms_from_client else step1_result["symptoms"]
        result.timing, result.named_again, raised.found = timing, named_again, result
        reasoning_chain.append(ReasoningStepResultDTO(
            step=ReasoningStep.ANALYZE, input_summary=f"Message: {len(message)} chars",
            output_summary=f"Extracted {len(step1_result['symptoms'])} symptoms",
            duration_ms=int((time.perf_counter() - step1_start) * 1000), details=step1_result,
        ))
        step2_start = time.perf_counter()
        # Retrieve session for calibration context (H-08)
        session = self._own_session(session_id, user_id)
        # REV-30, MVP-124: steps 2 to 4 reason about the whole session, this message included.
        # _update_session merges them into the session only AFTER this chain, so this is a local view of the same merge;
        # session.symptoms is left untouched here.
        prior_symptoms = list(session.symptoms) if session else []
        working_symptoms = self._working_set(prior_symptoms, [*step1_result["symptoms"], *named_again], timing)
        # A turn without new clinical content leaves the differential of the session as it was. So does one that
        # generates nothing, but what is missing is then that of the new set. A differential whose findings are all
        # withheld is one too.
        kept = session.differential if session is not None else None
        if kept is not None and kept.primary is None and session.withheld_confidence is None:
            kept = None
        if kept is not None:
            result.withheld_confidence = session.withheld_confidence
            result.requires_clinical_review = session.requires_clinical_review
        waiting = session is not None and session.finding_pending
        # A source that is not known counts as none: every symptom is then new to the differential.
        known = session.differential_symptoms if session else None
        generate = kept is None or not self._same_content(working_symptoms, known or [])
        # Nobody has seen a finding that was withheld: when it is shown, its evidence is new.
        known = known if kept is not None and kept.primary is not None else None
        step2_result: dict[str, Any] = {"hypotheses": [], "missing_info": [], "hitop_scores": {}}
        if generate:
            step2_result = await self._step2_hypothesize(working_symptoms, user_context, previous=kept)
        if step2_result["hypotheses"]:
            kept = None
        elif kept is not None:
            if generate:
                kept = kept.model_copy(update={"missing_info": step2_result["missing_info"]})
            step2_result.update(hypotheses=self._hypotheses_of(kept), missing_info=kept.missing_info)
        raised.degraded += step2_result.get("degraded", [])
        reasoning_chain.append(ReasoningStepResultDTO(
            step=ReasoningStep.HYPOTHESIZE, input_summary=f"{len(working_symptoms)} symptoms",
            output_summary=f"{'Kept' if kept else 'Generated'} {len(step2_result['hypotheses'])} hypotheses",
            duration_ms=int((time.perf_counter() - step2_start) * 1000), details=step2_result,
        ))
        step3_start = time.perf_counter()
        step3_result = await self._step3_challenge(step2_result["hypotheses"], working_symptoms)
        # Forward missing_info from step 2 so step 4 can use it
        step3_result["missing_info"] = step2_result.get("missing_info", [])
        if kept is not None and result.withheld_confidence is not None:
            self._drop_advice(step3_result, None)  # the session does not say which names were withheld
        reasoning_chain.append(ReasoningStepResultDTO(
            step=ReasoningStep.CHALLENGE, input_summary=f"{len(step2_result['hypotheses'])} hypotheses",
            output_summary=f"Identified {len(step3_result['challenges'])} challenges",
            duration_ms=int((time.perf_counter() - step3_start) * 1000), details=step3_result,
        ))
        step4_start = time.perf_counter()
        step4_result = await self._step4_synthesize(
            step2_result["hypotheses"], step3_result, began.phase, message, session=session,
            working_symptoms=working_symptoms, kept=kept, kept_withheld=result.withheld_confidence,
            turns_in_phase=began.turns_in_phase, waiting=waiting, known=known)
        differential = step4_result["differential"]
        withheld, finding = step4_result.pop("withheld", None), step4_result.pop("finding", waiting)
        if kept is None:
            result.withheld_confidence = withheld
            result.requires_clinical_review = withheld is not None or self._is_low(differential.primary)
            shown = await self._show_only(differential, reasoning_chain, working_symptoms, withheld)
            await self._dispatch_hypotheses(shown, user_id, session_id)
        reasoning_chain.append(ReasoningStepResultDTO(
            step=ReasoningStep.SYNTHESIZE, input_summary="All previous steps",
            output_summary=f"Final confidence: {step4_result['confidence']:.2f}",
            duration_ms=int((time.perf_counter() - step4_start) * 1000), details=step4_result,
        ))
        result.phase = self._determine_next_phase(
            began.phase, differential.primary, safety_flags=raised.screen.flags,
            turns_in_phase=began.turns_in_phase, finding=finding)
        result.differential = differential
        result.differential_symptoms = working_symptoms if generate else None
        result.reasoning_chain = reasoning_chain
        result.next_question = step4_result["next_question"]
        result.response_text = step4_result["response"]
        result.confidence_score = Decimal(str(step4_result["confidence"]))
        result.processing_time_ms = int((time.perf_counter() - start_time) * 1000)
        return result

    @staticmethod
    def _hypotheses_of(differential: DifferentialDTO | None) -> list[HypothesisDTO]:
        """The hypotheses of a differential, the primary one first."""
        if differential is None:
            return []
        return ([differential.primary] if differential.primary else []) + differential.alternatives

    @staticmethod
    def _is_low(primary: HypothesisDTO | None) -> bool:
        """Whether a primary hypothesis is so uncertain that a clinician has to look at it."""
        return primary is not None and level_of(primary) in (ConfidenceLevel.LOW, ConfidenceLevel.ESCALATE)

    async def _show_only(self, differential: DifferentialDTO, chain: list[ReasoningStepResultDTO],
                         symptoms: list[SymptomDTO], withheld: Decimal | None) -> list[HypothesisDTO]:
        """The hypotheses of step 2 that the ``differential`` still has. If any was ``withheld``, steps 2 and 3 of the
        ``chain`` keep only what they say about the others, and nothing that names a withheld one: the advice of the
        advocate is fixed, and the reasoning of the LLM is free."""
        ids = {h.hypothesis_id for h in self._hypotheses_of(differential)}
        hypothesize, challenge = chain[1], chain[2]
        shown = [h for h in hypothesize.details["hypotheses"] if h.hypothesis_id in ids]
        if withheld is not None:
            names = [h.name for h in hypothesize.details["hypotheses"]
                     if h.hypothesis_id not in ids and not any(is_same_disorder(h, s) for s in shown)]
            hypothesize.details["hypotheses"] = without_free_text(shown, symptoms)
            challenge.details = {**await self._step3_challenge(shown, symptoms),
                                 "missing_info": challenge.details["missing_info"]}
            self._drop_advice(challenge.details, names)
        return shown

    @staticmethod
    def _drop_advice(challenges: dict[str, Any], names: list[str] | None) -> None:
        """Take what names one of these disorders out of a result of step 3; None stands for any disorder."""
        for key in ("challenges", "alternatives"):
            challenges[key] = without_names(challenges[key], names)

    async def _dispatch_hypotheses(self, hypotheses: list[HypothesisDTO], user_id: UUID, session_id: UUID) -> None:
        """Tell the subscribers of this process which hypotheses the turn has generated."""
        if self._event_dispatcher is None:
            return
        for h in hypotheses:
            await self._dispatch(HypothesisGeneratedEvent(
                user_id=user_id, session_id=session_id,
                hypothesis_id=h.hypothesis_id, hypothesis_name=h.name,
                confidence=h.confidence, dsm5_code=h.dsm5_code,
                criteria_met_count=len(h.criteria_met),
            ))

    @staticmethod
    def _working_set(prior: list[SymptomDTO], extracted: list[SymptomDTO], timing: dict[str, str]) -> list[SymptomDTO]:
        """The symptoms of a session with those of one turn, each name once (case-insensitive). A known symptom keeps
        its entry and its details; it gets the details that it lacks and a higher severity from a turn that names it
        again, and the timing of a turn that names no new symptom, which answers a question about the known ones."""
        merged: dict[str, SymptomDTO] = {}
        for s in [*prior, *extracted]:
            known = merged.get(s.name.lower())
            merged[s.name.lower()] = s if known is None else restate(known, s)
        if {s.name.lower() for s in extracted} <= {s.name.lower() for s in prior}:
            return [fill_in(s, timing) for s in merged.values()]
        return list(merged.values())

    @staticmethod
    def _same_content(one: list[SymptomDTO], other: list[SymptomDTO]) -> bool:
        """Whether two sets say the same to the generator. Their order and the ids say nothing."""
        def content(symptoms: list[SymptomDTO]) -> dict[str, tuple[Any, ...]]:
            return {s.name.lower(): (s.severity, s.duration, s.onset, s.frequency, s.triggers) for s in symptoms}
        return content(one) == content(other)

    @classmethod
    def _replaces(cls, new: SessionState | AssessmentResult, held: SessionState, symptoms: list[SymptomDTO], *,
                  otherwise: bool) -> bool:
        """Which of two differentials stands when two turns have run at once: whether the ``new`` one replaces that of
        ``held``. The one that was generated from all that the ``symptoms`` say does; ``held`` if both were. If neither
        was, a withheld result is not replaced by one that withholds nothing. If both withhold something, the one that
        shows only what the other shows too stands: it may have withheld the rest. ``otherwise`` decides what is left."""
        new_is_whole, held_is_whole = [d.differential_symptoms is not None
                                       and cls._same_content(d.differential_symptoms, symptoms) for d in (new, held)]
        if new_is_whole or held_is_whole:
            return not held_is_whole
        new_withholds, held_withholds = [d.withheld_confidence is not None for d in (new, held)]
        if new_withholds is not held_withholds:
            return new_withholds
        new_shows, held_shows = [{h.name.lower() for h in cls._hypotheses_of(d.differential)} for d in (new, held)]
        if new_withholds and (new_shows < held_shows or held_shows < new_shows):
            return new_shows < held_shows
        return otherwise

    @staticmethod
    def _is_new_finding(hypotheses: list[HypothesisDTO], known: list[SymptomDTO] | None) -> bool:
        """Whether the ``hypotheses`` have evidence that can move the session on: a disorder that meets its minimum
        criteria has one that is none of the ``known`` symptoms, from which the differential before was generated. A
        time, a severity, a symptom that is no such criterion and another choice of the hypotheses are none, though the
        differential is generated again for them."""
        names = {s.name.lower() for s in known or []}
        return any(name.lower() not in names
                   for h in hypotheses if h.meets_minimum_criteria for name in h.criteria_met)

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
            # The client's list is no finding of this turn: the caller gets it back, the session does not get it.
            result = {"symptoms": [], "temporal": {}, "contextual": [], "failed": True}
        else:
            # The client's list may come from another session. A symptom of the message that only the client knows, or
            # that got worse, is news of this session; the others only bring their details.
            session = self._own_session(session_id, user_id)
            known = {s.name.lower(): s for s in session.symptoms} if session else {}
            listed = getattr(extraction, "named_again", [])
            news = [s for s in listed if s.name.lower() not in known or is_worse(s, known[s.name.lower()])]
            result = {"symptoms": [*extraction.symptoms, *news], "temporal": extraction.temporal_info,
                      "contextual": extraction.contextual_factors, "timing": getattr(extraction, "timing", {}),
                      "named_again": [s for s in listed if s not in news]}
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
                await self._dispatch(SymptomExtractedEvent(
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
            await self._dispatch(EventFactory.safety_flag_raised(
                user_id, session_id, screen.level.value, tuple(sorted(screen.categories)), screen.detection_layer,
                turn_id))
        return reasons

    async def _capture_crisis_event(self, user_id: UUID | None, session_id: UUID | None, screen: DiagnosisRiskScreen,
                                    turn_id: UUID) -> list[str]:
        """One bounded attempt to capture the event in the outbox. A failed one goes to the retrier, but the turn reports
        it: the page is not certain. Never raises and never fails silently."""
        publish = self._event_publisher
        if publish is None:
            logger.warning("diagnosis_crisis_event_unpublished", session_id=str(session_id))
            return [CRISIS_EVENT_UNPUBLISHED]
        counted, event = False, None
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
            # The trace of a page that was not sent at once: what an operator needs to find the user and the turn. Only
            # the type of the error, whose text may quote the event.
            logger.critical("diagnosis_crisis_event_publish_failed", error_type=type(e).__name__,
                            correlation_id=str(turn_id), user_id=str(user_id), session_id=str(session_id))
            if event is not None and self._crisis_retrier is not None:
                self._crisis_retrier.submit(event)
            return [CRISIS_EVENT_PUBLISH_FAILED]
        return []

    async def _step2_hypothesize(self, symptoms: list[SymptomDTO], user_context: dict[str, Any],
                                previous: DifferentialDTO | None = None) -> dict[str, Any]:
        """Step 2: Hypothesize - Generate differential diagnosis. A hypothesis of the ``previous`` one keeps its id."""
        if self._differential_generator:
            differential = await self._differential_generator.generate(symptoms, user_context)
            return {"hypotheses": self._with_known_ids(without_residual(differential.hypotheses), previous),
                    "missing_info": differential.missing_info,
                    "hitop_scores": differential.hitop_scores,
                    "degraded": getattr(differential, "degraded", [])}
        return {"hypotheses": [], "missing_info": [], "hitop_scores": {}}

    @staticmethod
    def _with_known_ids(hypotheses: list[HypothesisDTO], previous: DifferentialDTO | None) -> list[HypothesisDTO]:
        """The hypotheses, each with the id that its name had before: the caller may hold it for ``/challenge``.

        A name can stand for several hypotheses (the LLM gives a finer code than the rule). So an id goes to the one of
        the same code first, never to two, and a hypothesis that has an id of ``previous`` already keeps it."""
        if previous is None or previous.primary is None:
            return hypotheses
        taken = {h.hypothesis_id for h in hypotheses}
        known = [k for k in [previous.primary, *previous.alternatives] if k.hypothesis_id not in taken]
        ids = {k.hypothesis_id: k.hypothesis_id for k in [previous.primary, *previous.alternatives]}
        for any_code in (False, True):
            for h in hypotheses:
                match = next((k for k in known if k.name.lower() == h.name.lower()
                              and (any_code or k.dsm5_code == h.dsm5_code)), None)
                if match is not None and h.hypothesis_id not in ids:
                    ids[h.hypothesis_id] = match.hypothesis_id
                    known.remove(match)
        return [h.model_copy(update={"hypothesis_id": ids.get(h.hypothesis_id, h.hypothesis_id)}) for h in hypotheses]

    @classmethod
    def _with_ids_of(cls, previous: DifferentialDTO | None, new: DifferentialDTO) -> DifferentialDTO:
        """The ``new`` differential with the ids that its names had before."""
        if new.primary is None:
            return new
        primary, *alternatives = cls._with_known_ids([new.primary, *new.alternatives], previous)
        return new.model_copy(update={"primary": primary, "alternatives": alternatives})

    @staticmethod
    def _answer_with_held(session: SessionState, result: AssessmentResult) -> None:
        """Answer with the differential that the session holds, if it is not that of the turn: ``/challenge`` knows no
        other ids, and the session may have withheld meanwhile what the turn still shows."""
        held = session.differential
        score = held.primary.confidence if held is not None and held.primary else session.withheld_confidence
        if held is None or score is None or held == result.differential:
            return
        result.differential, result.confidence_score = held, score
        if session.withheld_confidence is not None:
            # What the turn has thought can name what is withheld by now. Copies: a step that is stored must not change.
            result.reasoning_chain = [s if s.step is ReasoningStep.ANALYZE else s.model_copy(update={"details": {}})
                                      for s in result.reasoning_chain]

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
                                 working_symptoms: list[SymptomDTO] | None = None,
                                 kept: DifferentialDTO | None = None, *, kept_withheld: Decimal | None = None,
                                 turns_in_phase: int = 0, waiting: bool = True,
                                 known: list[SymptomDTO] | None = None) -> dict[str, Any]:
        """Step 4: Synthesize - Integrate and generate response. A differential that the turn has ``kept`` is
        calibrated and ranked already, and ``kept_withheld`` is the highest confidence that it withholds. A finding
        moves the session on if it is ``waiting`` to do so, or if it is new to the ``known`` symptoms; a withheld one
        does not (``_determine_next_phase``)."""
        withheld = kept_withheld
        if kept is not None:
            differential, primary = kept, kept.primary
        else:
            escalated: list[Decimal] = []
            calibrated = await self._calibrate_confidence(hypotheses, challenge_result, session=session,
                                                           working_symptoms=working_symptoms, withheld=escalated)
            withheld = max(escalated, default=None)
            primary = calibrated[0] if calibrated else None
            alternatives = calibrated[1:] if len(calibrated) > 1 else []
            differential = DifferentialDTO(primary=primary, alternatives=alternatives,
                                            missing_info=challenge_result.get("missing_info", []))
        confidence = float(primary.confidence) if primary else 0.5 if withheld is None else float(withheld)
        finding = waiting or self._is_new_finding(self._hypotheses_of(differential), known)
        # The reply is that of the phase in which the turn ends, not of the one in which it began.
        phase = self._determine_next_phase(phase, primary, turns_in_phase=turns_in_phase, finding=finding)
        next_question = self._generate_next_question(phase, differential, challenge_result)
        response = self._generate_response(phase, differential, next_question)
        return {"differential": differential, "next_question": next_question,
                "response": response, "confidence": confidence, "withheld": withheld, "finding": finding}

    async def _calibrate_confidence(self, hypotheses: list[HypothesisDTO], challenges: dict[str, Any],
                                     session: SessionState | None = None,
                                     working_symptoms: list[SymptomDTO] | None = None,
                                     withheld: list[Decimal] | None = None) -> list[HypothesisDTO]:
        """Calibrate confidence scores using Bayesian calibrator and challenge results, and rank the hypotheses.

        Those of the ESCALATE tier are withheld (MVP-130, D-05), with what the LLM says of the same disorder: they are
        not returned, and ``withheld`` gets the highest confidence of that tier. The advocate can lower the level that
        the calibrator gives, and never raise it."""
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
            adjusted = max(Decimal("0"), cal_result.calibrated_confidence + hyp_adjustment)
            adjusted = min(Decimal("0.95"), adjusted)
            calibrated_hypotheses.append(h.model_copy(update={
                "confidence": adjusted, "confidence_interval": cal_result.confidence_interval,
                "confidence_level": cal_result.confidence_level}))
        shown, highest = without_escalated(ranked(calibrated_hypotheses), session_symptoms)
        if withheld is not None and highest is not None:
            withheld.append(highest)
        return shown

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

    def _determine_next_phase(self, current: DiagnosisPhase, primary: HypothesisDTO | None, *,
                              safety_flags: list[str] | None = None, turns_in_phase: int,
                              finding: bool) -> DiagnosisPhase:
        """The dialogue phase in which a turn ends. It is one further if the ``primary`` hypothesis meets its minimum
        criteria and the session has spent its turns in the phase, this one included. Confidence moves nothing. A
        ``finding`` has not moved the session on yet: small talk after it does not do so a second time."""
        # Safety flags override: escalate to CRISIS immediately. Only a crisis screen gives a turn any.
        if safety_flags:
            return DiagnosisPhase.CRISIS
        # No finding leads out of CRISIS: only the crisis watch ends it, and it did so before the turn if it was over.
        if current == DiagnosisPhase.CRISIS:
            return DiagnosisPhase.CRISIS
        if (finding and primary is not None and primary.meets_minimum_criteria
                and turns_in_phase + 1 >= self._settings.min_turns_per_phase):
            return DIALOGUE_PHASES[min(DIALOGUE_PHASES.index(current) + 1, len(DIALOGUE_PHASES) - 1)]
        return current

    async def _update_session(self, session_id: UUID, result: AssessmentResult,
                              message: str | None = None, *, user_id: UUID, began: _Began = _Began(),
                              crisis: bool = False, read: bool = True) -> SessionState | None:
        """Update the user's session with the assessment result and return it. None if nothing was updated: the
        session is unknown, or it belongs to another user. The result follows a session that is in CRISIS.

        ``read`` says whether the store answered. If it did not, a session that is not in memory is not unknown, and
        its crisis is kept for it."""
        # What the client lists is no symptom of the session: only an extraction of this session makes it one.
        extracted = [] if result.symptoms_from_client else result.extracted_symptoms
        async with self._session_lock:
            session = self._active_sessions.get(session_id)
            if session is None and crisis and not read and not self._erased_here(user_id):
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
                    dropped_symptoms=len(extracted),
                    dropped_safety_flags=len(result.safety_flags),
                )
                return None
            if session.user_id != user_id:
                return None
            before, wanted = session.phase, result.phase
            session.phase = self._apply_crisis_watch(session, wanted, began, crisis=crisis, now=_now())
            if session.phase is not before:
                session.turns_in_phase = 0
            elif session.phase is began.phase:  # else another turn has moved the session on: it is no turn of this phase
                session.turns_in_phase += 1
            if session.phase is DiagnosisPhase.CRISIS:
                self._answer_in_crisis(result)
            # Append user message and generated response to session messages (M-07)
            if message is not None:
                session.messages.append({"role": "user", "content": message})
            if result.response_text:
                session.messages.append({"role": "assistant", "content": result.response_text})
            session.symptoms = self._working_set(
                session.symptoms, [*extracted, *result.named_again], result.timing)
            # Only by a differential that this turn has generated: neither a timeout nor small talk is a new finding.
            # And not if another turn has meanwhile generated one from all the symptoms (MVP-124), or one that withholds
            # what this turn, which has not seen all the symptoms either, still shows (``_replaces``).
            # One whose findings are all withheld counts: else the diagnosis that it no longer supports would stay.
            if (result.differential_symptoms is not None
                    and (result.differential.primary is not None or result.withheld_confidence is not None)
                    and self._replaces(result, session, session.symptoms, otherwise=True)):
                primary = result.differential.primary
                shown = session.differential is not None and session.differential.primary is not None
                found = session.finding_pending or self._is_new_finding(
                    self._hypotheses_of(result.differential), session.differential_symptoms if shown else None)
                # A turn that ended meanwhile has given the caller ids: a hypothesis of both keeps the one of that reply.
                session.differential = self._with_ids_of(session.differential, result.differential)
                session.differential_symptoms = result.differential_symptoms
                session.withheld_confidence = result.withheld_confidence
                # Another turn may have asked for a clinician meanwhile. Only a turn that has seen all that the session
                # says can take that back.
                session.requires_clinical_review = result.requires_clinical_review or (
                    session.requires_clinical_review
                    and not self._same_content(result.differential_symptoms, session.symptoms))
                session.finding_pending = found and primary is not None and primary.meets_minimum_criteria
            if wanted is not began.phase and session.phase is wanted and not crisis:
                session.finding_pending = False  # it has moved the session on
            self._answer_with_held(session, result)
            session.reasoning_history.extend(result.reasoning_chain)
            session.safety_flags.extend(f for f in result.safety_flags if f not in session.safety_flags)
            from ..infrastructure.redis_session_repository import limit_history
            limit_history(session, self._history_limits)
            return session

    async def extract_symptoms(self, user_id: UUID, session_id: UUID, message: str,
                               conversation_history: list[dict[str, str]],
                               existing_symptoms: list[SymptomDTO], *,
                               turn_id: UUID | None = None) -> ExtractionResult:
        """Extract symptoms without full assessment. The crisis screen and its page come first, as in ``assess``: at
        most one page, and a crisis message never reaches the LLM. The extraction ends at the limit of the turn;
        ``degraded`` then says ``reasoning_timeout``, so that nobody reads the empty list as "no symptoms".
        Raises ``DiagnosisSessionNotFound`` for an erased user, after the page."""
        start_time = time.perf_counter()
        self._stats["extractions"] += 1
        result = ExtractionResult()
        raised = await self._screen_and_raise(message, user_id, session_id, turn_id or uuid4())
        if await self._is_known_erased(user_id):
            await self._refuse_turn(session_id, user_id, raised, start_time)
        before, indicators = raised.screen, []
        extraction = None
        if self._symptom_extractor is not None:
            # An error of a crisis message would make the caller send it, and page, again.
            if before.is_crisis:
                extract = self._extract_or_none(message, conversation_history, existing_symptoms, session_id)
            else:
                extract = self._symptom_extractor.extract(message, conversation_history, existing_symptoms)
            reason = "reasoning_failed"
            try:
                extraction = await self._within(extract, TURN_LIMIT_SECONDS - (time.perf_counter() - start_time))
            except asyncio.TimeoutError:
                reason = "reasoning_timeout"
                logger.warning("symptom_extraction_timeout", session_id=str(session_id), turn_id=str(raised.turn_id))
            if extraction is None:
                result.updated_symptoms = existing_symptoms
                result.degraded.append(reason)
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
            # Not calibrated, so they get no level. What is too uncertain to show is withheld all the same (MVP-130).
            shown, _ = without_escalated(ranked(differential.hypotheses), symptoms)
            hypotheses = [h.model_copy(update={"confidence_level": None}) for h in shown]
            result.differential = DifferentialDTO(
                primary=hypotheses[0] if hypotheses else None,
                alternatives=hypotheses[1:],
                missing_info=differential.missing_info)
            result.hitop_scores = differential.hitop_scores
            result.recommended_questions = differential.recommended_questions
        result.generation_time_ms = int((time.perf_counter() - start_time) * 1000)
        return result

    async def start_session(self, user_id: UUID, session_type: str, initial_context: dict[str, Any],
                            previous_session_id: UUID | None) -> SessionStartResult:
        """Start a new diagnosis session. Raises ``DiagnosisSessionNotFound`` for an erased user, who gets none.

        The number goes on from the stored sessions of the user (MVP-255). Two sessions that start at the same moment on
        two workers can get the same one: it is only for the greeting. ``loaded_context`` says that ``previous_session_id``
        is a stored session of this user (MVP-256)."""
        self._stats["sessions_started"] += 1
        await self._is_known_erased(user_id)  # what is left of a user who was erased elsewhere is not counted
        stored, returning = await self._stored_before(user_id, previous_session_id)
        session = SessionState(user_id=user_id)
        async with self._session_lock:
            if self._erased_here(user_id):
                raise DiagnosisSessionNotFound(session.session_id)
            session_number = session.session_number = max(stored, self._user_session_counts.get(user_id, 0)) + 1
            _remember(self._user_session_counts, user_id, session_number)
            self._active_sessions[session.session_id] = session
            self._evict_sessions()
        # REV-16: persist the new session so a later assess on any worker (or after
        # a restart) recovers it via read-through instead of dropping the turn.
        await self._persist_session(session)
        if session.removed:  # the user was erased, here or on another worker
            raise DiagnosisSessionNotFound(session.session_id)
        greeting = self._generate_greeting(session_number, returning)
        logger.info("session_started", user_id=str(user_id), session_id=str(session.session_id))
        return SessionStartResult(session_id=session.session_id, session_number=session_number,
                                  initial_phase=DiagnosisPhase.RAPPORT, greeting=greeting,
                                  loaded_context=returning)

    async def _stored_before(self, user_id: UUID, previous_session_id: UUID | None) -> tuple[int, bool]:
        """The highest session number of the user that is stored, and whether ``previous_session_id`` is a stored session of
        theirs. The counter in Redis goes with its sessions; the rows of the sessions that ended stay. What cannot be
        read counts as not there: a session starts all the same. The reads run at once, so that they take one wait."""
        store, repository = self._session_store, self._repository
        no_previous = repository is None or previous_session_id is None
        count, rows, previous = await asyncio.gather(
            self._read_at_start(user_id, None if store is None else store.get_session_count(user_id)),
            self._read_at_start(user_id, None if repository is None else repository.list_user_sessions(user_id, limit=1)),
            self._read_at_start(user_id, None if no_previous else repository.get_session(previous_session_id)))
        return (max(count or 0, rows[0].session_number if rows else 0),
                previous is not None and previous.user_id == user_id)

    async def _read_at_start(self, user_id: UUID, call: Coroutine[Any, Any, Any] | None) -> Any:
        """The result of one read, as the user. None if there is nothing to ask or no answer in time."""
        if call is None:
            return None
        try:
            with acting_as_user(user_id):
                return await self._within(call, STORE_WAIT_SECONDS)
        except Exception as e:
            logger.warning("diagnosis_session_start_read_failed", user_id=str(user_id), error_type=type(e).__name__)
            return None

    def _generate_greeting(self, session_number: int, has_previous: bool) -> str:
        """Generate session greeting. Nothing of an earlier session is loaded, so none may claim that it is remembered."""
        if has_previous:
            return "Welcome back. How have you been since we last spoke?"
        if session_number == 1:
            return "Hello, I'm here to help understand what you're experiencing. How are you feeling today?"
        return f"Welcome to session {session_number}. How have things been for you?"

    async def end_session(self, user_id: UUID, session_id: UUID, generate_summary: bool) -> SessionEndResult:
        """End a diagnosis session.

        The session row, the record and the outbox row of its ``diagnosis.completed`` event are saved in one
        transaction. If that fails this raises, the session stays, and the caller can end it again. A session without
        symptoms or without a finding is saved without a record and without an event. If its findings were all
        withheld, the record is "undetermined" and asks for a clinician.

        Turns go on until the session is removed. It is removed only as it was saved: if a turn has changed it
        meanwhile, here or on another worker, it is read and saved again. The ids of the row, of the record and of the
        event stay the same. If turns keep coming, this raises after ``MAX_END_SAVES``, and the session stays too.

        A later end that is stored already, also by another worker, is never replaced by an older one. The later one has
        everything that the older one has: what only this process has (a turn that could not be stored, a crisis that
        was kept) goes to the store before the session is saved, so that every later read finds it. If the store does
        not take it, the session is saved all the same.

        If the user is erased, also while the end waits for its transaction, nothing is saved and this raises
        ``DiagnosisSessionNotFound``."""
        self._stats["sessions_ended"] += 1
        from ..infrastructure.redis_session_repository import SessionPersistConflict, has_unstored
        for _ in range(MAX_END_SAVES):
            # Unlike a turn, this fails if the store does: the clinical record must not come from a copy that may be
            # old, and the stored session could not be deleted either.
            session = await self._checked(await self._load_session(session_id), session_id, user_id, "end_session")
            if (self._session_store is not None and has_unstored(session, self._history_limits)
                    and (await self._persist_session(session) or session.removed)):
                # Read it again: only a copy that is from after the write is later than all that lack the turn. And a
                # session whose user was erased meanwhile is not there any more, and must not be saved.
                continue
            session = session.snapshot()
            # The moment that this copy is from, so that it replaces the row of an earlier end only. That is now, or the
            # last write or read of a session that is gone from the store (expired, or lost by Redis).
            ended_at = session.updated_at
            summary = self._generate_session_summary(session) if generate_summary else None
            try:
                event = await self._save_completed_session(session, summary, ended_at)
            except SessionEndSuperseded:
                logger.warning("session_end_superseded", session_id=str(session_id))
                continue  # the next read finds no session any more, or what came after the other end
            except SessionErased:
                logger.info("session_end_of_an_erased_user", session_id=str(session_id))
                await self._forget_user(user_id)
                raise DiagnosisSessionNotFound(session_id) from None
            if self._erased_here(user_id):  # right after the commit: the erasure has deleted the rows
                raise DiagnosisSessionNotFound(session_id)
            self._store_session_history(user_id, session)
            if await self._remove_ended(session):
                break
            logger.info("session_changed_during_its_end", session_id=str(session_id))
        else:
            logger.error("session_end_did_not_converge", session_id=str(session_id), saves=MAX_END_SAVES)
            raise SessionPersistConflict(session_id)
        # Dispatch diagnosis recorded event (C-14), inside this process only
        if self._event_dispatcher and event is not None:
            await self._dispatch(event)
        logger.info("session_ended", user_id=str(user_id), session_id=str(session_id))
        return SessionEndResult(duration_minutes=int((ended_at - session.started_at).total_seconds() / 60),
                               messages_exchanged=session.messages_total, final_differential=session.differential,
                               summary=summary, recommendations=self._generate_recommendations(session))

    async def _remove_ended(self, saved: SessionState) -> bool:
        """Remove the session from memory and from the durable store (REV-16: a stale blob must not be recovered after
        the end), but only as it was ``saved``. False if either copy has changed: the session then goes on. The store
        lets no turn that still holds the session bring it back (``has_ended``).

        From the check of the copy in memory on, this worker takes no turn of the session (``_load_session``,
        ``_update_session``): the caller is told so. Another worker can still store one until the delete."""
        session_id = saved.session_id
        async with self._session_lock:
            session = self._active_sessions.get(session_id)
            if session is not None and session != saved:
                return False
            self._deleting[session_id] += 1
            if session is not None:
                self._ending[session_id] = self._active_sessions.pop(session_id)
        removed = True
        try:
            if self._session_store is not None:
                removed = await self._session_store.delete_session(session_id, saved)
        except Exception as e:
            # The clinical record is committed. An error would make the caller end the session, and send its
            # event, again. The stored copy goes with its TTL, or when the session is ended again.
            logger.error("ended_session_not_deleted", session_id=str(session_id), error_type=type(e).__name__)
        finally:
            # No await before the session is back: nobody may read the stored copy into memory without its turns.
            self._deletion_ended(session_id)
            taken = None if session is None else self._ending.pop(session_id, None)
            if taken is not None and not removed:
                self._active_sessions[session_id] = taken
            if removed:
                await self._forget_in_memory(session_id)
        return removed

    async def _save_completed_session(self, session: SessionState, summary: str | None,
                                      ended_at: datetime) -> DiagnosisRecordedEvent | None:
        """Save the ended session, and its record and event if it has a finding. Returns the event.

        M1-gate P0: a failure is never swallowed. Returning a successful SessionEndResult while the diagnosis record
        never landed silently loses clinical data."""
        if self._repository is None:
            return None
        record = self._completed_record(session)
        event = None
        if record is not None:
            # An end that is repeated has the ids of the first one: it updates the record, and consumers drop its event.
            found = session.differential.primary is not None
            event = DiagnosisRecordedEvent(
                event_id=uuid5(session.session_id, "diagnosis-recorded"),
                user_id=session.user_id, session_id=session.session_id, record_id=record.id,
                primary_diagnosis=record.primary_diagnosis if found else "", dsm5_code=record.dsm5_code,
                severity=record.severity, confidence=record.confidence, confidence_level=record.confidence_level,
                requires_clinical_review=record.requires_clinical_review)
            if self._event_publisher is None:
                logger.warning("diagnosis_completed_event_unpublished", session_id=str(session.session_id))
        try:
            # The rows belong to the user of the session, also when a clinician ends it. ``end_session`` has checked
            # that the session is the one of this user.
            with acting_as_user(session.user_id):
                await self._repository.save_completed_session(
                    self._completed_session(session, summary, ended_at), record,
                    event=to_kafka_event(event) if event is not None else None, publish=self._event_publisher,
                    is_erased=self._marked_erased)
        except (SessionEndSuperseded, SessionErased):
            raise
        except Exception as e:
            # Only the type is logged: the error's text may quote the session.
            logger.error("session_record_persist_failed", session_id=str(session.session_id),
                         error_type=type(e).__name__)
            raise
        logger.info("session_record_persisted", session_id=str(session.session_id), record=record is not None)
        return event

    def _completed_session(self, session: SessionState, summary: str | None,
                           ended_at: datetime) -> DiagnosisSessionEntity:
        """The ended session as it is stored."""
        user_id, session_id = session.user_id, session.session_id
        primary = session.differential.primary if session.differential else None
        symptoms = [SymptomEntity(
            id=s.symptom_id, name=s.name, description=s.description, symptom_type=s.symptom_type, severity=s.severity,
            onset=s.onset, duration=s.duration, frequency=s.frequency, triggers=s.triggers,
            extracted_from=s.extracted_from, confidence=s.confidence, session_id=session_id, user_id=user_id,
        ) for s in session.symptoms]
        return DiagnosisSessionEntity(
            id=session_id, user_id=user_id, session_number=session.session_number, phase=session.phase,
            symptoms=symptoms, hypotheses=[HypothesisEntity(
                id=h.hypothesis_id, name=h.name, dsm5_code=h.dsm5_code, icd11_code=h.icd11_code,
                confidence=h.confidence, confidence_level=level_of(h),
                criteria_met=h.criteria_met, criteria_missing=h.criteria_missing,
                supporting_evidence=h.supporting_evidence, contra_evidence=h.contra_evidence, severity=h.severity,
                hitop_dimensions=h.hitop_dimensions, session_id=session_id,
            ) for h in self._hypotheses_of(session.differential)],
            primary_hypothesis_id=primary.hypothesis_id if primary else None,
            messages=list(session.messages), safety_flags=list(dict.fromkeys(session.safety_flags)),
            started_at=session.started_at, ended_at=ended_at, is_active=False, summary=summary,
            recommendations=self._generate_recommendations(session), created_at=session.started_at,
            # Only the newest messages are kept: whoever reads them has to know that some are missing.
            metadata={"messages_total": session.messages_total} if session.messages_dropped else {},
        )

    def _completed_record(self, session: SessionState) -> DiagnosisRecordEntity | None:
        """The diagnosis record of the ended session; None if it has no symptoms or no finding. Findings that were all
        withheld leave a record without their names: silence would hide that a clinician has to look (MVP-130)."""
        primary = session.differential.primary if session.differential else None
        if not session.symptoms or (primary is None and session.withheld_confidence is None):
            return None
        record_id = uuid5(session.session_id, "diagnosis-record")
        if primary is None:
            return DiagnosisRecordEntity(
                id=record_id, user_id=session.user_id, session_id=session.session_id, primary_diagnosis=UNDETERMINED,
                confidence=session.withheld_confidence, confidence_level=ConfidenceLevel.ESCALATE.value,
                # The worst that was said: a default would call the state of the patient mild.
                severity=max((s.severity for s in session.symptoms), key=list(SeverityLevel).index),
                symptom_summary=[s.name for s in session.symptoms],
                recommendations=self._generate_recommendations(session), requires_clinical_review=True)
        return DiagnosisRecordEntity(
            id=record_id, user_id=session.user_id, session_id=session.session_id,
            primary_diagnosis=primary.name, dsm5_code=primary.dsm5_code or None, icd11_code=primary.icd11_code or None,
            confidence=primary.confidence, confidence_level=level_of(primary).value,
            severity=primary.severity, symptom_summary=[s.name for s in session.symptoms],
            supporting_evidence=primary.supporting_evidence,
            differential_diagnoses=[h.name for h in session.differential.alternatives],
            recommendations=self._generate_recommendations(session),
            requires_clinical_review=session.requires_clinical_review or self._is_low(primary),
        )

    def _generate_session_summary(self, session: SessionState) -> str:
        """Generate session summary."""
        primary = session.differential.primary.name if session.differential and session.differential.primary else UNDETERMINED
        return f"Session covered {len(session.symptoms)} symptoms. Primary working hypothesis: {primary}."

    def _generate_recommendations(self, session: SessionState) -> list[str]:
        """Generate recommendations based on session."""
        recs = ["Continue monitoring symptoms", "Schedule follow-up session"]
        if session.safety_flags:
            recs.insert(0, "Consider safety planning")
        return recs

    def _store_session_history(self, user_id: UUID, session: SessionState) -> None:
        """Store session in user history. A session that is saved again replaces its entry."""
        history = [entry for entry in self._user_history.get(user_id, [])
                   if entry["session_id"] != str(session.session_id)]
        record = self._completed_record(session)
        history.append({
            "session_id": str(session.session_id), "date": session.started_at.isoformat(),
            "phase": session.phase.value, "symptom_count": len(session.symptoms),
            "primary_diagnosis": record.primary_diagnosis if record else None,
            "confidence": str(record.confidence) if record else None})
        _remember(self._user_history, user_id, history[-MAX_HISTORY_ENTRIES:])

    async def get_history(self, user_id: UUID, limit: int, include_symptoms: bool, include_differentials: bool) -> HistoryResult:
        """Get user diagnosis history: the ``limit`` newest sessions, the newest first (MVP-254).

        The stored records, and the sessions that ended in this process without a record. What is stored counts, also if
        this process remembers the session. Raises ``DiagnosisHistoryUnavailable`` if the records cannot be read, or not
        within ``HISTORY_WAIT_SECONDS``, and ``PHIDecryptError`` if they cannot be understood. The history of an erased user is empty."""
        await self._is_known_erased(user_id)
        if self._erased_here(user_id):
            return HistoryResult(sessions=[])
        records: list[DiagnosisRecordEntity] = []
        if self._repository is not None:
            try:
                # The rows belong to the user. Anybody else would find none, and no error.
                with acting_as_user(user_id):
                    records = await self._within(
                        self._repository.list_user_records(user_id, limit=limit), HISTORY_WAIT_SECONDS)
            except PHIDecryptError:
                raise  # a history that cannot be read is not an empty one
            except Exception as e:
                logger.error("history_repo_load_failed", user_id=str(user_id), error_type=type(e).__name__)
                raise DiagnosisHistoryUnavailable from None  # the text of the error may quote the records
            if self._erased_here(user_id):  # while the records were read
                return HistoryResult(sessions=[])
        sessions = {entry["session_id"]: entry for entry in self._user_history.get(user_id, [])}
        for r in records:
            session_id = str(r.session_id)
            sessions[session_id] = {**sessions.get(session_id, {}),  # only it knows the phase
                                    "session_id": session_id, "date": r.created_at.isoformat(),
                                    "symptom_count": len(r.symptom_summary),
                                    "primary_diagnosis": r.primary_diagnosis, "confidence": str(r.confidence)}
        newest = sorted(sessions.values(), key=lambda entry: datetime.fromisoformat(entry["date"]), reverse=True)
        return HistoryResult(sessions=newest[:limit])

    async def get_session_state(self, session_id: UUID, user_id: UUID | None = None) -> dict[str, Any]:
        """Get current session state. ``user_id`` is the caller, who must own the session; None checks no owner."""
        with self._using(session_id):
            read = await self._read_session(session_id)
            session = await self._checked(self._active_sessions.get(session_id), session_id, user_id, "session_state")
        return {"session_id": str(session.session_id), "user_id": str(session.user_id),
                "phase": session.phase.value, "symptom_count": len(session.symptoms),
                "started_at": session.started_at.isoformat(),
                "degraded": [] if read else ["session_store_unavailable"]}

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
        with self._using(session_id):
            read = await self._read_session(session_id)
            session = await self._checked(self._active_sessions.get(session_id), session_id, user_id, "challenge")
        degraded = [] if read else ["session_store_unavailable"]
        if not session.differential:
            return ChallengeResult(degraded=degraded)
        target = next((h for h in self._hypotheses_of(session.differential) if h.hypothesis_id == hypothesis_id), None)
        if not target:
            return ChallengeResult(degraded=degraded)
        advocate_result = await self._advocate.challenge_hypothesis(target, session.symptoms, {})
        challenges = advocate_result.challenges
        if session.withheld_confidence is not None:
            challenges = without_names(challenges, None)  # the session does not say which names were withheld
        return ChallengeResult(
            challenges=challenges,
            counter_questions=advocate_result.counter_questions,
            bias_flags=advocate_result.bias_flags,
            degraded=degraded,
        )

    def _emit_erasure_audit(self, report: "ErasureReport") -> None:
        """Audit sink for a completed GDPR erasure.

        Invoked by the orchestrator ONLY on a fully successful erasure, giving a
        durable, structured audit trail of the right-to-erasure fulfilment.
        """
        logger.info("gdpr_erasure_completed", **report.to_dict())

    async def delete_user_data(self, user_id: UUID) -> None:
        """Delete all user data (GDPR compliance), as the direct route asks for it.

        The durable stores are erased through the shared fail-loud orchestrator (REV-17, ``build_erasure``) so a failed
        delete raises ``ErasureIncomplete`` and is NEVER reported as a completed erasure; without any store it raises
        too. The copies in this process go in any case (``_deletion_of``). Preserves the existing ``None`` return (the
        endpoint maps success to 204).
        """
        # The Postgres tables are RLS-protected: as an admin, who may ask for this, the delete would find no row.
        with acting_as_user(str(user_id)):
            async with self._deletion_of(user_id):
                report = await self.build_erasure().erase(str(user_id), audit_emit=self._emit_erasure_audit)
        logger.info("user_data_deleted", user_id=str(user_id), total_deleted=report.total_deleted,
                    stores=list(report.deleted))

    def build_erasure(self) -> UserDataErasure:
        """The erasure of the stores that this service has, also for the ``user.deleted`` consumer, which acts as the
        user and calls ``purge_user_caches`` at the end. Meanwhile this process keeps nothing of the user."""
        return build_user_data_erasure(self._repository, session_store=self._session_store, guard=self._deletion_of)

    async def get_status(self) -> dict[str, Any]:
        """Get service status."""
        return {"status": "operational" if self._initialized else "initializing",
                "initialized": self._initialized, "statistics": self._stats,
                "active_sessions": len(self._active_sessions), "users_tracked": len(self._user_session_counts)}

    @property
    def stats(self) -> dict[str, int]:
        """Get service statistics counters."""
        return self._stats
