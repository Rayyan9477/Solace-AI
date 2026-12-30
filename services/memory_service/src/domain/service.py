"""
Solace-AI Memory Service - Main memory orchestration service.
Coordinates 5-tier memory hierarchy, context assembly, and consolidation.
"""
from __future__ import annotations
import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from typing import Any, TYPE_CHECKING
from uuid import UUID, uuid4
from weakref import WeakValueDictionary
import math
import os
import re
import structlog
from solace_clinical import LEXICON_VERSION, normalize_text, screen_text
from solace_clinical.lexicon import load_lexicon
from solace_common.enums import CrisisLevel
from solace_common.request_context import acting_as_user
from solace_security.phi_codec import PHIDecryptError
from solace_security.production_guards import is_strict_environment

from .models import (
    MemoryServiceSettings, MemoryRecord, SessionState,
    StoreMemoryResult, RetrieveMemoryResult, ContextAssemblyResult,
    SessionStartResult, SessionEndResult, AddMessageResult,
    ConsolidationResult, UserProfileResult, MemoryPersistenceError, SessionOwnershipError,
)
from .consolidation import CRISIS_SUMMARY_START, ConsolidationPhase, crisis_sentence
from .context_assembler import one_line, speaker
from .decay_manager import NEVER_DECAY_CATEGORIES, DecaySettings, category_decay_rates
from .erasure import build_user_data_erasure
from ..infrastructure.hybrid_search import rank_bm25
from services.shared import ServiceBase

if TYPE_CHECKING:
    from .context_assembler import ContextAssembler
    from .consolidation import ConsolidationPipeline
    from .decay_manager import DecayManager
    from solace_infrastructure.gdpr import UserDataErasure
    from ..infrastructure.postgres_repo import PostgresRepository, UnsummarizedSession
    from ..infrastructure.weaviate_repo import WeaviateRepository
    from ..infrastructure.redis_cache import RedisCache

logger = structlog.get_logger(__name__)


# A session summary as a memory record: its table has no importance or retention column
_SUMMARY_IMPORTANCE = Decimal("0.8")
_SUMMARY_RETENTION = "long_term"

# Summaries read to find the crisis ones: their mark is in the encrypted text, so the query cannot ask for it
_CRISIS_SUMMARY_CANDIDATES = 500

# Records of one session that a consolidation reads, the oldest first
_SESSION_RECORDS = 5000

# How long a context waits for the consolidation of the previous session, which goes on behind it
_PREVIOUS_SESSION_SECONDS = 1.0

# Ordinary sessions that the first context of a session looks at, until one is long enough for a summary
_ORDINARY_SESSIONS_TRIED = 10

# Earlier sessions that this process remembers to have looked at
_SESSIONS_LOOKED_AT = 5_000

# How long a stop of the service waits for the consolidations that still go on
_STOP_SECONDS = 5.0

# Pairs of user and session whose first context was asked for in this process
_CONTEXTS_BEGUN = 10_000

# Decay per day of a category that has no rate of its own: the medium-term one
_FALLBACK_DECAY_RATE = Decimal("0.05")

# Known facts in a context
_CONTEXT_FACTS = 10

# Turns in the working memory: of a user in the process, of a session in Redis
_WORKING_TURNS = 20

# How long a message waits for the working memory in Redis before it leaves the stored turns as they are
_WORKING_READ_SECONDS = 1.0

# Metadata that only the service writes, and only on crisis content
_CRISIS_METADATA_KEYS = frozenset({"crisis_categories", "lexicon_version", "crisis_source"})

# Everything in the metadata that says what a record is: a caller's value for these keys is dropped
_RESERVED_METADATA_KEYS = _CRISIS_METADATA_KEYS | {"role", "emotion", "is_safety_critical"}

# The start of a generated summary: labels the pipeline chooses itself, none of them the user's words.
# Text in another form does not match, so it is screened
_SUMMARY_LABELS = re.compile(
    rf"\A(?:{re.escape(CRISIS_SUMMARY_START)} \(categories: [a-z_]+(?:, [a-z_]+)*; highest level: [A-Za-z]+\)\. )?"
    r"Session with \d+ exchanges\."
    r"(?: Main topics: [a-z_]+(?:, [a-z_]+)*\.)?"
    r"(?: Therapeutic approaches: [a-z_]+(?:, [a-z_]+)*\.)?"
)


def _strip_reserved(metadata: dict[str, Any]) -> dict[str, Any]:
    """A copy of the caller's metadata without the keys that only the service writes."""
    return {k: v for k, v in metadata.items() if k not in _RESERVED_METADATA_KEYS}


@contextmanager
def _durable_write(tier: str) -> Iterator[None]:
    """Turn any failure of a repository write into ``MemoryPersistenceError``.

    Only the exception's type is logged: its text can quote what was being written.
    """
    try:
        yield
    except Exception as exc:
        logger.error("memory_persist_failed", tier=tier, error_type=type(exc).__name__)
        raise MemoryPersistenceError from exc


@contextmanager
def _durable_read(source: str) -> Iterator[None]:
    """The same for a repository read, which is never answered from the process instead."""
    try:
        yield
    except Exception as exc:
        logger.error("memory_read_failed", source=source, error_type=type(exc).__name__)
        raise MemoryPersistenceError from exc


# The sweep that screens again what could not be screened: users and records in one step, and the rest between steps
_RESCREEN_USERS = 100
_RESCREEN_RECORDS = 50
_RESCREEN_PAUSE_SECONDS = 0.05
# A fact written by staff stands among what is known of the user, so it says who wrote it
_STAFF_NOTE = "Staff note: "


def _fact_text(row: dict[str, Any]) -> str:
    """The text of a stored fact, as the context and the profile give it."""
    staff = (row.get("record_metadata") or {}).get("author") == "staff"
    return _STAFF_NOTE + row["content"] if staff else row["content"]


class _ConsolidationIncompleteError(Exception):
    """A step of the pipeline failed. The pipeline has logged its type."""


class _UserGate:
    """Keeps the writes and the erasure of one user apart: one at a time, in the order they came."""

    __slots__ = ("lock", "erasures", "__weakref__")

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.erasures = 0  # completed ones; a write that sees it change was sent before the erasure


class MemoryService(ServiceBase):
    """Main memory service orchestrating 5-tier memory hierarchy.

    Tier-specific managers (WorkingMemoryManager, SessionMemoryManager,
    EpisodicMemoryManager, SemanticMemoryManager) are available in this
    package for advanced tier operations including token estimation, priority
    queuing, and knowledge graph. Current implementation uses Redis-backed
    dicts for T2/T3 and Postgres/Weaviate for T4/T5. Wire tier managers
    for advanced features post-MVP.
    """

    # Crisis keywords that force permanent retention (safety override), next to the shared lexicon
    CRISIS_KEYWORDS: frozenset[str] = frozenset({
        "suicide", "kill myself", "end my life", "self-harm",
        "hurt myself", "want to die",
    })

    def __init__(self, settings: MemoryServiceSettings | None = None,
                 context_assembler: ContextAssembler | None = None,
                 consolidation_pipeline: ConsolidationPipeline | None = None,
                 postgres_repo: PostgresRepository | None = None,
                 weaviate_repo: WeaviateRepository | None = None,
                 redis_cache: RedisCache | None = None,
                 decay_manager: DecayManager | None = None,
                 stores_not_started: tuple[str, ...] = ()) -> None:
        self._settings = settings or MemoryServiceSettings()
        self._context_assembler = context_assembler
        self._consolidation_pipeline = consolidation_pipeline
        self._postgres_repo = postgres_repo
        self._weaviate_repo = weaviate_repo
        self._redis = redis_cache
        self._stores_not_started = stores_not_started  # an erasure cannot be complete without them
        self._decay_manager = decay_manager
        # Tiers 1-2: always in-memory (ephemeral per-session data)
        self._tier_1_input: dict[UUID, MemoryRecord] = {}
        self._tier_2_working: dict[UUID, list[MemoryRecord]] = {}
        # Tiers 3-5: in-memory cache for active session, persisted to postgres
        self._tier_3_session: dict[UUID, list[MemoryRecord]] = {}
        self._tier_4_episodic: dict[UUID, list[MemoryRecord]] = {}
        self._tier_5_semantic: dict[UUID, list[MemoryRecord]] = {}
        self._active_sessions: dict[UUID, SessionState] = {}
        self._ending: set[UUID] = set()  # active sessions that a call is ending now
        self._user_session_counts: dict[UUID, int] = {}
        self._user_profiles: dict[UUID, dict[str, Any]] = {}
        self._contexts_begun: dict[tuple[UUID, UUID], None] = {}  # the oldest first
        self._looked_at: dict[tuple[UUID, UUID], UnsummarizedSession] = {}  # by user and session, the oldest first
        self._background_consolidations: set[asyncio.Task[None]] = set()
        self._rescreen: asyncio.Task[None] | None = None
        self._tier_lock = asyncio.Lock()
        # A gate lives only as long as a call holds it, so no trace of an erased user stays here
        self._user_gates: WeakValueDictionary[UUID, _UserGate] = WeakValueDictionary()
        self._initialized = False
        self._stats = {"total_stores": 0, "total_retrieves": 0, "total_assemblies": 0,
                      "sessions_started": 0, "sessions_ended": 0, "consolidations": 0}

    async def initialize(self) -> None:
        """Initialize the memory service. Raises when the crisis lexicon does not load."""
        logger.info("memory_service_initializing")
        # The first load takes many seconds of CPU: here and in a thread, not inside a user's first message
        await asyncio.to_thread(load_lexicon)
        if self._postgres_repo:
            await self._postgres_repo.initialize()
            logger.info("memory_service_postgres_connected")
        if self._weaviate_repo:
            try:
                await self._weaviate_repo.initialize()
                logger.info("memory_service_weaviate_connected")
            except Exception as e:
                # D-14: an enabled Weaviate that cannot be reached, or whose client package is missing, refuses a
                # strict boot; strict = the service's own MEMORY_ENVIRONMENT OR the bare ENVIRONMENT. Dev and test
                # go on without it, but it stays registered: vectors of an earlier run must still be erased.
                if is_strict_environment(os.environ.get("MEMORY_ENVIRONMENT") or "") or is_strict_environment():
                    logger.error("weaviate_init_failed", error_type=type(e).__name__, strict=True)
                    raise
                logger.warning("weaviate_init_failed", error_type=type(e).__name__, hint="Vector search unavailable")
        self._initialized = True
        logger.info("memory_service_initialized", settings={
            "working_memory_max": self._settings.working_memory_max_tokens,
            "auto_consolidation": self._settings.enable_auto_consolidation,
            "decay_enabled": self._settings.enable_decay,
            "persistent_storage": self._postgres_repo is not None,
        })

    async def shutdown(self) -> None:
        """Shutdown the memory service."""
        logger.info("memory_service_shutting_down", stats=self._stats)
        if self._rescreen is not None:  # the next start screens what is left
            self._rescreen.cancel()
            await asyncio.wait({self._rescreen})
        if self._background_consolidations:
            await asyncio.wait(self._background_consolidations, timeout=_STOP_SECONDS)
        for session in list(self._active_sessions.values()):
            await self.end_session(session.user_id, session.session_id, False, False)
        if self._postgres_repo:
            await self._postgres_repo.close()
        if self._weaviate_repo:
            try:
                await self._weaviate_repo.close()
            except Exception:
                pass
        self._initialized = False

    def _user_gate(self, user_id: UUID) -> _UserGate:
        """The gate shared by every call in flight for this user; keep the gate, not only its lock."""
        return self._user_gates.setdefault(user_id, _UserGate())

    @asynccontextmanager
    async def _writing(self, user_id: UUID) -> AsyncIterator[bool]:
        """Hold off the erasure of this user until a write has filled every store and cache.

        Yields False when an erasure completed while the write was waiting: what it carries was
        sent before that, so the caller stores nothing.
        """
        gate = self._user_gate(user_id)
        erasures = gate.erasures
        async with gate.lock:
            yield gate.erasures == erasures

    @asynccontextmanager
    async def _erasing(self, user_id: UUID) -> AsyncIterator[None]:
        """Hold off the writes of this user for an erasure step, and forget what the process holds of them.

        The state goes twice: at once, because a write whose store hangs can hold the gate for long, and again
        when the writes in flight are done. When the step fails, a write that waited is stored after all.
        """
        self._forget_user(user_id)
        gate = self._user_gate(user_id)
        async with gate.lock:
            self._forget_user(user_id)
            yield
            gate.erasures += 1

    def _classify_crisis(self, content: str) -> tuple[bool, tuple[str, ...], str]:
        """Whether ``content`` must be kept for good, its category codes (sorted) and the lexicon version.

        Any level of the shared screen counts, and so does a legacy keyword that the screen reads as
        negated or quoted: memory keeps too much rather than too little (D-05). Only a keyword gives
        no categories.
        """
        screen = screen_text(content)
        normalized = normalize_text(content)
        is_crisis = screen.level is not CrisisLevel.NONE or any(kw in normalized for kw in self.CRISIS_KEYWORDS)
        return is_crisis, tuple(sorted(screen.categories)), screen.lexicon_version

    def _apply_crisis_retention(self, record: MemoryRecord, event: str,
                                source_session_id: UUID | None = None, text: str | None = None,
                                known: tuple[tuple[str, ...], str] | None = None) -> bool:
        """Make a crisis record permanent and safety-critical, and say whether it is one.

        A record that cannot be screened is kept like crisis content: the check never costs a write.
        The crisis metadata comes from here alone: the caller's values for these keys are dropped.
        ``source_session_id`` is for the log line of a record that has no session of its own.
        ``text`` is what to screen when that is not the whole content. ``known`` is the category codes and
        the source of a crisis that the caller has already found: nothing is screened then.
        """
        session_id = record.session_id or source_session_id
        log_ids = {"user_id": str(record.user_id), "record_id": str(record.record_id),
                   "session_id": None if session_id is None else str(session_id)}
        try:
            if known is not None:
                is_crisis, (categories, crisis_source), lexicon_version = True, known, LEXICON_VERSION
            else:
                is_crisis, categories, lexicon_version = self._classify_crisis(
                    record.content if text is None else text)
                crisis_source = "lexicon" if categories else "legacy_keyword"
        except Exception as exc:
            # Only the type is logged: the exception's text can quote the content
            is_crisis, categories, lexicon_version, crisis_source = True, (), LEXICON_VERSION, "screen_error"
            logger.error("crisis_screen_failed", **log_ids, lexicon_version=lexicon_version,
                         error_type=type(exc).__name__)
        record.metadata = {k: v for k, v in record.metadata.items() if k not in _CRISIS_METADATA_KEYS}
        if is_crisis:
            record.retention_category = "permanent"
            record.importance_score = Decimal("1.0")
            record.is_safety_critical = True
            record.metadata.update(
                crisis_categories=list(categories), lexicon_version=lexicon_version,
                crisis_source=crisis_source,
            )
            logger.info(event, **log_ids, lexicon_version=lexicon_version)
        return is_crisis

    def start_crisis_rescreen(self) -> None:
        """Screen again, in the background and once, the stored records that could not be screened.

        A fault of the screen is fixed by a new start of the service, so each start makes one pass over all
        users. It ends by itself and logs ``crisis_rescreen_finished`` with its counts.
        """
        if self._postgres_repo and (self._rescreen is None or self._rescreen.done()):
            self._rescreen = asyncio.create_task(self._rescreen_unscreened())

    async def _rescreen_unscreened(self) -> None:
        """The sweep itself. It never raises, except when it is cancelled.

        It lists the users and acts as each of them, so row level security bounds every read and write. A user
        whose records cannot be read holds up no other one, and a record that fails holds up no later one.
        """
        counts = {name: 0 for name in ("users", "unscreened", "marked", "cleared", "left", "unreadable",
                                       "failed_records", "failed_users")}
        after: UUID | None = None
        try:
            while users := await self._postgres_repo.get_user_ids(after=after, limit=_RESCREEN_USERS):
                for user_id in users:
                    counts["users"] += 1
                    try:
                        await self._rescreen_user(user_id, counts)
                    except Exception as exc:
                        counts["failed_users"] += 1
                        logger.warning("crisis_rescreen_user_failed", user_id=str(user_id),
                                       error_type=type(exc).__name__)
                after = users[-1]
                await asyncio.sleep(_RESCREEN_PAUSE_SECONDS)
        except Exception as exc:
            logger.error("crisis_rescreen_stopped", error_type=type(exc).__name__, **counts)
            return
        logger.info("crisis_rescreen_finished", **counts)

    async def _rescreen_user(self, user_id: UUID, counts: dict[str, int]) -> None:
        after: UUID | None = None
        with acting_as_user(user_id):
            while True:
                rows, unreadable, after = await self._postgres_repo.get_safety_critical_records(
                    user_id, after=after, limit=_RESCREEN_RECORDS)
                counts["unreadable"] += unreadable
                for row in rows:
                    if row["record_metadata"].get("crisis_source") != "screen_error":
                        continue
                    counts["unscreened"] += 1
                    try:
                        async with self._writing(user_id) as current:
                            if not current:  # erased meanwhile
                                return
                            record = self._row_to_memory_record(row)
                            is_crisis = await self._screen_again(record)
                            if is_crisis is None:
                                counts["left"] += 1
                            elif await self._postgres_repo.rewrite_crisis_mark(record):
                                counts["marked" if is_crisis else "cleared"] += 1
                    except Exception as exc:  # every start takes the records in the same order: go on with the next
                        counts["failed_records"] += 1
                        logger.warning("crisis_rescreen_record_failed", user_id=str(user_id),
                                       record_id=str(row["id"]), error_type=type(exc).__name__)
                    await asyncio.sleep(0)
                if after is None:
                    return
                await asyncio.sleep(_RESCREEN_PAUSE_SECONDS)

    async def _screen_again(self, record: MemoryRecord) -> bool | None:
        """Screen a record that could not be screened and set its mark: whether it is crisis content.

        None when it cannot be said, and the stored record is then left as it is: the screen still fails, or
        the record is a fact whose message is gone. A fact is a piece of a message, and the piece alone may not
        show that the message is crisis content, so only its message can clear it. A record that is cleared
        keeps its retention.
        """
        texts = [record.content]
        source = record.metadata.get("source_session_id")
        if record.content_type == "fact" and source:
            try:
                session_id = UUID(str(source))
            except ValueError:  # a caller's own value: it names no session
                return None
            piece = record.content.lower()
            messages = [r.content for r in await self._session_records(record.user_id, session_id)
                        if r.metadata.get("role") not in ("assistant", "system") and piece in r.content.lower()]
            if not messages:
                return None
            texts += messages
        record.is_safety_critical = False
        for text in texts:
            if self._apply_crisis_retention(record, "crisis_safety_override_rescreen", text=text):
                return None if record.metadata["crisis_source"] == "screen_error" else True
        return False

    async def store_memory(self, user_id: UUID, session_id: UUID | None, content: str,
                           content_type: str, tier: str, retention_category: str,
                           importance_score: Decimal, metadata: dict[str, Any]) -> StoreMemoryResult:
        """Store a memory record to the specified tier.

        The reserved metadata keys are dropped. Nobody checked who wrote the text, so it counts as the
        user's: only the ``role`` "user" is kept, because another one could take a disclosure out of the
        crisis history.
        Raises ``MemoryPersistenceError``, with nothing cached, when the durable store fails.
        ``stored`` is False when the user was erased before the record could be written.
        """
        start_time = time.perf_counter()
        self._stats["total_stores"] += 1
        role = {"role": "user"} if metadata.get("role") == "user" else {}
        record = MemoryRecord(
            user_id=user_id, session_id=session_id, tier=tier, content=content,
            content_type=content_type, retention_category=retention_category,
            importance_score=importance_score, metadata={**_strip_reserved(metadata), **role},
        )
        # Safety override: crisis content is always permanent
        self._apply_crisis_retention(record, "crisis_safety_override_store")
        async with self._writing(user_id) as current:
            if not current:
                return StoreMemoryResult(record_id=record.record_id, tier=tier, stored=False)
            # Persist tiers 3-5 to postgres first
            if self._postgres_repo and tier in ("tier_3_session", "tier_4_episodic", "tier_5_semantic"):
                with _durable_write(tier):
                    await self._postgres_repo.store_memory_record(record)
            # In-memory cache for active session access
            self._store_to_tier(record, tier)
            # Index in Weaviate (tiers 3-5 only — persistent memories)
            if (self._weaviate_repo and self._weaviate_repo.is_initialized()
                    and tier in ("tier_3_session", "tier_4_episodic", "tier_5_semantic")):
                try:
                    from ..infrastructure.weaviate_repo import VectorRecord, CollectionName
                    _tier_to_collection = {
                        "tier_3_session": CollectionName.CONVERSATION_MEMORY.value,
                        "tier_4_episodic": CollectionName.SESSION_SUMMARY.value,
                        "tier_5_semantic": CollectionName.USER_FACT.value,
                    }
                    vector_record = VectorRecord(
                        record_id=record.record_id, user_id=user_id,
                        session_id=session_id, content=content,
                        collection=_tier_to_collection.get(tier, CollectionName.CONVERSATION_MEMORY.value),
                        importance=float(record.importance_score), metadata=record.metadata,
                        embedding=[],  # D-04: no embedding vendor is approved
                    )
                    await self._weaviate_repo.store_vector(vector_record)
                except Exception:
                    logger.debug("weaviate_index_failed", record_id=str(record.record_id))
        storage_time_ms = int((time.perf_counter() - start_time) * 1000)
        logger.debug("memory_stored", user_id=str(user_id), tier=tier, time_ms=storage_time_ms)
        return StoreMemoryResult(record_id=record.record_id, tier=tier, stored=True,
                                 storage_time_ms=storage_time_ms)

    async def retrieve_memories(self, user_id: UUID, session_id: UUID | None,
                                tiers: list[str] | None, query: str | None,
                                limit: int, min_importance: Decimal,
                                time_range_hours: int | None) -> RetrieveMemoryResult:
        """Retrieve memories based on query and filters.

        With a durable store, tiers 3-5 come from it alone and ``MemoryPersistenceError`` is raised
        when it cannot be read. It is also raised when the working memory in Redis does not decrypt.
        """
        start_time = time.perf_counter()
        self._stats["total_retrieves"] += 1
        search_tiers = tiers or ["tier_2_working", "tier_3_session", "tier_4_episodic", "tier_5_semantic"]
        all_records: list[MemoryRecord] = []
        persistent_tiers = {"tier_3_session", "tier_4_episodic", "tier_5_semantic"}
        since = None if time_range_hours is None else self._time_range_start(time_range_hours)
        # The query is matched here and not in the store, so it needs more rows than it returns
        candidates = max(limit * 5, 100) if query else limit

        for tier in search_tiers:
            # Try Redis first for T2 working memory
            if self._redis and tier == "tier_2_working" and session_id:
                try:
                    cached_wm = await self._redis.get_working_memory(user_id, session_id)
                    if cached_wm and cached_wm.items:
                        for item in cached_wm.items:
                            record = MemoryRecord(
                                record_id=UUID(item["record_id"]) if "record_id" in item else uuid4(),
                                user_id=user_id, session_id=session_id,
                                tier="tier_2_working", content=item.get("content", ""),
                                content_type="message",
                                importance_score=Decimal(str(item.get("importance", 0.5))),
                                metadata={"role": item.get("role", "user")},
                                # An entry from before WS-16.F3 has no date
                                **({"created_at": datetime.fromisoformat(item["created_at"])}
                                   if "created_at" in item else {}),
                            )
                            if record.importance_score >= min_importance and (
                                    time_range_hours is None or self._within_time_range(record, time_range_hours)):
                                all_records.append(record)
                        continue  # Redis had data, skip in-memory fallback
                except PHIDecryptError:
                    # A key or tamper fault, not a miss: the in-memory copy would hide it
                    with _durable_read("redis_working_memory"):
                        raise
                except Exception:
                    logger.debug("redis_working_memory_read_failed", user_id=str(user_id))

            if self._postgres_repo and tier in persistent_tiers:
                # Query persistent storage for tiers 3-5
                with _durable_read(tier):
                    rows = await self._postgres_repo.get_user_records(
                        user_id, tier=tier, session_id=session_id, since=since,
                        min_importance=min_importance, limit=candidates,
                    )
                    all_records.extend(self._row_to_memory_record(row) for row in rows)
                    # Consolidation keeps its summaries in their own table
                    if tier == "tier_4_episodic":
                        crisis_only = min_importance > _SUMMARY_IMPORTANCE
                        summaries = await self._postgres_repo.get_user_summaries(
                            user_id, limit=max(candidates, _CRISIS_SUMMARY_CANDIDATES) if crisis_only else candidates,
                            session_id=session_id, since=since,
                        )
                        all_records.extend(record for record in map(self._summary_to_memory_record, summaries)
                                           if record.importance_score >= min_importance)
            else:
                # In-memory tiers (1-2) or no postgres available
                tier_records = self._get_tier_records(user_id, tier)
                for record in tier_records:
                    if record.importance_score >= min_importance:
                        if session_id is None or record.session_id == session_id:
                            if time_range_hours is None or self._within_time_range(record, time_range_hours):
                                all_records.append(record)

        if query:
            # Relevance decides here, not importance: safety records would come first for every query
            all_records = self._semantic_filter(all_records, query)
        else:
            all_records = sorted(self._each_once(all_records), key=lambda r: (r.importance_score, r.created_at),
                                 reverse=True)
        all_records = all_records[:limit]
        retrieval_time_ms = int((time.perf_counter() - start_time) * 1000)
        return RetrieveMemoryResult(
            records=all_records, total_found=len(all_records),
            retrieval_time_ms=retrieval_time_ms, tiers_searched=search_tiers,
        )

    async def assemble_context(self, user_id: UUID, session_id: UUID | None,
                               current_message: str | None, token_budget: int,
                               include_safety: bool, include_therapeutic: bool,
                               retrieval_query: str | None,
                               priority_topics: list[str], *,
                               summarize_previous: bool = False) -> ContextAssemblyResult:
        """Assemble context for LLM within token budget.

        The turns are those of ``session_id`` alone; without one there are none. With a durable store
        the context also has the previous session's summary, known facts and the crisis history, and
        ``MemoryPersistenceError`` is raised when any of these cannot be read. With ``summarize_previous`` the
        first context of a session consolidates the user's earlier sessions, see ``_consolidate_previous_session``.
        Only the caller that stores the turns under ``session_id`` may ask for it: with any other id the chat that is
        still running would count as an earlier session, and be summarized halfway (WS-15.F5).
        """
        start_time = time.perf_counter()
        self._stats["total_assemblies"] += 1
        if summarize_previous:
            await self._consolidate_previous_session(user_id, session_id)
        if self._context_assembler:
            turns = await self._stored_session_turns(user_id, session_id, self._context_assembler.max_recent_messages)
            previous_summary, facts = await self._context_background(user_id, session_id)
            profile = self._user_profiles.get(user_id, {})
            if include_safety and (crisis_history := await self._crisis_history(user_id)):
                # A copy: kept in the process profile, this would outlive a change in the store
                profile = {**profile, "safety": {**profile.get("safety", {}), "crisis_history": crisis_history}}
            for record in self._session_turns(self._tier_3_session, user_id, session_id):
                turns.setdefault(record.record_id, record)
            result = await self._context_assembler.assemble(
                user_id=user_id, session_id=session_id, current_message=current_message,
                token_budget=token_budget, include_safety=include_safety,
                include_therapeutic=include_therapeutic, retrieval_query=retrieval_query,
                priority_topics=priority_topics,
                working_memory=self._session_turns(self._tier_2_working, user_id, session_id),
                session_memory=list(turns.values()),
                user_profile=profile, previous_summary=previous_summary, facts=facts,
            )
            assembly_time_ms = int((time.perf_counter() - start_time) * 1000)
            return ContextAssemblyResult(
                context_id=result.context_id, assembled_context=result.assembled_context,
                total_tokens=result.total_tokens, token_breakdown=result.token_breakdown,
                sources_used=result.sources_used, assembly_time_ms=assembly_time_ms,
                retrieval_count=result.retrieval_count,
            )
        context = self._build_basic_context(user_id, session_id, current_message, token_budget)
        assembly_time_ms = int((time.perf_counter() - start_time) * 1000)
        estimated_tokens = len(context) // 4  # chars/4 matches ContextAssembler._estimate_tokens
        return ContextAssemblyResult(
            assembled_context=context, total_tokens=estimated_tokens,
            token_breakdown={"basic": estimated_tokens}, sources_used=["working_memory"],
            assembly_time_ms=assembly_time_ms,
        )

    async def _consolidate_previous_session(self, user_id: UUID, current_session_id: UUID | None) -> None:
        """Consolidate the user's earlier sessions that need a summary, on the first context of a session.

        These are all that have a crisis turn which no summary covers, and the latest ordinary one that is long
        enough and has no summary. Nothing ends a session in the running stack, so the start of the next one does it
        (MVP-142). It never costs the context: a failure is logged and tried again with the next message, and work
        that takes longer than ``_PREVIOUS_SESSION_SECONDS`` goes on behind it.
        """
        begun = (user_id, current_session_id)
        if (current_session_id is None or not self._postgres_repo or not self._consolidation_pipeline
                or not self._settings.enable_auto_consolidation or begun in self._contexts_begun):
            return
        self._contexts_begun[begun] = None
        while len(self._contexts_begun) > _CONTEXTS_BEGUN:
            del self._contexts_begun[next(iter(self._contexts_begun))]
        task = asyncio.create_task(self._consolidate_unsummarized(user_id, current_session_id))
        self._background_consolidations.add(task)
        task.add_done_callback(self._background_consolidations.discard)
        await asyncio.wait({task}, timeout=_PREVIOUS_SESSION_SECONDS)

    async def _consolidate_unsummarized(self, user_id: UUID, current_session_id: UUID) -> None:
        """The work of ``_consolidate_previous_session``. It never raises.

        Each session is looked for under the user's gate: two new sessions at once would find the same one, and
        store its facts twice. The gate is let go after each, so that a message never waits for more than one. A
        session that fails holds up no other one. One that was looked at is not read again until it has another
        turn: not every session gets a summary, also when the store has a safety-critical turn of it, because the
        assistant's words are marked too and only the user's make a crisis.
        """
        passed_over: list[UUID] = []
        ordinary, again = 0, False
        while ordinary < _ORDINARY_SESSIONS_TRIED:
            found = None
            try:
                async with self._writing(user_id) as current:
                    if not current:  # the user was erased meanwhile: no trace of them stays here
                        again = True
                        break
                    with _durable_read("unsummarized_session"):
                        found = await self._postgres_repo.get_latest_unsummarized_session(
                            user_id, exclude_session_id=current_session_id, passed_over=passed_over,
                            looked_at=[seen for (user, _), seen in self._looked_at.items() if user == user_id])
                    if found is None:
                        break
                    passed_over.append(found.session_id)
                    ordinary += not found.is_crisis
                    self._require_session_owner(user_id, found.session_id)
                    self._stats["consolidations"] += 1
                    # The facts of a session that has a summary are stored already
                    result = await self._consolidate(
                        user_id, found.session_id, extract_facts=not found.has_summary, generate_summary=True,
                        update_knowledge_graph=not found.has_summary, apply_decay=False, automatic=True)
                    self._looked_at[user_id, found.session_id] = found
                    while len(self._looked_at) > _SESSIONS_LOOKED_AT:
                        del self._looked_at[next(iter(self._looked_at))]
                    # The sessions with a crisis come first, so none of them is left
                    if result.summary_generated and not found.is_crisis:
                        break
            except Exception as exc:
                again = True
                logger.warning("previous_session_not_consolidated", user_id=str(user_id),
                               session_id=str(current_session_id), error_type=type(exc).__name__)
                if found is None:
                    break
        if again:
            self._contexts_begun.pop((user_id, current_session_id), None)

    @staticmethod
    def _session_turns(tier: dict[UUID, list[MemoryRecord]], user_id: UUID,
                       session_id: UUID | None) -> list[MemoryRecord]:
        """The records of one session in a process tier; none without a session."""
        return [r for r in tier.get(user_id, []) if session_id is not None and r.session_id == session_id]

    async def _stored_session_turns(self, user_id: UUID, session_id: UUID | None,
                                    limit: int) -> dict[UUID, MemoryRecord]:
        """The newest ``limit`` stored turns of the session, by record id."""
        if not self._postgres_repo or session_id is None:
            return {}
        with _durable_read("context_turns"):
            rows = await self._postgres_repo.get_user_records(
                user_id, tier="tier_3_session", session_id=session_id, limit=limit)
            return {row["id"]: self._row_to_memory_record(row) for row in rows}

    async def _context_background(self, user_id: UUID, session_id: UUID | None) -> tuple[str | None, list[str]]:
        """The summary of the user's latest other session, and known facts.

        A fact marked as crisis content quotes the user, so it is left out (D-04): the crisis history
        stands for it with codes and a date.
        """
        if not self._postgres_repo:
            return None, []
        with _durable_read("context_summary"):
            summaries = await self._postgres_repo.get_user_summaries(
                user_id, limit=1, exclude_session_id=session_id)
            previous_summary = summaries[0]["summary_text"] if summaries else None
        with _durable_read("context_facts"):
            rows = await self._postgres_repo.get_user_facts(
                user_id, limit=_CONTEXT_FACTS, exclude_safety_critical=True)
            return previous_summary, [_fact_text(row) for row in rows]

    async def _crisis_history(self, user_id: UUID) -> str | None:
        """What the context says about earlier crises: category codes and a date, never crisis text."""
        if not self._postgres_repo:
            return None
        with _durable_read("crisis_history"):
            categories, latest = await self._postgres_repo.get_safety_critical_categories(user_id)
        if latest is None:
            return None
        return (f"prior crisis indicators on record (categories: {', '.join(categories) or 'unspecified'}; "
                f"most recent: {latest.astimezone(timezone.utc).date().isoformat()})")

    async def start_session(self, user_id: UUID, session_type: str,
                            initial_context: dict[str, Any]) -> SessionStartResult:
        """Start a new session for user.

        When the user was erased before it could begin, the session opens without the caller's type
        and context: both were sent before the erasure.
        Raises ``MemoryPersistenceError``, with no session opened, when the durable store cannot be read.
        """
        self._stats["sessions_started"] += 1
        async with self._writing(user_id) as current:
            # Both reads of the store come before the first change, so a failed start leaves nothing
            previous_summary = await self._get_previous_session_summary(user_id)
            async with self._tier_lock:
                # Recover session count from Postgres on first session for this user
                if user_id not in self._user_session_counts and self._postgres_repo:
                    with _durable_read("session_number"):
                        max_num = await self._postgres_repo.get_max_session_number(user_id)
                    self._user_session_counts[user_id] = max_num or 0
                session_number = self._user_session_counts.get(user_id, 0) + 1
                self._user_session_counts[user_id] = session_number
                session = SessionState(user_id=user_id, session_number=session_number)
                if current:
                    session.session_type, session.metadata = session_type, initial_context
                self._active_sessions[session.session_id] = session
                self._tier_2_working.setdefault(user_id, [])  # the user's other sessions keep their turns
                self._tier_3_session.setdefault(user_id, [])
            self._load_user_profile(user_id)
        logger.info("session_started", user_id=str(user_id), session_id=str(session.session_id),
                    session_number=session_number)
        return SessionStartResult(
            session_id=session.session_id, session_number=session_number,
            previous_session_summary=previous_summary, user_profile_loaded=True,
        )

    def _require_session_owner(self, user_id: UUID, session_id: UUID) -> None:
        """Raise ``SessionOwnershipError`` when the active session belongs to somebody other than the user.

        An active session is found by its id alone. An id without one passes: callers may use an id that
        was never started here, and its records are looked up by user.
        """
        session = self._active_sessions.get(session_id)
        if session is not None and session.user_id != user_id:
            raise SessionOwnershipError

    async def end_session(self, user_id: UUID, session_id: UUID,
                          trigger_consolidation: bool, include_summary: bool) -> SessionEndResult:
        """End a session and optionally trigger consolidation.

        The result is empty when the session is not active, and also when another call is ending it: that
        one does the work, and the session stays active when it fails, so that the call can be repeated.
        Raises ``SessionOwnershipError``, with nothing changed, when it is another user's session.
        """
        self._require_session_owner(user_id, session_id)
        self._stats["sessions_ended"] += 1
        async with self._tier_lock:
            session = self._active_sessions.get(session_id)
            if session is None or session_id in self._ending:
                return SessionEndResult(message_count=0, duration_minutes=0)
            self._ending.add(session_id)
        try:
            return await self._end_session(session, trigger_consolidation, include_summary)
        finally:
            self._ending.discard(session_id)

    async def _end_session(self, session: SessionState, trigger_consolidation: bool,
                           include_summary: bool) -> SessionEndResult:
        """The work of ``end_session``, which lets in one call for a session at a time."""
        user_id, session_id = session.user_id, session.session_id
        message_count = len(session.messages)
        duration_minutes = self._duration_minutes(session)
        summary = None
        key_topics: list[str] = []
        consolidation_triggered = False
        if include_summary and self._consolidation_pipeline:
            summary_result = await self._consolidation_pipeline.generate_summary(session.messages)
            summary = summary_result.summary
            key_topics = summary_result.key_topics
        if trigger_consolidation and self._settings.enable_auto_consolidation:
            await self.consolidate(user_id, session_id, True, True, True, self._settings.enable_decay)
            consolidation_triggered = True
        async with self._tier_lock:
            self._active_sessions.pop(session_id, None)  # an erasure may have removed it already
            # Only remove records belonging to this session, not all user records
            if user_id in self._tier_2_working:
                self._tier_2_working[user_id] = [
                    r for r in self._tier_2_working[user_id] if r.session_id != session_id
                ]
                if not self._tier_2_working[user_id]:
                    del self._tier_2_working[user_id]
            if user_id in self._tier_3_session:
                self._tier_3_session[user_id] = [
                    r for r in self._tier_3_session[user_id] if r.session_id != session_id
                ]
                if not self._tier_3_session[user_id]:
                    del self._tier_3_session[user_id]
        logger.info("session_ended", user_id=str(user_id), session_id=str(session_id),
                    message_count=message_count, duration_minutes=duration_minutes)
        return SessionEndResult(
            message_count=message_count, duration_minutes=duration_minutes,
            summary=summary, consolidation_triggered=consolidation_triggered, key_topics=key_topics,
        )

    @staticmethod
    def _duration_minutes(session: SessionState) -> int:
        """Whole minutes since the session started."""
        return int((datetime.now(timezone.utc) - session.started_at).total_seconds() / 60)

    async def add_message(self, user_id: UUID, session_id: UUID, role: str, content: str,
                          emotion_detected: str | None, importance_override: Decimal | None,
                          metadata: dict[str, Any]) -> AddMessageResult:
        """Add a message to the current session.

        ``role`` and ``emotion_detected`` win over the metadata, whose reserved keys are dropped.
        Raises ``SessionOwnershipError``, with nothing stored, when it is another user's session.
        Raises ``MemoryPersistenceError``, with nothing cached, when the durable store fails.
        ``working_memory_updated`` is False when the user was erased before the message could be written.
        """
        self._require_session_owner(user_id, session_id)
        start_time = time.perf_counter()
        importance = importance_override if importance_override is not None else self._calculate_importance(content, role)
        record = MemoryRecord(
            user_id=user_id, session_id=session_id, tier="tier_3_session",
            content=content, content_type="message", importance_score=importance,
            retention_category="medium_term",
            metadata={**_strip_reserved(metadata), "role": role, "emotion": emotion_detected},
        )
        # Safety override: crisis content is always permanent
        self._apply_crisis_retention(record, "crisis_safety_override_message")
        async with self._writing(user_id) as current:
            if not current:
                return AddMessageResult(message_id=record.record_id, stored_to_tier=record.tier,
                                        working_memory_updated=False)
            # Persist to postgres first
            if self._postgres_repo:
                with _durable_write(record.tier):
                    await self._postgres_repo.store_memory_record(record)
            tier_list = self._tier_3_session.setdefault(user_id, [])
            tier_list.append(record)
            self._enforce_tier_limit(tier_list)
            self._update_working_memory(user_id, record)
            session = self._active_sessions.get(session_id)
            if session:
                session.messages.append(record)
            # Write-through to Redis for T2 working memory and T3 session memory
            if self._redis:
                try:
                    from ..infrastructure.redis_cache import CachedWorkingMemory, CachedSessionState
                    # T2: cache the working memory items of this session to Redis
                    working_items = await self._working_items(user_id, session_id)
                    if working_items is not None:
                        wm = CachedWorkingMemory(
                            user_id=user_id, session_id=session_id,
                            items=working_items, total_tokens=len(working_items) * 50,
                        )
                        await self._redis.set_working_memory(wm)
                    # T3: update session state in Redis
                    if session:
                        session_state = CachedSessionState(
                            session_id=session_id, user_id=user_id,
                            session_number=session.session_number,
                            message_count=len(session.messages),
                            started_at=session.started_at,
                        )
                        await self._redis.set_session_state(session_state)
                except Exception:
                    logger.debug("redis_cache_write_failed", record_id=str(record.record_id))
        storage_time_ms = int((time.perf_counter() - start_time) * 1000)
        return AddMessageResult(
            message_id=record.record_id, stored_to_tier="tier_3_session",
            working_memory_updated=True, storage_time_ms=storage_time_ms,
        )

    async def _working_items(self, user_id: UUID, session_id: UUID) -> list[dict[str, Any]] | None:
        """The newest turns of the session for Redis: those stored there, also by another worker or before a
        restart, and those of this process. None when Redis does not answer in time or with an error: nothing is
        then written.

        A stored list that does not decrypt is replaced, as a message has always done. A stored turn without a date
        is dropped: it is from before WS-16.F3, when a list had the turns of the user's other sessions too.
        """
        stored = None
        try:
            async with asyncio.timeout(_WORKING_READ_SECONDS):
                stored = await self._redis.get_working_memory(user_id, session_id)
                # The cache returns None for a failed read too: only Redis can say that nothing is stored
                if stored is None and await self._redis._client.exists(
                        self._redis._key("working", str(user_id), str(session_id))):
                    logger.warning("working_memory_not_updated", error_type="ReadFailed")
                    return None
        except PHIDecryptError as exc:
            logger.warning("working_memory_not_read", error_type=type(exc).__name__)
        except Exception as exc:
            logger.warning("working_memory_not_updated", error_type=type(exc).__name__)
            return None
        items = {item["record_id"]: item for item in (stored.items if stored else []) if "created_at" in item}
        for r in self._session_turns(self._tier_2_working, user_id, session_id):
            items[str(r.record_id)] = {
                "record_id": str(r.record_id), "content": r.content, "role": r.metadata.get("role", "user"),
                "importance": float(r.importance_score), "created_at": r.created_at.isoformat()}
        # Every date is in UTC, so its text sorts like the date
        return sorted(items.values(), key=lambda item: item["created_at"])[-_WORKING_TURNS:]

    async def consolidate(self, user_id: UUID, session_id: UUID, extract_facts: bool,
                          generate_summary: bool, update_knowledge_graph: bool,
                          apply_decay: bool) -> ConsolidationResult:
        """Trigger memory consolidation pipeline.

        It works on the records of the session in the durable store and in the process.
        Raises ``SessionOwnershipError``, with nothing changed, when it is another user's session.
        Raises ``MemoryPersistenceError`` when the records cannot be read or a durable write fails; the
        summary and the facts are cached only once all of them are stored. The writes are separate
        transactions: repeating the call decays the memories again and replaces the summary, but stores again the facts that were
        already written. Does nothing when the user was erased before it could begin.
        """
        self._require_session_owner(user_id, session_id)
        self._stats["consolidations"] += 1
        async with self._writing(user_id) as current:
            if not current or not self._consolidation_pipeline:
                return ConsolidationResult(consolidation_time_ms=0)
            return await self._consolidate(user_id, session_id, extract_facts, generate_summary,
                                           update_knowledge_graph, apply_decay)

    async def _consolidate(self, user_id: UUID, session_id: UUID, extract_facts: bool,
                           generate_summary: bool, update_knowledge_graph: bool,
                           apply_decay: bool, *, automatic: bool = False) -> ConsolidationResult:
        """The consolidation itself; the caller holds the user's gate.

        ``automatic`` is for a consolidation that nobody asked for. It does nothing for a session that is too short
        for a summary: without one, every new session would find it again and store its facts again. And it raises
        when a step of the pipeline failed, after it has stored what the steps before that one gave.
        """
        start_time = time.perf_counter()
        session_records = await self._session_records(user_id, session_id)
        if automatic and not await self._consolidation_pipeline.has_enough_for_a_summary(session_records):
            return ConsolidationResult(consolidation_time_ms=0)
        # The pipeline does not decay: it does not know the safety mark, and it counts what nobody archives
        result = await self._consolidation_pipeline.consolidate(
            user_id=user_id, session_id=session_id, records=session_records,
            extract_facts=extract_facts, generate_summary=generate_summary,
            update_knowledge_graph=update_knowledge_graph, apply_decay=False,
        )
        # The decay comes first: when it fails, nothing is stored yet that a repeat would store again
        if apply_decay:
            decayed, archived = await self._apply_decay_model(user_id)
            result.memories_decayed = decayed
            result.memories_archived = archived
        summary_record = None
        if result.summary_generated:
            summary_record = MemoryRecord(
                user_id=user_id, session_id=session_id, tier="tier_4_episodic",
                content=result.summary_generated, content_type="session_summary",
                retention_category=_SUMMARY_RETENTION, importance_score=_SUMMARY_IMPORTANCE,
            )
            # A summary quotes the user too, after the labels the pipeline chose: a label is not a disclosure
            known = (tuple(result.crisis_categories), result.crisis_source or "lexicon") if result.crisis else None
            marked = self._apply_crisis_retention(summary_record, "crisis_safety_override_summary", known=known,
                                                  text=_SUMMARY_LABELS.sub("", summary_record.content, count=1))
            if marked and known is None:
                # Only a quoted piece of a message reads as crisis. The table has no column for the mark, so the text
                # says it, and quotes nobody
                labels = _SUMMARY_LABELS.match(summary_record.content)
                summary_record.content = " ".join(filter(None, (
                    crisis_sentence(summary_record.metadata["crisis_categories"], None), labels and labels.group())))
                result.summary_generated = summary_record.content
            # Persist summary to postgres
            if self._postgres_repo:
                session_state = self._active_sessions.get(session_id)
                started_at, ended_at = session_records[0].created_at, session_records[-1].created_at
                with _durable_write(summary_record.tier):
                    await self._postgres_repo.store_session_summary({
                        "session_id": session_id,
                        "user_id": user_id,
                        "session_number": session_state.session_number if session_state else 1,
                        "summary_text": result.summary_generated,
                        "message_count": len(session_state.messages if session_state else session_records),
                        "duration_minutes": (self._duration_minutes(session_state) if session_state
                                             else int((ended_at - started_at).total_seconds() / 60)),
                        "session_date": ended_at,
                    })
        fact_records = []
        for fact in result.extracted_facts:
            fact_record = MemoryRecord(
                user_id=user_id, tier="tier_5_semantic", content=fact["content"],
                content_type="fact", retention_category=fact.get("retention", "long_term"),
                importance_score=Decimal(str(fact.get("importance", 0.7))), metadata=fact.get("metadata", {}),
            )
            # A fact quotes the message it comes from, so it can be crisis content too. The piece alone may not
            # show it, so the finding of the message counts
            is_crisis = self._apply_crisis_retention(
                fact_record, "crisis_safety_override_fact", source_session_id=session_id, known=fact.get("crisis"))
            if is_crisis:
                # The crisis history of the context gives the date of the latest mark
                fact_record.created_at = fact.get("said_at") or fact_record.created_at
                fact_record.metadata.update(category=fact.get("fact_type", "general"),
                                            source_session_id=str(session_id))
            # Persist fact to postgres; store_user_fact cannot mark a row safety-critical
            if self._postgres_repo and is_crisis:
                with _durable_write(fact_record.tier):
                    await self._postgres_repo.store_memory_record(fact_record)
            elif self._postgres_repo:
                with _durable_write(fact_record.tier):
                    await self._postgres_repo.store_user_fact({
                        "fact_id": fact_record.record_id,
                        "user_id": user_id,
                        "category": fact.get("fact_type", "general"),
                        "content": fact_record.content,
                        "importance": fact_record.importance_score,
                        "retention": fact_record.retention_category,
                        "source_session_id": session_id,
                        "metadata": fact_record.metadata,
                    })
            fact_records.append(fact_record)
        if summary_record:
            self._tier_4_episodic.setdefault(user_id, []).append(summary_record)
        if fact_records:
            self._tier_5_semantic.setdefault(user_id, []).extend(fact_records)
        if automatic and result.phase is ConsolidationPhase.FAILED:
            raise _ConsolidationIncompleteError
        consolidation_time_ms = int((time.perf_counter() - start_time) * 1000)
        logger.info("consolidation_completed", user_id=str(user_id), session_id=str(session_id),
                    facts=result.facts_extracted, time_ms=consolidation_time_ms)
        return ConsolidationResult(
            consolidation_id=result.consolidation_id, summary_generated=result.summary_generated,
            facts_extracted=result.facts_extracted, knowledge_nodes_updated=result.knowledge_nodes_updated,
            memories_decayed=result.memories_decayed, memories_archived=result.memories_archived,
            consolidation_time_ms=consolidation_time_ms,
        )

    async def _session_records(self, user_id: UUID, session_id: UUID) -> list[MemoryRecord]:
        """The user's records of the session, oldest first: the stored ones, archived or not, and the cached ones."""
        records: dict[UUID, MemoryRecord] = {}
        if self._postgres_repo:
            with _durable_read("consolidation_records"):
                rows = await self._postgres_repo.get_session_records(session_id, limit=_SESSION_RECORDS)
                records = {row["id"]: self._row_to_memory_record(row) for row in rows
                           if row["user_id"] == user_id and row["tier"] == "tier_3_session"}
        records.update((r.record_id, r) for r in self._session_turns(self._tier_3_session, user_id, session_id))
        return sorted(records.values(), key=lambda r: r.created_at)

    async def get_user_profile(self, user_id: UUID, include_knowledge_graph: bool,
                               include_session_history: bool, session_limit: int) -> UserProfileResult:
        """Get user profile from memory.

        Raises ``MemoryPersistenceError`` when the durable store cannot be read.
        """
        profile = self._user_profiles.get(user_id, {})
        total_sessions = self._user_session_counts.get(user_id, 0)
        first_date = None
        last_date = None
        recent_sessions = []
        knowledge_graph = None

        if self._postgres_repo:
            with _durable_read("user_profile"):
                summaries = await self._postgres_repo.get_user_summaries(user_id, limit=session_limit)
                if summaries:
                    total_sessions = max(total_sessions, len(summaries))
                    dates = [s["session_date"] for s in summaries if s.get("session_date")]
                    first_date = min(dates) if dates else None
                    last_date = max(dates) if dates else None
                if len(summaries) >= session_limit:  # there can be more than were read
                    count, first_date = await self._postgres_repo.get_summary_totals(user_id)
                    total_sessions = max(total_sessions, count)
                if include_session_history:
                    for s in summaries:
                        recent_sessions.append({
                            "session_id": str(s.get("session_id", "")),
                            "date": s["session_date"].isoformat() if s.get("session_date") else None,
                            "summary": s.get("summary_text", "")[:200],
                        })
                if include_knowledge_graph:
                    facts = await self._postgres_repo.get_user_facts(user_id)
                    knowledge_graph = {"nodes": len(facts), "facts": [_fact_text(f) for f in facts]}
        else:
            # Fallback to in-memory
            sessions = self._tier_4_episodic.get(user_id, [])
            first_date = min((s.created_at for s in sessions), default=None) if sessions else None
            last_date = max((s.created_at for s in sessions), default=None) if sessions else None
            if include_session_history:
                for record in sorted(sessions, key=lambda r: r.created_at, reverse=True)[:session_limit]:
                    recent_sessions.append({"session_id": str(record.session_id), "date": record.created_at.isoformat(),
                                            "summary": record.content[:200] if record.content else None})
            if include_knowledge_graph:
                semantic_records = self._tier_5_semantic.get(user_id, [])
                knowledge_graph = {"nodes": len(semantic_records), "facts": [r.content for r in semantic_records[:20]]}

        return UserProfileResult(
            total_sessions=total_sessions, first_session_date=first_date, last_session_date=last_date,
            profile_facts=profile.get("facts", {}), knowledge_graph=knowledge_graph,
            recent_sessions=recent_sessions, therapeutic_context=profile.get("therapeutic", {}),
        )

    async def delete_user_data(self, user_id: UUID) -> None:
        """Delete all user data (GDPR right-to-erasure, REV-17), as the DELETE route asks for it.

        Every store is attempted, as the target user: row level security would hide the rows from anybody
        else, an admin included. Raises ``ErasureIncomplete`` when one of them fails. The process has
        forgotten the user by then in either case.

        It waits for the user's writes in flight and holds off new ones until the last store is done, so that
        none of them fills a store or a cache again behind the erasure. It leaves no mark on the user, who may
        keep the account and write again.
        """
        async with self._erasing(user_id):
            erasure = self._store_erasure()
            if erasure.store_names:
                with acting_as_user(user_id):
                    await erasure.erase(
                        str(user_id),
                        audit_emit=lambda report: logger.info("gdpr_erasure_complete", **report.to_dict()),
                    )
        logger.info("user_data_deleted", user_id=str(user_id))

    def build_erasure(self) -> UserDataErasure:
        """The erasure of this service's stores for the ``user.deleted`` consumer, which acts as the user.

        The consumer runs it store by store, so each store holds off the user's writes by itself. A write
        that waited for one is dropped; one sent between two stores is kept like any other new data.
        """
        return self._store_erasure(guard=self._erasing)

    def _store_erasure(self, **options: Any) -> UserDataErasure:
        return build_user_data_erasure(postgres_repo=self._postgres_repo, weaviate_repo=self._weaviate_repo,
                                       redis_cache=self._redis, not_started=self._stores_not_started, **options)

    async def purge_user_state(self, user_id: UUID) -> None:
        """Forget what the process holds of the user, once their writes in flight are done. Can be repeated."""
        async with self._erasing(user_id):
            pass

    def _forget_user(self, user_id: UUID) -> None:
        """Drop the user from every tier, session, profile and count of this process."""
        for held in (self._tier_1_input, self._tier_2_working, self._tier_3_session, self._tier_4_episodic,
                     self._tier_5_semantic, self._user_profiles, self._user_session_counts):
            held.pop(user_id, None)
        for pairs in (self._contexts_begun, self._looked_at):
            for pair in [pair for pair in pairs if pair[0] == user_id]:
                del pairs[pair]
        for session_id, session in list(self._active_sessions.items()):
            if session.user_id == user_id:
                del self._active_sessions[session_id]

    async def get_status(self) -> dict[str, Any]:
        """Get service status and statistics."""
        return {
            "status": "operational" if self._initialized else "initializing",
            "initialized": self._initialized,
            "statistics": self._stats,
            "active_sessions": len(self._active_sessions),
            "users_tracked": len(self._user_session_counts),
            "tier_counts": {
                "tier_2_working": sum(len(v) for v in self._tier_2_working.values()),
                "tier_3_session": sum(len(v) for v in self._tier_3_session.values()),
                "tier_4_episodic": sum(len(v) for v in self._tier_4_episodic.values()),
                "tier_5_semantic": sum(len(v) for v in self._tier_5_semantic.values()),
            },
        }

    @property
    def stats(self) -> dict[str, int]:
        """Get service statistics counters."""
        return self._stats

    def _store_to_tier(self, record: MemoryRecord, tier: str) -> None:
        """Store record to appropriate tier."""
        tier_map = {"tier_1_input": self._tier_1_input, "tier_2_working": self._tier_2_working,
                    "tier_3_session": self._tier_3_session, "tier_4_episodic": self._tier_4_episodic,
                    "tier_5_semantic": self._tier_5_semantic}
        storage = tier_map.get(tier)
        if storage is not None:
            if tier == "tier_1_input":
                storage[record.user_id] = record
            else:
                records_list = storage.setdefault(record.user_id, [])
                records_list.append(record)
                self._enforce_tier_limit(records_list)

    def _get_tier_records(self, user_id: UUID, tier: str) -> list[MemoryRecord]:
        """Get records from a tier for user."""
        if tier == "tier_1_input":
            record = self._tier_1_input.get(user_id)
            return [record] if record is not None else []
        tier_map = {"tier_2_working": self._tier_2_working, "tier_3_session": self._tier_3_session,
                    "tier_4_episodic": self._tier_4_episodic, "tier_5_semantic": self._tier_5_semantic}
        return tier_map.get(tier, {}).get(user_id, [])

    @staticmethod
    def _row_to_memory_record(row: dict[str, Any]) -> MemoryRecord:
        """Convert a ``memory_records`` row of the repository back to a MemoryRecord.

        A missing column raises: a default could make a safety-critical record look ordinary.
        """
        valence = row["emotional_valence"]
        return MemoryRecord(
            record_id=row["id"],
            user_id=row["user_id"],
            session_id=row["session_id"],
            tier=row["tier"],
            content=row["content"],
            content_type=row["content_type"],
            retention_category=row["retention_category"],
            importance_score=Decimal(str(row["importance_score"])),
            emotional_valence=None if valence is None else Decimal(str(valence)),
            metadata=row["record_metadata"],
            created_at=row["created_at"],
            accessed_at=row["accessed_at"],
            retention_strength=Decimal(str(row["retention_strength"])),
            is_safety_critical=row["is_safety_critical"],
        )

    @staticmethod
    def _summary_to_memory_record(row: dict[str, Any]) -> MemoryRecord:
        """Convert a ``session_summaries`` row of the repository to the tier 4 record it stands for.

        The table has no column for the crisis mark: the first words of the summary are the mark. Only the
        pipeline writes them there, because every quote of the user comes after its labels.
        """
        is_crisis = row["summary_text"].startswith(CRISIS_SUMMARY_START)
        return MemoryRecord(
            record_id=row["id"], user_id=row["user_id"], session_id=row["session_id"],
            tier="tier_4_episodic", content=row["summary_text"], content_type="session_summary",
            retention_category="permanent" if is_crisis else _SUMMARY_RETENTION,
            importance_score=Decimal("1.0") if is_crisis else _SUMMARY_IMPORTANCE, is_safety_critical=is_crisis,
            created_at=row["session_date"], accessed_at=row["session_date"],
            retention_strength=Decimal(str(row["retention_strength"])),
        )

    def _within_time_range(self, record: MemoryRecord, hours: int) -> bool:
        """Check if record is within time range."""
        cutoff = self._time_range_start(hours)
        return cutoff is None or record.created_at >= cutoff

    @staticmethod
    def _time_range_start(hours: int) -> datetime | None:
        """The start of the last ``hours``; None when no date is that old, so nothing is too old."""
        try:
            return datetime.now(timezone.utc) - timedelta(hours=hours)
        except OverflowError:
            return None

    @staticmethod
    def _each_once(records: list[MemoryRecord]) -> list[MemoryRecord]:
        """The records without the copies: one can be in two tiers. The deeper tier has the full copy, as Redis
        keeps no safety flag."""
        return list({r.record_id: r for r in sorted(records, key=lambda r: r.tier)}.values())

    @staticmethod
    def _semantic_filter(records: list[MemoryRecord], query: str) -> list[MemoryRecord]:
        """The caller's records that match the query, each once: the best match first, then the newest.

        They are ranked with BM25; only when that finds nothing does a substring match decide.
        """
        by_id = {r.record_id: r for r in MemoryService._each_once(records)}
        scores: dict[UUID, float] = {}
        try:
            scores = dict(rank_bm25([(r.record_id, r.content) for r in by_id.values()], query, limit=len(by_id)))
        except Exception as e:
            logger.warning("hybrid_search_failed_using_fallback", error_type=type(e).__name__)
        if not scores:
            scores = {r.record_id: 0.0 for r in by_id.values() if query.lower() in r.content.lower()}
        return sorted((by_id[record_id] for record_id in scores),
                      key=lambda r: (scores[r.record_id], r.created_at), reverse=True)

    async def _get_previous_session_summary(self, user_id: UUID) -> str | None:
        """Get summary from previous session: from the durable store alone when there is one."""
        if self._postgres_repo:
            with _durable_read("previous_summary"):
                summaries = await self._postgres_repo.get_user_summaries(user_id, limit=1)
                return summaries[0]["summary_text"] if summaries else None
        episodic = self._tier_4_episodic.get(user_id, [])
        summaries = [r for r in episodic if r.content_type == "session_summary"]
        if summaries:
            return sorted(summaries, key=lambda r: r.created_at, reverse=True)[0].content
        return None

    def _load_user_profile(self, user_id: UUID) -> None:
        """Load or initialize user profile."""
        if user_id not in self._user_profiles:
            self._user_profiles[user_id] = {"facts": {}, "therapeutic": {}, "preferences": {}}

    def _calculate_importance(self, content: str, role: str) -> Decimal:
        """Calculate importance score for content."""
        base_score = Decimal("0.5")
        if role == "user":
            base_score += Decimal("0.1")
        important_keywords = ["crisis", "emergency", "help", "suicide", "harm", "danger", "medication", "therapy"]
        if any(kw in content.lower() for kw in important_keywords):
            base_score += Decimal("0.3")
        return min(base_score, Decimal("1.0"))

    def _update_working_memory(self, user_id: UUID, record: MemoryRecord) -> None:
        """Update working memory with new record."""
        working = self._tier_2_working.setdefault(user_id, [])
        working.append(record)
        while len(working) > _WORKING_TURNS:
            working.pop(0)

    def _enforce_tier_limit(self, records: list[MemoryRecord]) -> None:
        """Evict the oldest ordinary records above max_tier_records_per_user.

        Safety-critical and permanent records are never evicted and do not count towards the limit.
        """
        max_records = self._settings.max_tier_records_per_user
        if len(records) <= max_records:
            return
        records.sort(key=lambda r: r.created_at)
        ordinary = [r for r in records if not (r.is_safety_critical or r.retention_category == "permanent")]
        evicted = {id(r) for r in ordinary[:max(0, len(ordinary) - max_records)]}
        records[:] = [r for r in records if id(r) not in evicted]

    def _build_basic_context(self, user_id: UUID, session_id: UUID | None,
                             current_message: str | None, token_budget: int) -> str:
        """Build basic context without assembler."""
        parts = []
        working = self._session_turns(self._tier_2_working, user_id, session_id)
        for record in working[-10:]:
            parts.append(f"{speaker(record)}: {one_line(record.content)}")
        if current_message:
            parts.append(f"user: {one_line(current_message)}")
        return "\n".join(parts)

    async def _apply_decay_model(self, user_id: UUID) -> tuple[int, int]:
        """Apply Ebbinghaus decay model to memories; how many were decayed, and how many archived.

        Uses exponential decay: R(t) = stability * e^(-lambda * t), between 0 and 1, where t is the days
        since the last access and stability is derived from access_count. The previous strength is not part
        of it, so a repeat changes nothing. Safety-critical memories and the ``NEVER_DECAY_CATEGORIES`` are
        exempt. With a durable store both counts are its rows. Only there are memories archived, and only
        with ``enable_decay_archival``.
        """
        decayed = 0
        archived = 0
        # Apply exponential batch decay in postgres
        if self._postgres_repo:
            with _durable_write("decay"):
                decayed = await self._postgres_repo.apply_batch_decay(
                    user_id, decay_factor=_FALLBACK_DECAY_RATE, exclude_permanent=True,
                )
                if self._settings.enable_decay_archival:
                    archived = await self._postgres_repo.archive_below_threshold(
                        user_id, DecaySettings().archive_threshold)
        # Also apply to in-memory cache
        rates = category_decay_rates()
        for tier_storage in [self._tier_3_session, self._tier_4_episodic]:
            records = tier_storage.get(user_id, [])
            for record in records:
                if record.is_safety_critical or record.retention_category in NEVER_DECAY_CATEGORIES:
                    continue
                last_access = record.accessed_at or record.created_at
                elapsed_days = (datetime.now(timezone.utc) - last_access).total_seconds() / 86400
                decay_rate = rates.get(record.retention_category, _FALLBACK_DECAY_RATE)
                # Stability based on access count (each access boosts 1.5x, max 3.0)
                access_count = getattr(record, 'access_count', 0)
                stability = min(3.0, 1.0 * (1.5 ** access_count))
                record.retention_strength = min(
                    Decimal("1.0"),
                    Decimal(str(stability)) * Decimal(str(math.exp(-float(decay_rate) * elapsed_days))),
                )
                if not self._postgres_repo:
                    decayed += 1
        return decayed, archived
