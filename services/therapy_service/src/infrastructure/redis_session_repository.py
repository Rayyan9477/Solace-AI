"""
Solace-AI Therapy Service - Redis Session Repository (REV-16 groundwork).

A Redis-backed implementation of the therapy ``SessionRepository`` port
(``domain/session_manager.py``): live session state (phase, agenda, safety
flags, engagement, nested technique/homework DTOs) serialized to JSON, keyed by
session id with a TTL, so it CAN survive a process restart and be shared across
workers.

✅ WIRED (REV-16 / Stage 2 B1, 2026-07-30). ``TherapyOrchestrator`` now write-throughs
session state to this store on every mutation and reads-through on a cache miss
(``domain/service.py`` ``_persist_session`` / ``_load_session``). Concurrency safety:
  1. optimistic concurrency via a ``version`` field + ``try_save_session`` (version
     check under Redis ``WATCH`` → ``MULTI/EXEC``), and ``save_session_cas_merge``
     which, on a conflict, reloads the committed state, MERGES the load-bearing
     safety fields (:func:`merge_safety_fields` — union ``safety_flags``, monotonic
     ``current_risk``, the newest crisis watch) and retries (a key that is gone is re-created, MVP-192) — so a
     concurrent write can never clobber a ``safety_flags``/``current_risk`` escalation
     (the clinically load-bearing race);
     a removal (:meth:`RedisSessionRepository.remove_session`) leaves a marker that every write
     watches: a write is seen by the removal or refused with ``SessionRemoved``, on any worker.
     An erasure (:meth:`RedisSessionRepository.delete_user_data`) does the same with a marker for
     the user (``SessionErased``, MVP-198), which also covers what it finds no trace of in Redis;
  2. ``SessionManager`` intentionally stays synchronous (its in-process dict is the
     per-request working copy → aliasing preserved); durability is driven from the
     already-async orchestrator, which no-ops when no store is injected;
  3. ``session_number`` (MVP-318) comes from the records in Postgres and, for the live sessions
     that have none yet, from ``get_session_count``. No write leaves that counter below the number of its
     session, also when Redis had lost it. It lives as long as the sessions do: a
     session that is never ended nor used again loses its number with it. Two workers that start a
     session of one user at the same moment can give both the same number. It is shown, and is no key;
  4. encryption at rest (MVP-320): with the IF-13 codec the stored value is the envelope
     ``{"user_id", "version", "enc"}``. The session itself is in ``enc``, bound to its user. A
     strict environment has no store without the codec. A stored session that cannot be decrypted
     raises ``PHIDecryptError`` and is never overwritten: nobody knows the risk that it holds. One that
     decrypts but has a value that this release does not understand is a ``ValueError``;
  5. only the newest ``max_messages`` messages are kept, so the blob does not grow with every turn;
  6. every write also sets ``session_version:{id}`` to ``"<version>:<stamp of the write>"``, in the same
     transaction. A worker whose copy has that version AND that stamp has no need of the blob
     (:meth:`RedisSessionRepository.is_current`). The version alone would not do: a key that Redis has
     lost starts its versions again, and the copy of an equal version can hold another risk;
  7. a risk belongs to the person (WS-15.F5): ``user_risk:{user_id}`` has the highest risk, the flags and the newest
     windows of all their sessions, whichever took it and however that one went (:meth:`RedisSessionRepository.share_risk`).
     Encrypted like a session, it lives as long as one after its last change, and goes with an erasure.
Tracked under REV-16 / C.1. Unit-verified with fakeredis (``test_redis_session_repository.py``,
``test_session_durability_wiring.py``); real-Redis multi-worker verification is B.3.

Architecture Layer: Infrastructure
Principles: Repository Pattern, Dependency Inversion
"""
from __future__ import annotations

import json
import weakref
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from types import NoneType
from typing import Any
from uuid import UUID, uuid4

import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from solace_clinical import CATEGORIES
from solace_infrastructure.runtime import is_strict_environment
from solace_security.phi_codec import PHICodec, PHIDecryptError

from ..domain.entities import TherapySessionEntity
from ..domain.models import SessionState
from ..domain.service import (
    CRISIS_WINDOWS,
    known_risk,
    open_windows,
    risk_runs,
    watch_has_time,
    window_end,
)
from ..domain.session_manager import SessionErased, SessionRemoved, SessionRepository, erasure_lock_end
from ..schemas import (
    HomeworkDTO,
    RiskLevel,
    SessionPhase,
    TechniqueDTO,
)

logger = structlog.get_logger(__name__)

# What the ciphertext of a session is bound to, next to its user.
BLOB_FIELD = "therapy_session_blob"
# The same for the risk of a person.
RISK_FIELD = "therapy_user_risk"
# How long the marker of a removed session stays: longer than an access token and any running turn.
REMOVED_MARKER_TTL_SECONDS = 7200
# How long the marker of an erased user stays. It refuses the user only for ERASURE_LOCK_SECONDS; after that it still tells
# which sessions are older than the erasure, because a worker can hold a copy that it has not used since.
ERASURE_MARKER_TTL_SECONDS = 30 * 86400
# The value of a marker without clinical data: the session was erased, so nothing may raise its record.
_ERASED = ""
# So often does a transaction start again after another worker changed one of its keys.
_MAX_WATCH_RETRIES = 5
# Of so many sessions does a store remember which write the copy of this process is.
MAX_KNOWN_WRITES = 4096
# So many chats, the newest ones, does the risk of a person name.
MAX_RISK_CHATS = 50


def marker_key(kind: str, entity_id: UUID) -> str:
    """The key of a marker (``removal`` of a session, ``erasure`` of a user): outside the prefix of the store, and
    without the id in it."""
    return f"solace:{kind}-marker:therapy:{sha256(str(entity_id).encode()).hexdigest()}"


class RedisSessionRepositorySettings(BaseSettings):
    """Session store tuning. The connection comes from the runtime's ``REDIS_URL`` client."""
    # Longer than the pauses of a weekly user: the first message after one ends the session properly (WS-15.F3).
    session_ttl: int = Field(default=14 * 86400)
    key_prefix: str = Field(default="solace:therapy:")
    # The rules of the phases count up to 11 turns of the user (``SessionManager.validate_transition``), and every
    # turn stores two messages: the turn and the reply.
    max_messages: int = Field(default=50, ge=22)
    model_config = SettingsConfigDict(
        env_prefix="THERAPY_SESSION_STORE_", env_file=".env", extra="ignore"
    )


class SessionPersistConflict(RuntimeError):
    """A CAS write-through could not converge within its retry budget (REV-16)."""

    def __init__(self, session_id: UUID) -> None:
        self.session_id = session_id
        super().__init__(f"session persist did not converge (CAS contention): {session_id}")


def _session_to_dict(session: SessionState, max_messages: int) -> dict[str, Any]:
    """Serialize a ``SessionState``, with its newest ``max_messages`` messages, to a JSON-safe dict.

    Nested pydantic DTOs are dumped in JSON mode (UUID/datetime -> str);
    UUID/datetime/Enum scalars on the dataclass are converted explicitly so
    nothing is lost to a stringly-typed default serializer.
    """
    return {
        "session_id": str(session.session_id),
        "user_id": str(session.user_id),
        "treatment_plan_id": str(session.treatment_plan_id),
        "session_number": session.session_number,
        "current_phase": session.current_phase.value,
        "started_at": session.started_at.isoformat(),
        "mood_rating": session.mood_rating,
        "agenda_items": session.agenda_items,
        "topics_covered": session.topics_covered,
        "skills_practiced": session.skills_practiced,
        "insights_gained": session.insights_gained,
        "techniques_used": [t.model_dump(mode="json") for t in session.techniques_used],
        "homework_assigned": [h.model_dump(mode="json") for h in session.homework_assigned],
        "messages": session.messages[-max_messages:],
        "phase_history": session.phase_history,
        "current_risk": session.current_risk.value,
        "safety_flags": session.safety_flags,
        "crisis_watch_turns_left": session.crisis_watch_turns_left,
        "crisis_watch_until": session.crisis_watch_until.isoformat() if session.crisis_watch_until else None,
        "checkin_turns_left": session.checkin_turns_left,
        "checkin_until": session.checkin_until.isoformat() if session.checkin_until else None,
        "risk_seen_here": session.risk_seen_here,
        "chat_session_id": str(session.chat_session_id) if session.chat_session_id else None,
        "risk_chats": {str(chat): at.isoformat() for chat, at in session.risk_chats.items()},
        "engagement_score": session.engagement_score,
        "session_rating": session.session_rating,
        "version": session.version,
        "updated_at": session.updated_at.isoformat(),
    }


def _time_of(text: str) -> datetime:
    """A stored time. ``ValueError`` without its zone: it cannot be compared with the clock, and nobody can say which one
    was meant."""
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        raise ValueError("a stored time has no zone")
    return moment


def _windows_of(data: dict[str, Any]) -> dict[str, Any]:
    """The crisis watch and the time of the check-in in a stored value, and whether its risk was seen in that session. One
    of an older version has neither time, and does not say where: then it was there, which keeps the strict side."""
    fields: dict[str, Any] = {"risk_seen_here": data.get("risk_seen_here", True)}
    for name in CRISIS_WINDOWS:
        until = data.get(f"{name}_until")
        fields[f"{name}_turns_left"] = data.get(f"{name}_turns_left", 0)
        fields[f"{name}_until"] = _time_of(until) if until else None
    return fields


def _risk_chats_of(data: dict[str, Any]) -> dict[UUID, datetime]:
    """In which chats the risk of a stored value was seen, and when. One of an older version names none."""
    return {UUID(chat): _time_of(at) for chat, at in data.get("risk_chats", {}).items()}


# What the code needs of the fields that are taken over as they are. A field that is missing has its default.
_KINDS: tuple[tuple[Any, tuple[str, ...]], ...] = (
    (int, ("session_number", "crisis_watch_turns_left", "checkin_turns_left", "version")),
    ((int, float), ("engagement_score",)),
    ((int, NoneType), ("mood_rating",)),
    ((int, float, NoneType), ("session_rating",)),
)
# The same for the lists: what each entry has to be.
_ENTRIES: tuple[tuple[type, tuple[str, ...]], ...] = (
    (str, ("agenda_items", "topics_covered", "skills_practiced", "insights_gained", "safety_flags")),
    (dict, ("messages", "phase_history")),
)


def _list_of(data: dict[str, Any], name: str, kind: type) -> list[Any]:
    """A list of a stored value; ``TypeError`` when it is none, or has an entry of another ``kind``."""
    entries = data.get(name, [])
    if not isinstance(entries, list) or not all(isinstance(entry, kind) for entry in entries):
        raise TypeError(name)
    return entries


def _flags_of(data: dict[str, Any]) -> list[str]:
    """The flags of a stored value; ``TypeError`` when they are no list of codes."""
    return _list_of(data, "safety_flags", str)


def _dict_to_session(data: dict[str, Any]) -> SessionState:
    """Reconstruct a ``SessionState`` from its serialized form. ``ValueError``, and nothing else, when this release cannot
    read it: another one has written it (WS-15.F7)."""
    try:
        return _to_session(data)
    except (AttributeError, KeyError, TypeError) as e:
        kind = type(e).__name__
    raise ValueError(f"the stored therapy session cannot be understood: {kind}")  # not chained: it can quote the session


def _to_session(data: dict[str, Any]) -> SessionState:
    for kind, names in _KINDS:
        for name in names:
            if name in data and not isinstance(data[name], kind):
                raise TypeError(name)
    lists = {name: _list_of(data, name, kind) for kind, names in _ENTRIES for name in names}
    # Every turn counts the messages and their length, and how long the session has worked since its user went on.
    if not all(isinstance(message[part], str) for message in lists["messages"] for part in ("role", "content")):
        raise TypeError("messages")
    for step in lists["phase_history"]:
        if step.get("trigger") == "user_goes_on":
            _time_of(step["timestamp"])
    return SessionState(
        session_id=UUID(data["session_id"]),
        user_id=UUID(data["user_id"]),
        treatment_plan_id=UUID(data["treatment_plan_id"]),
        session_number=data.get("session_number", 1),
        current_phase=SessionPhase(data["current_phase"]),
        started_at=_time_of(data["started_at"]),
        mood_rating=data.get("mood_rating"),
        **lists,
        techniques_used=[TechniqueDTO(**t) for t in data.get("techniques_used", [])],
        homework_assigned=[HomeworkDTO(**h) for h in data.get("homework_assigned", [])],
        current_risk=known_risk(data.get("current_risk")),
        **_windows_of(data),
        chat_session_id=UUID(data["chat_session_id"]) if data.get("chat_session_id") else None,
        risk_chats=_risk_chats_of(data),
        engagement_score=data.get("engagement_score", 0.0),
        session_rating=data.get("session_rating"),
        version=data.get("version", 0),
        updated_at=(
            _time_of(data["updated_at"])
            if data.get("updated_at")
            else datetime.now(timezone.utc)
        ),
    )


# Ascending severity for the monotonic risk merge (NONE < LOW < ELEVATED < HIGH < CRITICAL).
_RISK_ORDER: dict[str, int] = {
    RiskLevel.NONE.value: 0,
    RiskLevel.LOW.value: 1,
    RiskLevel.ELEVATED.value: 2,
    RiskLevel.HIGH.value: 3,
    RiskLevel.CRITICAL.value: 4,
}


def max_risk(a: RiskLevel, b: RiskLevel) -> RiskLevel:
    """Return the higher of two risk levels — in-session escalation is monotonic,
    so a concurrent write must never silently DOWNGRADE the current risk. A value
    that is not a known level counts as HIGH."""
    return max(known_risk(a), known_risk(b), key=lambda level: _RISK_ORDER[level.value])


def _watch_end_of(data: dict[str, Any]) -> datetime | None:
    """The end of the crisis watch in a stored value, for the marker of a removed session. One that nobody can read runs
    from now on: that is strict, and it ends, because the marker keeps the new time."""
    until = data.get("crisis_watch_until")
    try:
        return _time_of(until) if until else None
    except (TypeError, ValueError):
        return window_end()


def _strict_risk_of(data: Any) -> tuple[RiskLevel, list[str]]:
    """The level and the category codes of a stored value of which another part cannot be read, so the level is HIGH at
    least. ``data`` is empty when nobody can read any of it."""
    data = data if isinstance(data, dict) else {}
    flags = data.get("safety_flags")
    codes = [flag for flag in flags if isinstance(flag, str) and flag in CATEGORIES] if isinstance(flags, list) else []
    return max_risk(RiskLevel.HIGH, data.get("current_risk")), codes


def merge_risk(target: SessionState, known: SessionState | TherapySessionEntity) -> None:
    """Raise ``target`` to the risk and the flags of ``known``: another copy of the session, or its record, which has
    no crisis watch."""
    for flag in known.safety_flags:
        if flag not in target.safety_flags:
            target.safety_flags.append(flag)
    target.current_risk = max_risk(target.current_risk, known.current_risk)


def merge_safety_fields(target: SessionState, committed: SessionState) -> None:
    """Merge the clinically load-bearing fields of ``committed`` INTO ``target`` so a
    concurrent update can never LOSE a safety escalation (REV-16): ``safety_flags``
    becomes a union and ``current_risk`` is taken as the higher (never downgraded).
    The newest crisis watch of the two stays, and the newest time of the check-in. Both are copies of one session: for
    the risk of another session there is :func:`take_risk`.

    Used on a CAS conflict where ``target`` carries the caller's in-flight change and
    ``committed`` is the state another worker just persisted — after the merge,
    ``target`` reflects BOTH workers' safety signals.
    """
    take_risk(target, committed)
    target.risk_seen_here = target.risk_seen_here or committed.risk_seen_here


def has_all_of(stored: SessionState, copy: SessionState) -> bool:
    """Whether a worker loses nothing with its ``copy`` of a session: ``stored`` has its risk, its flags and its windows, and
    is either a later write of another worker or equal to it."""
    merged = replace(stored, safety_flags=list(stored.safety_flags))
    merge_safety_fields(merged, copy)
    return merged == stored and (
        stored.version > copy.version or replace(copy, version=stored.version, updated_at=stored.updated_at) == stored)


def take_risk(target: SessionState, known: SessionState) -> None:
    """Bring the risk, the flags and the windows of ``known``, another session of the same person, into ``target``, and the
    chats in which the risk was seen."""
    merge_risk(target, known)
    merge_windows(target, known)
    if known.risk_chats:
        chats = {**known.risk_chats, **target.risk_chats}
        for chat, at in known.risk_chats.items():
            chats[chat] = max(chats[chat], at)
        target.risk_chats = dict(sorted(chats.items(), key=lambda seen: seen[1])[-MAX_RISK_CHATS:])


def merge_windows(target: SessionState, known: SessionState, names: Iterable[str] = CRISIS_WINDOWS) -> None:
    """Bring the windows ``names`` of ``known`` into ``target``, without its risk."""
    for name in names:
        _merge_window(target, known, name)


def _merge_window(target: SessionState, committed: SessionState, name: str) -> None:
    """Bring a newer watch of ``committed`` into ``target``. Each watch has its own end; None is older than any.

    Two copies of the same watch: each has counted real turns down from the same number, so the smaller count is the
    better one and still ends no watch early. An old copy cannot bring back a watch that has ended."""
    never = datetime.min.replace(tzinfo=timezone.utc)
    turns_left, until = f"{name}_turns_left", f"{name}_until"
    ours, theirs = getattr(target, until) or never, getattr(committed, until) or never
    if theirs > ours:
        setattr(target, until, theirs)
        setattr(target, turns_left, getattr(committed, turns_left))
    elif theirs == ours:
        setattr(target, turns_left, min(getattr(target, turns_left), getattr(committed, turns_left)))


def _owner(session_id: UUID, user_id: Any) -> str:
    """Tells whose session a marker is for to those who know both ids, and nothing to anybody else."""
    return sha256(f"{session_id}:{user_id}".encode()).hexdigest()


def _version_of(stored: str | None) -> int:
    """The version in a version key; 0 when it is missing or says nothing."""
    version = (stored or "").partition(":")[0]
    return int(version) if version.isdecimal() else 0


def _lock_end(marker: str | None) -> datetime | None:
    """What the marker of an erased user says."""
    return datetime.fromisoformat(marker) if marker else None


def _marker_value(
    risk: Any, flags: Iterable[str], known: str | None = None, owner: str | None = None,
    copies: Iterable[SessionState] = (),
) -> str:
    """The value of the marker ``known``, raised to ``risk`` and ``flags``; only category codes, never the user's words.
    With the latest end of a crisis watch that it or one of the ``copies`` of the session has."""
    marked = json.loads(known) if known else {"risk": RiskLevel.NONE.value, "flags": [], "owner": owner}
    ends = [end for end in (_watch_end_of(marked), *(copy.crisis_watch_until for copy in copies)) if end]
    return json.dumps({
        **marked,
        "owner": marked["owner"] or owner,
        **({"crisis_watch_until": max(ends).isoformat()} if ends else {}),
        "risk": max_risk(marked["risk"], risk).value,
        "flags": marked["flags"] + [f for f in dict.fromkeys(flags) if f in CATEGORIES and f not in marked["flags"]],
    })


class RedisSessionRepository(SessionRepository):
    """Redis-backed durable store for live therapy session state."""

    def __init__(
        self,
        settings: RedisSessionRepositorySettings | None = None,
        *,
        client: Any,
        codec: PHICodec | None = None,
    ) -> None:
        """``client`` is the runtime's ``redis.asyncio.Redis`` (decode_responses=True).

        The store never builds or closes a connection: the runtime owns the client. Without a
        ``codec`` a strict environment has no store (``RuntimeError``). Elsewhere it then holds
        clear text, so that dev boots with the compose defaults.
        """
        if codec is None:
            if is_strict_environment():
                raise RuntimeError("therapy session store requires the PHI codec in strict environments")
            logger.warning("therapy_session_store_without_phi_codec", hint="sessions are stored in clear text")
        self._settings = settings or RedisSessionRepositorySettings()
        self._client: Any = client
        self._codec = codec
        self._initialized = client is not None
        # By session: the copy that has all that the stored one had at its last read or write here, and the version key
        # of that write. The copy itself, because one that is read can be dropped before anybody takes its risk over.
        self._known_writes: OrderedDict[UUID, tuple[weakref.ref[SessionState], str]] = OrderedDict()

    # -- Key helpers --

    def _session_key(self, session_id: UUID) -> str:
        return f"{self._settings.key_prefix}session:{session_id}"

    def _version_key(self, session_id: UUID) -> str:
        return f"{self._settings.key_prefix}session_version:{session_id}"

    def _user_index_key(self, user_id: UUID) -> str:
        return f"{self._settings.key_prefix}user_sessions:{user_id}"

    def _user_count_key(self, user_id: UUID) -> str:
        return f"{self._settings.key_prefix}session_count:{user_id}"

    def _risk_key(self, user_id: UUID) -> str:
        return f"{self._settings.key_prefix}user_risk:{user_id}"

    # -- Which write a copy is --

    def _remember(self, session: SessionState, stored: str | None) -> None:
        """Take note that ``session`` has what was written with this version key; a key without a stamp says nothing."""
        self._known_writes.pop(session.session_id, None)
        if stored and stored.partition(":")[2]:
            self._known_writes[session.session_id] = (weakref.ref(session), stored)
            if len(self._known_writes) > MAX_KNOWN_WRITES:
                self._known_writes.popitem(last=False)

    async def is_current(self, session: SessionState) -> bool:
        """Whether ``session`` has all that is stored of it, found out without the blob (MVP-320).

        False when any worker has written it since, or removed it, when its key is gone, or when nobody can say. Also
        when the key has another version than the copy: a worker without such keys does not renew it with the blob."""
        copy, known = self._known_writes.get(session.session_id, (None, None))
        if copy is None or copy() is not session or _version_of(known) != session.version:
            return False
        return await self._client.get(self._version_key(session.session_id)) == known

    async def get_session_version(self, session_id: UUID) -> int:
        """The version of the stored session, without its blob; 0 when there is none, or nobody can say."""
        if not self._initialized:
            return 0
        return _version_of(await self._client.get(self._version_key(session_id)))

    # -- The stored value --

    def _seal(self, session: SessionState) -> str:
        """The stored value of a session."""
        text = json.dumps(_session_to_dict(session, self._settings.max_messages))
        if self._codec is None:
            return text
        return json.dumps({
            "user_id": str(session.user_id), "version": session.version,
            "enc": self._codec.encrypt(text, field=BLOB_FIELD, owner_id=session.user_id)})

    def _open(self, blob: str, session_id: UUID) -> dict[str, Any]:
        """The serialized session of a stored value; ``PHIDecryptError`` if it cannot be read, also for want of a
        codec. A clear value goes through the codec too, which refuses it in staging and production."""
        if self._codec is None:
            data = json.loads(blob)
            if "enc" in data:
                raise PHIDecryptError("the stored therapy session is encrypted, and there is no codec")
            return data
        try:
            stored = json.loads(blob)
            data = json.loads(self._codec.decrypt(
                stored.get("enc", blob), field=BLOB_FIELD, owner_id=stored["user_id"]))
            known = data["session_id"] == str(session_id)
        except (AttributeError, KeyError, TypeError, ValueError):
            known = False  # not chained: such an error can quote the session
        if not known:
            raise PHIDecryptError("the stored therapy session cannot be understood")
        return data

    @staticmethod
    def _owner_of(blob: str) -> str | None:
        """Whose session a stored value is, also when it cannot be decrypted."""
        try:
            return json.loads(blob).get("user_id") or None
        except (AttributeError, ValueError):
            return None

    async def _watch(
        self, pipe: Any, session_id: UUID, write: SessionState | None = None
    ) -> tuple[str | None, str | None, int]:
        """Watch the key, the version and the removal marker of a session, and read the first and the last.

        A ``write`` of the session also watches the marker of its user: it raises :class:`SessionErased` when a worker
        has erased the user, or :class:`SessionRemoved` when one has removed the session. The last value is what the
        write has to add to the user's counter: one for a new session, and what the counter lacks to its number. The
        counter is not watched: two new sessions at once can add too much to one that was behind, never too little."""
        keys = [self._session_key(session_id), marker_key("removal", session_id)]
        if write is not None:
            keys.append(marker_key("erasure", write.user_id))
        await pipe.watch(*keys, self._version_key(session_id))
        missing = 0
        if write is None:
            stored, marker = await pipe.mget(*keys)
        else:
            stored, marker, erased, count = await pipe.mget(*keys, self._user_count_key(write.user_id))
            missing = max(write.session_number - int(count or 0), 0 if stored else 1)
            until = _lock_end(erased)
            if until is not None and write.started_at < until:
                raise SessionErased(session_id, until)
            if marker is not None:
                raise SessionRemoved(session_id)
        return stored, marker, missing

    # -- SessionRepository port --

    async def save_session(self, session: SessionState) -> None:
        """Write-through persist a session (create or update), whatever version is stored.

        Raises :class:`SessionRemoved` when the session has been removed, or its user erased."""
        if not self._initialized:
            logger.warning("therapy_session_redis_not_initialized", op="save")
            return
        from redis.exceptions import WatchError

        ttl = self._settings.session_ttl
        payload, version = self._seal(session), f"{session.version}:{uuid4().hex}"
        index_key = self._user_index_key(session.user_id)
        count_key = self._user_count_key(session.user_id)
        for _ in range(_MAX_WATCH_RETRIES):
            async with self._client.pipeline() as pipe:
                try:
                    _, _, missing = await self._watch(pipe, session.session_id, session)
                    pipe.multi()
                    pipe.set(self._session_key(session.session_id), payload, ex=ttl)
                    pipe.set(self._version_key(session.session_id), version, ex=ttl)
                    pipe.sadd(index_key, str(session.session_id))
                    pipe.expire(index_key, ttl)
                    if missing:  # mirrors SessionManager._user_session_counts, which never rolls back
                        pipe.incrby(count_key, missing)
                    pipe.expire(count_key, ttl)
                    await pipe.execute()
                    self._remember(session, version)
                    logger.debug("therapy_session_saved_redis", session_id=str(session.session_id))
                    return
                except WatchError:
                    continue
        raise SessionPersistConflict(session.session_id)

    async def try_save_session(self, session: SessionState) -> bool:
        """Optimistic-concurrency (CAS) write-through save (REV-16).

        Persists ``session`` ONLY if the durable copy is still at the ``version``
        the caller read (checked under a Redis ``WATCH`` on the session key, so the
        check and the write are atomic). Returns ``True`` on commit (and advances
        ``session.version`` to base+1); ``False`` on a concurrent-modification
        conflict — the caller must reload the committed state, re-merge its
        load-bearing safety fields (:func:`merge_safety_fields`), and retry. A new
        session (key absent, base version 0) commits under the same WATCH and
        raises the per-user counter by one, and to its number at least.

        ``session`` gets the new version only once the write is confirmed. A write at
        the committed version still takes over the stored safety fields: a re-created
        key starts its versions again, so an equal version is no proof of equal state.
        A session that any worker has removed is not written: :class:`SessionRemoved`. The
        marker of the removal is watched like the key, so a write that commits first is
        seen by the removal, and one that comes later is refused. The same holds for the marker
        of an erased user (:class:`SessionErased`). A stored copy that cannot be decrypted is
        not overwritten: ``PHIDecryptError``. After the write ``session`` has the messages
        that are stored, and no older ones.
        """
        if not self._initialized or self._client is None:
            raise RuntimeError("therapy session redis not initialized; cannot CAS-save")
        from redis.exceptions import WatchError

        key = self._session_key(session.session_id)
        index_key = self._user_index_key(session.user_id)
        count_key = self._user_count_key(session.user_id)
        ttl = self._settings.session_ttl
        base_version = session.version

        async with self._client.pipeline() as pipe:
            try:
                existing, _, missing = await self._watch(pipe, session.session_id, session)
                committed = self._open(existing, session.session_id) if existing else {}
                if committed.get("version", 0) != base_version:
                    # Someone advanced the session since we read it — conflict.
                    return False
                if committed:
                    merge_safety_fields(session, SessionState(
                        current_risk=committed.get("current_risk"), safety_flags=committed.get("safety_flags", []),
                        **_windows_of(committed)))
                saved = replace(session, version=base_version + 1, updated_at=datetime.now(timezone.utc))
                payload, sent = self._seal(saved), len(session.messages)
                version = f"{saved.version}:{uuid4().hex}"
                pipe.multi()
                pipe.set(key, payload, ex=ttl)
                pipe.set(self._version_key(session.session_id), version, ex=ttl)
                pipe.sadd(index_key, str(session.session_id))
                pipe.expire(index_key, ttl)
                if missing:
                    pipe.incrby(count_key, missing)
                pipe.expire(count_key, ttl)  # not less than the session that it counts
                await pipe.execute()  # WatchError if `key` or a marker changed since the watch
                session.version, session.updated_at = saved.version, saved.updated_at
                self._remember(session, version)
                del session.messages[:max(sent - self._settings.max_messages, 0)]
                logger.debug(
                    "therapy_session_cas_saved",
                    session_id=str(session.session_id), version=session.version,
                )
                return True
            except WatchError:
                logger.info("therapy_session_cas_conflict", session_id=str(session.session_id))
                return False

    async def save_session_cas_merge(
        self, session: SessionState, max_retries: int = 5
    ) -> None:
        """Durable write-through that never loses a safety escalation (REV-16).

        Attempts a CAS save; on a concurrent-modification conflict it reloads the
        committed state, MERGES the load-bearing safety fields into ``session``
        (:func:`merge_safety_fields` — union ``safety_flags``, keep the higher
        ``current_risk``), rebases onto the committed version, and retries. Only the
        safety fields are merged; other fields remain last-writer-wins (the
        pre-existing single-object behavior). When the key is gone (expired, or lost by
        Redis) the session is written as a new one, from version 0 (MVP-192); when it is gone
        because a worker removed it, :class:`SessionRemoved` is raised. Raises
        :class:`SessionPersistConflict` if the write cannot converge within
        ``max_retries`` (severe contention).
        """
        for _ in range(max_retries):
            if await self.try_save_session(session):
                return
            committed = await self.get_session(session.session_id)
            if committed is None:
                session.version = 0
            else:
                merge_safety_fields(session, committed)
                session.version = committed.version
        raise SessionPersistConflict(session.session_id)

    async def get_session(self, session_id: UUID) -> SessionState | None:
        """Read-through fetch of a session (recovers state on a fresh worker)."""
        if not self._initialized:
            return None
        # Both at once: a version that is read later could belong to a newer blob.
        data, version = await self._client.mget(self._session_key(session_id), self._version_key(session_id))
        if not data:
            return None
        session = _dict_to_session(self._open(data, session_id))
        self._remember(session, version)
        return session

    async def get_owner(self, session_id: UUID) -> UUID | None:
        """Whose session is stored, also when it cannot be decrypted; None when there is none, or it names no user."""
        stored = await self._client.get(self._session_key(session_id))
        try:
            return UUID(self._owner_of(stored)) if stored else None
        except (AttributeError, TypeError, ValueError):
            return None

    async def get_active_sessions(self, user_id: UUID | None = None) -> list[SessionState]:
        """Return stored sessions, optionally scoped to a single user. One that cannot be read is left out: it stays for up
        to 14 days, and may not hide the others, which can have a risk (WS-15.F7)."""
        if not self._initialized:
            return []
        if user_id is not None:
            session_ids = await self._client.smembers(self._user_index_key(user_id))
            keys = [self._session_key(UUID(sid)) for sid in session_ids]
        else:
            keys = []
            pattern = f"{self._settings.key_prefix}session:*"
            cursor = 0
            while True:
                cursor, batch = await self._client.scan(cursor, match=pattern, count=100)
                keys.extend(batch)
                if cursor == 0:
                    break
        sessions: list[SessionState] = []
        for key in keys:
            data = await self._client.get(key)
            if not data:
                continue
            session_id = UUID(key.rpartition(":")[2])
            try:
                sessions.append(_dict_to_session(self._open(data, session_id)))
            except (PHIDecryptError, TypeError, ValueError) as e:
                logger.warning("therapy_stored_session_unreadable", session_id=str(session_id), error_type=type(e).__name__)
        return sessions

    async def remove_session(
        self, session_id: UUID, expected_version: int | None = None, *, written_at: datetime | None = None
    ) -> SessionState | None:
        """Remove a session in one atomic step: set its marker, delete its key, take it out of the user's index.

        ``None`` when the session is removed, also when it was removed before or its key had expired. When the
        stored copy is not the write that the caller has read (``expected_version``, and ``written_at``, its
        ``updated_at``: a re-created key starts its versions again), that copy is returned and nothing changes.
        Without ``expected_version`` any copy is removed, also one that cannot be read, which counts as HIGH, or as the
        higher level that can still be read in it; with it such a copy raises ``PHIDecryptError`` or ``ValueError``. The marker holds the risk,
        the category flags and the crisis watch of the removed copy, and tells whose it was (:meth:`is_owner`). Does not
        roll back the counter."""
        if not self._initialized or self._client is None:
            raise RuntimeError("therapy session redis not initialized; cannot remove a session")
        from redis.exceptions import WatchError

        key = marker_key("removal", session_id)
        for _ in range(_MAX_WATCH_RETRIES):
            async with self._client.pipeline() as pipe:
                try:
                    stored, marker, _ = await self._watch(pipe, session_id)
                    data: dict[str, Any] = {}
                    try:
                        data = self._open(stored, session_id) if stored else {}
                        flags, windows = _flags_of(data), SessionState(**_windows_of(data))
                    except (AttributeError, PHIDecryptError, TypeError, ValueError):
                        if expected_version is not None:
                            raise
                        level, flags = _strict_risk_of(data)
                        windows = SessionState(crisis_watch_until=_watch_end_of(data) if isinstance(data, dict) else None)
                        data = {"user_id": self._owner_of(stored), "current_risk": level}
                    if stored and expected_version is not None and (
                            data.get("version", 0) != expected_version
                            or (written_at is not None and data.get("updated_at") != written_at.isoformat())):
                        return _dict_to_session(data)
                    if stored is None and marker is not None:
                        return None
                    risk = data.get("current_risk") if stored else RiskLevel.NONE
                    owner = _owner(session_id, data["user_id"]) if data.get("user_id") else None
                    pipe.multi()
                    if marker != _ERASED:
                        pipe.set(key, _marker_value(risk, flags, marker, owner, [windows]), ex=REMOVED_MARKER_TTL_SECONDS)
                    pipe.delete(self._session_key(session_id), self._version_key(session_id))
                    if data.get("user_id"):
                        pipe.srem(self._user_index_key(data["user_id"]), str(session_id))
                    await pipe.execute()
                    self._known_writes.pop(session_id, None)
                    logger.debug("therapy_session_removed_redis", session_id=str(session_id))
                    return None
                except WatchError:
                    logger.info("therapy_session_cas_conflict", session_id=str(session_id))
        raise SessionPersistConflict(session_id)

    async def is_removed(self, session_id: UUID) -> bool:
        """True while the marker of a removal is there, whichever worker removed the session."""
        return self._initialized and bool(await self._client.exists(marker_key("removal", session_id)))

    async def is_owner(self, session_id: UUID, user_id: UUID) -> bool | None:
        """Whether a removed session was the user's; ``None`` when its marker does not say so (erased, or its key had
        expired before the removal)."""
        marker = await self._client.get(marker_key("removal", session_id))
        owner = json.loads(marker)["owner"] if marker else None
        return None if owner is None else owner == _owner(session_id, user_id)

    async def removed_watch_runs(self, session_id: UUID, user_id: UUID) -> bool:
        """Whether a removed session was the user's and the time of the crisis watch that it had has not passed."""
        marker = await self._client.get(marker_key("removal", session_id))
        marked = json.loads(marker) if marker else {}
        return marked.get("owner") == _owner(session_id, user_id) and watch_has_time(
            SessionState(**_windows_of(marked)))

    async def raise_removed(
        self, session_id: UUID, risk: RiskLevel, flags: Iterable[str], copies: Sequence[SessionState] = ()
    ) -> tuple[RiskLevel, list[str]] | None:
        """Raise the risk and flags in the marker of a removed session; returns what it holds then.

        Every worker that writes the record of the session looks here again after its write, so the record ends
        with the highest risk that any of them knew. ``None`` when the session was erased: its record must not be
        written. Without a marker (expired) the caller's own values are all that there is. The ``copies`` of the session
        give the marker a later crisis watch, and its owner if it names none: the stored copy may have been without the
        one, or have been gone."""
        from redis.exceptions import WatchError

        key = marker_key("removal", session_id)
        for _ in range(_MAX_WATCH_RETRIES):
            async with self._client.pipeline() as pipe:
                try:
                    await pipe.watch(key)
                    marker = await pipe.get(key)
                    if marker == _ERASED:
                        return None
                    owner = _owner(session_id, copies[0].user_id) if copies else None
                    value = _marker_value(risk, flags, marker, owner, copies)
                    if marker is not None and value != marker:
                        pipe.multi()
                        pipe.set(key, value, xx=True, keepttl=True)  # xx: never a marker without its TTL
                        await pipe.execute()
                    data = json.loads(value)
                    return RiskLevel(data["risk"]), data["flags"]
                except WatchError:
                    continue
        raise SessionPersistConflict(session_id)

    async def delete_session(self, session_id: UUID) -> int:
        """Erase a session, whatever its state: its marker holds no clinical data. Returns the number of keys deleted.

        A session that ends, or that its user deletes, goes with :meth:`remove_session`."""
        if not self._initialized:
            return 0
        data = await self._client.get(self._session_key(session_id))
        user_id = self._owner_of(data) if data else None
        async with self._client.pipeline() as pipe:
            pipe.set(marker_key("removal", session_id), _ERASED, ex=REMOVED_MARKER_TTL_SECONDS)
            pipe.delete(self._session_key(session_id))
            pipe.delete(self._version_key(session_id))
            if user_id:
                pipe.srem(self._user_index_key(user_id), str(session_id))
            _, deleted, *_ = await pipe.execute()
        self._known_writes.pop(session_id, None)
        logger.debug("therapy_session_deleted_redis", session_id=str(session_id))
        return int(deleted)

    # -- The risk of a person --

    def _seal_risk(self, risk: SessionState) -> str:
        """The stored value of what ``share_risk`` keeps of a person: codes, times and the ids of chats, and nothing of what
        they said."""
        data = _session_to_dict(risk, 0)
        text = json.dumps({name: value for name, value in data.items()
                           if name in ("current_risk", "safety_flags", "risk_chats")
                           or name.startswith(tuple(CRISIS_WINDOWS))})
        return text if self._codec is None else self._codec.encrypt(text, field=RISK_FIELD, owner_id=risk.user_id)

    def _open_risk(self, stored: str | None, user_id: UUID) -> tuple[SessionState | None, bool]:
        """What is stored of the person's risk, and whether anybody can read all of it. A value that nobody can read counts
        as HIGH from now on: that is strict, but it ends, because the caller replaces the value. What can still be read
        stays: a higher level and the category codes."""
        if stored is None:
            return None, True
        risk, readable, data = SessionState(user_id=user_id), True, None
        try:
            data = json.loads(stored if self._codec is None else
                              self._codec.decrypt(stored, field=RISK_FIELD, owner_id=user_id))
            _flags_of(data)  # every reader of them expects codes
            if not all(isinstance(data.get(f"{name}_turns_left", 0), int) for name in CRISIS_WINDOWS):
                raise TypeError("turns_left")
            for name, value in _windows_of(data).items():
                setattr(risk, name, value)
            risk.current_risk, risk.safety_flags = known_risk(data["current_risk"]), list(data["safety_flags"])
            risk.risk_chats = _risk_chats_of(data)
        except (KeyError, TypeError, ValueError, AttributeError, PHIDecryptError) as e:
            logger.error("therapy_user_risk_unreadable", error_type=type(e).__name__)
            level, flags = _strict_risk_of(data)
            risk, readable = SessionState(user_id=user_id, current_risk=level, safety_flags=flags), False
            open_windows(risk, CRISIS_WINDOWS)
        risk.risk_seen_here = False
        return risk, readable

    async def share_risk(self, known: SessionState) -> SessionState | None:
        """Bring the risk that ``known`` has into the record of its user, and return what that has then: the risk of the
        person over all their sessions, on any worker. None when there is none.

        A session without a risk only asks. The record starts with a risk whose window runs; after that it only goes up,
        and an old copy cannot start a window again. :class:`SessionErased` when a worker has erased the user."""
        if not self._initialized or self._client is None:
            raise RuntimeError("therapy session redis not initialized; cannot share a risk")
        from redis.exceptions import WatchError

        key, erasure = self._risk_key(known.user_id), marker_key("erasure", known.user_id)

        def raised(stored: str | None) -> tuple[SessionState | None, bool]:
            before, readable = self._open_risk(stored, known.user_id)
            if before is None and not risk_runs(known):
                return None, False
            after = replace(before, safety_flags=list(before.safety_flags)) if before else SessionState(
                user_id=known.user_id)
            take_risk(after, known)
            return after, after != before or not readable

        risk, changed = raised(await self._client.get(key))
        if not changed:
            return risk
        for _ in range(_MAX_WATCH_RETRIES):
            async with self._client.pipeline() as pipe:
                try:
                    await pipe.watch(key, erasure)
                    stored, erased = await pipe.mget(key, erasure)
                    until = _lock_end(erased)
                    if until is not None and known.started_at < until:
                        raise SessionErased(known.session_id, until)
                    risk, changed = raised(stored)
                    if changed:
                        pipe.multi()
                        pipe.set(key, self._seal_risk(risk), ex=self._settings.session_ttl)
                        await pipe.execute()
                    return risk
                except WatchError:
                    continue
        raise SessionPersistConflict(known.session_id)

    async def get_session_count(self, user_id: UUID) -> int:
        """The number of the user's last session: it goes up with each new one, and is never below the number of a
        session that is written."""
        if not self._initialized:
            return 0
        count = await self._client.get(self._user_count_key(user_id))
        return int(count) if count else 0

    async def erased_until(self, user_id: UUID) -> datetime | None:
        """What the user began before this time is erased, by any worker. None if they were not erased lately.

        The time lies ahead for ``ERASURE_LOCK_SECONDS``: until then nothing of the user is taken, also nothing new."""
        if not self._initialized or self._client is None:
            raise RuntimeError("therapy session redis not initialized; cannot look for an erasure")
        return _lock_end(await self._client.get(marker_key("erasure", user_id)))

    async def delete_user_data(self, user_id: UUID) -> int:
        """GDPR right-to-erasure (REV-17): purge ALL durable state for a user.

        First sets the marker of the user (:meth:`erased_until`): from then on every write of
        any worker is refused, so nothing comes after what this deletes. Then deletes, in one step,
        every session of the user's index, the index itself, the risk of the user and the per-user session
        counter — so nothing keyed to this user survives in Redis. Each session leaves
        its removal marker, without clinical data. Safe to repeat. Returns the
        number of session records removed (bookkeeping keys are not counted).
        """
        if not self._initialized or self._client is None:
            # An erasure that silently reports 0 would claim PHI was erased when it was not.
            raise RuntimeError("therapy session redis not initialized; cannot erase user data")
        await self._client.set(
            marker_key("erasure", user_id), erasure_lock_end().isoformat(), ex=ERASURE_MARKER_TTL_SECONDS)
        index_key = self._user_index_key(user_id)
        session_ids = [UUID(sid) for sid in await self._client.smembers(index_key)]
        async with self._client.pipeline() as pipe:
            pipe.delete(index_key, self._user_count_key(user_id), self._risk_key(user_id),
                        *map(self._version_key, session_ids))
            for session_id in session_ids:
                pipe.set(marker_key("removal", session_id), _ERASED, ex=REMOVED_MARKER_TTL_SECONDS)
            for session_id in session_ids:
                pipe.delete(self._session_key(session_id))
            results = await pipe.execute()
        deleted = sum(results[1 + len(session_ids):])
        for session_id in session_ids:
            self._known_writes.pop(session_id, None)
        logger.info(
            "therapy_session_user_data_deleted_redis",
            user_id=str(user_id), deleted=deleted,
        )
        return deleted


def build_session_store(
    client: Any,
    settings: RedisSessionRepositorySettings | None = None,
    *,
    codec: PHICodec | None = None,
) -> RedisSessionRepository | None:
    """Build the session store on the runtime's Redis client; `None` when there is no client."""
    if client is None:
        return None
    return RedisSessionRepository(settings, client=client, codec=codec)
