"""Solace-AI Diagnosis Service - Redis live-session store (REV-16).

The diagnosis ``DiagnosisService`` held live session state (phase, extracted
symptoms, differential, reasoning history, safety_flags) in an in-memory
``_active_sessions`` dict that was lost on restart and never shared across
workers — only COMPLETED records were persisted (at ``end_session``). This module
adds a durable, concurrency-safe Redis store for the LIVE session, mirroring the
therapy service's REV-16 store:

  * whole-object JSON serialization of the diagnosis ``SessionState`` (pydantic
    DTOs dumped in JSON mode), keyed by session id with a TTL;
  * optimistic concurrency: a ``version`` field + :meth:`try_save_session` (version
    check under Redis ``WATCH`` -> ``MULTI/EXEC``). Each write also has a random
    ``write_id``: a key that was lost, or that Redis brings back with an older copy,
    reaches a version again that another worker knows from a lost write;
  * :meth:`save_session_cas_merge` — on a conflict, reload the committed state,
    keep what both copies hold (:func:`merge_concurrent_turns`: the turns, the
    ``safety_flags`` and the newest crisis watch) and retry, so a concurrent write
    can never clobber a safety escalation. A stored session that is gone is written
    again, unless it has ended (``_ended_key``, or the row of the end) or its user was erased (``_erased_key``);
  * encryption at rest (MVP-252): with the IF-13 codec the stored value is the envelope
    ``{"user_id", "version", "write_id", "enc"}``. The session itself is in ``enc``, bound to its user. What stays
    readable is what the CAS and the deletions need. A strict environment has no store without the codec;
  * limits: the newest ``max_messages`` messages and ``max_reasoning_steps`` steps are kept, in whole turns
    (:func:`limit_history`), so that the blob does not grow with every turn.

Wired into ``DiagnosisService`` via ``_persist_session`` / ``_load_session``.
Live multi-instance / real-Redis verification is a Stage-3 (B.3) task.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, NamedTuple
from uuid import UUID, uuid4

import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_infrastructure.runtime import is_strict_environment
from solace_security.phi_codec import PHICodec, PHIDecryptError

from ..domain.confidence import without_escalated
from ..domain.erasure import ERASED_MARKER_TTL_SECONDS, ERASURE_TIME_TTL_SECONDS, Erasure
from ..domain.models import DIALOGUE_PHASES, SessionErased, SessionState
from ..domain.service import DiagnosisService
from ..domain.symptom_extractor import restate
from ..schemas import DiagnosisPhase, DifferentialDTO, ReasoningStep, ReasoningStepResultDTO, SymptomDTO

logger = structlog.get_logger(__name__)

# What the ciphertext of a session is bound to, next to its user.
BLOB_FIELD = "diagnosis_session_blob"


class DiagnosisSessionRedisSettings(BaseSettings):
    """Store settings for the diagnosis live-session Redis store.

    The connection comes from the runtime (``REDIS_URL``); only the TTL, the key prefix and the limits of the
    session's two lists live here. Each limit has room for one turn at least.
    """

    session_ttl: int = Field(default=86400)  # 24h
    key_prefix: str = Field(default="solace:diagnosis:")
    max_messages: int = Field(default=50, ge=2)
    max_reasoning_steps: int = Field(default=8, ge=4)
    model_config = SettingsConfigDict(env_prefix="DIAGNOSIS_SESSION_STORE_", extra="ignore")


def _session_to_dict(session: SessionState, settings: DiagnosisSessionRedisSettings) -> dict[str, Any]:
    """Serialize a diagnosis ``SessionState`` to a JSON-safe dict, within the limits of ``settings``."""
    messages = _newest_turns(session.messages, settings.max_messages, _begins_with_user)
    steps = _newest_turns(session.reasoning_history, settings.max_reasoning_steps, _begins_with_analysis)
    return {
        "session_id": str(session.session_id),
        "user_id": str(session.user_id),
        "session_number": session.session_number,
        "phase": session.phase.value,
        "symptoms": [s.model_dump(mode="json") for s in session.symptoms],
        "differential": session.differential.model_dump(mode="json") if session.differential else None,
        "differential_symptoms": (None if session.differential_symptoms is None
                                  else [s.model_dump(mode="json") for s in session.differential_symptoms]),
        "withheld_confidence": None if session.withheld_confidence is None else str(session.withheld_confidence),
        "requires_clinical_review": session.requires_clinical_review,
        "messages": messages,
        "messages_dropped": session.messages_total - len(messages),
        "started_at": session.started_at.isoformat(),
        "reasoning_history": [r.model_dump(mode="json") for r in steps],
        "steps_dropped": session.steps_total - len(steps),
        "safety_flags": session.safety_flags,
        "crisis_watch_turns_left": session.crisis_watch_turns_left,
        "crisis_watch_until": session.crisis_watch_until.isoformat() if session.crisis_watch_until else None,
        "phase_before_crisis": session.phase_before_crisis.value if session.phase_before_crisis else None,
        "turns_in_phase": session.turns_in_phase,
        "finding_pending": session.finding_pending,
        "version": session.version,
        "write_id": session.write_id,
        "updated_at": session.updated_at.isoformat(),
    }


# What the code needs of the fields that are taken over as they are. A field that is missing has its default.
_KINDS: tuple[tuple[type, tuple[str, ...]], ...] = (
    (int, ("session_number", "crisis_watch_turns_left", "turns_in_phase", "version", "messages_dropped", "steps_dropped")),
    (bool, ("requires_clinical_review", "finding_pending")),
    (str, ("write_id",)),
)


def _time_of(text: str) -> datetime:
    """A stored time. ``ValueError`` without its zone: it cannot be compared with the clock."""
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        raise ValueError("a stored time has no zone")
    return moment


def _confidence_of(text: str) -> Decimal:
    try:
        confidence = Decimal(text)
    except InvalidOperation:
        confidence = Decimal("NaN")
    if not confidence.is_finite():
        raise ValueError("a stored confidence is no number")
    return confidence


def _list_of(data: dict[str, Any], name: str, kind: type) -> list[Any]:
    """A list of a stored value; ``TypeError`` when it is none, or has an entry of another ``kind``."""
    entries = data.get(name, [])
    if not isinstance(entries, list) or not all(isinstance(entry, kind) for entry in entries):
        raise TypeError(name)
    return entries


def _dict_to_session(data: dict[str, Any]) -> SessionState:
    """Reconstruct a diagnosis ``SessionState`` from its serialized form. ``AttributeError``, ``KeyError``, ``TypeError``
    or ``ValueError`` when a part of it is damaged or of another kind: a later turn must not stumble over it (WS-15.F7)."""
    for kind, names in _KINDS:
        for name in names:
            if name in data and not isinstance(data[name], kind):
                raise TypeError(name)
    messages = _list_of(data, "messages", dict)
    if not all(isinstance(message[part], str) for message in messages for part in ("role", "content")):
        raise TypeError("messages")
    session = SessionState(
        session_id=UUID(data["session_id"]),
        user_id=UUID(data["user_id"]),
        session_number=data.get("session_number", 1),
        phase=DiagnosisPhase(data["phase"]),
        symptoms=[SymptomDTO.model_validate(s) for s in data.get("symptoms", [])],
        differential=(
            DifferentialDTO.model_validate(data["differential"])
            if data.get("differential")
            else None
        ),
        differential_symptoms=(  # missing in a blob of an older version
            None if data.get("differential_symptoms") is None
            else [SymptomDTO.model_validate(s) for s in data["differential_symptoms"]]
        ),
        withheld_confidence=(
            None if data.get("withheld_confidence") is None else _confidence_of(data["withheld_confidence"])),
        requires_clinical_review=data.get("requires_clinical_review", False),
        messages=messages,
        started_at=_time_of(data["started_at"]),
        reasoning_history=[
            ReasoningStepResultDTO.model_validate(r) for r in data.get("reasoning_history", [])
        ],
        safety_flags=_list_of(data, "safety_flags", str),
        # A blob of a version without the crisis watch lacks these three.
        crisis_watch_turns_left=data.get("crisis_watch_turns_left", 0),
        crisis_watch_until=(
            _time_of(data["crisis_watch_until"])
            if data.get("crisis_watch_until")
            else None
        ),
        phase_before_crisis=(
            DiagnosisPhase(data["phase_before_crisis"])
            if data.get("phase_before_crisis")
            else None
        ),
        # Missing in a blob of an older version: the pace starts anew, with the next finding.
        turns_in_phase=data.get("turns_in_phase", 0),
        finding_pending=data.get("finding_pending", False),
        version=data.get("version", 0),
        write_id=data.get("write_id", ""),  # missing in a blob of an older version
        updated_at=(
            _time_of(data["updated_at"])
            if data.get("updated_at")
            else datetime.now(timezone.utc)
        ),
        messages_dropped=data.get("messages_dropped", 0),
        steps_dropped=data.get("steps_dropped", 0),
    )
    if "requires_clinical_review" not in data and session.differential is not None:
        _apply_tiers(session)
    session.messages_stored, session.steps_stored = session.messages_total, session.steps_total
    return session


def _apply_tiers(session: SessionState) -> None:
    """Withhold what an older version still showed (MVP-130). It also did not say whether a clinician has to look at the
    session: unknown means yes."""
    shown, session.withheld_confidence = without_escalated(
        DiagnosisService._hypotheses_of(session.differential), session.symptoms)
    session.differential = session.differential.model_copy(
        update={"primary": shown[0] if shown else None, "alternatives": shown[1:]})
    session.requires_clinical_review = True


def _digest(session: SessionState, settings: DiagnosisSessionRedisSettings) -> str:
    """Of everything that a write stores, except for what tells one write from another."""
    content = _session_to_dict(session, settings)
    for name in ("version", "write_id", "updated_at"):
        del content[name]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def has_unstored(session: SessionState, settings: DiagnosisSessionRedisSettings) -> bool:
    """Whether the copy has anything that the store did not have at its last write or read: a turn whose write failed
    or is still under way, but also a flag, a crisis watch or a reply that was corrected."""
    return _digest(session, settings) != session.stored_digest


def merge_safety_flags(target: SessionState, committed: SessionState) -> None:
    """Union the ``safety_flags`` of ``committed`` INTO ``target`` so a concurrent
    update can never LOSE a safety signal (REV-16), and keep the newest crisis watch
    of the two. Diagnosis carries no risk-level scalar, so nothing else is merged."""
    for flag in committed.safety_flags:
        if flag not in target.safety_flags:
            target.safety_flags.append(flag)
    _merge_crisis_watch(target, committed)


def _watch_order(session: SessionState) -> datetime:
    """Where the last crisis watch of a copy stands in time. Each watch has its own end. CRISIS without one comes from
    a version that knows no watch: nobody can say that it is over, so it counts as the newest."""
    if session.crisis_watch_until is not None:
        return session.crisis_watch_until
    return (datetime.max if session.phase is DiagnosisPhase.CRISIS else datetime.min).replace(tzinfo=timezone.utc)


def _merge_crisis_watch(target: SessionState, committed: SessionState) -> None:
    """Bring the newer watch of ``committed`` into ``target``, with its CRISIS phase or with its end.

    Two copies of the same watch: each has counted real turns down from the same number, so the smaller count is the
    better one and still ends no watch early. A watch that has ended in one copy is over, or an old copy in the memory
    of another worker would bring it back."""
    ours, theirs = _watch_order(target), _watch_order(committed)
    if theirs < ours:
        return
    in_crisis = target.phase is DiagnosisPhase.CRISIS
    if theirs == ours and (not in_crisis or committed.phase is DiagnosisPhase.CRISIS):
        target.crisis_watch_turns_left = min(target.crisis_watch_turns_left, committed.crisis_watch_turns_left)
        return
    if in_crisis or committed.phase is DiagnosisPhase.CRISIS:
        target.phase = committed.phase
    target.crisis_watch_turns_left = committed.crisis_watch_turns_left
    target.crisis_watch_until = committed.crisis_watch_until
    target.phase_before_crisis = committed.phase_before_crisis


def _dialogue_phase(session: SessionState) -> DiagnosisPhase:
    """The phase of the dialogue, also while a crisis interrupts it."""
    if session.phase is DiagnosisPhase.CRISIS:
        return session.phase_before_crisis or DiagnosisPhase.RAPPORT
    return session.phase


def _merge_watch_and_phase(target: SessionState, committed: SessionState) -> None:
    """Merge the safety flags, the crisis watch and the dialogue phase of two copies. A session never goes back a phase
    (MVP-048), so the later one stands: in a crisis, or when its watch is over in one copy, as the phase after it."""
    later = max(_dialogue_phase(target), _dialogue_phase(committed), key=DIALOGUE_PHASES.index)
    merge_safety_flags(target, committed)
    if target.phase is DiagnosisPhase.CRISIS:
        target.phase_before_crisis = later
    else:
        target.phase = later


def _merge_pace(target: SessionState, committed: SessionState) -> None:
    """Merge the pace of two copies to the slower one (MVP-048). Copies in two phases disagree about the turns of the
    later one, which are counted anew. A finding waits only if it waits in both copies: one may have moved on with it."""
    same = target.phase is committed.phase
    target.turns_in_phase = min(target.turns_in_phase, committed.turns_in_phase) if same else 0
    target.finding_pending = target.finding_pending and committed.finding_pending


def merge_concurrent_turns(target: SessionState, committed: SessionState) -> None:
    """Bring into ``target`` everything that another worker has stored in ``committed`` since the two copies parted:
    its turns come first, those of ``target`` that are not stored yet follow."""
    _merge_pace(target, committed)
    _merge_watch_and_phase(target, committed)
    messages, steps = _joined_messages(target, committed), _joined_steps(target, committed)
    target.messages, target.messages_dropped = messages.entries, committed.messages_dropped
    target.reasoning_history = committed.reasoning_history + steps.unstored
    target.steps_dropped = committed.steps_dropped
    target.messages_stored, target.steps_stored = committed.messages_total, committed.steps_total
    target.stored_digest = committed.stored_digest
    target.requires_clinical_review = target.requires_clinical_review or committed.requires_clinical_review
    known = {s.name.lower() for s in committed.symptoms}
    new_symptoms = [s for s in target.symptoms if s.name.lower() not in known]
    ours = {s.name.lower(): s for s in target.symptoms}
    target.symptoms = [restate(s, ours.get(s.name.lower(), s)) for s in committed.symptoms] + new_symptoms
    if _has_finding(committed):
        # A differential follows from the symptoms, and from all that is known about them. A caller may hold the ids of
        # the other one, so ours takes them over.
        if _has_finding(target) and DiagnosisService._replaces(target, committed, target.symptoms,
                                                               otherwise=bool(new_symptoms)):
            target.differential = DiagnosisService._with_ids_of(committed.differential, target.differential)
        else:
            target.differential = committed.differential
            target.differential_symptoms = committed.differential_symptoms
            target.withheld_confidence = committed.withheld_confidence


def is_other_write(stored: SessionState, session: SessionState) -> bool:
    """Whether ``stored`` comes from another write than ``session``, so that it may have something that ``session``
    lacks. It need not be newer. Blobs of an older version have no write id: there only the version can tell."""
    return stored.write_id != session.write_id or stored.version > session.version


def adopt_stored_copy(session: SessionState, stored: SessionState) -> None:
    """Bring the ``stored`` copy of another write into ``session``, with the flags and the watch of both. It happens in
    place: a turn that holds the object must see it, and also that the session ends. Turns that only this worker has,
    as it could not store them or Redis lost them, follow those that are stored."""
    messages = _joined_messages(session, stored)
    if messages.unstored or _joined_steps(session, stored).unstored:
        # Without a turn that this worker lacks it is an older copy: our dialogue phase and differential are the later.
        older = not messages.has_news
        found, withheld = _has_finding(session), session.withheld_confidence
        differential, source = session.differential, session.differential_symptoms
        turns, pending = session.turns_in_phase, session.finding_pending
        merge_concurrent_turns(session, stored)
        if older:
            session.turns_in_phase, session.finding_pending = turns, pending
        if older and found:
            session.differential, session.differential_symptoms = differential, source
            session.withheld_confidence = withheld
        session.version, session.write_id = stored.version, stored.write_id
        return
    _merge_watch_and_phase(stored, session)
    stored.messages = messages.entries
    for item in fields(stored):
        if item.name != "removed":
            setattr(session, item.name, getattr(stored, item.name))


def _begins_with_user(message: dict[str, str]) -> bool:
    return message.get("role") == "user"


def _begins_with_analysis(step: ReasoningStepResultDTO) -> bool:
    return step.step is ReasoningStep.ANALYZE


class _History(NamedTuple):
    """One of the two lists of a session, which holds its newest entries. Entries are counted from the start of the
    session: the first one of the list has the number ``dropped``, and those before ``stored`` were in the store."""
    entries: list[Any]
    dropped: int
    stored: int


class _Joined(NamedTuple):
    entries: list[Any]
    unstored: list[Any]  # the entries that only our copy has: the last ones of ``entries``
    has_news: bool  # whether the stored list has a turn that ours lacks


def _joined_messages(session: SessionState, stored: SessionState) -> _Joined:
    ours, theirs = (_History(s.messages, s.messages_dropped, s.messages_stored) for s in (session, stored))
    return _joined_turns(ours, theirs, _begins_with_user, dict)


def _joined_steps(session: SessionState, stored: SessionState) -> _Joined:
    ours, theirs = (_History(s.reasoning_history, s.steps_dropped, s.steps_stored) for s in (session, stored))
    return _joined_turns(ours, theirs, _begins_with_analysis, lambda step: step.model_dump(mode="json"))


def _joined_turns(ours: _History, stored: _History, begins_turn: Callable[[Any], bool],
                  comparable: Callable[[Any], Any]) -> _Joined:
    """The stored list with the turns that only ``ours`` has after it.

    A turn counts as stored wherever it stands: when a lost session is stored again, another worker can put its turn
    between older ones. Each stored turn matches one of ours, so a turn that repeats an earlier one is kept. What both
    have stays the object of ours: a turn may still correct its reply in it.

    A turn that was stored and is older than the first one of the stored list is not missing there: the limit has cut
    it off. In the same way a stored turn that is older than the first one of ours is no news."""
    joined, unstored = _turns(stored.entries, begins_turn), []
    unmatched = [[comparable(entry) for entry in turn] for turn in joined]
    end = ours.dropped
    for turn in _turns(ours.entries, begins_turn):
        start, end = end, end + len(turn)
        if start < stored.dropped and end <= ours.stored:
            continue
        key = [comparable(entry) for entry in turn]
        if key in unmatched:
            at = unmatched.index(key)
            joined[at], unmatched[at] = turn, None
        else:
            unstored += turn
    has_news, number = False, stored.dropped
    for turn, key in zip(joined, unmatched, strict=True):
        has_news = has_news or (key is not None and number >= ours.dropped)
        number += len(turn)
    return _Joined([entry for turn in joined for entry in turn] + unstored, unstored, has_news)


def _newest_turns(entries: list[Any], limit: int, begins_turn: Callable[[Any], bool]) -> list[Any]:
    """The newest turns that fit into ``limit`` entries; of a turn that is longer than that, its end."""
    if len(entries) <= limit:
        return entries
    newest = entries[-limit:]
    return newest[next((at for at, entry in enumerate(newest) if begins_turn(entry)), 0):]


def limit_history(session: SessionState, settings: DiagnosisSessionRedisSettings) -> None:
    """Drop the oldest turns of the session that are over the limits, and count them."""
    total, steps = session.messages_total, session.steps_total
    session.messages = _newest_turns(session.messages, settings.max_messages, _begins_with_user)
    session.reasoning_history = _newest_turns(
        session.reasoning_history, settings.max_reasoning_steps, _begins_with_analysis)
    session.messages_dropped, session.steps_dropped = total - len(session.messages), steps - len(session.reasoning_history)


def _turns(entries: list[Any], begins_turn: Callable[[Any], bool]) -> list[list[Any]]:
    turns: list[list[Any]] = []
    for entry in entries:
        if not turns or begins_turn(entry):
            turns.append([])
        turns[-1].append(entry)
    return turns


def _has_finding(session: SessionState) -> bool:
    """Whether the copy has a hypothesis, or had one that is withheld (MVP-130)."""
    return session.withheld_confidence is not None or bool(DiagnosisService._hypotheses_of(session.differential))


class SessionPersistConflict(RuntimeError):
    """A CAS write-through could not converge within its retry budget (REV-16), or the session has ended meanwhile."""

    def __init__(self, session_id: UUID) -> None:
        self.session_id = session_id
        super().__init__(f"session persist did not converge (CAS contention): {session_id}")


class DiagnosisSessionStore:
    """Redis-backed durable store for live diagnosis session state (REV-16)."""

    def __init__(
        self,
        settings: DiagnosisSessionRedisSettings | None = None,
        *,
        client: Any,
        codec: PHICodec | None = None,
    ) -> None:
        """``client`` is the runtime's Redis client; the store never opens or closes a connection.

        Without a ``codec`` a strict environment has no store (``RuntimeError``). Elsewhere it then holds clear text:
        the service itself is never composed like that (``main.py``)."""
        if codec is None:
            if is_strict_environment():
                raise RuntimeError("diagnosis session store requires the PHI codec in strict environments")
            logger.warning("diagnosis_session_store_without_phi_codec", hint="sessions are stored in clear text")
        self._settings = settings or DiagnosisSessionRedisSettings()
        self._client: Any = client
        self._codec = codec
        self._initialized = client is not None

    @property
    def settings(self) -> DiagnosisSessionRedisSettings:
        return self._settings

    def _session_key(self, session_id: UUID) -> str:
        return f"{self._settings.key_prefix}session:{session_id}"

    def _ended_key(self, session_id: UUID) -> str:
        """Set when an end or an erasure deletes the stored session, for as long as a stored session lives. Another
        worker can hold a copy of it for longer, and Redis can lose the mark: then the row of the ended session tells
        (``has_ended`` of :meth:`save_session_cas_merge`). The key shows no id: the mark outlives the erasure."""
        return f"{self._settings.key_prefix}ended:{hashlib.sha256(str(session_id).encode()).hexdigest()}"

    @staticmethod
    def _erased_key(user_id: UUID) -> str:
        """The marker of an erased user. It is no data of the user: it has neither their id nor the prefix of the store."""
        return f"solace:erasure-marker:diagnosis:{hashlib.sha256(str(user_id).encode()).hexdigest()}"

    @staticmethod
    def _erasure_time_key(user_id: UUID) -> str:
        """When the user was erased. It outlives the marker, and it shows no more than the marker does."""
        return f"solace:erasure-time:diagnosis:{hashlib.sha256(str(user_id).encode()).hexdigest()}"

    def _user_index_key(self, user_id: UUID) -> str:
        return f"{self._settings.key_prefix}user_sessions:{user_id}"

    def _user_count_key(self, user_id: UUID) -> str:
        return f"{self._settings.key_prefix}session_count:{user_id}"

    def _seal(self, session: SessionState, version: int, write_id: str, updated_at: datetime) -> str:
        """The stored value of one write."""
        write = {"version": version, "write_id": write_id}
        text = json.dumps({**_session_to_dict(session, self._settings), **write, "updated_at": updated_at.isoformat()})
        if self._codec is None:
            return text
        return json.dumps({"user_id": str(session.user_id), **write,
                           "enc": self._codec.encrypt(text, field=BLOB_FIELD, owner_id=session.user_id)})

    def _open(self, blob: str, session_id: UUID) -> SessionState:
        """The session of a stored value; ``PHIDecryptError`` if it cannot be read, also for want of a codec. A clear
        blob goes through the codec too, which refuses it in staging and production."""
        try:
            stored = json.loads(blob)
            sealed = stored.get("enc")
            if self._codec is not None:
                stored = json.loads(self._codec.decrypt(
                    blob if sealed is None else sealed, field=BLOB_FIELD, owner_id=stored["user_id"]))
            session = _dict_to_session(stored)
        except (AttributeError, KeyError, TypeError, ValueError):
            session = None  # not chained: such an error can quote the session
        if session is None or session.session_id != session_id:
            raise PHIDecryptError("the stored diagnosis session cannot be understood")
        session.stored_digest = _digest(session, self._settings)
        return session

    async def try_save_session(self, session: SessionState) -> bool:
        """Optimistic-concurrency (CAS) write-through save. Persists ONLY if the
        durable copy is still the write (``version`` and ``write_id``) that the caller
        read or stored last (checked under a Redis WATCH). Returns True on commit (advancing ``session.version``); False
        on a concurrent-modification conflict. Until the commit ``session`` keeps the
        two that it had: another turn must not take the new ones for stored. Raises
        :class:`SessionPersistConflict` if there is no durable copy because a worker
        has ended it or this process has erased it, and :class:`SessionErased` if any
        worker has erased the user: the marker is watched too, so the write is either
        there for the erasure to delete, or refused."""
        if not self._initialized or self._client is None:
            raise RuntimeError("diagnosis session redis not initialized; cannot CAS-save")
        from redis.exceptions import WatchError

        key, ended_key = self._session_key(session.session_id), self._ended_key(session.session_id)
        erased_key = self._erased_key(session.user_id)
        index_key = self._user_index_key(session.user_id)
        count_key = self._user_count_key(session.user_id)
        ttl = self._settings.session_ttl

        async with self._client.pipeline() as pipe:
            try:
                await pipe.watch(key, ended_key, erased_key)
                existing, erased = await pipe.mget(key, erased_key)
                if erased is not None:
                    raise SessionErased(session.session_id, await pipe.pttl(erased_key) / 1000)
                if existing is None and (session.removed or await pipe.exists(ended_key)):
                    raise SessionPersistConflict(session.session_id)
                committed = {} if existing is None else json.loads(existing)
                if (committed.get("version", 0), committed.get("write_id", "")) != (session.version, session.write_id):
                    return False
                version, write_id, updated_at = session.version + 1, uuid4().hex, datetime.now(timezone.utc)
                payload = self._seal(session, version, write_id, updated_at)
                stored = session.messages_total, session.steps_total, _digest(session, self._settings)
                pipe.multi()
                pipe.set(key, payload, ex=ttl)
                pipe.sadd(index_key, str(session.session_id))
                pipe.expire(index_key, ttl)
                if existing is None:
                    pipe.incr(count_key)
                    pipe.expire(count_key, ttl)
                await pipe.execute()
                session.version, session.write_id = version, write_id
                session.updated_at = max(session.updated_at, updated_at)
                session.messages_stored, session.steps_stored, session.stored_digest = stored
                logger.debug("diagnosis_session_cas_saved", session_id=str(session.session_id), version=session.version)
                return True
            except WatchError:
                logger.info("diagnosis_session_cas_conflict", session_id=str(session.session_id))
                return False

    async def save_session_cas_merge(self, session: SessionState, max_retries: int = 5, *,
                                     has_ended: Callable[[SessionState], Awaitable[bool]] | None = None) -> None:
        """Durable write-through that never loses a safety flag (REV-16). On a CAS
        conflict, reload committed state, merge it into ``session``
        (:func:`merge_concurrent_turns`), rebase onto the committed version, and retry. A
        durable copy that is gone (expired, or lost by Redis) is created again, unless
        ``has_ended`` says that the session has ended: the mark of the end can be gone too. Raises
        :class:`SessionPersistConflict` if it has, or if this cannot converge, and
        :class:`SessionErased` as :meth:`try_save_session` does."""
        held = session.version, session.write_id
        for _ in range(max_retries):
            try:
                if await self.try_save_session(session):
                    return
            except SessionPersistConflict:
                break
            committed = await self.get_session(session.session_id)
            if committed is not None:
                merge_concurrent_turns(session, committed)
                held = session.version, session.write_id = committed.version, committed.write_id
                continue
            if has_ended is not None and await has_ended(session):
                break
            session.version, session.write_id = 0, ""
        session.version, session.write_id = held  # it is still a copy of that write, and not a new session
        raise SessionPersistConflict(session.session_id)

    async def get_session(self, session_id: UUID) -> SessionState | None:
        """Read-through fetch of a live session (recovers state on a fresh worker)."""
        if not self._initialized or self._client is None:
            return None
        data = await self._client.get(self._session_key(session_id))
        if not data:
            return None
        return self._open(data, session_id)

    async def has_ended(self, session_id: UUID) -> bool:
        """Whether a worker has ended the session. A session that is only gone may have expired or been lost."""
        if not self._initialized or self._client is None:
            return False
        return bool(await self._client.exists(self._ended_key(session_id)))

    async def get_erasure(self, user_id: UUID) -> Erasure | None:
        """The last erasure of the user by any worker, also one that is under way. None if there was none lately."""
        if not self._initialized or self._client is None:
            return None
        refused_for = max(await self._client.pttl(self._erased_key(user_id)), 0) / 1000
        erased_at = await self._client.get(self._erasure_time_key(user_id))
        if erased_at is None:  # the marker is set first
            return Erasure(refused_for, datetime.now(timezone.utc)) if refused_for else None
        # No session starts while the marker is there. Half of its time is far from every start on both sides, also when
        # the clock of the worker that erased is not that of the worker with the session.
        return Erasure(refused_for,
                       datetime.fromisoformat(erased_at) + timedelta(seconds=ERASED_MARKER_TTL_SECONDS / 2))

    async def delete_session(self, session_id: UUID, saved: SessionState | None = None) -> bool:
        """Evict a session (and its user-index entry) from the store.

        With ``saved``, the copy that an end has saved elsewhere, this deletes only that write: False if the store
        holds another one, which then stays, as it may have a turn that ``saved`` lacks. Otherwise True, also if there
        is no stored session, and from then on no worker can store the session again (``has_ended``)."""
        if not self._initialized or self._client is None:
            return True
        if saved is not None:
            return await self._delete_write(saved)
        existing = await self._client.get(self._session_key(session_id))
        await self._client.delete(self._session_key(session_id))
        if existing:
            try:
                user_id = json.loads(existing).get("user_id")
                if user_id:
                    await self._client.srem(self._user_index_key(UUID(user_id)), str(session_id))
            except (ValueError, TypeError):
                pass
        return True

    async def _delete_write(self, saved: SessionState) -> bool:
        from redis.exceptions import WatchError

        key = self._session_key(saved.session_id)
        while True:
            async with self._client.pipeline() as pipe:
                try:
                    await pipe.watch(key)
                    existing = await pipe.get(key)
                    if existing is not None:
                        stored = json.loads(existing)
                        if (stored.get("version", 0), stored.get("write_id", "")) != (saved.version, saved.write_id):
                            return False
                    pipe.multi()
                    pipe.set(self._ended_key(saved.session_id), "1", ex=self._settings.session_ttl)
                    pipe.delete(key)
                    pipe.srem(self._user_index_key(saved.user_id), str(saved.session_id))
                    await pipe.execute()
                    return True
                except WatchError:
                    continue  # it was written or deleted meanwhile: the next look says which

    async def get_session_count(self, user_id: UUID) -> int:
        """Cumulative number of sessions created for a user (monotonic)."""
        if not self._initialized or self._client is None:
            return 0
        count = await self._client.get(self._user_count_key(user_id))
        return int(count) if count else 0

    async def delete_user_data(self, user_id: UUID) -> int:
        """GDPR right-to-erasure (REV-17): purge ALL of a user's live-session PHI.

        The live-session blobs hold special-category PHI (symptoms, differential,
        safety_flags), so a GDPR erasure MUST remove them. Sets the marker of the user first
        (``get_erasure``), so that no worker stores a session after this has looked, and the time of the erasure,
        which stays for copies that outlive the marker. Then reads
        the user's session index, marks every session in it as ended and deletes its blob, the
        index set and the per-user session counter. Safe to repeat. Fail-loud: an operational Redis error RAISES
        (never a silent 0 that would let the orchestrator attest a complete erasure
        while PHI remains). Accepts the ``str`` the orchestrator passes.
        """
        if not self._initialized or self._client is None:
            raise RuntimeError("diagnosis session redis not initialized; cannot erase")
        uid = user_id if isinstance(user_id, UUID) else UUID(str(user_id))
        await self._client.set(self._erased_key(uid), "1", ex=ERASED_MARKER_TTL_SECONDS)
        await self._client.set(self._erasure_time_key(uid), datetime.now(timezone.utc).isoformat(),
                               ex=ERASURE_TIME_TTL_SECONDS)
        index_key = self._user_index_key(uid)
        session_ids = await self._client.smembers(index_key)
        deleted = 0
        for sid in session_ids:
            # Another worker can keep its copy of the session for longer than the marker of the user lasts.
            await self._client.set(self._ended_key(UUID(sid)), "1", ex=self._settings.session_ttl)
            removed = await self._client.delete(self._session_key(UUID(sid)))
            deleted += int(removed or 0)
        # Remove the index set and the cumulative counter (both keyed to the user).
        await self._client.delete(index_key)
        await self._client.delete(self._user_count_key(uid))
        logger.info("diagnosis_session_user_data_deleted", user_id=str(uid), deleted=deleted)
        return deleted


def build_session_store(
    client: Any,
    settings: DiagnosisSessionRedisSettings | None = None,
    *,
    codec: PHICodec | None = None,
) -> DiagnosisSessionStore | None:
    """Build the session store on the runtime's Redis client; `None` when there is no client."""
    if client is None:
        return None
    return DiagnosisSessionStore(settings, client=client, codec=codec)
