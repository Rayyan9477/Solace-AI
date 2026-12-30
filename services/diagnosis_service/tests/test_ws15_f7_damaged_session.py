"""WS-15.F7: a stored diagnosis session with a part of another kind is unreadable at the read, and not an error in the
middle of a later turn. The checks are those of the therapy service."""
from __future__ import annotations

import json
from uuid import uuid4

import pytest

from services.diagnosis_service.src.infrastructure.redis_session_repository import DiagnosisSessionStore
from services.diagnosis_service.src.schemas import DiagnosisPhase
from services.diagnosis_service.tests.test_mvp_252_session_blob_encrypted import (
    CRISIS_TEXT, FIELD, MARKER, _assess, _codec, _full_session, _key, _redis, _started, _svc)
from solace_security.phi_codec import PHIDecryptError

DAMAGE = [
    ("session_number", "3"), ("crisis_watch_turns_left", "2"), ("crisis_watch_turns_left", None),
    ("turns_in_phase", "1"), ("messages_dropped", None), ("steps_dropped", "0"), ("version", "1"),
    ("requires_clinical_review", "no"), ("finding_pending", None), ("write_id", None),
    ("safety_flags", None), ("safety_flags", MARKER), ("safety_flags", [["self_harm"]]), ("safety_flags", [None]),
    ("messages", None), ("messages", {"role": "user"}), ("messages", [MARKER]), ("messages", [{"role": "user"}]),
    ("messages", [{"role": "user", "content": None}]),
    ("started_at", "2026-12-29T10:00:00"), ("updated_at", "2026-12-29T10:00:00"),
    ("crisis_watch_until", "2026-12-29T10:00:00"),
    ("withheld_confidence", "much"), ("withheld_confidence", "NaN"),
]


async def _damaged(codec, session, client, **parts) -> DiagnosisSessionStore:
    store = DiagnosisSessionStore(client=client, codec=codec)
    await store.save_session_cas_merge(session)
    await _damage(codec, client, session.session_id, session.user_id, **parts)
    return store


async def _damage(codec, client, session_id, user_id, **parts) -> None:
    envelope = json.loads(await client.get(_key(session_id)))
    content = json.loads(codec.decrypt(envelope["enc"], field=FIELD, owner_id=user_id))
    assert set(parts) <= set(content)
    envelope["enc"] = codec.encrypt(json.dumps({**content, **parts}), field=FIELD, owner_id=user_id)
    await client.set(_key(session_id), json.dumps(envelope))


@pytest.mark.parametrize("name, value", DAMAGE, ids=lambda part: str(part)[:30])
async def test_a_part_of_another_kind_makes_the_stored_session_unreadable(name, value) -> None:
    session = _full_session()
    store = await _damaged(_codec(), session, _redis(), **{name: value})
    with pytest.raises(PHIDecryptError) as failure:
        await store.get_session(session.session_id)
    assert MARKER not in f"{failure.value!r} {failure.value.__cause__!r}"


async def test_a_session_with_nothing_damaged_is_read_as_before() -> None:
    session = _full_session()
    store = await _damaged(_codec(), session, _redis())
    assert await store.get_session(session.session_id) == session


async def test_a_session_of_an_older_version_without_the_newer_parts_is_still_read() -> None:
    codec, client, session = _codec(), _redis(), _full_session()
    store = await _damaged(codec, session, client)
    envelope = json.loads(await client.get(_key(session.session_id)))
    content = json.loads(codec.decrypt(envelope["enc"], field=FIELD, owner_id=session.user_id))
    for name in ("crisis_watch_turns_left", "crisis_watch_until", "phase_before_crisis", "turns_in_phase",
                 "finding_pending", "write_id", "messages_dropped", "steps_dropped", "withheld_confidence", "updated_at"):
        del content[name]
    envelope["enc"] = codec.encrypt(json.dumps(content), field=FIELD, owner_id=session.user_id)
    await client.set(_key(session.session_id), json.dumps(envelope))
    read = await store.get_session(session.session_id)
    assert read.safety_flags == session.safety_flags and read.messages == session.messages


async def test_a_crisis_turn_over_a_damaged_session_is_answered_and_keeps_the_flags_in_memory() -> None:
    codec, client = _codec(), _redis()
    svc = _svc(DiagnosisSessionStore(client=client, codec=codec))
    uid, sid = await _started(svc)
    await _damage(codec, client, sid, uid, safety_flags=None)
    result = await _assess(svc, uid, sid, CRISIS_TEXT)
    assert result.phase is DiagnosisPhase.CRISIS and result.response_text
    assert "session_store_unavailable" in result.degraded
    assert svc._active_sessions[sid].safety_flags


async def test_another_worker_does_not_take_a_damaged_session_for_a_calm_one() -> None:
    codec, client = _codec(), _redis()
    first, second = (_svc(DiagnosisSessionStore(client=client, codec=codec)) for _ in range(2))
    uid, sid = await _started(first)
    await _damage(codec, client, sid, uid, safety_flags=MARKER)
    await second.initialize()
    with pytest.raises(PHIDecryptError):
        await _assess(second, uid, sid)
    assert sid not in second._active_sessions and uuid4() not in second._active_sessions
