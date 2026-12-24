"""WS-17.F1: the chat text that memory-service keeps in Redis is encrypted with the PHI codec."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from structlog.testing import capture_logs

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain.models import MemoryPersistenceError, MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure.redis_cache import (
    CachedSessionState,
    CachedWorkingMemory,
    RedisCache,
    RedisSettings,
)
from solace_security.phi_codec import PHICodec, PHIDecryptError

TEXT = "SYNTHETIC-PHI-MARKER"
PREFIX = "solace:memory:"
KEYS = {"test-k1": b"\x11" * 32}
NOW = datetime(2026, 10, 2, tzinfo=UTC).isoformat()


def _codec(*, strict: bool = True, key_id: str = "test-k1", keys: dict[str, bytes] | None = None) -> PHICodec:
    return PHICodec(active_key_id=key_id, keys=keys or KEYS, search_salt=b"synthetic-salt-0123456789",
                    allow_plaintext=not strict)


class _NoEncrypt:
    """A codec that cannot encrypt; its error quotes the value, as a careless one could."""

    active_key_id = "test-k1"

    def encrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None:
        raise RuntimeError(f"cannot encrypt {value}")

    def decrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None:
        raise AssertionError("nothing was written")


@pytest.fixture
def client() -> FakeRedis:
    return FakeRedis(server=FakeServer(), decode_responses=True)


@pytest.fixture
async def cache(client: FakeRedis) -> RedisCache:
    return await _cache(client, _codec())


async def _cache(client: Any, codec: Any) -> RedisCache:
    cache = RedisCache(RedisSettings(key_prefix=PREFIX), client=client, codec=codec)
    await cache.initialize()
    return cache


def _service(cache: RedisCache) -> MemoryService:
    return MemoryService(MemoryServiceSettings(enable_auto_consolidation=False, enable_decay=False),
                         redis_cache=cache)


async def _say(service: MemoryService, user_id: UUID, session_id: UUID, text: str = TEXT):
    return await service.add_message(user_id=user_id, session_id=session_id, role="user", content=text,
                                     emotion_detected=None, importance_override=None, metadata={})


async def _heard(service: MemoryService, user_id: UUID, session_id: UUID) -> list[str]:
    result = await service.retrieve_memories(
        user_id=user_id, session_id=session_id, tiers=["tier_2_working"], query=None, limit=20,
        min_importance=Decimal("0"), time_range_hours=None)
    return [record.content for record in result.records]


async def _raw(client: FakeRedis) -> dict[str, str]:
    return {key: await client.get(key) for key in await client.keys("*")}


def _memory(user_id: UUID, session_id: UUID, text: str = TEXT) -> CachedWorkingMemory:
    return CachedWorkingMemory(user_id=user_id, session_id=session_id, items=[{"content": text}], total_tokens=50)


def _state(user_id: UUID, session_id: UUID) -> CachedSessionState:
    return CachedSessionState(session_id=session_id, user_id=user_id, message_count=3,
                              topics_detected=[TEXT], metadata={"note": TEXT})


def _working_key(user_id: UUID, session_id: UUID) -> str:
    return f"{PREFIX}working:{user_id}:{session_id}"


async def _fill(cache: RedisCache, user_id: UUID, session_id: UUID) -> None:
    assert await cache.set_working_memory(_memory(user_id, session_id))
    assert await cache.set_session_state(_state(user_id, session_id))
    assert await cache.cache_context(user_id, "ctx", TEXT)


# Each kind of entry that holds text: its key, the method that reads it, and the entry as the old code wrote it
KINDS = ["working", "session", "active_session", "context"]


def _key(kind: str, user_id: UUID, session_id: UUID) -> str:
    return {"working": _working_key(user_id, session_id),
            "session": f"{PREFIX}session:{session_id}",
            "active_session": f"{PREFIX}session:{session_id}",
            "context": f"{PREFIX}context:{user_id}:ctx"}[kind]


async def _read(cache: RedisCache, kind: str, user_id: UUID, session_id: UUID) -> Any:
    if kind == "working":
        return await cache.get_working_memory(user_id, session_id)
    if kind == "session":
        return await cache.get_session_state(session_id)
    if kind == "active_session":
        return await cache.get_active_session(user_id)
    return await cache.get_cached_context(user_id, "ctx")


async def _write_old(client: FakeRedis, kind: str, user_id: UUID, session_id: UUID) -> None:
    old = {"working": json.dumps(_memory(user_id, session_id).to_dict()), "context": TEXT}.get(
        kind, json.dumps(_state(user_id, session_id).to_dict()))
    await client.set(_key(kind, user_id, session_id), old)
    if kind == "active_session":
        await client.set(f"{PREFIX}user_session:{user_id}", str(session_id))


async def _reseal(client: FakeRedis, kind: str, user_id: UUID, session_id: UUID, change: Any) -> None:
    """Put ``change(envelope)`` in place of the envelope of an entry."""
    key = _key(kind, user_id, session_id)
    raw = await client.get(key)
    if kind != "context":
        name = "items_enc" if kind == "working" else "detail_enc"
        blob = json.loads(raw)
        raw = json.dumps(blob | {name: change(blob[name])})
    else:
        raw = change(raw)
    await client.set(key, raw)


# --- what is stored ----------------------------------------------------------------------------


async def test_ws17_f1_no_redis_value_holds_the_message(client, cache) -> None:
    user_id = uuid4()
    service = _service(cache)
    session_id = (await service.start_session(user_id, "therapy", {})).session_id
    await _say(service, user_id, session_id)
    raw = await _raw(client)
    assert set(raw) == {_working_key(user_id, session_id), f"{PREFIX}session:{session_id}",
                        f"{PREFIX}user_session:{user_id}"}
    assert TEXT not in str(raw)
    working = json.loads(raw[_working_key(user_id, session_id)])
    assert working["items_enc"].startswith("enc:v1:test-k1:")
    assert "items" not in working
    assert (working["user_id"], working["session_id"]) == (str(user_id), str(session_id))
    assert (working["total_tokens"], working["max_tokens"]) == (50, 8000)
    assert {"created_at", "updated_at"} <= set(working)


async def test_ws17_f1_another_process_reads_the_message_back(cache) -> None:
    user_id, session_id = uuid4(), uuid4()
    await _say(_service(cache), user_id, session_id)
    assert await _heard(_service(cache), user_id, session_id) == [TEXT]


async def test_ws17_f1_session_and_context_round_trip_and_are_not_clear(client, cache) -> None:
    user_id, session_id = uuid4(), uuid4()
    state = _state(user_id, session_id)
    assert await cache.set_session_state(state)
    assert await cache.cache_context(user_id, "ctx", TEXT)
    assert await cache.get_session_state(session_id) == state
    assert await cache.get_active_session(user_id) == state
    assert await cache.get_cached_context(user_id, "ctx") == TEXT
    raw = await _raw(client)
    assert TEXT not in str(raw)
    blob = json.loads(raw[f"{PREFIX}session:{session_id}"])
    assert blob["detail_enc"].startswith("enc:v1:test-k1:")
    assert not {"topics_detected", "metadata"} & set(blob)
    assert blob["user_id"] == str(user_id)  # erasure finds the blob by it


async def test_ws17_f1_working_memory_round_trips_whole(cache) -> None:
    memory = _memory(uuid4(), uuid4(), text="synthétique \u2028 \U0001f642")
    assert await cache.set_working_memory(memory)
    assert await cache.get_working_memory(memory.user_id, memory.session_id) == memory


async def test_ws17_f1_every_kind_has_its_own_field_name(client, cache) -> None:
    user_id, session_id = uuid4(), uuid4()
    await _fill(cache, user_id, session_id)
    raw, codec = await _raw(client), _codec()
    items = codec.decrypt(json.loads(raw[_key("working", user_id, session_id)])["items_enc"],
                          field="redis_working_memory.items", owner_id=user_id)
    detail = codec.decrypt(json.loads(raw[_key("session", user_id, session_id)])["detail_enc"],
                           field="redis_session_state.detail", owner_id=user_id)
    assert json.loads(items) == [{"content": TEXT}]
    assert json.loads(detail) == {"topics_detected": [TEXT], "metadata": {"note": TEXT}}
    assert codec.decrypt(raw[_key("context", user_id, session_id)],
                         field="redis_context.text", owner_id=user_id) == TEXT


async def test_ws17_f1_a_topic_and_a_count_are_added_to_an_encrypted_session(client, cache) -> None:
    user_id, session_id = uuid4(), uuid4()
    await cache.set_session_state(_state(user_id, session_id))
    assert await cache.add_session_topic(session_id, f"{TEXT}-2") is True
    assert await cache.increment_session_message_count(session_id) == 4
    state = await cache.get_session_state(session_id)
    assert (state.topics_detected, state.message_count) == ([TEXT, f"{TEXT}-2"], 4)
    assert TEXT not in str(await _raw(client))


# --- a value that cannot be read ---------------------------------------------------------------


def _flip(envelope: str) -> str:
    return envelope[:-10] + ("A" if envelope[-10] != "A" else "B") + envelope[-9:]


UNREADABLE = {
    "changed": _flip,
    "unknown_key_id": lambda envelope: envelope.replace("test-k1", "test-k0"),
    "malformed": lambda envelope: "enc:v1:nothing",
}


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "lax"])
@pytest.mark.parametrize("change", UNREADABLE.values(), ids=UNREADABLE)
@pytest.mark.parametrize("kind", KINDS)
async def test_ws17_f1_an_unreadable_value_raises_and_stays(client, kind, change, strict) -> None:
    user_id, session_id = uuid4(), uuid4()
    cache = await _cache(client, _codec(strict=strict))
    await _fill(cache, user_id, session_id)
    await _reseal(client, kind, user_id, session_id, change)
    before = await _raw(client)
    with pytest.raises(PHIDecryptError):
        await _read(cache, kind, user_id, session_id)
    assert await _raw(client) == before


@pytest.mark.parametrize("kind", ["working", "context"])
async def test_ws17_f1_a_value_under_another_users_key_does_not_decrypt(client, cache, kind) -> None:
    user_a, user_b, session_id = uuid4(), uuid4(), uuid4()
    await _fill(cache, user_a, session_id)
    await client.copy(_key(kind, user_a, session_id), _key(kind, user_b, session_id))
    with pytest.raises(PHIDecryptError):
        await _read(cache, kind, user_b, session_id)


async def test_ws17_f1_another_users_session_does_not_decrypt(client, cache) -> None:
    user_a, user_b, session_id = uuid4(), uuid4(), uuid4()
    await cache.set_session_state(_state(user_a, session_id))
    # B's pointer leads to A's session: the owner is the user who was asked for, not the one in the blob
    await client.set(f"{PREFIX}user_session:{user_b}", str(session_id))
    with pytest.raises(PHIDecryptError):
        await cache.get_active_session(user_b)
    # A session read by its id alone is bound to the user in its blob
    key = _key("session", user_a, session_id)
    await client.set(key, json.dumps(json.loads(await client.get(key)) | {"user_id": str(user_b)}))
    with pytest.raises(PHIDecryptError):
        await cache.get_session_state(session_id)


async def test_ws17_f1_an_unreadable_session_is_not_written_over(client, cache) -> None:
    user_id, session_id = uuid4(), uuid4()
    await cache.set_session_state(_state(user_id, session_id))
    await _reseal(client, "session", user_id, session_id, _flip)
    before = await _raw(client)
    with pytest.raises(PHIDecryptError):
        await cache.add_session_topic(session_id, "synthetic")
    with pytest.raises(PHIDecryptError):
        await cache.increment_session_message_count(session_id)
    assert await _raw(client) == before


@pytest.mark.parametrize("change", UNREADABLE.values(), ids=UNREADABLE)
async def test_ws17_f1_the_route_answers_503_until_the_next_message(
        client, cache, memory_api, memory_service_inmem, change) -> None:
    user_id, session_id = uuid4(), uuid4()
    memory_service_inmem._redis = cache
    await _say(memory_service_inmem, user_id, session_id)
    await _reseal(client, "working", user_id, session_id, change)
    with capture_logs() as logs, pytest.raises(MemoryPersistenceError) as raised:
        await _heard(memory_service_inmem, user_id, session_id)  # the in-process copy is there
    assert isinstance(raised.value.__cause__, PHIDecryptError)
    [failure] = [entry for entry in logs if entry["event"] == "memory_read_failed"]
    assert failure == {"event": "memory_read_failed", "log_level": "error", "source": "redis_working_memory",
                       "error_type": "PHIDecryptError"}

    request = {"user_id": str(user_id), "session_id": str(session_id), "tiers": ["tier_2_working"]}
    transport = httpx.ASGITransport(app=memory_api(str(user_id)).app)
    async with httpx.AsyncClient(transport=transport, base_url="http://memory") as http:
        refused = await http.post("/api/v1/memory/retrieve", json=request)
        await _say(memory_service_inmem, user_id, session_id, "synthetic next")
        answered = await http.post("/api/v1/memory/retrieve", json=request)
    assert (refused.status_code, refused.json()) == (503, {"detail": "Memory store unavailable"})
    assert answered.status_code == 200
    assert {record["content"] for record in answered.json()["records"]} == {TEXT, "synthetic next"}


# --- entries written before the change ---------------------------------------------------------


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "lax"])
@pytest.mark.parametrize("kind", KINDS)
async def test_ws17_f1_an_old_clear_entry_is_dropped(client, kind, strict) -> None:
    user_id, session_id = uuid4(), uuid4()
    cache = await _cache(client, _codec(strict=strict))
    await _write_old(client, kind, user_id, session_id)
    assert await _read(cache, kind, user_id, session_id) is None
    assert await client.exists(_key(kind, user_id, session_id)) == 0
    assert (cache.get_statistics()["hits"], cache.get_statistics()["misses"]) == (0, 1)


@pytest.mark.parametrize("kind", KINDS)
async def test_ws17_f1_an_old_entry_that_cannot_be_deleted_is_still_a_miss(client, cache, monkeypatch, kind) -> None:
    user_id, session_id = uuid4(), uuid4()
    await _write_old(client, kind, user_id, session_id)

    async def _refuse(*keys: str) -> int:
        raise ConnectionError(TEXT)

    monkeypatch.setattr(client, "delete", _refuse)
    with capture_logs() as logs:
        assert await _read(cache, kind, user_id, session_id) is None
    assert cache.get_statistics()["misses"] == 1
    assert TEXT not in str(logs)


@pytest.mark.parametrize("value", [None, 7, [TEXT], TEXT, ""], ids=["null", "number", "list", "clear", "blank"])
@pytest.mark.parametrize("kind", ["working", "session"])
@pytest.mark.parametrize("strict", [True, False], ids=["strict", "lax"])
async def test_ws17_f1_a_blob_without_an_envelope_is_dropped(client, kind, value, strict) -> None:
    user_id, session_id = uuid4(), uuid4()
    cache = await _cache(client, _codec(strict=strict))
    await _fill(cache, user_id, session_id)
    await _reseal(client, kind, user_id, session_id, lambda envelope: value)
    assert await _read(cache, kind, user_id, session_id) is None
    assert await client.exists(_key(kind, user_id, session_id)) == 0


@pytest.mark.parametrize("raw", ["[]", '"text"', "null", f"{TEXT} {{"], ids=["list", "string", "null", "no-json"])
@pytest.mark.parametrize("kind", ["working", "session"])
async def test_ws17_f1_a_value_that_is_no_blob_is_dropped(client, cache, kind, raw) -> None:
    user_id, session_id = uuid4(), uuid4()
    await client.set(_key(kind, user_id, session_id), raw)
    assert await _read(cache, kind, user_id, session_id) is None
    assert await client.exists(_key(kind, user_id, session_id)) == 0


async def test_ws17_f1_after_an_old_entry_the_in_process_copy_answers(client, cache) -> None:
    user_id, session_id = uuid4(), uuid4()
    service = _service(cache)
    await _say(service, user_id, session_id, "synthetic in process")
    await _write_old(client, "working", user_id, session_id)
    assert await _heard(service, user_id, session_id) == ["synthetic in process"]


# --- no codec, and faults ----------------------------------------------------------------------


async def test_ws17_f1_without_a_codec_nothing_is_written(client) -> None:
    user_id, session_id = uuid4(), uuid4()
    with capture_logs() as logs:
        cache = await _cache(client, None)
        assert await cache.set_working_memory(_memory(user_id, session_id)) is False
        assert await cache.set_session_state(_state(user_id, session_id)) is False
        assert await cache.cache_context(user_id, "ctx", TEXT) is False
    # One warning at construction; a write that is not even tried is no error
    assert [entry["event"] for entry in logs if entry["log_level"] in ("warning", "error")] == [
        "redis_cache_without_phi_codec"]
    assert cache.get_statistics()["sets"] == 0
    service = _service(cache)
    await _say(service, user_id, session_id)
    assert await _raw(client) == {}
    assert await _heard(service, user_id, session_id) == [TEXT]  # from the process


@pytest.mark.parametrize("old", [True, False], ids=["clear", "encrypted"])
@pytest.mark.parametrize("kind", KINDS)
async def test_ws17_f1_without_a_codec_a_read_misses_and_leaves_the_entry(client, cache, kind, old) -> None:
    user_id, session_id = uuid4(), uuid4()
    if old:
        await _write_old(client, kind, user_id, session_id)
    else:
        await _fill(cache, user_id, session_id)
    before = await _raw(client)
    blind = await _cache(client, None)
    assert await _read(blind, kind, user_id, session_id) is None
    assert await _raw(client) == before


async def test_ws17_f1_a_codec_is_no_reason_to_warn(client) -> None:
    with capture_logs() as logs:
        await _cache(client, _codec())
    assert [entry for entry in logs if entry["log_level"] == "warning"] == []


async def test_ws17_f1_a_redis_fault_does_not_fail_a_message(client, cache, monkeypatch) -> None:
    user_id, session_id = uuid4(), uuid4()
    service = _service(cache)

    async def _down(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError(f"lost while sending {TEXT}")

    monkeypatch.setattr(client, "setex", _down)
    monkeypatch.setattr(client, "get", _down)
    with capture_logs() as logs:
        assert (await _say(service, user_id, session_id)).working_memory_updated is True
        assert await _heard(service, user_id, session_id) == [TEXT]  # from the process
    assert TEXT not in str(logs)


async def test_ws17_f1_an_encrypt_fault_writes_nothing_and_does_not_fail_a_message(client) -> None:
    user_id = uuid4()
    cache = await _cache(client, _NoEncrypt())
    service = _service(cache)
    with capture_logs() as logs:
        session_id = (await service.start_session(user_id, "therapy", {})).session_id
        assert (await _say(service, user_id, session_id)).working_memory_updated is True
        assert await cache.cache_context(user_id, "ctx", TEXT) is False
    assert await _raw(client) == {}
    assert TEXT not in str(logs)
    assert {entry["error_type"] for entry in logs if entry["log_level"] == "error"} == {"RuntimeError"}


async def test_ws17_f1_no_log_line_holds_the_text(client, cache, monkeypatch) -> None:
    user_id, session_id = uuid4(), uuid4()

    async def _broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(TEXT)

    with capture_logs() as logs:
        await _fill(cache, user_id, session_id)
        for name in ("get", "setex"):
            monkeypatch.setattr(client, name, _broken)
        assert await cache.set_working_memory(_memory(user_id, session_id)) is False
        assert await cache.set_session_state(_state(user_id, session_id)) is False
        assert await cache.cache_context(user_id, "ctx", TEXT) is False
        for kind in KINDS:
            assert await _read(cache, kind, user_id, session_id) is None
        monkeypatch.setattr(cache, "get_session_state", _broken)
        assert await cache.add_session_topic(session_id, TEXT) is False
        assert await cache.increment_session_message_count(session_id) == 0
    failures = [entry for entry in logs if entry["log_level"] == "error"]
    assert len(failures) == 9
    assert {entry["error_type"] for entry in failures} == {"RuntimeError"}
    assert not any("error" in entry for entry in failures)
    assert TEXT not in str(logs)


# --- erasure and composition -------------------------------------------------------------------


@pytest.mark.parametrize("with_codec", [True, False], ids=["codec", "no_codec"])
async def test_ws17_f1_erasure_removes_old_new_and_unreadable_entries(client, cache, with_codec) -> None:
    user_id, other = uuid4(), uuid4()
    old, new, unreadable, theirs = (uuid4() for _ in range(4))
    for session_id in (unreadable, new):  # the pointer names only the last: the others are found by their blob
        await _fill(cache, user_id, session_id)
    for kind in ("working", "session"):
        await _reseal(client, kind, user_id, unreadable, _flip)
        await _write_old(client, kind, user_id, old)
    await _fill(cache, other, theirs)
    await _write_old(client, "working", other, old)
    expected = {key: value for key, value in (await _raw(client)).items()
                if str(other) in key or key.endswith(str(theirs))}
    assert len(expected) == 5

    eraser = cache if with_codec else await _cache(client, None)
    assert await eraser.delete_user_cache(user_id) == 8
    assert await _raw(client) == expected


async def test_ws17_f1_the_service_hands_the_runtime_codec_to_the_cache(client) -> None:
    codec = _codec(key_id="runtime-k9", keys={"runtime-k9": b"\x22" * 32})
    runtime = SimpleNamespace(pg_pool=object(), redis=client, phi_codec=codec, event_plane=None)
    cache = memory_main.build_memory_service(runtime, memory_main.SETTINGS)._redis
    await cache.initialize()
    user_id = uuid4()
    assert await cache.cache_context(user_id, "ctx", TEXT)
    [stored] = (await _raw(client)).values()
    assert codec.decrypt(stored, field="redis_context.text", owner_id=user_id) == TEXT
