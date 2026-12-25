"""MVP-192 / MVP-196: the removal of a session is one atomic step in Redis that leaves a marker, and every write
watches that marker. So a write is seen by the removal or refused by it, whichever worker sends it."""
from __future__ import annotations

import json
from hashlib import sha256
from uuid import uuid4

import fakeredis
import pytest

from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.infrastructure.redis_session_repository import (
    REMOVED_MARKER_TTL_SECONDS,
    SessionRemoved,
    marker_key,
)
from services.therapy_service.src.schemas import RiskLevel
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import _store
from services.therapy_service.tests.test_mvp_192_removed_sessions import _at_exec, _once
from solace_clinical import screen_text

WRITES = pytest.mark.parametrize("write", ["try_save_session", "save_session_cas_merge", "save_session"])
REMOVALS = pytest.mark.parametrize("removal", ["remove", "delete", "erase"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


def _session(**values) -> SessionState:
    return SessionState(user_id=uuid4(), treatment_plan_id=uuid4(), **values)


async def _stored_session(**values):
    """The store of this worker, the one of another worker, and a session that is stored at version 1."""
    server = fakeredis.FakeServer()
    store, session = _store(server), _session(**values)
    await store.save_session_cas_merge(session)
    return store, _store(server), session


async def _remove(store, session, how: str) -> None:
    if how == "remove":
        assert await store.remove_session(session.session_id, (await store.get_session(session.session_id)).version) is None
    elif how == "delete":
        await store.delete_session(session.session_id)
    else:
        await store.delete_user_data(session.user_id)


# ---- The marker ----

def test_the_marker_key_holds_no_id_and_is_outside_the_prefix_of_the_store() -> None:
    sid = uuid4()
    assert marker_key("removal", sid) == f"solace:removal-marker:therapy:{sha256(str(sid).encode()).hexdigest()}"
    assert marker_key("removal", sid) != marker_key("erasure", sid)


@REMOVALS
async def test_a_removal_leaves_only_the_marker_and_the_counter(removal) -> None:
    store, other, session = await _stored_session()
    assert await other.is_removed(session.session_id) is False
    await _remove(store, session, removal)
    assert await other.get_session(session.session_id) is None and await other.is_removed(session.session_id) is True
    marker, keys = marker_key("removal", session.session_id), await other._client.keys("*")
    other_key = marker_key("erasure", session.user_id) if removal == "erase" else store._user_count_key(session.user_id)
    assert set(keys) == {marker, other_key}
    assert 0 < await other._client.ttl(marker) <= REMOVED_MARKER_TTL_SECONDS == 7200
    value = await other._client.get(marker)
    assert str(session.session_id) not in marker + value and str(session.user_id) not in marker + value


# ---- Every write watches it ----

@WRITES
@REMOVALS
async def test_a_write_after_the_removal_is_refused_and_writes_nothing(removal, write) -> None:
    store, other, session = await _stored_session()
    await _remove(other, session, removal)
    before = sorted(await other._client.keys("*"))
    for version in (session.version, 0):  # 0: the caller takes the key for an expired one
        session.version = version
        with pytest.raises(SessionRemoved) as error:
            await getattr(store, write)(session)
        assert (session.version, error.value.session_id) == (version, session.session_id)
    assert sorted(await other._client.keys("*")) == before


@WRITES
@REMOVALS
@pytest.mark.parametrize("key", ["live", "expired"])
async def test_a_removal_at_the_exec_of_a_write_wins(key, removal, write) -> None:
    store, other, session = await _stored_session()
    if key == "expired":
        await other._client.delete(store._session_key(session.session_id))
        session.version = 0

    async def _removal() -> None:
        if removal == "remove":
            assert await other.remove_session(session.session_id, 1) is None
        else:
            await _remove(other, session, removal)
    _at_exec(store, _removal)
    if write == "try_save_session":  # a conflict first; the next try is refused
        assert await store.try_save_session(session) is False
    with pytest.raises(SessionRemoved):
        await getattr(store, write)(session)
    assert await other.get_session(session.session_id) is None


async def test_a_plain_save_that_meets_another_write_lands_after_it_and_counts_the_session_once() -> None:
    server = fakeredis.FakeServer()
    store, other, session = _store(server), _store(server), _session()

    async def _other_write() -> None:
        await other.save_session(SessionState(session_id=session.session_id, user_id=session.user_id, version=7))
    _at_exec(store, _other_write)
    await store.save_session(session)
    assert (await other.get_session(session.session_id)).version == 0
    assert await other.get_session_count(session.user_id) == 1


# ---- The removal is one atomic step ----

async def test_a_removal_with_another_version_returns_the_stored_copy_and_changes_nothing() -> None:
    store, other, session = await _stored_session()
    newer = await other.get_session(session.session_id)
    newer.current_risk, newer.safety_flags = RiskLevel.CRITICAL, ["suicidal_ideation"]
    await other.save_session_cas_merge(newer)
    before = await other.get_session(session.session_id)
    assert await store.remove_session(session.session_id, session.version) == before
    assert await other.get_session(session.session_id) == before and not await other.is_removed(session.session_id)
    assert await other.get_active_sessions(session.user_id) == [before]
    assert await store.remove_session(session.session_id, before.version) is None
    assert await other.is_removed(session.session_id)


@pytest.mark.parametrize("last", [False, True], ids=["removal-first", "write-first"])
async def test_a_write_and_a_removal_that_meet_leave_no_third_case(last) -> None:
    """The write commits before the EXEC of the removal: the removal sees it. Or the other way round: it is refused."""
    store, other, session = await _stored_session()
    turn = await other.get_session(session.session_id)
    turn.current_risk = RiskLevel.CRITICAL
    if last:
        _at_exec(store, lambda: other.save_session_cas_merge(turn))
        seen = await store.remove_session(session.session_id, session.version)
        assert (seen.version, seen.current_risk) == (2, RiskLevel.CRITICAL)
        assert (await other.get_session(session.session_id)).current_risk == RiskLevel.CRITICAL
        return
    _at_exec(other, lambda: store.remove_session(session.session_id, session.version))
    with pytest.raises(SessionRemoved):
        await other.save_session_cas_merge(turn)
    assert await store.get_session(session.session_id) is None


async def test_an_absent_key_is_removed_as_well_and_a_second_removal_changes_nothing() -> None:
    store, other, session = await _stored_session()
    await other._client.delete(store._session_key(session.session_id))
    for _ in range(2):
        assert await store.remove_session(session.session_id, session.version) is None
        assert await other.is_removed(session.session_id)


async def test_an_equal_version_of_another_write_is_not_taken_for_the_same_state() -> None:
    """The key was lost and created again by another worker, so its versions started again."""
    store, other, session = await _stored_session()
    await other._client.flushall()
    again = _session(session_id=session.session_id, current_risk=RiskLevel.CRITICAL)
    await other.save_session_cas_merge(again)
    assert again.version == session.version
    seen = await store.remove_session(session.session_id, session.version, written_at=session.updated_at)
    assert seen.current_risk == RiskLevel.CRITICAL and not await other.is_removed(session.session_id)
    assert await store.remove_session(session.session_id, seen.version, written_at=seen.updated_at) is None


async def test_a_removal_of_any_version_takes_also_a_copy_that_cannot_be_read() -> None:
    store, other, session = await _stored_session()
    key = store._session_key(session.session_id)
    data = json.loads(await other._client.get(key))
    data.update(current_phase="a_later_release", current_risk="SEVERE?")
    del data["treatment_plan_id"]
    await other._client.set(key, json.dumps(data))
    _at_exec(store, lambda: other._client.expire(key, 60))  # changed in between: it looks again
    assert await store.remove_session(session.session_id) is None
    assert await other._client.get(key) is None and await other.is_removed(session.session_id)
    assert (await other.raise_removed(session.session_id, RiskLevel.NONE, []))[0] == RiskLevel.HIGH


async def test_a_removal_that_never_converges_fails_and_leaves_the_session() -> None:
    store, other, session = await _stored_session()
    client, pipeline = store._client, store._client.pipeline

    def _always_overtaken(*args, **kwargs):
        pipe = pipeline(*args, **kwargs)
        _once(pipe, "execute", before=lambda: other._client.expire(store._session_key(session.session_id), 60))
        return pipe
    client.pipeline = _always_overtaken
    with pytest.raises(RuntimeError, match="did not converge"):
        await store.remove_session(session.session_id)
    assert await other.get_session(session.session_id) is not None and not await other.is_removed(session.session_id)


# ---- The marker keeps the highest risk that anybody knows of the removed session ----

async def test_the_marker_starts_with_the_risk_of_the_stored_copy_and_only_goes_up() -> None:
    store, other, session = await _stored_session(
        current_risk=RiskLevel.ELEVATED, safety_flags=["self_harm", "crisis_keyword: PHI-MARK"])
    await store.remove_session(session.session_id, session.version)
    marker = marker_key("removal", session.session_id)
    await store._client.expire(marker, 100)
    assert await other.raise_removed(session.session_id, RiskLevel.NONE, []) == (RiskLevel.ELEVATED, ["self_harm"])
    assert await other.raise_removed(session.session_id, RiskLevel.CRITICAL, ["suicidal_ideation"]) == (
        RiskLevel.CRITICAL, ["self_harm", "suicidal_ideation"])
    assert await store.raise_removed(session.session_id, RiskLevel.LOW, ["self_harm"]) == (
        RiskLevel.CRITICAL, ["self_harm", "suicidal_ideation"])
    assert 0 < await store._client.ttl(marker) <= 100  # what comes late does not prolong it
    assert "PHI-MARK" not in await store._client.get(marker)


async def test_the_marker_tells_whose_session_it_was_without_an_id() -> None:
    store, other, session = await _stored_session()
    assert await other.is_owner(session.session_id, session.user_id) is None  # not removed
    await store.remove_session(session.session_id, session.version)
    await store.raise_removed(session.session_id, RiskLevel.HIGH, ["self_harm"])
    assert await other.is_owner(session.session_id, session.user_id) is True
    assert await other.is_owner(session.session_id, uuid4()) is False
    value = await other._client.get(marker_key("removal", session.session_id))
    # Not even the hash of an id: who knows only the user cannot find the marker.
    assert sha256(str(session.user_id).encode()).hexdigest() not in value


@pytest.mark.parametrize("removal", ["expired", "delete"])
async def test_a_marker_that_does_not_know_the_owner_says_so(removal) -> None:
    store, other, session = await _stored_session()
    if removal == "expired":
        await other._client.delete(store._session_key(session.session_id))
        await store.remove_session(session.session_id, session.version)
    else:
        await store.delete_session(session.session_id)
    assert await other.is_owner(session.session_id, session.user_id) is None


async def test_two_workers_that_raise_the_marker_together_keep_both() -> None:
    store, other, session = await _stored_session()
    await store.remove_session(session.session_id, session.version)
    _at_exec(store, lambda: other.raise_removed(session.session_id, RiskLevel.CRITICAL, ["suicidal_ideation"]))
    assert await store.raise_removed(session.session_id, RiskLevel.ELEVATED, ["self_harm"]) == (
        RiskLevel.CRITICAL, ["suicidal_ideation", "self_harm"])


@pytest.mark.parametrize("removal", ["delete", "erase"])
async def test_the_marker_of_an_erased_session_holds_no_clinical_data_and_never_gets_any(removal) -> None:
    store, other, session = await _stored_session(current_risk=RiskLevel.CRITICAL, safety_flags=["self_harm"])
    await _remove(store, session, removal)
    assert await other.raise_removed(session.session_id, RiskLevel.CRITICAL, ["self_harm"]) is None
    assert await other.remove_session(session.session_id, 1) is None  # an end that overlapped it adds nothing either
    assert await other._client.get(marker_key("removal", session.session_id)) == ""


async def test_a_key_that_an_older_release_wrote_beside_the_marker_goes_and_the_marker_stays_as_it_is() -> None:
    """During a deployment a worker that knows no marker can still store its cached session."""
    store, other, session = await _stored_session(current_risk=RiskLevel.CRITICAL, safety_flags=["self_harm"])
    key = store._session_key(session.session_id)
    written = await other._client.get(key)
    await store.delete_session(session.session_id)
    await other._client.set(key, written)
    assert await store.remove_session(session.session_id) is None
    assert await other._client.get(key) is None
    assert await other._client.get(marker_key("removal", session.session_id)) == ""


@pytest.mark.parametrize("when", ["before", "at-exec"])
async def test_raising_a_marker_that_has_expired_creates_none(when) -> None:
    store, other, session = await _stored_session()
    marker = marker_key("removal", session.session_id)
    if when == "at-exec":
        await store.remove_session(session.session_id, session.version)
        _at_exec(store, lambda: other._client.delete(marker))
    assert await store.raise_removed(session.session_id, RiskLevel.HIGH, ["self_harm"]) == (RiskLevel.HIGH, ["self_harm"])
    assert await other._client.get(marker) is None
