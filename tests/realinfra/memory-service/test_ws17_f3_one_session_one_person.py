"""WS-17.F3 on the migrated schema as solace_app under RLS: a session id belongs to one person only, and records that
could not be screened are screened again."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from structlog.testing import capture_logs

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain import service as service_module
from services.orchestrator_service.src.events import session_uuid
from solace_clinical.phrases import load_phrase_set
from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

CATEGORY = "suicidal_ideation"


def _service(phi_codec):
    return memory_main.build_memory_service(
        SimpleNamespace(pg_pool=object(), redis=None, phi_codec=phi_codec, event_plane=None), memory_main.SETTINGS)


def _crisis() -> str:
    return next(p.text for p in load_phrase_set().positive if p.categories == {CATEGORY})


async def test_ws17_f3_two_people_with_the_same_session_label_both_get_a_summary_and_facts(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    first, second = await seed_users(2)
    service = _service(phi_codec)
    shared = session_uuid("visit-1")
    turns = ("i work as a synthetic gardener", "synthetic two", "synthetic three", "synthetic four")
    for user_id in (first, second):
        with acting_as_user(user_id):
            for text in turns:
                await service.add_message(user_id=user_id, session_id=shared, role="user", content=text,
                                          emotion_detected=None, importance_override=None, metadata={})
            await service.assemble_context(
                user_id=user_id, session_id=uuid4(), current_message=None, token_budget=2000, include_safety=True,
                include_therapeutic=True, retrieval_query=None, priority_topics=[], summarize_previous=True)
    await service.shutdown()  # waits for the consolidation that runs behind the context
    for user_id in (first, second):
        assert await superuser_conn.fetchval(
            "SELECT count(*) FROM session_summaries WHERE user_id = $1 AND session_id = $2", user_id, shared) == 1
        assert await superuser_conn.fetchval(
            "SELECT count(*) FROM memory_records WHERE user_id = $1 AND content_type = 'fact'", user_id) >= 1


# --- records that could not be screened ------------------------------------------------------------------------------


async def _unscreened(service, monkeypatch, user_id, text: str, *, role: str = "user", session_id=None):
    """Store a turn while the screen fails, as a fault of the screen leaves it."""
    with monkeypatch.context() as broken:
        broken.setattr(service_module, "screen_text", _raise)
        with acting_as_user(user_id):
            result = await service.add_message(user_id=user_id, session_id=session_id or uuid4(), role=role,
                                               content=text, emotion_detected=None, importance_override=None,
                                               metadata={})
    return result.message_id


def _raise(_text: str):
    raise RuntimeError("synthetic screen fault")


async def _fact(service, user_id, piece: str, source, *, record_id=None):
    """Store a fact that was taken from a message of session ``source`` while the screen failed."""
    record = service_module.MemoryRecord(
        record_id=record_id or uuid4(), user_id=user_id, tier="tier_5_semantic", content=piece, content_type="fact",
        retention_category="permanent", is_safety_critical=True,
        metadata={"crisis_source": "screen_error", "crisis_categories": [], "source_session_id": str(source)})
    with acting_as_user(user_id):
        await service._postgres_repo.store_memory_record(record)
    return record.record_id


async def _sweep(service) -> tuple[dict, list[dict]]:
    """Run one pass to its end: its closing line and every line."""
    with capture_logs() as logs:
        service.start_crisis_rescreen()
        await service._rescreen
    [finished] = [entry for entry in logs if entry["event"] == "crisis_rescreen_finished"]
    return finished, logs


async def _stored(superuser_conn, phi_codec, record_id, user_id) -> SimpleNamespace:
    row = await superuser_conn.fetchrow(
        "SELECT content, record_metadata::text AS meta, encryption_key_id, is_safety_critical, retention_category "
        "FROM memory_records WHERE id = $1", record_id)
    meta = json.loads(phi_codec.decrypt(row["meta"].strip('"'), field="memory_records.record_metadata",
                                        owner_id=user_id))
    return SimpleNamespace(row=row, meta=meta, safety=row["is_safety_critical"],
                           content=phi_codec.decrypt(row["content"], field="memory_records.content", owner_id=user_id))


async def test_ws17_f3_the_sweep_screens_again_what_could_not_be_screened(
        cpm_default, seed_users, phi_codec, superuser_conn, monkeypatch) -> None:
    first, second = await seed_users(2)
    service = _service(phi_codec)
    crisis = await _unscreened(service, monkeypatch, first, _crisis())
    ordinary = await _unscreened(service, monkeypatch, first, "synthetic ordinary note")
    other = await _unscreened(service, monkeypatch, second, _crisis())
    with acting_as_user(first):
        assert await service._crisis_history(first) is None  # left out while unscreened

    # Small steps: one user and one record at a time
    monkeypatch.setattr(service_module, "_RESCREEN_USERS", 1)
    monkeypatch.setattr(service_module, "_RESCREEN_RECORDS", 1)
    monkeypatch.setattr(service_module, "_RESCREEN_PAUSE_SECONDS", 0)
    with capture_logs() as logs:
        service.start_crisis_rescreen()
        await service._rescreen

    for record_id, user_id in ((crisis, first), (other, second)):
        stored = await _stored(superuser_conn, phi_codec, record_id, user_id)
        assert stored.safety is True
        assert stored.meta["crisis_source"] == "lexicon" and stored.meta["crisis_categories"] == [CATEGORY]
        assert stored.row["content"].startswith("enc:v1:") and stored.row["meta"].startswith('"enc:v1:')
        assert stored.row["encryption_key_id"] == phi_codec.active_key_id
        assert stored.content == _crisis()
    cleared = await _stored(superuser_conn, phi_codec, ordinary, first)
    assert cleared.safety is False
    assert "crisis_source" not in cleared.meta and cleared.meta["role"] == "user"
    assert cleared.row["retention_category"] == "permanent"  # memory keeps too much rather than too little
    with acting_as_user(first):
        assert CATEGORY in await service._crisis_history(first)
    [finished] = [entry for entry in logs if entry["event"] == "crisis_rescreen_finished"]
    assert finished["unscreened"] >= 3 and finished["failed_users"] == 0
    assert _crisis() not in repr(logs)

    with capture_logs() as logs:
        service.start_crisis_rescreen()
        await service._rescreen
    [finished] = [entry for entry in logs if entry["event"] == "crisis_rescreen_finished"]
    assert (finished["marked"], finished["cleared"]) == (0, 0)


async def test_ws17_f3_a_record_that_still_cannot_be_screened_stays_as_it_is(
        cpm_default, seed_users, phi_codec, superuser_conn, monkeypatch) -> None:
    (user_id,) = await seed_users(1)
    service = _service(phi_codec)
    record_id = await _unscreened(service, monkeypatch, user_id, "synthetic ordinary note")
    before = await superuser_conn.fetchrow("SELECT * FROM memory_records WHERE id = $1", record_id)
    monkeypatch.setattr(service_module, "screen_text", _raise)
    with capture_logs() as logs:
        service.start_crisis_rescreen()
        await service._rescreen
    assert await superuser_conn.fetchrow("SELECT * FROM memory_records WHERE id = $1", record_id) == before
    [finished] = [entry for entry in logs if entry["event"] == "crisis_rescreen_finished"]
    assert finished["left"] >= 1
    assert any(e["event"] == "crisis_screen_failed" and e["record_id"] == str(record_id) for e in logs)


async def test_ws17_f3_a_fact_of_a_crisis_message_is_not_cleared_by_its_own_words(
        cpm_default, seed_users, phi_codec, superuser_conn, monkeypatch) -> None:
    """A fact is a piece of a message: the message decides, and without it the fact stays marked."""
    (user_id,) = await seed_users(1)
    service = _service(phi_codec)
    session_id, piece = uuid4(), "i work as a synthetic gardener"
    text = f"{piece}. {_crisis()}"
    await _unscreened(service, monkeypatch, user_id, text, session_id=session_id)

    quoted, orphan, odd = [await _fact(service, user_id, piece, source)
                           for source in (session_id, uuid4(), "not-an-id")]
    with capture_logs() as logs:
        service.start_crisis_rescreen()
        await service._rescreen
    [finished] = [entry for entry in logs if entry["event"] == "crisis_rescreen_finished"]
    assert finished["failed_users"] == 0

    stored = await _stored(superuser_conn, phi_codec, quoted, user_id)
    assert stored.safety is True and stored.meta["crisis_categories"] == [CATEGORY]
    assert stored.meta["source_session_id"] == str(session_id)
    for record_id in (orphan, odd):
        kept = await _stored(superuser_conn, phi_codec, record_id, user_id)
        assert kept.safety is True and kept.meta["crisis_source"] == "screen_error"


async def test_ws17_f3_a_fact_is_cleared_by_the_words_of_its_user_only(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    """A user message that screens clean clears its fact; a turn of the assistant or the system never does."""
    (user_id,) = await seed_users(1)
    service = _service(phi_codec)
    piece = "i work as a synthetic gardener"
    facts = {}
    for role in ("user", "assistant", "system"):
        session_id = uuid4()
        with acting_as_user(user_id):
            await service.add_message(user_id=user_id, session_id=session_id, role=role, content=f"{piece}.",
                                      emotion_detected=None, importance_override=None, metadata={})
        facts[role] = await _fact(service, user_id, piece, session_id)

    finished, _ = await _sweep(service)
    assert (finished["marked"], finished["cleared"], finished["left"]) == (0, 1, 2)
    cleared = await _stored(superuser_conn, phi_codec, facts["user"], user_id)
    assert cleared.safety is False and "crisis_source" not in cleared.meta
    for role in ("assistant", "system"):
        kept = await _stored(superuser_conn, phi_codec, facts[role], user_id)
        assert kept.safety is True and kept.meta["crisis_source"] == "screen_error"


@pytest.mark.parametrize("fault", ["its session cannot be read", "it cannot be written"])
async def test_ws17_f3_a_record_that_fails_holds_up_no_later_record_of_its_user(
        cpm_default, seed_users, phi_codec, superuser_conn, monkeypatch, fault) -> None:
    (user_id,) = await seed_users(1)
    service = _service(phi_codec)
    session_id, piece = uuid4(), "i work as a synthetic gardener"
    with acting_as_user(user_id):
        await service.add_message(user_id=user_id, session_id=session_id, role="user", content=piece,
                                  emotion_detected=None, importance_override=None, metadata={})
        other = await service.add_message(user_id=user_id, session_id=session_id, role="user",
                                          content="synthetic other turn", emotion_detected=None,
                                          importance_override=None, metadata={})
    # The records are taken in id order: this one comes first
    failing = await _fact(service, user_id, piece, session_id, record_id=UUID(int=uuid4().int >> 16))
    later = await _unscreened(service, monkeypatch, user_id, _crisis())
    assert failing < later
    if fault == "it cannot be written":
        rewrite = service._postgres_repo.rewrite_crisis_mark

        async def _refused(record):
            if record.record_id == failing:
                raise RuntimeError(piece)
            return await rewrite(record)

        monkeypatch.setattr(service._postgres_repo, "rewrite_crisis_mark", _refused)
    else:
        await superuser_conn.execute("UPDATE memory_records SET content = 'enc:v1:broken' WHERE id = $1",
                                     other.message_id)
    before = await superuser_conn.fetchrow("SELECT * FROM memory_records WHERE id = $1", failing)

    finished, logs = await _sweep(service)

    stored = await _stored(superuser_conn, phi_codec, later, user_id)
    assert stored.meta["crisis_source"] == "lexicon" and stored.meta["crisis_categories"] == [CATEGORY]
    with acting_as_user(user_id):
        assert CATEGORY in await service._crisis_history(user_id)
    assert await superuser_conn.fetchrow("SELECT * FROM memory_records WHERE id = $1", failing) == before
    assert (finished["marked"], finished["failed_records"], finished["failed_users"]) == (1, 1, 0)
    [failed] = [entry for entry in logs if entry["event"] == "crisis_rescreen_record_failed"]
    assert (failed["user_id"], failed["record_id"]) == (str(user_id), str(failing))
    assert failed["error_type"] in ("MemoryPersistenceError", "RuntimeError")
    assert piece not in repr(logs)


async def test_ws17_f3_a_user_whose_records_cannot_be_read_holds_up_no_other(
        cpm_default, seed_users, phi_codec, superuser_conn, monkeypatch) -> None:
    broken, sound = sorted(await seed_users(2))  # the users are taken in id order
    service = _service(phi_codec)
    unread, screened = [await _unscreened(service, monkeypatch, user_id, _crisis()) for user_id in (broken, sound)]
    read = service._postgres_repo.get_safety_critical_records

    async def _cut(user_id, **page):
        if user_id == broken:
            raise ConnectionError("synthetic cut")
        return await read(user_id, **page)

    monkeypatch.setattr(service._postgres_repo, "get_safety_critical_records", _cut)
    finished, logs = await _sweep(service)

    assert (finished["marked"], finished["failed_users"]) == (1, 1)
    assert (await _stored(superuser_conn, phi_codec, screened, sound)).meta["crisis_source"] == "lexicon"
    assert (await _stored(superuser_conn, phi_codec, unread, broken)).meta["crisis_source"] == "screen_error"
    [failed] = [entry for entry in logs if entry["event"] == "crisis_rescreen_user_failed"]
    assert (failed["user_id"], failed["error_type"]) == (str(broken), "ConnectionError")


async def test_ws17_f3_shutdown_stops_a_running_sweep(cpm_default, seed_users, phi_codec, monkeypatch) -> None:
    await seed_users(2)
    service = _service(phi_codec)
    monkeypatch.setattr(service_module, "_RESCREEN_USERS", 1)
    monkeypatch.setattr(service_module, "_RESCREEN_PAUSE_SECONDS", 3600)
    service.start_crisis_rescreen()
    await service.shutdown()
    assert service._rescreen.done()


# --- the profile ------------------------------------------------------------------------------------------------------


async def test_ws17_f3_the_profile_counts_every_session_not_only_those_it_reads(
        cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    service = _service(phi_codec)
    oldest = datetime.now(UTC) - timedelta(days=30)
    with acting_as_user(user_id):
        for number in range(4):
            await service._postgres_repo.store_session_summary({
                "session_id": uuid4(), "user_id": user_id, "session_number": number + 1,
                "summary_text": "synthetic summary", "session_date": oldest + timedelta(days=number)})
        profile = await service.get_user_profile(user_id, False, True, session_limit=2)
    assert profile.total_sessions == 4
    assert profile.first_session_date == oldest
    assert profile.last_session_date == oldest + timedelta(days=3)
    assert len(profile.recent_sessions) == 2
