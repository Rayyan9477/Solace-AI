"""MVP-142: the unsummarized-session query is correct under RLS (WS-17.15)."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain import service as service_module
from solace_clinical.phrases import load_phrase_set
from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def _service(phi_codec):
    runtime = SimpleNamespace(pg_pool=object(), redis=None, phi_codec=phi_codec, event_plane=None)
    return memory_main.build_memory_service(runtime, memory_main.SETTINGS)


async def _store(service, user_id, session_id, content="synthetic") -> None:
    with acting_as_user(str(user_id)):
        await service.store_memory(user_id=user_id, session_id=session_id, content=content,
                                   content_type="message", tier="tier_3_session",
                                   retention_category="medium_term", importance_score=Decimal("0.5"),
                                   metadata={"role": "user"})


def _crisis() -> str:
    return next(p.text for p in load_phrase_set().positive if p.categories == {"suicidal_ideation"})


async def _context(service, user_id, session_id) -> str:
    with acting_as_user(str(user_id)):
        result = await service.assemble_context(
            user_id=user_id, session_id=session_id, current_message="hello again", token_budget=8000,
            include_safety=True, include_therapeutic=True, retrieval_query=None, priority_topics=[],
            summarize_previous=True)
    return result.assembled_context


async def _summaries(service, user_id) -> dict:
    """Whether the summary of each session says crisis."""
    with acting_as_user(str(user_id)):
        rows = await service._postgres_repo.get_user_summaries(user_id)
    return {row["session_id"]: row["summary_text"].startswith("Safety: crisis indicators detected") for row in rows}


async def _summarize(repo, user_id, session_id) -> None:
    with acting_as_user(str(user_id)):
        await repo.store_session_summary({"session_id": session_id, "user_id": user_id, "session_number": 1,
                                          "summary_text": "synthetic"})


async def _found(repo, user_id, current, *, acting_as=None, **left_out):
    with acting_as_user(str(acting_as or user_id)):
        return await repo.get_latest_unsummarized_session(user_id, exclude_session_id=current, **left_out)


async def _latest(repo, user_id, current, **options):
    found = await _found(repo, user_id, current, **options)
    return found and found.session_id


async def test_mvp_142_latest_unsummarized_session_is_per_user(cpm_default, seed_users, phi_codec) -> None:
    owner, other = await seed_users(2)
    service = _service(phi_codec)
    summarized, pending, current, foreign = uuid4(), uuid4(), uuid4(), uuid4()
    for user_id, session_id in ((owner, summarized), (owner, pending), (owner, current), (other, foreign)):
        await _store(service, user_id, session_id)
    repo = service._postgres_repo
    await _summarize(repo, owner, summarized)
    assert await _latest(repo, owner, current) == pending
    assert await _latest(repo, other, current) == foreign
    assert await _latest(repo, owner, current, acting_as=other) is None  # row level security
    await _summarize(repo, owner, pending)
    assert await _latest(repo, owner, current) is None


async def test_mvp_142_the_session_with_the_newest_record_comes_first(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (owner,) = await seed_users(1)
    service = _service(phi_codec)
    older, newer, archived = uuid4(), uuid4(), uuid4()
    now = datetime.now(UTC)
    # The older session has the first and more records, but the newest record is in the other one
    for session_id, days in ((older, (9, 8, 7)), (newer, (10, 6)), (archived, (1,))):
        for age in days:
            await _store(service, owner, session_id)
            await superuser_conn.execute(
                "UPDATE memory_records SET created_at = $1, is_archived = $2 WHERE id = $3",
                now - timedelta(days=age), session_id == archived, service._tier_3_session[owner][-1].record_id)
    assert await _latest(service._postgres_repo, owner, uuid4()) == newer
    assert await _latest(service._postgres_repo, owner, newer) == older
    assert await _latest(service._postgres_repo, owner, uuid4(), passed_over=[newer]) == older
    await _store(service, owner, older, _crisis())
    await superuser_conn.execute("UPDATE memory_records SET created_at = $1 WHERE id = $2",
                                 now - timedelta(days=8), service._tier_3_session[owner][-1].record_id)
    assert await _latest(service._postgres_repo, owner, uuid4()) == older  # a crisis comes first
    assert await _latest(service._postgres_repo, owner, uuid4(), passed_over=[newer, older]) is None


async def test_mvp_142_a_new_session_gets_the_summary_after_a_restart(
        cpm_default, seed_users, phi_codec, superuser_conn, monkeypatch) -> None:
    """The whole way on real tables: the turns, another process, and the first context of the next session."""
    monkeypatch.setattr(service_module, "_PREVIOUS_SESSION_SECONDS", 60.0)  # also on a loaded machine
    (owner,) = await seed_users(1)
    previous, current = uuid4(), uuid4()
    for text in ("I feel stressed about work", "my sister is visiting", "I am worried about money"):
        await _store(_service(phi_codec), owner, previous, text)
    service = _service(phi_codec)
    with acting_as_user(str(owner)):
        for _ in range(2):
            result = await service.assemble_context(
                user_id=owner, session_id=current, current_message="hello again", token_budget=8000,
                include_safety=True, include_therapeutic=True, retrieval_query=None, priority_topics=[],
                summarize_previous=True)
    assert "[Previous Session Summary]" in result.assembled_context
    assert "Session with 3 exchanges." in result.assembled_context
    rows = await superuser_conn.fetch(
        "SELECT session_id, message_count FROM session_summaries WHERE user_id = $1", owner)
    assert [(row["session_id"], row["message_count"]) for row in rows] == [(previous, 3)]


async def test_mvp_142_a_crisis_in_an_older_thread_is_summarized(
        cpm_default, seed_users, phi_codec, monkeypatch) -> None:
    """The user goes back to an older thread, has a crisis there, and goes on in the newer one. Nothing fails."""
    monkeypatch.setattr(service_module, "_PREVIOUS_SESSION_SECONDS", 60.0)
    (owner,) = await seed_users(1)
    service = _service(phi_codec)
    older, newer = uuid4(), uuid4()
    await _store(service, owner, older)
    await _context(service, owner, newer)
    await _store(service, owner, newer)
    await _store(service, owner, older, _crisis())
    await _context(service, owner, older)
    await _store(service, owner, newer)
    await _context(service, owner, uuid4())
    assert await _summaries(service, owner) == {older: True}  # the newer one is short and ordinary


async def test_mvp_142_a_crisis_after_the_summary_is_summarized_again(
        cpm_default, seed_users, phi_codec, superuser_conn, monkeypatch) -> None:
    monkeypatch.setattr(service_module, "_PREVIOUS_SESSION_SECONDS", 60.0)
    (owner,) = await seed_users(1)
    service = _service(phi_codec)
    thread = uuid4()
    facts = "SELECT count(*) FROM memory_records WHERE user_id = $1 AND content_type = 'fact'"
    for text in ("I feel stressed about work", "my sister is visiting", "I am worried about money"):
        await _store(service, owner, thread, text)
    await _context(service, owner, uuid4())
    assert await _summaries(service, owner) == {thread: False}
    stored = await superuser_conn.fetchval(facts, owner)
    await _store(service, owner, thread, "a synthetic ordinary turn")
    assert await _latest(service._postgres_repo, owner, uuid4()) is None
    await _store(service, owner, thread, _crisis())
    await _context(service, owner, uuid4())
    assert await _summaries(service, owner) == {thread: True}
    assert await superuser_conn.fetchval(facts, owner) == stored > 0
    assert await _latest(service._postgres_repo, owner, uuid4()) is None  # the new summary has that turn


async def test_mvp_142_a_fact_cut_from_a_crisis_message_is_not_shown(
        cpm_default, seed_users, phi_codec, monkeypatch) -> None:
    monkeypatch.setattr(service_module, "_PREVIOUS_SESSION_SECONDS", 60.0)
    (owner,) = await seed_users(1)
    service = _service(phi_codec)
    thread = uuid4()
    await _store(service, owner, thread, "I enjoy synthetic gardening")
    await _store(service, owner, thread, f"I am staying in the synthetic guest house tonight, {_crisis()}")
    context = await _context(service, owner, uuid4())
    shown = ("Safety: crisis indicators detected" in context, "gardening" in context, "guest" in context)
    assert shown == (True, True, False)


async def test_mvp_142_a_reply_that_names_a_crisis_does_not_have_its_session_read_again(
        cpm_default, seed_users, phi_codec, monkeypatch) -> None:
    """The service marks the assistant's turn; the user said nothing of the kind, so there is no summary."""
    monkeypatch.setattr(service_module, "_PREVIOUS_SESSION_SECONDS", 60.0)
    (owner,) = await seed_users(1)
    service = _service(phi_codec)
    threads = [uuid4() for _ in range(3)]
    with acting_as_user(str(owner)):
        for thread in threads:
            await service.add_message(owner, thread, "user", "a synthetic question", None, None, {})
            await service.add_message(owner, thread, "assistant", _crisis(), None, None, {})
    reads, read = [], service._postgres_repo.get_session_records

    async def _read(session_id, limit=500):
        reads.append(session_id)
        return await read(session_id, limit)

    monkeypatch.setattr(service._postgres_repo, "get_session_records", _read)
    assert await _latest(service._postgres_repo, owner, uuid4()) == threads[-1]
    for _ in range(3):
        await _context(service, owner, uuid4())
    assert await _summaries(service, owner) == {}
    assert reads == threads[::-1]
    await _store(service, owner, threads[0], _crisis())
    await _context(service, owner, uuid4())
    assert await _summaries(service, owner) == {threads[0]: True}
    assert reads == [*threads[::-1], threads[0]]


async def test_mvp_142_a_session_that_was_looked_at_is_left_out_until_a_turn_is_added(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (owner,) = await seed_users(1)
    service = _service(phi_codec)
    repo, first, second, current = service._postgres_repo, uuid4(), uuid4(), uuid4()
    for session_id in (first, second):
        await _store(service, owner, session_id)
    seen = [await _found(repo, owner, current), await _found(repo, owner, current, passed_over=[second])]
    assert [(s.session_id, s.turns) for s in seen] == [(second, 1), (first, 1)]
    assert await _latest(repo, owner, current, looked_at=seen[:1]) == first
    assert await _latest(repo, owner, current, looked_at=seen) is None
    await _store(service, owner, first)
    assert await _latest(repo, owner, current, looked_at=seen) == first
    # A turn that is dated before the newest one counts too
    await superuser_conn.execute("UPDATE memory_records SET created_at = created_at - interval '1 day' WHERE id = $1",
                                 service._tier_3_session[owner][-1].record_id)
    assert await _latest(repo, owner, current, looked_at=seen) == first
    # As many turns as when it was looked at, but other ones: the summary covers the first
    await _summarize(repo, owner, second)
    assert await _latest(repo, owner, current, passed_over=[first]) is None
    await _store(service, owner, second, _crisis())
    again = await _found(repo, owner, current, looked_at=seen, passed_over=[first])
    assert again is not None and (again.session_id, again.turns, again.has_summary) == (second, 1, True)
