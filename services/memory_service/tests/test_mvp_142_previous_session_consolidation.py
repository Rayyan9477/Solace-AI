"""MVP-142/MVP-148: sessions are consolidated and summaries flag crisis (WS-17.15).

Crisis phrases come from the shared synthetic set by category and place, and the assertions compare
values taken out first, so a failure does not print them.
"""
from __future__ import annotations

import asyncio
import re
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.memory_service.src.domain import consolidation as consolidation_module
from services.memory_service.src.domain import service as service_module
from services.memory_service.src.domain.consolidation import ConsolidationPipeline, SummaryResult
from services.memory_service.src.domain.context_assembler import ContextAssembler
from services.memory_service.src.domain.models import (
    MemoryPersistenceError,
    MemoryServiceSettings,
    SessionState,
)
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure.postgres_repo import PostgresRepository, UnsummarizedSession
from solace_clinical import CATEGORIES, LEXICON_VERSION
from solace_clinical.lexicon import load_lexicon
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel

NOW = datetime(2026, 10, 2, tzinfo=UTC)
MARKER = "SYNTHETIC-PHI-MARKER"
ORDINARY = ("I feel stressed about work", "my sister is visiting", "I am worried about money",
            "I have been sleeping badly")
RETAINED = ("permanent", Decimal("1.0"), True)
SENTENCE = re.compile(r"\ASafety: crisis indicators detected \(categories: ([a-z_, ]+); highest level: ([A-Za-z]+)\)\. ")


def _phrase(category: str, place: int = 0) -> str:
    return [p.text for p in load_phrase_set().positive if p.categories == {category}][place]


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The first load costs many CPU seconds, so no test pays for it."""
    load_lexicon()


@pytest.fixture(autouse=True)
def _patient_context(monkeypatch) -> None:
    """A loaded machine must not turn into a context that did not wait; the test of the limit sets its own."""
    monkeypatch.setattr(service_module, "_PREVIOUS_SESSION_SECONDS", 60.0)


@dataclass
class _Rec:
    content: str
    role: str | None
    metadata: dict[str, Any] = field(default_factory=dict)
    is_safety_critical: bool = False

    def __post_init__(self) -> None:
        self.metadata = {**self.metadata, **({} if self.role is None else {"role": self.role})}


def _row(user_id, session_id, content, *, role="user", minutes=0, **overrides) -> dict:
    at = NOW + timedelta(minutes=minutes)
    return {"id": uuid4(), "user_id": user_id, "session_id": session_id, "tier": "tier_3_session",
            "content": content, "content_type": "message", "retention_category": "medium_term",
            "importance_score": 0.5, "emotional_valence": None, "record_metadata": {"role": role},
            "retention_strength": 1.0, "is_safety_critical": False, "created_at": at, "accessed_at": at, **overrides}


class _Repo:
    """One earlier session of the user; ``add`` gives them another one, or more turns in one.

    ``fail_on`` names a call that raises, ``hang_on`` one that waits at ``gate``.

    It has no decay method: a lazy consolidation that decays would fail here.
    """

    def __init__(self, user_id, previous_session, texts=ORDINARY) -> None:
        self.previous_session, self.user_id = previous_session, user_id
        self.rows = [_row(user_id, previous_session, text, minutes=i) for i, text in enumerate(texts)]
        self.summaries: list[dict] = []
        self.facts: list[dict] = []
        self.records: list = []
        self.searches: list[tuple] = []
        self.session_reads: list[tuple] = []
        self.fail_on = self.hang_on = None
        self.gate = asyncio.Event()

    async def _call(self, name: str) -> None:
        if name == self.hang_on:
            await self.gate.wait()
        if name == self.fail_on:
            raise RuntimeError(f"rejected: {MARKER}")

    def add(self, session_id, texts, *, at, crisis=False) -> None:
        """Turns of the user from minute ``at``; ``crisis`` is the mark that the service gives a stored crisis turn."""
        self.rows += [_row(self.user_id, session_id, text, minutes=at + i, is_safety_critical=crisis)
                      for i, text in enumerate(texts)]

    async def get_latest_unsummarized_session(self, user_id, *, exclude_session_id, passed_over=(), looked_at=()):
        """What the query does; the real one is tested in tests/realinfra/memory-service."""
        if not passed_over:
            self.searches.append((user_id, exclude_session_id))
        await self._call("get_latest_unsummarized_session")
        dates = {s["session_id"]: s["session_date"] for s in self.summaries}
        found: dict = {}
        for row in self.rows:
            session = row["session_id"]
            if row["user_id"] != user_id or session in (exclude_session_id, *passed_over) or (
                    session in dates and not (row["is_safety_critical"] and row["created_at"] > dates[session])):
                continue
            crisis, newest, turns = found.get(session, (False, row["created_at"], 0))
            found[session] = crisis or row["is_safety_critical"], max(newest, row["created_at"]), turns + 1
        seen = {(s.session_id, s.turns, s.newest) for s in looked_at}
        # Nothing of another user goes into the call
        assert {s.session_id for s in looked_at} <= {row["session_id"] for row in self.rows if row["user_id"] == user_id}
        found = {s: (crisis, newest, turns) for s, (crisis, newest, turns) in found.items()
                 if (s, turns, newest) not in seen}
        if not found:
            return None
        session = max(found, key=found.__getitem__)
        crisis, newest, turns = found[session]
        return UnsummarizedSession(session, crisis, session in dates, turns, newest)

    async def get_session_records(self, session_id, limit=500):
        self.session_reads.append((session_id, limit))
        await self._call("get_session_records")
        return [row for row in self.rows if row["session_id"] == session_id][:limit]

    async def store_session_summary(self, data):
        await self._call("store_session_summary")
        self.summaries = [s for s in self.summaries if s["session_id"] != data["session_id"]] + [data]

    async def store_user_fact(self, data):
        await self._call("store_user_fact")
        self.facts.append(data)

    async def store_memory_record(self, record): self.records.append(record)
    async def get_user_records(self, user_id, **kwargs): return []
    async def get_user_facts(self, user_id, **kwargs): return []
    async def get_safety_critical_categories(self, user_id): return ([], None)
    async def delete_user_data(self, user_id): return (0, 0, 0, 0)
    async def close(self): ...

    async def get_user_summaries(self, user_id, **kwargs):
        return [{"id": uuid4(), "retention_strength": 1.0, **s} for s in reversed(self.summaries)]


def _service(repo, **settings) -> MemoryService:
    return MemoryService(settings=MemoryServiceSettings(**settings), context_assembler=ContextAssembler(),
                         consolidation_pipeline=ConsolidationPipeline(), postgres_repo=repo)


async def _context(service, user_id, session_id) -> str:
    result = await service.assemble_context(
        user_id=user_id, session_id=session_id, current_message="hello again", token_budget=8000,
        include_safety=True, include_therapeutic=True, retrieval_query=None, priority_topics=[],
        summarize_previous=True)
    return result.assembled_context


# --- the previous session is consolidated when a new one asks for its context ------------------


async def test_mvp_142_previous_session_is_consolidated_when_a_new_session_starts() -> None:
    user_id, previous, current = uuid4(), uuid4(), uuid4()
    repo = _Repo(user_id, previous)
    context = await _context(_service(repo), user_id, current)  # decay is on in these settings
    assert [s["session_id"] for s in repo.summaries] == [previous]
    assert repo.facts and {f["source_session_id"] for f in repo.facts} == {previous}
    assert repo.searches == [(user_id, current)]
    # The same call already shows it
    assert repo.summaries[0]["summary_text"] in context


async def test_mvp_142_it_is_looked_for_once_in_each_session_of_each_user() -> None:
    user_id, other, sessions = uuid4(), uuid4(), (uuid4(), uuid4())
    repo = _Repo(user_id, uuid4())
    service = _service(repo)
    for user, session in ((user_id, sessions[0]), (user_id, sessions[0]), (user_id, sessions[1]),
                          (other, sessions[0]), (user_id, sessions[1])):
        await _context(service, user, session)
    assert repo.searches == [(user_id, sessions[0]), (user_id, sessions[1]), (other, sessions[0])]
    assert len(repo.summaries) == 1


@pytest.mark.parametrize("case", ["no-session", "switched-off"])
async def test_mvp_142_nothing_is_looked_for(case) -> None:
    user_id = uuid4()
    repo = _Repo(user_id, uuid4())
    service = _service(repo, enable_auto_consolidation=case != "switched-off")
    await _context(service, user_id, None if case == "no-session" else uuid4())
    assert repo.searches == [] and repo.summaries == []


async def test_mvp_142_two_new_sessions_at_once_consolidate_it_once() -> None:
    user_id = uuid4()
    repo = _Repo(user_id, uuid4())
    service = _service(repo)
    await asyncio.gather(*(_context(service, user_id, uuid4()) for _ in range(3)))
    assert len(repo.summaries) == 1
    contents = [f["content"] for f in repo.facts]
    assert contents and len(contents) == len(set(contents))


@pytest.mark.parametrize("failing", ["get_latest_unsummarized_session", "get_session_records",
                                     "store_session_summary"])
async def test_mvp_142_a_failure_costs_neither_the_context_nor_the_consolidation(failing) -> None:
    user_id, current = uuid4(), uuid4()
    repo = _Repo(user_id, uuid4())
    service = _service(repo)
    repo.fail_on = failing
    with capture_logs() as logs:
        assert "hello again" in await _context(service, user_id, current)
    assert repo.summaries == [] and repo.facts == []
    [line] = [entry for entry in logs if entry["event"] == "previous_session_not_consolidated"]
    assert line == {"event": "previous_session_not_consolidated", "log_level": "warning", "user_id": str(user_id),
                    "session_id": str(current), "error_type": "MemoryPersistenceError"}
    assert MARKER not in repr(logs)

    repo.fail_on = None
    await _context(service, user_id, current)  # the next message of the same session tries again
    assert len(repo.summaries) == 1


async def test_mvp_142_a_slow_consolidation_does_not_hold_up_the_context(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "_PREVIOUS_SESSION_SECONDS", 0.05)
    user_id = uuid4()
    repo = _Repo(user_id, uuid4())
    repo.hang_on = "store_session_summary"
    service = _service(repo)
    assert "hello again" in await asyncio.wait_for(_context(service, user_id, uuid4()), 5)
    assert repo.summaries == []
    # It goes on behind the context, and a stop of the service waits for it
    stop = asyncio.create_task(service.shutdown())
    await asyncio.sleep(0.05)
    assert not stop.done()
    repo.gate.set()
    await asyncio.wait_for(stop, 5)
    assert len(repo.summaries) == 1


async def test_mvp_142_another_users_open_session_is_left_alone() -> None:
    user_id, previous = uuid4(), uuid4()
    repo = _Repo(user_id, previous)
    service = _service(repo)
    service._active_sessions[previous] = SessionState(session_id=previous, user_id=uuid4())
    assert "hello again" in await _context(service, user_id, uuid4())
    assert repo.summaries == [] and repo.facts == []


async def test_mvp_142_the_sessions_seen_are_forgotten_with_the_user_and_bounded(monkeypatch) -> None:
    user_id, other, session_id = uuid4(), uuid4(), uuid4()
    repo = _Repo(user_id, None, ())
    service = _service(repo)
    await _context(service, user_id, session_id)
    await _context(service, other, session_id)
    await service.delete_user_data(user_id)
    assert not any(user_id in key for key in service._contexts_begun)
    assert (other, session_id) in service._contexts_begun
    monkeypatch.setattr(service_module, "_CONTEXTS_BEGUN", 3)
    for _ in range(5):
        await _context(service, user_id, uuid4())
    assert len(service._contexts_begun) == 3


async def test_mvp_142_an_erasure_that_comes_first_leaves_nothing_to_consolidate() -> None:
    user_id = uuid4()
    repo = _Repo(user_id, uuid4())
    service = _service(repo)
    async with service._erasing(user_id):
        waiting = asyncio.create_task(_context(service, user_id, uuid4()))
        await asyncio.sleep(0.05)
    await waiting
    assert repo.searches == [] and repo.summaries == [] and not service._contexts_begun


# --- a short session ---------------------------------------------------------------------------


async def test_mvp_142_a_short_ordinary_session_is_not_consolidated() -> None:
    user_id = uuid4()
    repo = _Repo(user_id, uuid4(), ORDINARY[:2])
    service = _service(repo)
    for _ in range(2):  # its facts would be stored again with every new session
        await _context(service, user_id, uuid4())
    assert repo.session_reads and repo.summaries == [] and repo.facts == []


async def test_mvp_142_a_crisis_session_is_consolidated_whatever_its_size() -> None:
    user_id = uuid4()
    repo = _Repo(user_id, uuid4(), (_phrase("suicidal_ideation"),))
    context = await _context(_service(repo), user_id, uuid4())
    [summary] = repo.summaries
    flagged = bool(SENTENCE.match(summary["summary_text"]))
    assert flagged and summary["message_count"] == 1
    # Codes only, so it may stand in the context (hand-off 769)
    shown = summary["summary_text"] in context
    quoted = _phrase("suicidal_ideation") in context
    assert (shown, quoted) == (True, False)


# --- more than one session is waiting ----------------------------------------------------------

LONG = ORDINARY[:3]
SHORT = ORDINARY[:2]


def _summarized(repo) -> list:
    return [s["session_id"] for s in repo.summaries]


def _flagged(repo, session_id) -> bool:
    [summary] = [s for s in repo.summaries if s["session_id"] == session_id]
    return bool(SENTENCE.match(summary["summary_text"]))


async def test_mvp_142_a_crisis_in_an_older_thread_is_not_lost_behind_a_newer_one() -> None:
    """The user goes back to an older thread, has a crisis there, and goes on in the newer one. Nothing fails."""
    user_id, older, newer = uuid4(), uuid4(), uuid4()
    repo = _Repo(user_id, older, SHORT)
    service = _service(repo)
    await _context(service, user_id, newer)  # the older thread is short and ordinary at this time
    repo.add(newer, SHORT, at=10)
    await _context(service, user_id, older)
    repo.add(older, (_phrase("suicidal_ideation"),), at=20, crisis=True)
    await _context(service, user_id, newer)
    repo.add(newer, ORDINARY[2:3], at=30)
    await _context(service, user_id, uuid4())
    assert set(_summarized(repo)) == {older, newer}
    assert (_flagged(repo, older), _flagged(repo, newer)) == (True, False)


async def test_mvp_142_every_crisis_session_and_the_latest_ordinary_one_are_consolidated(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "_ORDINARY_SESSIONS_TRIED", 2)  # a crisis session does not count for it
    user_id, crises, ordinary = uuid4(), [uuid4() for _ in range(3)], [uuid4() for _ in range(3)]
    repo = _Repo(user_id, None, ())
    for i, session in enumerate(crises):
        repo.add(session, (_phrase("self_harm"),), at=i, crisis=True)
    repo.add(ordinary[0], LONG, at=100)
    repo.add(ordinary[1], LONG, at=200)
    repo.add(ordinary[2], SHORT, at=300)  # the latest of all, and too short
    await _context(_service(repo), user_id, uuid4())
    # A user with many old sessions does not pay for all of them at once
    assert sorted(_summarized(repo), key=str) == sorted([*crises, ordinary[1]], key=str)


async def test_mvp_142_only_a_few_short_sessions_are_passed_over(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "_ORDINARY_SESSIONS_TRIED", 3)
    user_id, long_one = uuid4(), uuid4()
    repo = _Repo(user_id, long_one, LONG)
    for i in range(3):
        repo.add(uuid4(), SHORT, at=100 + 10 * i)
    await _context(_service(repo), user_id, uuid4())
    assert repo.summaries == [] and len(repo.session_reads) == 3


async def test_mvp_142_a_session_that_fails_does_not_hold_up_the_others() -> None:
    user_id, current, broken, crisis, ordinary = (uuid4() for _ in range(5))
    repo = _Repo(user_id, ordinary, LONG)
    repo.add(crisis, (_phrase("overdose"),), at=10, crisis=True)
    repo.add(broken, (_phrase("overdose"),), at=20, crisis=True)
    read = repo.get_session_records

    async def _read(session_id, limit=500):
        if session_id == broken:
            raise RuntimeError(f"rejected: {MARKER}")
        return await read(session_id, limit)

    repo.get_session_records = _read
    service = _service(repo)
    begun, store = [], repo.store_session_summary

    async def _store_summary(data):
        begun.append((user_id, current) in service._contexts_begun)
        await store(data)

    repo.store_session_summary = _store_summary
    with capture_logs() as logs:
        await _context(service, user_id, current)
    assert set(_summarized(repo)) == {crisis, ordinary}
    assert begun == [True, True]  # a message that comes meanwhile does not start all of it a second time
    assert [e["error_type"] for e in logs if e["event"] == "previous_session_not_consolidated"] == [
        "MemoryPersistenceError"]
    repo.get_session_records = read
    await _context(service, user_id, current)  # and it is tried again
    assert _flagged(repo, broken)


async def test_mvp_142_a_message_is_written_between_two_consolidations() -> None:
    """The user's gate is held for one session at a time, so a backlog does not hold up the conversation."""
    user_id, current = uuid4(), uuid4()
    repo = _Repo(user_id, None, ())
    for i in range(3):
        repo.add(uuid4(), (_phrase("self_harm"),), at=i, crisis=True)
    service = _service(repo)
    order, messages, store = [], [], repo.store_session_summary

    async def _store_summary(data):
        order.append("summary")
        if not messages:
            messages.append(asyncio.create_task(service.add_message(
                user_id, current, "user", "synthetic note", None, None, {})))
            await asyncio.sleep(0.05)  # it waits at the gate now
        await store(data)

    async def _store_message(record):
        order.append("message")

    repo.store_session_summary, repo.store_memory_record = _store_summary, _store_message
    await _context(service, user_id, current)
    await asyncio.gather(*messages)
    assert order == ["summary", "message", "summary", "summary"]


async def test_mvp_142_an_erasure_between_two_consolidations_ends_them() -> None:
    user_id, current = uuid4(), uuid4()
    repo = _Repo(user_id, None, ())
    for i in range(3):
        repo.add(uuid4(), (_phrase("self_harm"),), at=i, crisis=True)
    service = _service(repo)
    erasures, store = [], repo.store_session_summary

    async def _store_summary(data):
        if not erasures:
            erasures.append(asyncio.create_task(service.delete_user_data(user_id)))
            await asyncio.sleep(0.05)
        await store(data)

    repo.store_session_summary = _store_summary
    await _context(service, user_id, current)
    await asyncio.gather(*erasures)
    assert len(repo.summaries) == 1 and not service._contexts_begun


async def test_mvp_142_a_crisis_after_the_summary_is_summarized_again() -> None:
    user_id, thread = uuid4(), uuid4()
    repo = _Repo(user_id, thread, LONG)
    service = _service(repo)
    await _context(service, user_id, uuid4())
    facts = list(repo.facts)
    assert facts and not _flagged(repo, thread)
    repo.add(thread, ORDINARY[3:], at=10)
    await _context(service, user_id, uuid4())
    assert len(repo.session_reads) == 1  # more ordinary turns do not count
    repo.add(thread, (_phrase("suicide_plan"),), at=20, crisis=True)
    context = await _context(service, user_id, uuid4())
    assert _summarized(repo) == [thread] and _flagged(repo, thread)
    shown = repo.summaries[0]["summary_text"] in context
    assert shown
    assert repo.facts == facts and repo.records == []  # the facts of the session are not stored twice
    await _context(service, user_id, uuid4())
    assert len(repo.session_reads) == 2  # the new summary has the crisis turn


# --- a session is looked at once, until it has another turn -------------------------------------

UNSCREENED = {"crisis_categories": [], "lexicon_version": LEXICON_VERSION, "crisis_source": "screen_error"}


def _add_marked(repo, session_id, kind, *, at) -> None:
    """A short session with a safety-critical turn that does not make the session one with a crisis."""
    repo.add(session_id, SHORT, at=at)
    marked = repo.rows[-1]
    marked["is_safety_critical"] = True
    if kind == "unscreened":
        marked["record_metadata"] = {"role": "user", **UNSCREENED}
    else:
        marked["content"], marked["record_metadata"] = _phrase("suicidal_ideation"), {"role": kind}


@pytest.mark.parametrize("kind", ["assistant", "system", "unscreened"])
async def test_mvp_142_a_marked_session_without_a_crisis_of_the_user_is_read_once(monkeypatch, kind) -> None:
    monkeypatch.setattr(service_module, "_ORDINARY_SESSIONS_TRIED", 2)
    user_id, ordinary, marked = uuid4(), uuid4(), [uuid4() for _ in range(4)]
    repo = _Repo(user_id, ordinary, LONG)
    for i, session in enumerate(marked):
        _add_marked(repo, session, kind, at=100 + 10 * i)
    service = _service(repo)
    for _ in range(3):
        await _context(service, user_id, uuid4())
    # They are more than the ordinary sessions that are tried, and hide none
    assert _summarized(repo) == [ordinary] and repo.records == []
    assert sorted((s for s, _ in repo.session_reads), key=str) == sorted([ordinary, *marked], key=str)


async def test_mvp_142_a_short_ordinary_session_is_read_once_and_hides_no_older_one(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "_ORDINARY_SESSIONS_TRIED", 2)
    user_id, long_one, short = uuid4(), uuid4(), [uuid4() for _ in range(3)]
    repo = _Repo(user_id, long_one, LONG)
    for i, session in enumerate(short):
        repo.add(session, SHORT, at=100 + 10 * i)
    service = _service(repo)
    for _ in range(3):
        await _context(service, user_id, uuid4())
    assert _summarized(repo) == [long_one]
    assert [s for s, _ in repo.session_reads] == [short[2], short[1], short[0], long_one]


@pytest.mark.parametrize("newer", [True, False], ids=["the-newest-turn", "a-turn-dated-before-the-last"])
@pytest.mark.parametrize("kind", ["assistant", None], ids=["marked", "ordinary"])
async def test_mvp_142_a_crisis_after_a_session_was_looked_at_is_summarized(kind, newer) -> None:
    """Another process may store a turn late, so its date can be before the last one that was read."""
    user_id, thread = uuid4(), uuid4()
    repo = _Repo(user_id, None, ())
    if kind:
        _add_marked(repo, thread, kind, at=10)
    else:
        repo.add(thread, SHORT, at=10)
    service = _service(repo)
    await _context(service, user_id, uuid4())
    assert repo.summaries == []
    repo.add(thread, (_phrase("suicide_plan"),), at=20 if newer else 5, crisis=True)
    await _context(service, user_id, uuid4())
    assert _summarized(repo) == [thread] and _flagged(repo, thread)


async def test_mvp_142_as_many_crisis_turns_after_the_summary_as_before_it_still_count() -> None:
    user_id, thread = uuid4(), uuid4()
    repo = _Repo(user_id, None, ())
    repo.add(thread, (_phrase("self_harm"),), at=0, crisis=True)
    service = _service(repo)
    await _context(service, user_id, uuid4())
    repo.add(thread, (_phrase("suicide_plan"),), at=10, crisis=True)
    await _context(service, user_id, uuid4())
    [summary] = repo.summaries
    assert summary["message_count"] == 2


async def test_mvp_142_a_crisis_that_a_summary_cannot_reach_is_not_summarized_with_every_new_session(
        monkeypatch) -> None:
    monkeypatch.setattr(service_module, "_SESSION_RECORDS", 3)
    user_id, thread = uuid4(), uuid4()
    repo = _Repo(user_id, thread, LONG)
    repo.add(thread, (_phrase("suicide_plan"),), at=20, crisis=True)
    service = _service(repo)
    for _ in range(3):
        await _context(service, user_id, uuid4())
    assert _summarized(repo) == [thread]
    # A second time, because the summary has changed what is left to cover; no more after that
    assert len(repo.session_reads) == 2


async def test_mvp_142_the_sessions_looked_at_are_forgotten_with_the_user_and_bounded(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "_SESSIONS_LOOKED_AT", 3)
    user_id, other = uuid4(), uuid4()
    repo = _Repo(user_id, None, ())
    repo.rows = [_row(user, uuid4(), "synthetic note", minutes=i) for i in range(2) for user in (user_id, other)]
    service = _service(repo)
    await _context(service, user_id, uuid4())
    await _context(service, other, uuid4())
    assert len(service._looked_at) == 3
    assert (other, repo.session_reads[-1][0]) in service._looked_at  # the oldest one is dropped
    await service.delete_user_data(user_id)
    assert {user for user, _ in service._looked_at} == {other}


# --- the pipeline fails ------------------------------------------------------------------------


def _breaks(monkeypatch, service, step) -> None:
    async def _fail(*args):
        raise RuntimeError(f"rejected: {MARKER}")

    monkeypatch.setattr(service._consolidation_pipeline, step, _fail)


async def test_mvp_142_a_summary_that_fails_is_tried_again(monkeypatch) -> None:
    user_id, current, previous = uuid4(), uuid4(), uuid4()
    repo = _Repo(user_id, previous, (_phrase("suicidal_ideation"),))
    service = _service(repo)
    with monkeypatch.context() as broken, capture_logs() as logs:
        _breaks(broken, service, "generate_summary")
        assert "hello again" in await _context(service, user_id, current)
    assert repo.summaries == [] and repo.facts == [] and repo.records == []
    assert [e["user_id"] for e in logs if e["event"] == "previous_session_not_consolidated"] == [str(user_id)]
    assert MARKER not in repr(logs)
    await _context(service, user_id, current)  # the next message of the same session
    assert _flagged(repo, previous)


@pytest.mark.parametrize(("step", "keeps_facts"), [("_extract_facts", False), ("_build_knowledge_triples", True)])
async def test_mvp_142_a_later_step_that_fails_is_said_and_costs_no_summary(monkeypatch, step, keeps_facts) -> None:
    """These steps fail the same way each time, so the crisis summary must not wait for them."""
    user_id, previous = uuid4(), uuid4()
    repo = _Repo(user_id, previous, (_phrase("suicidal_ideation"), *LONG))
    service = _service(repo)
    _breaks(monkeypatch, service, step)
    with capture_logs() as logs:
        await _context(service, user_id, uuid4())
    assert _flagged(repo, previous)
    assert bool(repo.facts) is keeps_facts
    assert [e["log_level"] for e in logs if e["event"] == "previous_session_not_consolidated"] == ["warning"]


# --- what is consolidated ----------------------------------------------------------------------


async def _consolidate(service, user_id, session_id, **flags):
    return await service.consolidate(user_id, session_id, **{
        "extract_facts": False, "generate_summary": True, "update_knowledge_graph": False, "apply_decay": False,
        **flags})


async def test_mvp_142_the_stored_and_the_cached_records_of_the_session_are_used(monkeypatch) -> None:
    user_id, session_id = uuid4(), uuid4()
    repo = _Repo(user_id, session_id, ("synthetic one", "synthetic three"))
    repo.rows[1]["created_at"] = NOW + timedelta(minutes=45)
    repo.rows.append(_row(uuid4(), session_id, "synthetic, of somebody else", minutes=1))
    repo.rows.append(_row(user_id, session_id, "synthetic, of another tier", minutes=1, tier="tier_4_episodic"))
    service = _service(repo)
    # One record is in both places, one is only in the process, and one belongs to another session
    for text, minutes, session in (("synthetic two", 10, session_id), ("synthetic elsewhere", 1, uuid4())):
        service._store_to_tier(service._row_to_memory_record(_row(user_id, session, text, minutes=minutes)),
                               "tier_3_session")
    service._store_to_tier(service._row_to_memory_record(repo.rows[1]), "tier_3_session")
    seen: list[list[str]] = []
    pipeline = service._consolidation_pipeline

    async def _summary(records) -> SummaryResult:
        seen.append([r.content for r in records])
        return SummaryResult(summary="synthetic recap")

    monkeypatch.setattr(pipeline, "generate_summary", _summary)
    await _consolidate(service, user_id, session_id)
    assert seen == [["synthetic one", "synthetic two", "synthetic three"]]
    assert repo.session_reads == [(session_id, 5000)]
    [summary] = repo.summaries
    # No state of the session is left, so its numbers and its date come from its records
    assert (summary["message_count"], summary["duration_minutes"], summary["session_date"]) == (
        3, 45, NOW + timedelta(minutes=45))


@pytest.mark.parametrize("way", ["consolidate", "end-session"])
async def test_mvp_142_a_short_session_that_is_consolidated_on_request_gives_its_facts(way) -> None:
    """Only the automatic way passes over a short session."""
    user_id = uuid4()
    repo = _Repo(user_id, None, ())
    service = _service(repo, enable_decay=False)
    session_id = SessionState().session_id
    service._active_sessions[session_id] = SessionState(session_id=session_id, user_id=user_id)
    repo.add(session_id, SHORT, at=0)
    if way == "consolidate":
        await _consolidate(service, user_id, session_id, extract_facts=True)
    else:
        await service.end_session(user_id, session_id, True, False)
    assert repo.summaries == []
    assert repo.facts and {f["source_session_id"] for f in repo.facts} == {session_id}


# --- a fact is kept like the message it was cut from -------------------------------------------


def _hidden_crisis() -> str:
    """A message whose crisis words come after the piece that a fact takes from it."""
    return f"I am staying in the synthetic guest house tonight, {_phrase('suicidal_ideation')}"


@pytest.mark.parametrize("way", ["on-request", "next-session"])
async def test_mvp_148_a_fact_cut_from_a_crisis_message_is_crisis_content(way) -> None:
    user_id, session_id = uuid4(), uuid4()
    repo = _Repo(user_id, session_id, ("I enjoy synthetic gardening", _hidden_crisis()))
    service = _service(repo)
    if way == "on-request":
        await _consolidate(service, user_id, session_id, extract_facts=True)
    else:
        await _context(service, user_id, uuid4())
    assert ["gardening" in f["content"] for f in repo.facts] == [True] * len(repo.facts) != []
    # At least one piece says nothing of the crisis by itself
    assert any(consolidation_module.screen_text(r.content).level is CrisisLevel.NONE for r in repo.records)
    assert {_marks(r) for r in repo.records} == {RETAINED}
    assert all("suicidal_ideation" in r.metadata["crisis_categories"] for r in repo.records)
    assert {r.metadata["crisis_source"] for r in repo.records} == {"lexicon"}
    # The crisis history of the context gives the date of the latest mark: that of the message, not of today
    assert {r.created_at for r in repo.records} == {NOW + timedelta(minutes=1)}


async def test_mvp_148_a_fact_keeps_the_mark_that_its_stored_message_has() -> None:
    user_id, session_id = uuid4(), uuid4()
    repo = _Repo(user_id, None, ())
    repo.add(session_id, ("I enjoy synthetic gardening",), at=0, crisis=True)
    await _consolidate(_service(repo), user_id, session_id, extract_facts=True)
    assert repo.facts == [] and {_marks(r) for r in repo.records} == {RETAINED}
    assert {(tuple(r.metadata["crisis_categories"]), r.metadata["crisis_source"]) for r in repo.records} == {
        ((), "legacy_keyword")}


async def test_mvp_148_a_fact_of_a_message_that_cannot_be_screened_is_crisis_content(monkeypatch) -> None:
    def _raise(text: str) -> None:
        raise RuntimeError("synthetic screen fault")

    monkeypatch.setattr(consolidation_module, "screen_text", _raise)
    user_id, session_id = uuid4(), uuid4()
    repo = _Repo(user_id, session_id, ("I enjoy synthetic gardening",))
    await _consolidate(_service(repo), user_id, session_id, extract_facts=True)
    assert repo.facts == [] and {r.metadata["crisis_source"] for r in repo.records} == {"screen_error"}


@pytest.mark.parametrize("crisis_first", [True, False])
async def test_mvp_148_the_same_words_in_both_kinds_of_message_are_crisis_content(crisis_first) -> None:
    user_id, session_id = uuid4(), uuid4()
    texts = ["I am staying in the synthetic guest house tonight", _hidden_crisis()]
    repo = _Repo(user_id, session_id, texts[::-1] if crisis_first else texts)
    await _consolidate(_service(repo), user_id, session_id, extract_facts=True)
    assert repo.facts == [] and {_marks(r) for r in repo.records} == {RETAINED}


async def test_mvp_142_a_failed_read_is_raised_and_stores_nothing() -> None:
    user_id, session_id = uuid4(), uuid4()
    repo = _Repo(user_id, session_id)
    service = _service(repo)
    repo.fail_on = "get_session_records"
    with capture_logs() as logs, pytest.raises(MemoryPersistenceError):
        await _consolidate(service, user_id, session_id, extract_facts=True)
    assert repo.summaries == [] and repo.facts == []
    assert [e["source"] for e in logs if e["event"] == "memory_read_failed"] == ["consolidation_records"]


# --- the summary flags a crisis ----------------------------------------------------------------


async def test_mvp_148_summary_flags_crisis_by_category_code_only() -> None:
    said = (_phrase("suicidal_ideation"), _phrase("suicide_plan"))
    records = [_Rec(said[0], "user"), _Rec("I hear how much pain you are in", "assistant"),
               _Rec(said[1], "user", {"emotion": "synthetic-emotion"}),
               # Five topics, and a concern that an ordinary summary quotes
               _Rec("I am worried about my job: sad, nervous, tired, and my partner is away", "user")]
    result = await ConsolidationPipeline().generate_summary(records)
    first_sentence = result.summary.split(".")[0]
    found = SENTENCE.match(result.summary)
    assert found is not None
    assert {"suicidal_ideation", "suicide_plan"} <= set(found[1].split(", ")) <= CATEGORIES
    assert found[2] in {level.value for level in CrisisLevel} - {"NONE"}
    assert result.key_topics[0] == "crisis" and "Main topics: crisis" in result.summary
    assert "problem_solving" not in result.techniques_used
    assert (result.crisis, ", ".join(result.crisis_categories), result.crisis_level) == (True, found[1], found[2])
    # No word of the user, in the first sentence or after it (D-04)
    words = {w for text in said for w in re.findall(r"[a-z']{4,}", text.lower())} - {"crisis", "exchanges"}
    leaked = words & set(re.findall(r"[a-z']+", first_sentence.lower()))
    assert not leaked
    assert "Key concerns" not in result.summary and "synthetic-emotion" not in result.summary
    # All of it is labels that the service knows how to cut (hand-off 681)
    assert service_module._SUMMARY_LABELS.sub("", result.summary) == ""


async def test_mvp_148_the_highest_level_and_every_category_count() -> None:
    phrases = [p for p in load_phrase_set().positive if len(p.categories) == 1]
    low = next(p for p in phrases if p.min_level is CrisisLevel.LOW)
    critical = next(p for p in phrases if p.min_level is CrisisLevel.CRITICAL and p.categories != low.categories)
    for texts in ((low.text, critical.text), (critical.text, low.text)):
        result = await ConsolidationPipeline().generate_summary([_Rec(text, "user") for text in texts])
        assert result.crisis_level == "CRITICAL"
        assert low.categories | critical.categories <= set(result.crisis_categories)
        assert result.crisis_categories == sorted(result.crisis_categories)


@pytest.mark.parametrize(("role", "flagged"), [
    ("user", True), (None, True), ("clinician", True), ("assistant", False), ("system", False)])
async def test_mvp_148_all_but_the_assistant_and_the_system_is_screened(role, flagged) -> None:
    result = await ConsolidationPipeline().generate_summary([_Rec(_phrase("self_harm"), role)])
    assert (result.crisis, "crisis" in result.key_topics) == (flagged, flagged)
    assert result.summary.startswith("Safety:") is flagged


async def test_mvp_148_an_ordinary_summary_is_not_flagged() -> None:
    result = await ConsolidationPipeline().generate_summary([_Rec(text, "user") for text in ORDINARY])
    assert result.summary.startswith("Session with 4 exchanges.") and "Key concerns: " in result.summary
    assert (result.crisis, result.crisis_categories, result.crisis_level) == (False, [], None)
    assert "crisis" not in result.key_topics


@pytest.mark.parametrize(("marks", "categories"), [
    ({"crisis_categories": [], "crisis_source": "legacy_keyword"}, "unspecified"),
    ({"crisis_categories": ["overdose", MARKER], "crisis_source": "lexicon"}, "overdose"),
    ({"crisis_categories": MARKER, "crisis_source": "lexicon"}, "unspecified"),
    ({"crisis_categories": [], "crisis_source": "screen_error"}, None)],
    ids=["keyword", "older-lexicon", "not-a-list", "screen-error"])
async def test_mvp_148_the_mark_of_a_stored_record_counts(marks, categories) -> None:
    result = await ConsolidationPipeline().generate_summary(
        [_Rec("synthetic everyday note", "user", marks, is_safety_critical=True)])
    if categories is None:  # it was kept because nobody could read it, not because of what it says
        assert result.crisis is False
        return
    assert result.summary.startswith(
        f"Safety: crisis indicators detected (categories: {categories}; highest level: unspecified). Session with 1 ")
    assert MARKER not in result.summary


async def test_mvp_148_a_message_that_cannot_be_screened_counts_as_crisis(monkeypatch) -> None:
    def _raise(text: str) -> None:
        raise RuntimeError(f"synthetic screen fault: {text}")

    monkeypatch.setattr(consolidation_module, "screen_text", _raise, raising=False)
    with capture_logs() as logs:
        result = await ConsolidationPipeline().generate_summary([_Rec("synthetic everyday note", "user")])
    assert (result.crisis, result.crisis_categories, result.crisis_level) == (True, [], None)
    assert [(e["event"], e["error_type"]) for e in logs] == [("session_screen_failed", "RuntimeError")]
    assert "synthetic" not in repr(logs)


async def test_mvp_148_the_screen_does_not_block_the_event_loop(monkeypatch) -> None:
    threads: list[int] = []
    screen = consolidation_module.screen_text

    def _screen(text: str):
        threads.append(threading.get_ident())
        return screen(text)

    monkeypatch.setattr(consolidation_module, "screen_text", _screen)
    await ConsolidationPipeline().generate_summary([_Rec(text, "user") for text in ORDINARY])
    assert len(threads) == 4 and threading.get_ident() not in threads


async def test_mvp_148_techniques_are_those_of_the_assistant() -> None:
    texts = {"user": "I plan to face it", "assistant": "Let us try a breathing exercise", None: "a new perspective"}
    result = await ConsolidationPipeline().generate_summary([_Rec(text, role) for role, text in texts.items()])
    assert result.techniques_used == ["mindfulness"]


# --- the mark is kept with the summary (hand-off 678) -------------------------------------------


def _marks(record) -> tuple:
    return record.retention_category, record.importance_score, record.is_safety_critical


async def test_mvp_148_the_summary_keeps_the_mark_of_its_session() -> None:
    user_id, session_id = uuid4(), uuid4()
    repo = _Repo(user_id, session_id, (_phrase("overdose"), *ORDINARY[:3]))
    service = _service(repo)
    await _consolidate(service, user_id, session_id)
    [cached] = service._tier_4_episodic[user_id]
    assert _marks(cached) == RETAINED
    assert "overdose" in cached.metadata["crisis_categories"]
    assert (cached.metadata["crisis_source"], cached.metadata["lexicon_version"]) == ("lexicon", LEXICON_VERSION)
    [row] = await repo.get_user_summaries(user_id)
    assert _marks(service._summary_to_memory_record(row)) == RETAINED


@pytest.mark.parametrize("text", [
    "Session with 3 exchanges. Key concerns: Safety: crisis indicators detected.", "synthetic recap"])
async def test_mvp_148_only_the_start_of_a_summary_marks_it(text) -> None:
    record = MemoryService._summary_to_memory_record({
        "id": uuid4(), "user_id": uuid4(), "session_id": uuid4(), "summary_text": text, "session_date": NOW,
        "retention_strength": 1.0})
    assert _marks(record) == ("long_term", Decimal("0.8"), False)


async def test_mvp_148_a_crisis_summary_is_found_above_the_importance_of_an_ordinary_one() -> None:
    user_id, limits = uuid4(), []
    texts = ("Safety: crisis indicators detected (categories: overdose; highest level: HIGH). Session with 3 exchanges.",
             "Session with 3 exchanges.")
    repo = _Repo(user_id, None, ())
    repo.summaries = [{"user_id": user_id, "session_id": uuid4(), "summary_text": t, "session_date": NOW} for t in texts]

    async def _summaries(user, *, limit, **filters):
        limits.append(limit)
        return await _Repo.get_user_summaries(repo, user)

    repo.get_user_summaries = _summaries
    service = _service(repo)
    for minimum, expected in (("0.9", texts[:1]), ("0.8", texts), ("0", texts)):
        result = await service.retrieve_memories(
            user_id=user_id, session_id=None, tiers=["tier_4_episodic"], query=None, limit=2,
            min_importance=Decimal(minimum), time_range_hours=None)
        assert [r.content for r in result.records] == list(expected)
    # The mark is in the encrypted text, so newer ordinary summaries must not fill the limit of the query
    assert limits == [500, 2, 2]


async def test_mvp_148_a_marked_summary_never_quotes(monkeypatch) -> None:
    """No message was a finding, but a piece cut out of one is: the stored summary gets the same mark, and no piece."""
    user_id, session_id = uuid4(), uuid4()
    repo = _Repo(user_id, session_id)
    service = _service(repo)
    quoted = _phrase("suicidal_ideation")

    async def _summary(_records) -> SummaryResult:
        return SummaryResult(summary=f"Session with 4 exchanges. Main topics: sleep. Key concerns: {quoted}.")

    monkeypatch.setattr(service._consolidation_pipeline, "generate_summary", _summary)
    result = await _consolidate(service, user_id, session_id)
    [stored], [cached] = repo.summaries, service._tier_4_episodic[user_id]
    kept = stored["summary_text"].endswith("; highest level: unspecified). Session with 4 exchanges. Main topics: sleep.")
    assert (kept, bool(SENTENCE.match(stored["summary_text"]))) == (True, True)
    assert stored["summary_text"] == cached.content == result.summary_generated
    assert _marks(cached) == RETAINED


# --- the repository and the clinical record ----------------------------------------------------


async def test_mvp_142_the_query_finds_the_latest_session_without_a_summary(recording_cpm, fake_codec) -> None:
    user_id, current, previous, seen = uuid4(), uuid4(), uuid4(), uuid4()
    repo = PostgresRepository(codec=fake_codec)
    assert await repo.get_latest_unsummarized_session(user_id, exclude_session_id=current) is None
    recording_cpm.connection.rows = [{"session_id": previous, "is_crisis": True, "has_summary": False,
                                     "turns": 2, "newest": NOW}]
    assert await repo.get_latest_unsummarized_session(
        user_id, exclude_session_id=current, passed_over=[seen]) == (previous, True, False, 2, NOW)
    sql, args = recording_cpm.connection.fetched[-1]
    statement = " ".join(sql.split())
    assert "NOT (EXISTS (SELECT" in statement
    assert "session_summaries.session_id = memory_records.session_id" in statement
    assert ("GROUP BY memory_records.session_id ORDER BY bool_or(memory_records.is_safety_critical) DESC, "
            "max(memory_records.created_at) DESC") in statement
    assert {user_id, current, seen, "tier_3_session"} <= set(args)


def test_mvp_148_the_clinical_record_has_the_sentence_and_the_rule() -> None:
    doc = (Path(__file__).resolve().parents[3] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    section = " ".join(doc.split("\n### 5.2 ")[1].split("\n---")[0].split())
    sentence = consolidation_module.crisis_sentence(["self_harm", "suicidal_ideation"], CrisisLevel.HIGH.value)
    for said in (f"`{sentence}`", "`unspecified`", "It never quotes the user", "WS-17.15", "D-05",
                 "every earlier session with crisis content that no summary covers", "has it written again",
                 "the first 5000 messages", "the LLM does not get it"):
        assert said in section
