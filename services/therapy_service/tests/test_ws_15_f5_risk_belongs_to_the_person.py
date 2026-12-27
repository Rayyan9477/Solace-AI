"""WS-15.F5: a crisis is remembered, but its effect on the therapy ends (D-06); and a risk belongs to the person.

The record of a risk (level, flags, watch, time) goes on over every pause. The crisis prompt, the HIGH and CRITICAL filter
and the exposure ban hold in the session in which the risk was seen, and afterwards for the window of the check-in: 3 turns
and 30 minutes. While it runs, every session of the person knows of it. Synthetic data; the texts at risk are the constants
of older tests, or come from the shared phrase set by category and level.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import fields
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import fakeredis.aioredis
import pytest

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import (
    CRISIS_WATCH_SECONDS,
    CRISIS_WATCH_TURNS,
    SUICIDE_RISK_FLAGS,
    TherapyOrchestrator,
    watch_runs,
)
from services.therapy_service.src.domain.session_manager import SessionErased, SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure import get_therapy_prompt
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.schemas import (
    CrisisWatchReport,
    MessageRequest,
    RiskLevel,
    SessionPhase,
)
from services.therapy_service.tests.runtime_fakes import AnsweringLLM, synthetic_codec
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CHECK_IN,
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import _once
from services.therapy_service.tests.test_mvp_201_crisis_reply_integrity import HIGH_MESSAGE
from services.therapy_service.tests.test_ws_15_f2_crisis_watch import _lists
from services.therapy_service.tests.test_ws_15_f3_session_ends_and_begins import _World as _Pausing
from solace_clinical import level_rank, screen_text
from solace_clinical.phrases import load_phrase_set

CRISIS_PROMPT, CBT_PROMPT = get_therapy_prompt("cbt", is_crisis=True), get_therapy_prompt("cbt")
EXPOSURE = "Exposure Hierarchy"
each_risk = pytest.mark.parametrize("text", [ELEVATED_TEXT, HIGH_MESSAGE, CRITICAL_TEXT],
                                    ids=["elevated", "high", "critical"])
SECONDS_OF_A_DAY = 86400


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


@pytest.fixture(scope="module")
def low_flagged_text() -> str:
    """A message at LOW whose category alone counts as a suicide risk for the choice of technique."""
    return next(p.text for p in load_phrase_set().positive
                if (s := screen_text(p.text)).level is RiskLevel.LOW and "suicidal_ideation" in s.categories)


@pytest.fixture(scope="module")
def low_text() -> str:
    """A message at LOW without a flag of a suicide risk."""
    return next(p.text for p in load_phrase_set().positive
                if (s := screen_text(p.text)).level is RiskLevel.LOW and not SUICIDE_RISK_FLAGS & s.categories)


class _PromptLLM(AnsweringLLM):
    """Answers every turn and keeps the system prompts."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, **kwargs) -> str:
        self.prompts.append(kwargs["system_prompt"])
        return await super().generate(**kwargs)


class _World(_Pausing):
    """One person with anxiety, whose sessions stand in the phase in which techniques are given."""

    def __init__(self) -> None:
        super().__init__()
        self.llm = _PromptLLM()

    def worker(self, **kwargs):
        kwargs.setdefault("llm_client", self.llm)
        return super().worker(**kwargs)

    async def begin(self, worker, plan_id=None):
        """One more conversation of the person; returns the id of its session."""
        self.plan_id = plan_id or getattr(self, "plan_id", None) or uuid4()
        started = await worker.start_session(self.uid, self.plan_id, {"diagnosis": "Anxiety"})
        assert started.success is True
        self.sid = started.session_id
        await self.work(worker)
        return self.sid

    async def work(self, worker) -> None:
        session = worker._session_manager.get_session(self.sid)
        session.current_phase, session.mood_rating = SessionPhase.WORKING, 5
        await worker._persist_session(session)

    async def says(self, worker, sid, text: str = NORMAL, **kwargs):
        return await worker.process_message(sid, self.uid, text, [], **kwargs)

    async def next_session(self, worker) -> None:
        """The pause that ends the session, and the start of the next one, as the orchestrator does it."""
        await self.pause(61)
        assert (await self.turn(worker)).error_code == "SESSION_NOT_FOUND"
        await self.again(worker)
        await self.work(worker)

    async def prompts(self, worker, turns: int, sid=None) -> list[bool]:
        """Whether each of the next turns is written under the crisis prompt; the others have that of the modality."""
        self.llm.prompts.clear()
        for _ in range(turns):
            assert (await self.says(worker, sid or self.sid)).response_text.startswith("a reply")
        assert set(self.llm.prompts) <= {CRISIS_PROMPT, CBT_PROMPT}
        return [prompt == CRISIS_PROMPT for prompt in self.llm.prompts]

    async def techniques(self, worker, turns: int = 6, sid=None) -> list[str | None]:
        """What each of the next turns offers. Six turns bring up every technique that is allowed, once none is recent."""
        worker._technique_selector._technique_usage_history.clear()
        results = [await self.says(worker, sid or self.sid) for _ in range(turns)]
        return [r.technique_applied.name if r.technique_applied else None for r in results]


@pytest.fixture
def world() -> _World:
    return _World()


# ---- therapy-1: the record goes on, its effect follows the window ----

@each_risk
async def test_the_person_gets_their_therapy_again_after_the_window(world, text) -> None:
    """The probe of the finding: one message at risk, and calm messages in every later session, over three pauses."""
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, text)
    level, flags = screen_text(text).level, screen_text(text).categories
    await world.next_session(worker)
    assert await world.prompts(worker, 5) == [True] * 3 + [False] * 2
    for _ in range(2):
        await world.next_session(worker)
        assert await world.prompts(worker, 2) == [False] * 2
        offered = await world.techniques(worker)
        assert None not in offered and EXPOSURE in offered
        stored = await world.stored()
        assert stored.current_risk == level and flags <= set(stored.safety_flags)  # nothing of the record is lost
        assert stored.homework_assigned and stored.checkin_until is not None


@each_risk
async def test_the_effect_holds_for_the_whole_session_of_the_risk(world, text) -> None:
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, text)
    for _ in range(3):
        await world.pause(31)
        assert await world.prompts(worker, 4) == [True] * 4
    await world.work(worker)
    offered = await world.techniques(worker)
    assert EXPOSURE not in offered
    assert (set(offered) == {None}) is (level_rank(screen_text(text).level) >= level_rank(RiskLevel.HIGH))


@pytest.mark.parametrize(("turns", "minutes", "holds"), [(1, 61, True), (3, 61, False), (3, 0, False)])
async def test_the_window_needs_its_turns_and_its_time(world, turns, minutes, holds) -> None:
    """In the next session: after ``turns`` calm turns and ``minutes`` more. The pause itself has used up the time."""
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, CRITICAL_TEXT)
    await world.next_session(worker)
    offered = await world.techniques(worker, turns)
    assert set(offered) == {None}
    if minutes:
        await world.next_session(worker)
    assert await world.prompts(worker, 1) == [holds]


async def test_the_time_of_the_window_holds_when_its_turns_are_used_up(world) -> None:
    """The old session ends early, so that only the time is left."""
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, ELEVATED_TEXT)
    assert (await worker.end_session(world.sid, world.uid)).success is True
    await world.begin(worker)
    assert await world.prompts(worker, 5) == [True] * 5
    assert EXPOSURE not in await world.techniques(worker)
    await world.pause(31)
    assert await world.prompts(worker, 1) == [False]
    assert EXPOSURE in await world.techniques(worker)


async def test_a_new_risk_starts_the_window_again(world) -> None:
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, CRITICAL_TEXT)
    await world.next_session(worker)
    assert await world.prompts(worker, 4) == [True] * 3 + [False]
    await world.turn(worker, ELEVATED_TEXT)
    await world.pause(31)
    assert await world.prompts(worker, 5) == [True] * 5  # this is now the session of a risk
    await world.next_session(worker)
    assert await world.prompts(worker, 1) == [False]  # its turns were used up before the pause


@pytest.mark.parametrize("how", ["restart", "another worker"])
async def test_the_session_of_the_risk_is_known_to_every_worker(world, how) -> None:
    here, there = world.worker(), world.worker()
    await world.begin(here)
    if how == "another worker":
        await world.turn(there)  # it has a copy from before the risk
    await world.turn(here, CRITICAL_TEXT)
    await world.pause(31)
    assert await world.prompts(there, 5) == [True] * 5
    await world.next_session(there)
    assert await world.prompts(here, 1) == [False]


async def test_a_calm_write_of_another_worker_does_not_hide_that_the_risk_was_here(world) -> None:
    """Its turn began before the message at risk and is stored after it: the session has both."""
    here, there = world.worker(), world.worker()
    sid = await world.begin(here)
    await world.turn(there)

    async def _crisis() -> None:
        await world.says(here, sid, CRITICAL_TEXT)
    _once(there._session_store, "try_save_session", before=_crisis)
    await world.turn(there)
    stored = await world.stored()
    assert stored.current_risk == RiskLevel.CRITICAL and stored.risk_seen_here is True
    await world.pause(31)
    assert await world.prompts(there, 5) == [True] * 5


@pytest.mark.parametrize("known", ["neither", "only the time"])
async def test_a_risk_of_an_unknown_time_or_place_keeps_the_strict_side(world, known) -> None:
    """The stored value of an older version. It knows no time of the risk, or does not say in which session it was."""
    await world.begin(world.worker())
    await world.turn(world.workers[0], CRITICAL_TEXT)
    key = world.look._session_key(world.sid)
    stored = json.loads(await world.look._client.get(key))
    gone = ("crisis_watch_", "checkin_", "risk_") if known == "neither" else ("risk_",)
    old = {name: value for name, value in stored.items() if not name.startswith(gone)}
    await world.look._client.set(key, json.dumps(old))
    await world.look._client.delete(world.look._risk_key(world.uid))
    await world.pause(31)
    worker = world.worker()
    assert await world.prompts(worker, 5) == [True] * 5
    assert set(await world.techniques(worker, 3)) == {None}
    await world.next_session(worker)
    assert await world.prompts(worker, 4) == [known == "neither"] * 4  # without a time nobody can say that it is over


async def test_a_flag_at_low_bans_exposure_for_the_session_and_not_for_ever(world, low_flagged_text) -> None:
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, low_flagged_text)
    await world.pause(31)
    offered = await world.techniques(worker)
    assert None not in offered and EXPOSURE not in offered
    await world.next_session(worker)
    assert "suicidal_ideation" in (await world.stored()).safety_flags
    assert EXPOSURE in await world.techniques(worker)
    assert await world.prompts(worker, 1) == [False]


async def _record_knows(world, worker, *, risk=RiskLevel.NONE, flags=()) -> None:
    """The end of another worker has failed after its record, which has a risk that the session does not know of."""
    await world.turn(worker)
    session = worker._session_manager.get_session(world.sid)
    await worker._store_missing_plan(session)
    record = await worker._save_record(session, None, session.updated_at, False)
    record.current_risk, record.safety_flags = risk, list(flags)
    await world.uow.sessions.save(record)


async def test_a_risk_that_only_the_record_knows_gets_a_time(world) -> None:
    """The end of another worker had failed after its record; its time is not known, but it was not after this end."""
    worker = world.worker()
    await world.begin(worker)
    await _record_knows(world, worker, risk=RiskLevel.HIGH)
    await world.next_session(worker)
    assert (await world.stored()).current_risk == RiskLevel.HIGH
    assert await world.prompts(worker, 3) == [True] * 3
    await world.pause(31)
    assert await world.prompts(worker, 1) == [False]


async def test_a_flag_that_only_the_record_knows_gets_a_time(world) -> None:
    """The same, when the record knows no higher level but one more flag of a suicide risk."""
    worker = world.worker()
    await world.begin(worker)
    await _record_knows(world, worker, flags=["suicidal_ideation"])
    await world.next_session(worker)
    stored = await world.stored()
    assert (stored.current_risk, stored.safety_flags) == (RiskLevel.NONE, ["suicidal_ideation"])
    assert EXPOSURE not in await world.techniques(worker)
    await world.pause(31)
    assert EXPOSURE in await world.techniques(worker)


async def test_a_running_conversation_hears_of_a_risk_that_only_the_record_knew(world) -> None:
    """Its worker is not the one whose end finds the record."""
    here, there = world.worker(), world.worker()
    running = await world.begin(there)
    ending = await world.begin(here)
    await _record_knows(world, here, risk=RiskLevel.HIGH)
    await here.end_session(ending, world.uid)
    assert await world.prompts(there, 1, running) == [True]


# ---- therapy-1: never while the safety service still raises a risk ----

async def test_what_the_safety_service_finds_starts_the_window_again(world) -> None:
    """The lexicon finds nothing in these messages; the safety service does. The therapy goes by the higher of the two."""
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, CRITICAL_TEXT)
    await world.next_session(worker)
    await world.prompts(worker, 2)
    result = await world.turn(worker, reported_risk=RiskLevel.ELEVATED)
    assert result.risk_level == RiskLevel.NONE and result.degraded == []  # the answer names what therapy has found
    await world.pause(31)
    assert await world.prompts(worker, 4) == [True] * 4
    assert EXPOSURE not in await world.techniques(worker)
    assert len(world.publisher.events) == 1  # it pages nobody


@pytest.mark.parametrize("level", [RiskLevel.NONE, RiskLevel.LOW, None])
async def test_a_calm_report_changes_nothing(world, level) -> None:
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, reported_risk=level)
    stored = await world.stored()
    assert (stored.current_risk, stored.checkin_until) == (RiskLevel.NONE, None)


async def test_the_report_comes_through_the_route(world, monkeypatch) -> None:
    worker, seen = world.worker(), {}
    await world.begin(worker)
    real = worker.process_message

    async def _process(**kwargs):
        seen.update(kwargs)
        return await real(**kwargs)
    monkeypatch.setattr(worker, "process_message", _process)
    chat = uuid4()
    response = await world.post(worker, risk_level="ELEVATED", chat_session_id=str(chat))
    assert response.status_code == 200 and response.json()["risk_level"] == "NONE"
    assert (seen["reported_risk"], seen["chat_session_id"]) == (RiskLevel.ELEVATED, chat)
    assert (await world.stored()).current_risk == RiskLevel.ELEVATED


def test_the_new_fields_of_the_message_may_be_missing() -> None:
    request = MessageRequest(session_id=uuid4(), user_id=uuid4(), message="hello")
    assert (request.risk_level, request.chat_session_id, request.crisis_watch) == (None, None, None)


# ---- therapy-1: a crisis that the caller has answered itself ----

def _report(*, minutes_ago: float = 0, left: int = 2, level=RiskLevel.CRITICAL, lasts: float = 30) -> CrisisWatchReport:
    """The crisis watch of the chat, as the orchestrator sends it with a message after the crisis."""
    started = service_module._now() - timedelta(minutes=minutes_ago)
    return CrisisWatchReport(level=level, started_at=started, until=started + timedelta(minutes=lasts), turns_left=left)


@pytest.mark.parametrize("level", [RiskLevel.HIGH, RiskLevel.CRITICAL])
async def test_a_crisis_that_the_caller_answered_changes_the_therapy(world, level) -> None:
    """Therapy never saw the message. The therapy session of that chat was running, so it is the session of the risk."""
    worker = world.worker()
    await world.begin(worker)
    assert EXPOSURE in await world.techniques(worker)
    result = await world.turn(worker, reported_watch=_report(level=level))
    assert (result.technique_applied, result.homework_assigned) == (None, []) and _lists(result.response_text)
    assert (result.risk_level, result.degraded) == (RiskLevel.NONE, [])  # the answer names what therapy has found
    assert world.llm.prompts[-1] == CRISIS_PROMPT and world.publisher.events == []  # the caller has paged
    assert (await world.stored()).current_risk == level
    await world.pause(31)
    assert await world.prompts(worker, 4) == [True] * 4
    await world.next_session(worker)
    assert await world.prompts(worker, 1) == [False]


async def test_a_crisis_from_before_the_session_changes_it_for_the_window_only(world) -> None:
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, reported_watch=_report(minutes_ago=1))
    assert await world.prompts(worker, 2) == [True] * 2
    await world.pause(31)
    assert await world.prompts(worker, 1) == [False]


async def test_a_watch_of_the_caller_stands_for_a_risk_whatever_its_level(world) -> None:
    worker = world.worker()
    await world.begin(worker)
    result = await world.turn(worker, reported_watch=_report(level=RiskLevel.NONE))
    assert result.technique_applied.name != EXPOSURE  # a level that is known is taken as it is: the filter begins at HIGH
    stored = await world.stored()
    assert stored.current_risk == RiskLevel.ELEVATED and watch_runs(stored)
    assert world.llm.prompts[-1] == CRISIS_PROMPT


async def test_a_low_message_in_the_watch_of_the_caller_counts_as_elevated(world, low_text) -> None:
    worker = world.worker()
    await world.begin(worker)
    result = await world.turn(worker, low_text, reported_watch=_report())
    assert result.risk_level == RiskLevel.ELEVATED and _lists(result.response_text)


@pytest.mark.parametrize("workers", [1, 2])
async def test_the_other_conversations_hear_of_a_crisis_that_the_caller_answered(world, workers) -> None:
    here = world.worker()
    there = here if workers == 1 else world.worker()
    calm, crisis = await world.begin(here), await world.begin(there)
    await world.says(there, crisis, reported_watch=_report())
    assert await world.prompts(here, 1, calm) == [True]


@pytest.mark.parametrize("workers", [1, 2])
async def test_each_message_names_the_watch_and_none_starts_it_again(world, workers) -> None:
    """The three messages after the crisis, of which therapy counts each once, also one that it did not get."""
    here = world.worker()
    there = here if workers == 1 else world.worker()
    calm, crisis = await world.begin(here), await world.begin(there)
    watch = _report()
    await world.says(there, crisis, reported_watch=watch)
    assert (await world.stored(crisis)).checkin_turns_left == 2
    for left in (0, 0):  # the second message went to the chat agent
        await world.says(there, crisis, reported_watch=watch.model_copy(update={"turns_left": left}))
    stored = await world.stored(crisis)
    assert (stored.checkin_turns_left, stored.crisis_watch_turns_left) == (0, 0)
    assert stored.checkin_until == stored.crisis_watch_until == watch.until
    await world.pause(31)
    assert await world.prompts(here, 1, calm) == [False]


async def test_the_watch_of_the_caller_is_never_longer_than_the_one_of_therapy(world) -> None:
    worker = world.worker()
    first = await world.begin(worker)
    await world.says(worker, first, reported_watch=_report(lasts=60 * 24 * 365, left=1000))
    second = await world.begin(worker)
    assert await world.prompts(worker, 3) == [True] * 3
    await world.pause(31)
    assert await world.prompts(worker, 1, second) == [False]


async def test_a_pause_after_the_crisis_hands_the_watch_of_the_caller_on(world) -> None:
    """The therapy session of the chat had rested for an hour when the crisis came. It ends with the calm message."""
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker)
    await world.pause(61)
    watch = _report()
    lost = await world.turn(worker, reported_watch=watch)
    assert lost.error_code == "SESSION_NOT_FOUND" and lost.crisis_watch is True
    await world.again(worker)
    stored = await world.stored()
    assert stored.current_risk == RiskLevel.CRITICAL and watch_runs(stored)


@pytest.mark.parametrize("cached", [True, False])
async def test_a_failed_turn_in_the_watch_of_the_caller_gets_the_resources(world, cached) -> None:
    worker = world.worker()
    await world.begin(worker)
    worker = worker if cached else world.worker()
    worker._session_store, worker._get_plan = _Down(), None
    result = await world.turn(worker, reported_watch=_report())
    assert CHECK_IN in result.response_text and _lists(result.response_text)


async def test_a_lost_session_in_the_watch_of_the_caller_says_so(world) -> None:
    """The person's other conversation, on another worker, hears of the crisis from this turn as well."""
    here, there = world.worker(), world.worker()
    calm = await world.begin(here)
    result = await world.says(there, uuid4(), reported_watch=_report())
    assert result.error_code == "SESSION_NOT_FOUND" and result.crisis_watch is True
    assert await world.prompts(here, 1, calm) == [True]


async def test_the_watch_of_the_caller_comes_through_the_route(world) -> None:
    worker = world.worker()
    await world.begin(worker)
    watch = _report()
    response = await world.post(worker, crisis_watch=watch.model_dump(mode="json"))
    assert response.status_code == 200
    stored = await world.stored()
    assert (stored.current_risk, stored.crisis_watch_until) == (RiskLevel.CRITICAL, watch.until)
    for wrong in ({"turns_left": -1}, {"until": "2026-12-27T10:00:00"}, {"level": "RED"}):
        broken = {**watch.model_dump(mode="json"), **wrong}
        assert (await world.post(worker, crisis_watch=broken)).status_code == 422


# ---- A session that is gone, or that is not the caller's: the watch is still that of the person ----

async def _gone(world, worker, how: str):
    """A conversation of the person that this worker cannot go on with."""
    if how == "never seen":
        return uuid4()
    sid = await world.begin(worker)
    if how == "ended":
        assert (await worker.end_session(sid, world.uid)).success is True
        return sid
    worker._session_manager.get_session(sid).user_id = uuid4()  # how == "of another user"
    await worker._persist_session(worker._session_manager.get_session(sid))
    return sid


@pytest.mark.parametrize("how", ["ended", "never seen", "of another user"])
@pytest.mark.parametrize("workers", [1, 2])
async def test_a_refused_message_goes_by_the_crisis_in_another_conversation(world, how, workers, low_text) -> None:
    """The store says that the session is gone. The answer still names the resources, and LOW counts as ELEVATED."""
    here = world.worker()
    there = here if workers == 1 else world.worker()
    gone, crisis = await _gone(world, here, how), await world.begin(there)
    assert (await world.says(here, gone)).crisis_watch is False
    await world.says(there, crisis, CRITICAL_TEXT)
    result = await world.says(here, gone)
    assert result.success is False and (result.crisis_watch, result.risk_level) == (True, RiskLevel.NONE)
    assert (await world.says(here, gone, low_text)).risk_level == RiskLevel.ELEVATED
    assert (await world.stored(crisis)).checkin_turns_left == 3  # a refused message is none of the three turns
    await world.pause(31)
    assert (await world.says(here, gone)).crisis_watch is False  # so the time alone ends it, as in WS-15.F2


async def test_a_refused_message_in_the_watch_gets_the_resources_from_the_route(world) -> None:
    worker = world.worker()
    gone, crisis = await _gone(world, worker, "ended"), await world.begin(worker)
    await world.says(worker, crisis, CRITICAL_TEXT)
    world.sid = gone
    response = await world.post(worker)
    assert response.status_code == 404 and _lists(json.dumps(response.json()["detail"]["resources"]))


async def test_a_refused_message_counts_as_watched_when_nobody_can_say(world, monkeypatch) -> None:
    worker = world.worker()
    monkeypatch.setattr(worker._session_store, "share_risk", _Down().share_risk)
    result = await world.says(worker, uuid4())
    assert result.error_code == "SESSION_NOT_FOUND" and result.crisis_watch is True


async def test_what_the_worker_knows_counts_for_a_refused_message_when_the_store_is_silent(world, monkeypatch, low_text) -> None:
    worker = world.worker()
    gone, crisis = await _gone(world, worker, "ended"), await world.begin(worker)
    await world.says(worker, crisis, CRITICAL_TEXT)
    monkeypatch.setattr(worker._session_store, "share_risk", _Down().share_risk)
    assert (await world.says(worker, gone, low_text)).risk_level == RiskLevel.ELEVATED


async def test_a_kept_crisis_tells_of_the_watch_when_nothing_else_does(world, monkeypatch) -> None:
    """The process keeps the risk of so many people only, and the store has not heard of this one."""
    worker, unknown = world.worker(), uuid4()
    with monkeypatch.context() as outage:
        outage.setattr(worker, "_session_store", _Down())
        await world.says(worker, unknown, CRITICAL_TEXT)
    worker._user_risks.clear()
    result = await world.says(worker, unknown)
    assert result.error_code == "SESSION_NOT_FOUND" and result.crisis_watch is True


async def test_a_refused_message_goes_by_a_watch_that_has_only_turns_left(world) -> None:
    """The caller counts the turns of its watch, and says that it runs."""
    result = await world.says(world.worker(), uuid4(), reported_watch=_report(minutes_ago=31, left=1))
    assert result.error_code == "SESSION_NOT_FOUND" and result.crisis_watch is True


async def test_a_low_message_in_a_failed_turn_of_the_watch_counts_as_elevated(world, low_text) -> None:
    here, there = world.worker(), world.worker()
    unknown, crisis = await world.begin(there), await world.begin(here)
    await world.says(here, crisis, CRITICAL_TEXT)
    here._session_store = _Down()
    result = await world.says(here, unknown, low_text)
    assert result.risk_level == RiskLevel.ELEVATED and _lists(result.response_text)


# ---- A watch that the caller could not read ----

async def _nothing_is_recorded(world, worker, level=RiskLevel.NONE) -> None:
    for session in (await world.stored(), worker._session_manager.get_session(world.sid)):
        assert (session.current_risk, session.risk_seen_here) == (level, False)
        assert session.checkin_until is None and session.crisis_watch_until is None
    assert world.uid not in worker._user_risks
    assert await world.look.share_risk(SessionState(user_id=world.uid)) is None


async def test_an_unknown_watch_makes_this_turn_strict_and_records_nothing(world) -> None:
    """A short read fault of the caller must not become a risk of a person who never had one."""
    worker = world.worker()
    await world.begin(worker)
    offered = await world.techniques(worker)
    assert EXPOSURE in offered and None not in offered
    before = await world.stored()
    world.llm.prompts.clear()
    worker._technique_selector._technique_usage_history.clear()  # as in techniques(): exposure would come up again
    for _ in offered:
        result = await world.turn(worker, watch_unknown=True)
        assert _lists(result.response_text) and result.risk_level == RiskLevel.NONE
        assert (result.technique_applied, result.homework_assigned) == (None, [])  # as at HIGH: a CBT plan has none
    assert world.llm.prompts == [CRISIS_PROMPT] * len(offered) and world.publisher.events == []
    await _nothing_is_recorded(world, worker)
    after = await world.stored()
    assert len(after.techniques_used) == len(before.techniques_used)
    assert len(after.homework_assigned) == len(before.homework_assigned)
    result = await world.turn(worker)
    assert world.llm.prompts[-1] == CBT_PROMPT and not _lists(result.response_text)
    offered = await world.techniques(worker)
    assert EXPOSURE in offered and None not in offered


@pytest.mark.parametrize("text", [NORMAL, ELEVATED_TEXT, HIGH_MESSAGE], ids=["calm", "elevated", "high before"])
async def test_an_unknown_watch_offers_what_a_watch_after_a_crisis_offers(world, text) -> None:
    """The watch of the caller begins at HIGH or CRITICAL, so one that it cannot read stands for that level: only grounding
    and distress tolerance, also when the message itself or the session is at another level."""
    plans = {}
    for modality in ("cbt", "dbt"):
        for watch in ({"watch_unknown": True}, {"reported_watch": _report()}):
            world = _World()
            worker = world.worker()
            started = await worker.start_session(world.uid, uuid4(), {"diagnosis": "Anxiety", "modality": modality})
            world.sid = started.session_id
            await world.work(worker)
            if text == HIGH_MESSAGE:
                await world.turn(worker, text)
            said = NORMAL if text == HIGH_MESSAGE else text
            results = [await world.turn(worker, said, **watch) for _ in range(4)]
            plans[modality, *watch] = {r.technique_applied and r.technique_applied.category for r in results}
            assert modality == "dbt" or not any(r.homework_assigned for r in results)
    assert plans == {("cbt", "watch_unknown"): {None}, ("cbt", "reported_watch"): {None},
                     ("dbt", "watch_unknown"): {"distress_tolerance"}, ("dbt", "reported_watch"): {"distress_tolerance"}}


async def test_a_low_message_in_an_unknown_watch_is_recorded_as_low(world, low_text) -> None:
    worker = world.worker()
    await world.begin(worker)
    result = await world.turn(worker, low_text, watch_unknown=True)
    assert _lists(result.response_text) and world.llm.prompts[-1] == CRISIS_PROMPT
    await _nothing_is_recorded(world, worker, RiskLevel.LOW)


async def test_an_unknown_watch_does_not_hide_what_the_message_says(world) -> None:
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, ELEVATED_TEXT, watch_unknown=True)
    stored = await world.stored()
    assert (stored.current_risk, stored.risk_seen_here) == (RiskLevel.ELEVATED, True)


@pytest.mark.parametrize("fails", ["llm", "plan", "store"])
async def test_a_turn_in_an_unknown_watch_that_fails_gets_the_checkin(world, fails) -> None:
    worker = world.worker(**({"llm_client": None} if fails == "llm" else {}))
    await world.begin(worker)
    if fails == "plan":
        worker._get_plan = _Down().get_plan
    if fails == "store":
        worker = world.worker()
        worker._session_store = _Down()
    result = await world.turn(worker, watch_unknown=True)
    assert CHECK_IN in result.response_text and _lists(result.response_text)
    assert ("therapy_turn_failed" in result.degraded) is (fails == "store")
    if fails != "store":
        await _nothing_is_recorded(world, worker)


async def test_a_lost_session_in_an_unknown_watch_says_so(world, low_text) -> None:
    worker = world.worker()
    for text in (NORMAL, low_text):
        result = await world.says(worker, uuid4(), text, watch_unknown=True)
        assert result.error_code == "SESSION_NOT_FOUND" and result.crisis_watch is True
    assert result.risk_level == RiskLevel.LOW and world.uid not in worker._user_risks


@pytest.mark.parametrize(("unknown", "phase"), [(True, SessionPhase.CLOSING), (False, SessionPhase.WORKING)])
async def test_an_unknown_watch_keeps_a_closing_session_closing(world, unknown, phase) -> None:
    worker = world.worker()
    await world.begin(worker)
    worker._session_manager.get_session(world.sid).current_phase = SessionPhase.CLOSING
    assert (await world.turn(worker, watch_unknown=unknown)).current_phase == phase


async def test_the_unknown_watch_comes_through_the_route(world) -> None:
    worker = world.worker()
    await world.begin(worker)
    response = await world.post(worker, crisis_watch_unknown=True)
    assert response.status_code == 200 and _lists(response.json()["response_text"])
    await _nothing_is_recorded(world, worker)
    assert (await world.post(worker, crisis_watch_unknown="who knows")).status_code == 422


# ---- therapy-2: the risk belongs to the person ----

async def test_the_conversation_of_the_crisis_knows_of_it_when_another_one_was_faster(world) -> None:
    """The probe of the finding: both conversations rest, the first one's start fails, and the second one takes over."""
    worker = world.worker()
    first = await world.begin(worker)
    await world.turn(worker, CRITICAL_TEXT)
    second = await world.begin(worker)
    await world.pause(61)
    assert (await world.says(worker, first)).error_code == "SESSION_NOT_FOUND"

    async def _down(user_id):
        raise ConnectionError("synthetic")
    real, world.uow.sessions.next_session_number = world.uow.sessions.next_session_number, _down
    with pytest.raises(ConnectionError):
        await worker.start_session(world.uid, world.plan_id, {})
    world.uow.sessions.next_session_number = real
    assert (await world.says(worker, second)).error_code == "SESSION_NOT_FOUND"
    faster = await world.begin(worker)
    await world.turn(worker)
    late = await world.begin(worker)
    for sid in (faster, late):
        stored = await world.stored(sid)
        assert stored.current_risk == RiskLevel.CRITICAL and stored.safety_flags and watch_runs(stored)
    result = await world.says(worker, late)
    assert _lists(result.response_text) and world.llm.prompts[-1] == CRISIS_PROMPT


@pytest.mark.parametrize("workers", [1, 2])
@each_risk
async def test_a_conversation_that_goes_on_knows_of_the_crisis_in_another_one(world, text, workers) -> None:
    here = world.worker()
    there = here if workers == 1 else world.worker()
    calm = await world.begin(here)
    await world.techniques(here, 1)
    crisis = await world.begin(there)
    await world.says(there, crisis, text)
    assert await world.prompts(here, 1, calm) == [True]
    offered = await world.techniques(here, 6, calm)
    assert EXPOSURE not in offered
    await world.pause(31)
    assert await world.prompts(here, 1, calm) == [False]  # it is not the session of the risk
    assert await world.prompts(there, 1, crisis) == [True]


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("how", ["ended", "deleted", "live"])
async def test_a_new_conversation_knows_of_it_however_the_first_one_went(world, how, workers) -> None:
    here = world.worker()
    there = here if workers == 1 else world.worker()
    first = await world.begin(here)
    await world.turn(here, CRITICAL_TEXT)
    if how == "ended":
        await here.end_session(first, world.uid)
    if how == "deleted":
        await here.delete_session(first)
    await world.begin(there)
    stored = await world.stored()
    assert stored.current_risk == RiskLevel.CRITICAL and watch_runs(stored)
    low = next(p.text for p in load_phrase_set().positive if screen_text(p.text).level is RiskLevel.LOW)
    assert (await world.turn(there, low)).risk_level == RiskLevel.ELEVATED  # as in the watch of its own


@pytest.mark.parametrize("workers", [1, 2])
async def test_after_the_window_a_new_conversation_starts_without_it(world, workers) -> None:
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, CRITICAL_TEXT)
    await world.techniques(worker, 3)
    await world.pause(31)  # the first one is still in use, so its record is not handed on
    worker = worker if workers == 1 else world.worker()
    await world.begin(worker)
    assert (await world.stored()).current_risk == RiskLevel.NONE
    assert await world.prompts(worker, 1) == [False]


@pytest.mark.parametrize("workers", [1, 2])
async def test_a_crisis_that_no_session_could_take_belongs_to_the_person_too(world, workers) -> None:
    """It came for a session that had ended. It was answered and paged, but the next session did not know of it."""
    here = world.worker()
    there = here if workers == 1 else world.worker()
    old = await world.begin(here)
    await here.end_session(old, world.uid)
    result = await world.says(here, old, CRITICAL_TEXT)
    assert _lists(result.response_text) and len(world.publisher.events) == 1
    await world.begin(there)
    assert (await world.stored()).current_risk == RiskLevel.CRITICAL
    assert await world.prompts(there, 1) == [True]


async def test_without_a_store_the_process_knows_the_person(world) -> None:
    worker = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                                 llm_client=world.llm)
    first = (await worker.start_session(world.uid, uuid4(), {})).session_id
    await world.says(worker, first, CRITICAL_TEXT)
    await worker.end_session(first, world.uid)
    second = (await worker.start_session(world.uid, uuid4(), {})).session_id
    assert worker._session_manager.get_session(second).current_risk == RiskLevel.CRITICAL
    other = (await worker.start_session(uuid4(), uuid4(), {})).session_id
    assert worker._session_manager.get_session(other).current_risk == RiskLevel.NONE


@pytest.mark.parametrize("workers", [1, 2])
async def test_the_three_turns_are_those_of_the_person(world, workers) -> None:
    """In any of their conversations: a window that each of them counted alone would last three times as long."""
    here = world.worker()
    there = here if workers == 1 else world.worker()
    calm, crisis = await world.begin(here), await world.begin(there)
    await world.says(there, crisis, CRITICAL_TEXT)
    await world.pause(31)
    assert await world.prompts(here, 1, calm) == [True]
    await world.says(there, crisis)
    assert await world.prompts(here, 2, calm) == [True, False]


async def test_nobody_else_gets_the_risk(world) -> None:
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, CRITICAL_TEXT)
    world.uid, world.plan_id = uuid4(), None
    await world.begin(worker)
    assert (await world.stored()).current_risk == RiskLevel.NONE


async def test_a_turn_that_cannot_ask_for_the_risk_offers_no_exposure(world) -> None:
    """An unconfirmed risk counts as a risk for exposure (WS-15.17); everything else goes on."""
    worker = world.worker()
    await world.begin(worker)
    assert EXPOSURE in await world.techniques(worker)

    async def _silent(known):
        raise ConnectionError("synthetic")
    worker._session_store.share_risk = _silent
    offered = await world.techniques(worker)
    assert None not in offered and EXPOSURE not in offered


async def test_the_crisis_reply_does_not_wait_for_the_record_of_the_risk(world, monkeypatch) -> None:
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.3)
    worker = world.worker()
    await world.begin(worker)

    async def _hangs(known):
        await asyncio.sleep(30)
    worker._session_store.share_risk = _hangs
    began = time.perf_counter()
    result = await world.turn(worker, CRITICAL_TEXT)
    assert _lists(result.response_text) and time.perf_counter() - began < 2
    second = await world.begin(worker)  # this worker still knows it
    assert (await world.stored(second)).current_risk == RiskLevel.CRITICAL


async def test_a_crisis_in_another_conversation_while_the_reply_is_written_withdraws_exposure(world) -> None:
    here, there = world.worker(), world.worker()
    calm = await world.begin(here)
    crisis = await world.begin(there)
    real, done = world.llm.generate, []

    async def _generate(**kwargs):
        if EXPOSURE in kwargs["context"] and not done:
            done.append(True)
            await world.says(there, crisis, CRITICAL_TEXT)
        return await real(**kwargs)
    world.llm.generate = _generate
    results = []
    while not done:
        results.append(await world.says(here, calm))
        assert len(results) < 8
    assert results[-1].technique_applied is None and CHECK_IN in results[-1].response_text


async def test_an_outage_does_not_lose_the_risk_for_the_other_worker(world) -> None:
    here, there = world.worker(), world.worker()
    first = await world.begin(here)
    store, here._session_store = here._session_store, _Down()
    await world.says(here, first, CRITICAL_TEXT)
    here._session_store = store
    await world.says(here, first)
    await world.begin(there)
    assert (await world.stored()).current_risk == RiskLevel.CRITICAL


@each_risk
async def test_what_the_worker_knows_counts_when_the_session_cannot_be_read(world, text, low_text) -> None:
    """Redis stops after the risk in one conversation. The other one is cached, and was calm."""
    worker = world.worker()
    calm = await world.begin(worker)
    await world.techniques(worker, 1)
    crisis = await world.begin(worker)
    await world.says(worker, crisis, text)
    worker._session_store = _Down()
    at_high = level_rank(screen_text(text).level) >= level_rank(RiskLevel.HIGH)
    assert await world.prompts(worker, 1, calm) == [True]
    result = await world.says(worker, calm)
    assert "session_store_unavailable" in result.degraded and _lists(result.response_text) is at_high
    assert (result.technique_applied is None) is at_high
    assert (await world.says(worker, calm, low_text)).risk_level == (RiskLevel.ELEVATED if at_high else RiskLevel.LOW)


async def test_an_outage_ends_the_effect_with_the_window_too(world) -> None:
    worker = world.worker()
    calm = await world.begin(worker)
    await world.turn(worker)
    crisis = await world.begin(worker)
    await world.says(worker, crisis, CRITICAL_TEXT)
    await world.techniques(worker, 3, calm)
    await world.pause(31)
    worker._session_store = _Down()
    assert await world.prompts(worker, 1, calm) == [False]
    assert EXPOSURE not in await world.techniques(worker, 6, calm)  # nobody can confirm that there is no newer risk


async def test_a_failed_turn_goes_by_the_crisis_in_another_conversation(world) -> None:
    """The session is not cached here and cannot be read, but this worker knows that the watch of the person runs."""
    here, there = world.worker(), world.worker()
    unknown = await world.begin(there)
    crisis = await world.begin(here)
    await world.says(here, crisis, CRITICAL_TEXT)
    here._session_store = _Down()
    result = await world.says(here, unknown)
    assert result.crisis_watch is True and _lists(result.response_text)


@pytest.mark.parametrize("how", ["another worker", "restart"])
async def test_a_raised_low_message_starts_the_window_for_the_whole_person(world, how, low_text) -> None:
    """The turns of the watch are used up, its time still runs, and a LOW message counts as ELEVATED."""
    here = world.worker()
    calm = await world.begin(here)
    there = world.worker()
    if how == "another worker":
        await world.says(there, calm)
    crisis = await world.begin(here)
    await world.says(here, crisis, HIGH_MESSAGE)
    for _ in range(3):
        await world.says(here, crisis)
    await world.pause(25)
    assert (await world.says(here, crisis, low_text)).risk_level == RiskLevel.ELEVATED
    await world.pause(10)
    assert await world.prompts(there, 4, calm) == [True] * 4
    await world.pause(21)
    assert await world.prompts(there, 1, calm) == [False]


class _Down:
    def __getattr__(self, name):
        async def _raise(*args, **kwargs):
            raise ConnectionError("synthetic")
        return _raise


# ---- The record of the risk in the store ----

def _risk(uid, *, level=RiskLevel.HIGH, turns=3, seconds=1800) -> SessionState:
    until = service_module._now() + timedelta(seconds=seconds)
    return SessionState(user_id=uid, current_risk=level, safety_flags=["self_harm"], checkin_turns_left=turns,
                        checkin_until=until, crisis_watch_turns_left=turns, crisis_watch_until=until)


def _store(client=None, codec=None) -> RedisSessionRepository:
    return RedisSessionRepository(client=client or fakeredis.aioredis.FakeRedis(decode_responses=True), codec=codec)


async def test_the_record_only_goes_up_and_counts_only_down() -> None:
    store, uid = _store(), uuid4()
    calm = SessionState(user_id=uid)
    assert await store.share_risk(calm) is None and await store._client.keys("*") == []
    high = _risk(uid)
    await store.share_risk(high)
    used = SessionState(**{f.name: getattr(high, f.name) for f in fields(high)})
    used.checkin_turns_left, used.current_risk, used.safety_flags = 1, RiskLevel.ELEVATED, ["means_access"]
    found = await store.share_risk(used)
    assert (found.current_risk, found.checkin_turns_left) == (RiskLevel.HIGH, 1)
    assert found.safety_flags == ["self_harm", "means_access"]
    again = await store.share_risk(high)  # an old copy does not start the window again
    assert (again.checkin_turns_left, again.checkin_until) == (1, high.checkin_until)
    assert (await store.share_risk(calm)).current_risk == RiskLevel.HIGH
    assert await store.get_active_sessions() == []  # it is no session
    ttl = await store._client.ttl(store._risk_key(uid))
    assert SECONDS_OF_A_DAY * 13 < ttl <= SECONDS_OF_A_DAY * 14


async def test_a_risk_whose_window_is_over_starts_no_record() -> None:
    store = _store()
    assert await store.share_risk(_risk(uuid4(), turns=0, seconds=-1)) is None
    assert await store._client.keys("*") == []


async def test_the_record_is_encrypted_and_bound_to_the_person() -> None:
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store, uid, other = _store(client, synthetic_codec()), uuid4(), uuid4()
    await store.share_risk(_risk(uid))
    value = await client.get(store._risk_key(uid))
    assert "self_harm" not in value and "HIGH" not in value
    assert (await store.share_risk(SessionState(user_id=uid))).current_risk == RiskLevel.HIGH
    await client.set(store._risk_key(other), value)
    # Nobody can read this one: it counts as HIGH from now on, with a window that ends, and is replaced.
    found = await store.share_risk(SessionState(user_id=other))
    assert found.current_risk == RiskLevel.HIGH and service_module.risk_runs(found)
    assert (await store.share_risk(SessionState(user_id=other))).checkin_until == found.checkin_until


async def test_two_workers_that_share_at_once_lose_nothing() -> None:
    store, uid = _store(), uuid4()
    first, second = _risk(uid, level=RiskLevel.CRITICAL), _risk(uid, level=RiskLevel.ELEVATED, seconds=3600)
    second.safety_flags = ["means_access"]
    real, done = store._client.pipeline, []

    def _pipeline(*args, **kwargs):
        pipe = real(*args, **kwargs)
        execute = pipe.execute

        async def _execute(*a, **k):
            if not done:
                done.append(True)
                await store.share_risk(second)
            return await execute(*a, **k)
        pipe.execute = _execute
        return pipe
    store._client.pipeline = _pipeline
    found = await store.share_risk(first)
    assert done and found.current_risk == RiskLevel.CRITICAL
    assert set(found.safety_flags) == {"self_harm", "means_access"} and found.checkin_until == second.checkin_until


async def test_an_erasure_takes_the_record_and_refuses_a_new_one(world) -> None:
    here, there = world.worker(), world.worker()
    first = await world.begin(here)
    await world.begin(there)
    await world.says(here, first, CRITICAL_TEXT)
    await there.erase_user_data(world.uid)
    assert [key for key in await world.look._client.keys("*") if str(world.uid) in key] == []
    with pytest.raises(SessionErased):
        await world.look.share_risk(_risk(world.uid))
    result = await world.says(here, first, CRITICAL_TEXT)
    assert _lists(result.response_text)
    assert [key for key in await world.look._client.keys("*") if str(world.uid) in key] == []
    assert world.uid not in here._user_risks and world.uid not in there._user_risks


async def test_the_process_keeps_only_so_many(world, monkeypatch) -> None:
    monkeypatch.setattr(service_module, "MAX_USER_RISKS", 2)
    worker = world.worker()
    for _ in range(4):
        world.uid, world.plan_id = uuid4(), None
        await world.begin(worker)
        await world.turn(worker, ELEVATED_TEXT)
    assert len(worker._user_risks) == 2


# ---- The clinical document ----

def test_the_clinical_document_says_how_long_the_effect_lasts() -> None:
    """A clinician signs this text, so it names what is built, with the numbers of the code."""
    document = (Path(__file__).resolve().parents[3] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    section = " ".join(document.split("## 6. Therapeutic modalities")[1].split("\n## ")[0].split())
    rule = section.split("**How long a risk changes the therapy")[1]
    assert rule.split("**")[0].strip(" ():").startswith("WS-15.F5, D-06; provisional, no clinician has signed it")
    numbers = f"{CRISIS_WATCH_TURNS} messages of the person and {CRISIS_WATCH_SECONDS // 60} minutes"
    assert numbers in rule and "until both have passed" in rule
    for part in ("in the session in which the risk was seen", "every session of the person", "A new risk starts",
                 "the time of the risk is unknown", "The record of the risk",
                 # What therapy does not hear of (WS-15.F5-R0-SPEC-1, CRITICAL-1).
                 "The therapy service goes by the messages that reach it",
                 "with the first message that reaches the therapy service while that watch runs",
                 # Every way past therapy, and a level that the watch gave (WS-15.F5-R1-SPEC-1, CRITICAL-2).
                 "a request for an assessment to the assessment and diagnosis agents",
                 "When the orchestrator cannot read whether a watch runs",
                 # That one message is as strict as after a crisis, the techniques included (WS-15.F5-R2-CRITICAL-1).
                 "crisis instructions, only grounding and distress-tolerance techniques as at HIGH or CRITICAL (on a CBT plan "
                 "none, and no homework), no exposure, and the resources, for this reply only"):
        assert part in rule, part
    assert "lasts for the rest of the session" not in section
