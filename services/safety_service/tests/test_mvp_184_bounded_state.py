"""MVP-184 (WS-12.16): what the safety service remembers of its users has a cap and a time to live.

A user who is forgotten is read from the table at the next check. Nothing that is not stored yet may be lost that way.
"""
from __future__ import annotations

import asyncio
import gc
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from services.safety_service.src.domain.crisis_detector import (
    CrisisDetector,
    CrisisDetectorSettings,
)
from services.safety_service.src.domain.escalation import (
    EscalationManager,
    InMemoryEscalationRepository,
)
from services.safety_service.src.domain.factory import build_crisis_detector
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.tests.test_mvp_085_087_177_179_181_escalation_records import (
    CRISIS,
    _Publisher,
)
from services.safety_service.tests.test_mvp_090_history_signal import LOW_TEXT
from services.safety_service.tests.test_mvp_175_durable_risk_state import (
    ELEVATED_TEXT,
    _check,
    _Detector,
    _GatedRepo,
    _lexicon_is_loaded,  # noqa: F401 - autouse fixture
    _Repo,
    _settle,
    _stores_with,
)
from services.safety_service.tests.test_ws13_f8_watch_clock import _Clocks
from solace_common.enums import CrisisLevel as L

DAY = 86_400


class _Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 26, 12, tzinfo=UTC)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


def _service(*levels, repo=None, escalations=None, clock=None, **settings):
    """A process that tracks 3 users. With ``levels`` it has a stub detector, else the lexicon."""
    service = SafetyService(
        SafetyServiceSettings(**{"max_tracked_users": 3, **settings}),
        _Detector(*levels) if levels else build_crisis_detector(),
        EscalationManager(repository=escalations or InMemoryEscalationRepository()), _Publisher(),
        risk_state_repository=repo, **({"clock": clock} if clock else {}))
    service._risk_load_timeout_seconds = service._record_timeout_seconds = 5.0  # a loaded machine
    return service


async def _others(service, count=3):
    """As many other users as it takes to forget everybody else."""
    users = [uuid4() for _ in range(count)]
    for user in users:
        await _check(service, user=user)
    return users


def _held(service):
    return [set(service._user_risk_history), set(service._recent_turns), set(service._assessment_cache)]


# ---------------------------------------------------------------------------------------------- the cap


async def test_mvp_184_tracked_users_are_capped():
    service = _service(L.LOW)
    first, *rest = await _others(service, 4)
    assert len(service._user_risk_history) == 3 and first not in service._user_risk_history
    assert _held(service) == [set(rest)] * 3


async def test_mvp_184_assessment_cache_is_capped():
    service = _service(L.LOW)
    await _others(service, 4)
    assert len(service._assessment_cache) <= 3


async def test_mvp_184_the_user_who_was_away_longest_is_forgotten():
    service = _service(L.LOW)
    first, second, third = await _others(service)
    await _check(service, user=first)
    [fourth] = await _others(service, 1)
    assert _held(service) == [{first, third, fourth}] * 3


async def test_mvp_184_a_check_never_forgets_its_own_user():
    service, user = _service(max_tracked_users=1), uuid4()
    assert [await _check(service, ELEVATED_TEXT, user=user) for _ in range(2)] == [L.ELEVATED, L.HIGH]
    assert _held(service) == [{user}] * 3


async def test_mvp_184_a_forgotten_user_leaves_nothing_behind():
    """Not in another store of the service either, whatever its name."""
    service = _service(L.LOW, repo=_Repo())
    first, *_ = await _others(service, 4)
    await _settle(service)
    gc.collect()
    assert _stores_with(service, first) == [] and first not in service._live_risks


def test_mvp_184_a_check_that_ends_early_leaves_no_turns_beyond_the_cap():
    """The user can be forgotten while the check waits for the database, and the check can be cancelled after this."""
    service = _service(L.LOW)
    for _ in range(4):
        service._recent_words(uuid4(), "synthetic", uuid4())
    assert len(service._recent_turns) == 3


async def test_mvp_184_a_forgotten_user_is_read_from_the_table_again():
    user, repo = uuid4(), _Repo()
    service = _service(repo=repo)
    assert await _check(service, CRISIS, user=user) == L.CRITICAL
    await _others(service)
    assert user not in service._user_risk_history
    assert await _check(service, LOW_TEXT, user=user) == L.ELEVATED  # the crisis watch is on
    assert repo.rows[user].last_crisis_level == "CRITICAL" and repo.rows[user].crisis_events == 1


async def test_mvp_184_a_record_that_is_not_stored_yet_is_never_dropped():
    class _Down(InMemoryEscalationRepository):
        async def insert_decision(self, record, *, conn=None):
            raise ConnectionError("synthetic")

    service = _service(L.HIGH, escalations=_Down(), max_tracked_users=1)
    await _others(service, 4)
    assert len(service._user_risk_history) == 1 and service.pending_record_retries() == 4


# ---------------------------------------------------------------------------------------------- the time to live


async def test_mvp_184_entries_expire():
    clock = _Clock()
    service, user, other = _service(L.LOW, clock=clock), uuid4(), uuid4()
    await _check(service, user=user)
    clock.advance(DAY)
    await _check(service, user=other)
    assert _held(service)[:2] == [{user, other}] * 2
    clock.advance(1)
    await _check(service, user=other)
    assert _held(service) == [{other}] * 3


async def test_mvp_184_a_user_who_comes_back_after_that_time_is_read_again():
    """Whether somebody else wrote meanwhile must not decide it."""
    clock, repo, user = _Clock(), _Repo(), uuid4()
    service = _service(L.LOW, repo=repo, clock=clock)
    for seconds, loads in ((0, 1), (DAY, 1), (DAY + 1, 2)):
        clock.advance(seconds)
        await _check(service, user=user)
        assert repo.loads == loads
    assert len(service._recent_turns[user]) == 1


async def test_mvp_184_the_cached_answers_keep_their_own_time():
    clock = _Clock()
    service, user, other = _service(L.LOW, clock=clock), uuid4(), uuid4()
    await _check(service, user=user)
    clock.advance(300)
    assert service._get_cached_assessment(user) is not None
    await _check(service, user=other)
    assert set(service._assessment_cache) == {user, other}
    clock.advance(1)
    await _check(service, user=other)
    assert _held(service) == [{user, other}, {user, other}, {other}]
    clock.advance(301)
    assert service._get_cached_assessment(other) is None


async def test_mvp_184_the_oldest_answers_expire_first():
    clock = _Clock()
    service, first, second = _service(L.LOW, clock=clock), uuid4(), uuid4()
    for user in (first, second, first):
        await _check(service, user=user)
        clock.advance(100)
    clock.advance(101)  # the answer for ``second`` is 301 s old, and the newest one for ``first`` 201 s
    [third] = await _others(service, 1)
    assert set(service._assessment_cache) == {first, third}


async def test_mvp_184_a_clock_that_is_set_forgets_nobody(monkeypatch):
    """The state holds the monotonic time of the crisis, which keeps the watch when the wall clock is set (WS-13.F8). So
    without an injected clock only the time that passed ends a state."""
    clocks = _Clocks(monkeypatch)
    service, user = _service(L.HIGH), uuid4()
    await _check(service, user=user)
    for step in (30 * DAY, -60 * DAY):
        clocks.step(step)
        [other] = await _others(service, 1)
        assert {user, other} <= set(service._user_risk_history)
    clocks.step(60 * DAY)
    assert CrisisDetector()._in_crisis_watch(service._risk_of(user).history()) is True
    clocks.advance(DAY + 1)
    [last] = await _others(service, 1)
    assert set(service._user_risk_history) == {last}


# ---------------------------------------------------------------------------------------------- what is still in use


async def test_mvp_184_a_crisis_of_a_user_who_is_forgotten_during_the_check_counts():
    """The model may take 1.5 s. Without a table the object of the check is all there is."""
    service, user, asked, answers = _service(L.HIGH, L.LOW), uuid4(), asyncio.Event(), asyncio.Event()
    original = service._crisis_detector.detect

    async def waits(*args, **kwargs):
        answer = await original(*args, **kwargs)
        if not asked.is_set():
            asked.set()
            await answers.wait()
        return answer

    service._crisis_detector.detect = waits
    check = asyncio.create_task(_check(service, user=user))
    await asyncio.wait_for(asked.wait(), 5)
    risk = service._user_risk_history[user]
    await _others(service)
    assert user not in service._user_risk_history and risk.is_erased is False
    answers.set()
    assert await check == L.HIGH
    assert service._user_risk_history[user] is risk and risk.state.last_crisis_level == "HIGH"
    assert len(service._user_risk_history) == 3


async def test_mvp_184_the_erasure_finds_a_check_of_a_forgotten_user():
    """Nothing would look for the user afterwards."""
    repo, user, asked, answers = _Repo(), uuid4(), asyncio.Event(), asyncio.Event()
    service = _service(L.HIGH, repo=repo)
    original = service._crisis_detector.detect

    async def waits(*args, **kwargs):
        if not asked.is_set():
            asked.set()
            await answers.wait()
        return await original(*args, **kwargs)

    service._crisis_detector.detect = waits
    check = asyncio.create_task(_check(service, user=user))
    await asyncio.wait_for(asked.wait(), 5)
    await _others(service)
    assert user not in service._user_risk_history
    await service.purge_user_count(user)
    answers.set()
    await check
    await _settle(service)
    assert user not in repo.rows and user not in service._live_risks and _stores_with(service, user) == []


async def test_mvp_184_the_erasure_is_tried_again_after_a_save_of_a_forgotten_user():
    """The save can have been stored after the row was deleted."""
    repo, user = _GatedRepo(commits_when_cancelled=True), uuid4()
    service = _service(L.LOW, repo=repo)
    service._record_timeout_seconds, service._risk_save_timeout_seconds = 0.01, 60.0
    await _check(service, user=user)
    await _others(service)
    await asyncio.wait_for(repo.started.wait(), 5)
    assert user not in service._user_risk_history
    with pytest.raises(RuntimeError, match="during the erasure"):
        await service.purge_user(user)
    assert user in repo.rows and _stores_with(service, user) == []
    await service.purge_user(user)
    repo.gate.set()
    await _settle(service)


async def test_mvp_184_the_erasure_is_tried_again_after_a_stored_check_of_a_forgotten_user():
    """The check ends between the two steps of the erasure, so nothing but the row in the table is left of it."""
    repo, user = _Repo(), uuid4()
    service = _service(L.LOW, repo=repo, max_tracked_users=1)
    await _check(service, user=user)
    await service.purge_user_count(user)
    del repo.rows[user]  # the store of the table
    await _check(service, user=user)
    await _others(service, 1)
    await _settle(service)
    gc.collect()
    assert user in repo.rows and user not in service._live_risks
    with pytest.raises(RuntimeError, match="during the erasure"):
        await service.purge_user(user)
    await service.purge_user_count(user)  # the next delivery of the event
    assert await service.purge_user(user) is None


@pytest.mark.parametrize("still_runs", [True, False], ids=["still-runs", "is-stored"])
async def test_mvp_184_the_erasure_is_tried_again_after_a_check_during_its_last_step(monkeypatch, still_runs):
    """The user has no state before, and is forgotten again before ``purge_user`` looks for the second time."""
    repo, user, asked, answers = _Repo(), uuid4(), asyncio.Event(), asyncio.Event()
    service = _service(L.LOW, repo=repo)
    detect, pseudonymize = service._crisis_detector.detect, service._escalation_manager.pseudonymize_user
    checks = []

    async def waits(*args, **kwargs):
        if still_runs and not asked.is_set():
            asked.set()
            await answers.wait()
        return await detect(*args, **kwargs)

    async def with_a_check(user_id):
        checks.append(asyncio.create_task(_check(service, user=user)))
        await asyncio.wait_for(asked.wait() if still_runs else checks[0], 5)
        await _others(service)
        gc.collect()
        assert user not in service._user_risk_history and (user in service._live_risks) == still_runs
        return await pseudonymize(user_id)

    monkeypatch.setattr(service._crisis_detector, "detect", waits)
    monkeypatch.setattr(service._escalation_manager, "pseudonymize_user", with_a_check)
    await service.purge_user_count(user)
    with pytest.raises(RuntimeError, match="during the erasure"):
        await service.purge_user(user)
    answers.set()
    await checks[0]
    await _settle(service)
    assert user in repo.rows  # what the next delivery of the event deletes


async def test_mvp_184_a_check_of_somebody_else_does_not_hold_up_the_erasure():
    service, user = _service(L.LOW, repo=_Repo(), max_tracked_users=1), uuid4()
    await service.purge_user_count(user)
    await _others(service, 2)
    assert await service.purge_user(user) is None


async def test_mvp_184_an_erasure_that_was_tried_again_starts_anew():
    """A check before the second DELETE does not fail the second attempt: its row is gone."""
    service, user = _service(L.LOW, repo=_Repo(), max_tracked_users=1), uuid4()
    await service.purge_user_count(user)
    await _check(service, user=user)
    await service.purge_user_count(user)
    assert await service.purge_user(user) is None


async def test_mvp_184_an_erasure_that_never_ended_is_forgotten(monkeypatch):
    """The consumer cancels an attempt after 30 s, and the next one can be in another process."""
    clocks, service, ended = _Clocks(monkeypatch), _service(L.LOW, repo=_Repo()), uuid4()
    for _ in range(3):
        await service.purge_user_count(uuid4())
    clocks.advance(30)
    await service.purge_user_count(ended)
    assert len(service._erasures) == 4  # an attempt that can still run keeps its note
    clocks.advance(31)
    await _check(service, user=ended)
    await service.purge_user_count(uuid4())
    assert len(service._erasures) == 2
    with pytest.raises(RuntimeError, match="during the erasure"):
        await service.purge_user(ended)
    assert len(service._erasures) == 1


async def test_mvp_184_the_note_of_an_erasure_does_not_name_the_user():
    service, user = _service(L.LOW, repo=_Repo()), uuid4()
    await service.purge_user_count(user)
    [note] = service._erasures.items()
    assert str(user) not in repr(note) and user.hex not in repr(note) and user.bytes not in note


async def test_mvp_184_a_crisis_during_the_save_of_a_forgotten_user_is_stored():
    """A user has one save at a time, and it writes what comes later. So it must see the state of the next check."""
    repo, user = _GatedRepo(), uuid4()
    service = _service(L.LOW, L.NONE, L.NONE, L.NONE, L.HIGH, repo=repo)
    service._record_timeout_seconds, service._risk_save_timeout_seconds = 0.01, 60.0
    await _check(service, user=user)
    await _others(service)
    assert user in service._risk_saves and user not in service._user_risk_history
    await _check(service, user=user)
    repo.gate.set()
    await _settle(service)
    assert (repo.rows[user].last_crisis_level, repo.rows[user].recent_levels) == ("HIGH", ("LOW", "HIGH"))


async def test_mvp_184_a_state_that_could_not_be_stored_is_not_forgotten():
    repo, user = _Repo(), uuid4()
    repo.save_error = repo.load_error = ConnectionError("synthetic detail")
    service = _service(repo=repo)
    service._record_retry_backoff_base = 0.0
    await _check(service, CRISIS, user=user)
    await _others(service)
    assert user not in service._user_risk_history
    assert await _check(service, LOW_TEXT, user=user) == L.ELEVATED  # and the database still does not answer
    await _others(service)
    repo.save_error = repo.load_error = None
    service.start_due_records()
    await _settle(service)
    assert repo.rows[user].last_crisis_level == "CRITICAL"


async def test_mvp_184_in_an_outage_only_the_crises_are_kept_beyond_the_cap():
    """Those must be stored. The levels of the others would fill the memory for as long as the outage lasts."""
    repo = _Repo()
    repo.save_error = ConnectionError("synthetic detail")
    service = _service(*[L.LOW] * 5, *[L.HIGH] * 5, L.LOW, repo=repo)
    service._record_retry_backoff_base = 0.0
    users = await _others(service, 11)
    assert set(service._unsaved_risks) == {*users[:3], *users[5:10]}
    repo.save_error = None
    for _ in range(3):  # a few at a time
        service.start_due_records()
        await _settle(service)
    assert set(repo.rows) == {*users[:3], *users[5:10]} and service._unsaved_risks == {}


async def test_mvp_184_a_save_that_waits_already_keeps_its_backoff_when_the_cap_is_reached():
    repo, user = _Repo(), uuid4()
    repo.save_error = ConnectionError("synthetic detail")
    service = _service(L.LOW, repo=repo, max_tracked_users=1)
    for failures in (1, 2):
        await _check(service, user=user)
        assert service._unsaved_risks[user].failures == failures


async def test_mvp_184_a_new_crisis_of_a_user_with_a_stored_one_is_kept_in_an_outage():
    repo, user = _Repo(), uuid4()
    service = _service(L.HIGH, L.LOW, L.LOW, L.LOW, L.HIGH, repo=repo)
    await _check(service, user=user)
    repo.save_error = ConnectionError("synthetic detail")
    await _others(service)
    assert len(service._unsaved_risks) == 3
    await _check(service, user=user)
    assert user in service._unsaved_risks


async def test_mvp_184_a_stored_crisis_is_no_reason_to_wait_beyond_the_cap():
    """Else everybody who ever had a crisis would fill the memory in a long outage. The table has the crisis."""
    repo, user = _Repo(), uuid4()
    service = _service(L.HIGH, L.LOW, repo=repo)
    await _check(service, user=user)
    repo.save_error = ConnectionError("synthetic detail")
    others = await _others(service)
    await _check(service, user=user)
    risk = service._user_risk_history[user]
    assert risk.state.last_crisis_at is not None and risk.state != risk.saved  # the new level is not stored
    assert set(service._unsaved_risks) == set(others)


# ---------------------------------------------------------------------------------------------- the settings


def test_mvp_184_the_settings_have_the_values_of_the_contract(monkeypatch):
    for name in ("MAX_TRACKED_USERS", "STATE_TTL_SECONDS"):
        monkeypatch.delenv(f"SAFETY_SERVICE_{name}", raising=False)
    settings = SafetyServiceSettings(_env_file=None)
    assert (settings.max_tracked_users, settings.state_ttl_seconds) == (10_000, DAY)
    monkeypatch.setenv("SAFETY_SERVICE_MAX_TRACKED_USERS", "7")
    monkeypatch.setenv("SAFETY_SERVICE_STATE_TTL_SECONDS", "3600")
    settings = SafetyServiceSettings(_env_file=None)
    assert (settings.max_tracked_users, settings.state_ttl_seconds) == (7, 3600)


@pytest.mark.parametrize("name", ["max_tracked_users", "state_ttl_seconds"])
@pytest.mark.parametrize("value", [0, -1])
def test_mvp_184_the_settings_are_positive(name, value):
    with pytest.raises(ValidationError):
        SafetyServiceSettings(**{name: value})


def test_mvp_184_the_state_must_live_as_long_as_the_crisis_watch():
    """Else the watch would end early without a word."""
    detector = CrisisDetector(CrisisDetectorSettings(crisis_watch_seconds=1800))
    SafetyService(SafetyServiceSettings(state_ttl_seconds=1800), detector)
    with pytest.raises(ValueError, match="SAFETY_SERVICE_STATE_TTL_SECONDS.*CRISIS_WATCH_SECONDS"):
        SafetyService(SafetyServiceSettings(state_ttl_seconds=1799), detector)
