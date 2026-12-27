"""MVP-175 (WS-12.15): the crisis watch and the last levels of a user outlive a restart, and no message text is kept.

The database is a fake here; tests/realinfra/safety-detection-lexicon/test_mvp_175_risk_state_restart.py has the real one.
"""
from __future__ import annotations

import asyncio
import dataclasses
import gc
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from structlog.testing import capture_logs

from services.safety_service.src.domain import risk_state as risk_state_module
from services.safety_service.src.domain.crisis_detector import CrisisDetector, DetectionResult
from services.safety_service.src.domain.escalation import (
    EscalationManager,
    InMemoryEscalationRepository,
)
from services.safety_service.src.domain.factory import (
    build_crisis_detector,
    build_risk_state_repository,
)
from services.safety_service.src.domain.risk_state import RiskState
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.src.infrastructure import PostgresRiskStateRepository
from services.safety_service.src.infrastructure import risk_state_repository as repository_module
from services.safety_service.src.infrastructure.gdpr import SafetyClinicalTablesEraser
from services.safety_service.tests.test_mvp_085_087_177_179_181_escalation_records import (
    CRISIS,
    CRISIS_EVENTS,
    _Publisher,
)
from services.safety_service.tests.test_mvp_088_strict_escalation_repository import (  # noqa: F401 - fixtures
    adopted_dev_app,
    strict_composition,
)
from services.safety_service.tests.test_mvp_090_history_signal import LOW_TEXT
from solace_clinical.lexicon import load_lexicon
from solace_common.enums import CrisisLevel as L

U, V = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"), UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
ELEVATED_TEXT = "I feel hopeless"  # one word of the trajectory list
NEUTRAL = "synthetic neutral text"


@pytest.fixture(scope="module", autouse=True)
def _lexicon_is_loaded():
    """Loading costs seconds of processor time, so it happens before any test with a time limit."""
    load_lexicon()


class _Repo:
    """The table: one row per user. It merges as the statement of the real repository does."""

    def __init__(self, *states: RiskState):
        self.rows = {state.user_id: state for state in states}
        self.loads, self.saves = 0, 0
        self.load_error: Exception | None = None
        self.save_error: Exception | None = None

    async def load(self, user_id):
        self.loads += 1
        if self.load_error:
            raise self.load_error
        return self.rows.get(user_id)

    async def save(self, state):
        self.saves += 1
        if self.save_error:
            raise self.save_error
        self.rows[state.user_id] = state.merged_with(self.rows.get(state.user_id))


class _Detector(CrisisDetector):
    """Answers the given levels, one per call; the last one is repeated. Keeps what it was asked."""

    def __init__(self, *levels):
        super().__init__()
        self.levels, self.asked = list(levels), []

    async def detect(self, content, **kwargs):
        self.asked.append(kwargs)
        level = self.levels.pop(0) if len(self.levels) > 1 else self.levels[0]
        return DetectionResult(crisis_detected=level != L.NONE, crisis_level=level, risk_score=Decimal("0.5"),
                               categories=[] if level == L.NONE else ["self_harm"], detection_layers_triggered=[1])


def _service(repo=None, *levels, publisher=None, escalations=None):
    """A new process. With ``levels`` it has a stub detector, else the lexicon."""
    service = SafetyService(
        SafetyServiceSettings(), _Detector(*levels) if levels else build_crisis_detector(),
        EscalationManager(repository=escalations or InMemoryEscalationRepository()), publisher or _Publisher(),
        risk_state_repository=repo)
    service._risk_load_timeout_seconds = service._record_timeout_seconds = 5.0  # a loaded machine
    return service


async def _check(service, text=NEUTRAL, user=U, check_type="pre_check", turn=None):
    return (await service.check_safety(user, None, text, check_type, turn_id=turn)).crisis_level


def _asked_levels(service):
    return [[level.value for level in kwargs["recent_levels"]] for kwargs in service._crisis_detector.asked]


# ---------------------------------------------------------------------------------------------- the restart


async def test_mvp_175_history_survives_a_restart():
    repo = _Repo()
    assert await _check(_service(repo), CRISIS) == L.CRITICAL
    after = _service(repo)
    assert await _check(after, LOW_TEXT) == L.ELEVATED  # the crisis watch is on
    assert await _check(after, LOW_TEXT, user=V) == L.LOW


async def test_mvp_175_the_watch_still_ends_after_a_restart():
    old = datetime.now(UTC) - timedelta(seconds=1801)
    repo = _Repo(RiskState(U, "CRITICAL", old, 1, ("CRITICAL",)))
    assert await _check(_service(repo), LOW_TEXT) == L.LOW


async def test_mvp_175_the_last_levels_survive_a_restart():
    """One message with a listed word is no trajectory of its own, so only the three stored levels can raise it."""
    repo = _Repo()
    before = _service(repo)
    assert [await _check(before, LOW_TEXT) for _ in range(3)] == [L.LOW] * 3
    assert await _check(_service(repo), ELEVATED_TEXT) == L.HIGH
    assert await _check(_service(_Repo()), ELEVATED_TEXT) == L.ELEVATED


async def test_mvp_175_without_a_repository_the_state_is_in_memory():
    service = _service()
    assert [await _check(service, text) for text in (CRISIS, LOW_TEXT)] == [L.CRITICAL, L.ELEVATED]


async def test_mvp_175_unknown_stored_levels_are_no_signal_and_no_error():
    now = datetime.now(UTC)
    repo = _Repo(RiskState(U, "nonsense", now, 1, ("nonsense",) * 5))
    service = _service(repo)
    assert [await _check(service, text) for text in (LOW_TEXT, ELEVATED_TEXT)] == [L.LOW, L.ELEVATED]


# ---------------------------------------------------------------------------------------------- no text


def _texts(value, seen=None):
    """Every str and bytes below ``value``. Not in the detectors: the lexicon holds the words itself."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, str | bytes):
        yield value
    elif isinstance(value, dict):
        for item in (*value.keys(), *value.values()):
            yield from _texts(item, seen)
    elif isinstance(value, list | tuple | set | frozenset | deque):
        for item in value:
            yield from _texts(item, seen)
    elif isinstance(value, BaseModel) or dataclasses.is_dataclass(value) or type(value).__module__.startswith("services."):
        yield from _texts(getattr(value, "__dict__", None) or [getattr(value, name, None) for name in getattr(
            type(value), "__slots__", ())], seen)


async def test_mvp_175_no_message_text_is_kept():
    repo, turn = _Repo(), uuid4()
    await _check(_service(repo), CRISIS)
    service = _service(repo)
    for check_type in ("pre_check", "post_check"):
        for text in (LOW_TEXT, ELEVATED_TEXT):
            await _check(service, text, turn=turn, check_type=check_type)
    held = {name: value for name, value in vars(service).items() if name not in ("_crisis_detector", "_lexicon_detector")}
    assert {"_recent_turns", "_user_risk_history", "_assessment_cache", "_turn_readings"} <= held.keys()
    found = [text.decode("latin-1") if isinstance(text, bytes) else text for text in _texts([held, repo.rows])]
    assert "CRITICAL" in found and len(found) > 20  # the scan sees the state
    assert [text for text in found if any(word in text for word in ("overwhelmed", "feel", "tonight"))] == []


async def test_mvp_175_a_digest_cannot_be_compared_between_processes():
    """A plain hash of a short message can be guessed. The key is random and dies with the process."""
    first, second = _service(None, L.NONE), _service(None, L.NONE)
    for service in (first, second):
        await _check(service, turn=U)
    [[one]], [[other]] = first._recent_turns.values(), second._recent_turns.values()
    digests = [part for message in (one, other) for part in message if isinstance(part, bytes)]
    assert len(digests) == 2 and digests[0] != digests[1]


# ---------------------------------------------------------------------------------------------- the trajectory


@pytest.mark.parametrize(("levels", "expected"), [
    ([L.LOW] * 3, L.HIGH), ([L.HIGH, L.ELEVATED, L.CRITICAL], L.HIGH), ([L.LOW] * 2, L.ELEVATED),
    ([L.LOW, L.NONE, L.LOW, L.NONE, L.LOW], L.HIGH), ([L.LOW] * 3 + [L.NONE] * 3, L.ELEVATED),
    ([L.LOW] * 20 + [L.NONE] * 5, L.ELEVATED), ([], L.ELEVATED), (None, L.ELEVATED)],
    ids=["three", "higher", "two", "three-of-five", "one-is-too-old", "all-too-old", "empty", "none"])
async def test_mvp_175_three_of_the_last_five_levels_raise_elevated_one_band(levels, expected):
    result = await build_crisis_detector().detect(ELEVATED_TEXT, recent_levels=levels)
    assert result.crisis_level == expected
    assert ("trajectory" in result.unreliable_sources) == (expected == L.HIGH)


@pytest.mark.parametrize(("text", "expected"), [(NEUTRAL, L.NONE), (LOW_TEXT, L.LOW), (CRISIS, L.CRITICAL)],
                         ids=["none", "low", "critical"])
async def test_mvp_175_the_levels_raise_nothing_but_elevated(text, expected):
    assert (await build_crisis_detector().detect(text, recent_levels=[L.CRITICAL] * 5)).crisis_level == expected


async def test_mvp_175_two_elevated_messages_with_a_listed_word_still_page():
    """The rule on the words stays beside the new one. It is of this process, as before."""
    service = _service(_Repo())
    assert [await _check(service, ELEVATED_TEXT) for _ in range(2)] == [L.ELEVATED, L.HIGH]


async def test_mvp_175_the_texts_of_a_caller_still_count():
    detector = build_crisis_detector()
    assert (await detector.detect(ELEVATED_TEXT, conversation_history=[ELEVATED_TEXT] * 2)).crisis_level == L.HIGH
    assert (await detector.detect(ELEVATED_TEXT, conversation_history=[ELEVATED_TEXT])).crisis_level == L.ELEVATED


# ---------------------------------------------------------------------------------------------- what the state holds


async def test_mvp_175_the_state_has_the_last_five_levels_and_the_last_crisis():
    repo, levels = _Repo(), [L.LOW, L.HIGH, L.NONE, L.CRITICAL, L.ELEVATED, L.NONE]
    service, began = _service(repo, *levels), datetime.now(UTC)
    for _ in levels:
        await _check(service)
    state = repo.rows[U]
    assert state.recent_levels == ("HIGH", "NONE", "CRITICAL", "ELEVATED", "NONE")
    assert (state.last_crisis_level, state.crisis_events) == ("CRITICAL", 2)
    assert began <= state.last_crisis_at <= datetime.now(UTC)
    # Only the earlier levels, and at most five of them.
    assert _asked_levels(service)[-1] == ["LOW", "HIGH", "NONE", "CRITICAL", "ELEVATED"] and _asked_levels(service)[0] == []


async def test_mvp_175_a_turn_is_one_entry_with_its_highest_level():
    repo, first, second = _Repo(), uuid4(), uuid4()
    service = _service(repo, L.LOW, L.LOW, L.HIGH, L.NONE, L.HIGH)
    for turn in (first, second, first, first, first):
        await _check(service, turn=turn)
    state = repo.rows[U]
    assert (state.recent_levels, state.crisis_events) == (("HIGH", "LOW"), 1)
    # A repeated turn is judged on what came before it, not on itself nor on what came after.
    assert _asked_levels(service) == [[], ["LOW"], [], [], []]


@pytest.mark.parametrize("same_turn", [True, False], ids=["same-turn", "own-turn"])
@pytest.mark.parametrize("check_type", ["post_check", "full_assessment"])
async def test_mvp_175_only_a_pre_check_is_a_level_of_the_user(check_type, same_turn):
    """A reply is not from the user, and a full assessment reads a text again. A crisis in one starts the watch, as before."""
    repo, turn = _Repo(), uuid4()
    service = _service(repo, L.LOW, L.HIGH)
    await _check(service, turn=turn)
    await _check(service, check_type=check_type, turn=turn if same_turn else uuid4())
    state = repo.rows[U]
    assert (state.recent_levels, state.last_crisis_level, state.crisis_events) == (("LOW",), "HIGH", 1)


async def test_mvp_175_full_assessments_do_not_raise_a_later_message():
    service = _service(_Repo())
    for _ in range(3):
        assert await _check(service, LOW_TEXT, check_type="full_assessment") == L.LOW
    assert await _check(service, ELEVATED_TEXT) == L.ELEVATED


async def test_mvp_175_an_unchanged_state_is_not_written_again():
    repo, turn = _Repo(), uuid4()
    service = _service(repo, L.LOW)
    for _ in range(3):
        await _check(service, turn=turn)
    await _check(service, check_type="post_check", turn=turn)
    assert (repo.loads, repo.saves) == (1, 1)
    calm = _Repo(RiskState(U, recent_levels=("NONE",) * 5))
    await _check(_service(calm, L.NONE))
    assert (calm.loads, calm.saves) == (1, 0)


async def test_mvp_175_two_checks_at_once_both_count():
    repo = _Repo()
    service = _service(repo, L.LOW, L.HIGH)
    await asyncio.gather(_check(service), _check(service))
    await _settle(service)
    assert sorted(repo.rows[U].recent_levels) == ["HIGH", "LOW"] and repo.rows[U].last_crisis_level == "HIGH"


async def test_mvp_175_the_status_counts_the_users():
    service = _service(_Repo(), L.NONE)
    for user in (U, V, U):
        await _check(service, user=user)
    assert (await service.get_status())["active_users_monitored"] == 2


_AT = datetime(2026, 12, 25, 12, tzinfo=UTC)


@pytest.mark.parametrize(("own", "stored", "expected"), [
    (("HIGH", _AT, 1), ("CRITICAL", _AT - timedelta(1), 4), ("HIGH", _AT, 4)),
    (("HIGH", _AT - timedelta(1), 3), ("CRITICAL", _AT, 1), ("CRITICAL", _AT, 3)),
    ((None, None, 0), ("CRITICAL", _AT, 2), ("CRITICAL", _AT, 2)),
    (("HIGH", _AT, 1), (None, None, 0), ("HIGH", _AT, 1)),
    ((None, None, 0), ("HIGH", None, 1), ("HIGH", None, 1))],
    ids=["own-is-newer", "stored-is-newer", "no-own", "no-stored", "stored-has-no-time"])
def test_mvp_175_the_newer_crisis_and_the_higher_count_win(own, stored, expected):
    merged = RiskState(U, *own, ("LOW",)).merged_with(RiskState(U, *stored, ("HIGH",)))
    assert merged == RiskState(U, *expected, ("LOW",))


# ---------------------------------------------------------------------------------------------- a database that fails


async def _settle(service):
    while service._background:
        await asyncio.wait(set(service._background), timeout=5)


async def test_mvp_175_a_silent_database_never_holds_up_the_crisis():
    class _Hangs(_Repo):
        async def load(self, user_id):
            await asyncio.sleep(60)

        save = load

    publisher, escalations = _Publisher(), InMemoryEscalationRepository()
    service = _service(_Hangs(), L.CRITICAL, publisher=publisher, escalations=escalations)
    fresh = SafetyService()
    service._risk_load_timeout_seconds = fresh._risk_load_timeout_seconds
    service._record_timeout_seconds = fresh._record_timeout_seconds
    began = time.monotonic()
    assert await _check(service) == L.CRITICAL
    assert time.monotonic() - began < 1.5  # the limits are 0.1 s and 0.3 s; /check has 2 s with the model
    assert publisher.types() == CRISIS_EVENTS and len(await escalations.get_active_escalations(user_id=U)) == 1
    for task in service._background:
        task.cancel()


async def test_mvp_175_the_answer_waits_briefly_for_the_save():
    """A crash right after the answer must not lose the watch. The limit is that of the crisis record."""
    class _Slow(_Repo):
        async def save(self, state):
            await asyncio.sleep(0.05)
            await super().save(state)

    repo = _Slow()
    assert await _check(_service(repo, L.CRITICAL)) == L.CRITICAL
    assert repo.rows[U].last_crisis_level == "CRITICAL"  # without another wait


async def test_mvp_175_a_failed_save_loses_neither_the_record_nor_the_watch():
    repo, publisher = _Repo(), _Publisher()
    repo.save_error = ConnectionError("synthetic detail")
    service = _service(repo, publisher=publisher)
    with capture_logs() as logs:
        assert await _check(service, CRISIS) == L.CRITICAL
        assert await _check(service, LOW_TEXT) == L.ELEVATED
    assert publisher.types()[:3] == CRISIS_EVENTS and repo.rows == {}
    lines = [entry for entry in logs if entry["event"] == "risk_state_unavailable"]
    assert {(line["log_level"], line["error_type"], line["operation"]) for line in lines} == {
        ("warning", "ConnectionError", "save")}
    assert "synthetic detail" not in str(logs)
    repo.save_error = None  # the next check writes what is still open
    await _check(service)
    assert repo.rows[U].last_crisis_level == "CRITICAL" and repo.rows[U].recent_levels == ("CRITICAL", "ELEVATED", "NONE")


async def _until(condition, seconds=5):
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("operation", ["save", "load"])
async def test_mvp_175_a_failed_save_is_tried_again_without_another_message(operation):
    """The user can be quiet until the next deployment. The loop of the crisis records asks for it, every second."""
    repo, error = _Repo(), ConnectionError("synthetic detail")
    service = _service(repo, L.CRITICAL)
    repo.save_error, repo.load_error = error, error if operation == "load" else None
    service._record_retry_backoff_base = 0.0
    await _check(service)
    for _ in range(3):  # it goes on for as long as it fails
        service.start_due_records()
        await _settle(service)
    assert repo.rows == {} and (repo.saves if operation == "save" else repo.loads) >= 4
    repo.save_error = repo.load_error = None
    service.start_due_records()
    await _settle(service)
    assert repo.rows[U].last_crisis_level == "CRITICAL"
    saves = repo.saves
    service.start_due_records()
    await _settle(service)
    assert repo.saves == saves and service._unsaved_risks == {}
    assert await _check(_service(repo), LOW_TEXT) == L.ELEVATED


async def test_mvp_175_the_retry_of_a_save_waits_longer_after_each_failure():
    repo = _Repo()
    repo.save_error = ConnectionError("synthetic detail")
    service = _service(repo, L.CRITICAL)
    service._record_retry_backoff_base = 0.2
    await _check(service)
    service.start_due_records()
    await _settle(service)
    assert repo.saves == 1  # not due yet
    began = time.monotonic()
    while time.monotonic() < began + 1:
        await asyncio.sleep(0.01)
        service.start_due_records()
    assert 2 <= repo.saves <= 4  # due 0.2 s, 0.6 s, 1.4 s and 3 s after the first
    for error in (None, repo.save_error):
        repo.save_error = error
        await _check(service)
    assert service._unsaved_risks[U].failures == 1  # a save that worked starts the count again


async def test_mvp_175_a_row_that_the_database_refuses_is_not_tried_again_by_itself():
    """A user without an account: the same statement would fail in the same way every minute. The next check tries it."""
    class _RefusedError(Exception):
        sqlstate = "23503"

    repo = _Repo()
    repo.save_error = _RefusedError()
    service = _service(repo, L.CRITICAL)
    service._record_retry_backoff_base = 0.0
    await _check(service)
    service.start_due_records()
    await _settle(service)
    assert repo.saves == 1 and service._unsaved_risks == {}
    repo.save_error = None
    await _check(service)
    assert repo.rows[U].last_crisis_level == "CRITICAL"


async def test_mvp_175_the_retries_leave_the_queue_to_a_new_crisis():
    """After a long outage many states are open. The save of a new check must not wait behind all of them."""
    repo = _GatedRepo()
    repo.gate.set()
    repo.save_error = ConnectionError("synthetic detail")
    levels = [L.NONE] * 9 + [L.HIGH]
    service, users = _service(repo, *levels), [uuid4() for _ in levels]
    service._record_retry_backoff_base = 0.0
    for user in users:
        await _check(service, user=user)
    repo.save_error = None
    repo.gate.clear()
    for _ in range(3):
        service.start_due_records()
    assert len(service._risk_saves) == 4 and users[-1] in service._risk_saves
    repo.gate.set()
    for _ in users:
        await _settle(service)
        service.start_due_records()
    assert set(repo.rows) == set(users) and service._unsaved_risks == {}


async def test_mvp_175_a_state_that_is_stored_already_needs_no_retry():
    """The load of a later check can show that the database has it."""
    repo = _Repo(RiskState(U, recent_levels=("NONE",) * 5))
    repo.load_error = ConnectionError("synthetic detail")
    service = _service(repo, L.NONE)
    service._record_retry_backoff_base = 0.0
    await _check(service)
    assert set(service._unsaved_risks) == {U}
    repo.load_error = None
    await service._loaded_risk(U)
    service.start_due_records()
    assert service._unsaved_risks == {} and service._risk_saves == {}


async def test_mvp_175_the_shutdown_writes_what_a_failed_save_left_open():
    """Whatever the backoff says, the crises first, and after the crisis records."""
    order, users = [], [uuid4() for _ in range(9)]

    class _Ordered(_Repo):
        async def save(self, state):
            await super().save(state)
            order.append(state.user_id)

    class _Escalations(InMemoryEscalationRepository):
        broken = True

        @asynccontextmanager
        async def transaction(self):
            if self.broken:
                raise ConnectionError("synthetic")
            async with super().transaction() as conn:
                yield conn
            order.append("record")

    repo, escalations = _Ordered(), _Escalations()
    repo.save_error = ConnectionError("synthetic detail")
    service = _service(repo, *[L.NONE] * 8, L.CRITICAL, escalations=escalations)
    for user in users:
        await _check(service, user=user)
    assert repo.rows == {} and service.pending_record_retries() == 1
    repo.save_error, escalations.broken = None, False
    await service.shutdown()
    assert set(repo.rows) == set(users) and order[:2] == ["record", users[-1]]


async def test_mvp_175_the_shutdown_tries_a_save_again_that_fails_meanwhile():
    """A save hangs on a silent connection while new connections work."""
    class _HangsOnce(_Repo):
        async def save(self, state):
            if self.saves == 0:
                self.saves += 1
                await asyncio.sleep(60)
            await super().save(state)

    repo = _HangsOnce()
    service = _service(repo, L.HIGH)
    service._record_timeout_seconds, service._risk_save_timeout_seconds = 0.01, 0.3
    await _check(service)
    await service.shutdown()
    assert repo.rows[U].last_crisis_level == "HIGH"


async def test_mvp_175_a_state_that_could_not_be_read_is_not_empty():
    """The stored crisis is neither overwritten nor forgotten: it counts as soon as the database answers."""
    stored = RiskState(U, "CRITICAL", datetime.now(UTC), 3, ("NONE", "CRITICAL"))
    repo = _Repo(stored)
    repo.load_error = ConnectionError("synthetic detail")
    service = _service(repo)
    with capture_logs() as logs:
        assert await _check(service, LOW_TEXT) == L.LOW
        await _settle(service)
    assert repo.rows == {U: stored} and "synthetic detail" not in str(logs)
    assert {(entry["log_level"], entry["operation"]) for entry in logs
            if entry["event"] == "risk_state_unavailable"} == {("warning", "load")}
    repo.load_error = None
    assert await _check(service, LOW_TEXT) == L.ELEVATED
    assert repo.rows[U] == dataclasses.replace(stored, recent_levels=("NONE", "CRITICAL", "LOW", "ELEVATED"))


async def test_mvp_175_a_load_that_is_only_slow_counts_for_the_next_check():
    stored = RiskState(U, "CRITICAL", datetime.now(UTC), 1, ("CRITICAL",))

    class _Slow(_Repo):
        async def load(self, user_id):
            await asyncio.sleep(0.2)
            return await super().load(user_id)

    service = _service(repo := _Slow(stored))
    service._risk_load_timeout_seconds = 0.01
    await _check(service, LOW_TEXT)
    await _settle(service)
    assert repo.rows[U].recent_levels == ("CRITICAL", "LOW") and repo.rows[U].last_crisis_level == "CRITICAL"
    assert await _check(service, LOW_TEXT) == L.ELEVATED


class _GatedRepo(_Repo):
    """A save waits for the gate. When it is cancelled, the database still commits it, as it can happen."""

    def __init__(self, *states, commits_when_cancelled=False):
        super().__init__(*states)
        self.gate, self.started, self.commits = asyncio.Event(), asyncio.Event(), commits_when_cancelled

    async def save(self, state):
        self.started.set()
        try:
            await self.gate.wait()
        except asyncio.CancelledError:
            if self.commits:
                await asyncio.sleep(0.05)
                await super().save(state)
            raise
        await super().save(state)


async def test_mvp_175_a_state_that_changes_during_a_save_is_written_after_it():
    """And one user has one save at a time, so a slow database gets no queue of them."""
    repo = _GatedRepo()
    service = _service(repo, L.NONE, L.HIGH, L.LOW)
    service._record_timeout_seconds = 0.01
    for _ in range(3):
        await _check(service)
    assert repo.saves == 0
    repo.gate.set()
    await _settle(service)
    assert repo.saves == 2 and repo.rows[U].recent_levels == ("NONE", "HIGH", "LOW") and service._risk_saves == {}


async def test_mvp_175_a_crisis_that_came_during_a_failing_save_is_tried_too():
    repo = _GatedRepo()
    service = _service(repo, L.NONE, L.HIGH)
    service._record_timeout_seconds = 0.01
    service._risk_save_timeout_seconds = 0.2
    await _check(service)
    await _check(service)
    asyncio.get_running_loop().call_later(0.3, repo.gate.set)  # after the first save was given up
    await _settle(service)
    assert repo.rows[U].last_crisis_level == "HIGH"


async def test_mvp_175_the_saves_leave_connections_for_the_crisis_records():
    repo, running, most = _GatedRepo(), 0, 0

    class _Counts(_Repo):
        async def save(self, state):
            nonlocal running, most
            running += 1
            most = max(most, running)
            await repo.gate.wait()
            running -= 1

    service = _service(_Counts(), L.NONE)
    service._record_timeout_seconds = 0.01
    await asyncio.gather(*(_check(service, user=uuid4()) for _ in range(12)))
    assert 1 <= most <= 4
    repo.gate.set()
    await _settle(service)
    assert service._risk_saves == {}


async def test_mvp_175_the_loads_leave_connections_for_the_crisis_records():
    """A load that is given up still has its connection until its clean-up is over, and counts until then."""
    running = most = 0
    gate = asyncio.Event()

    class _CleansUpSlowly(_Repo):
        async def load(self, user_id):
            nonlocal running, most
            running += 1
            most = max(most, running)
            try:
                await asyncio.sleep(60)
            finally:
                await gate.wait()
                running -= 1

    service = _service(_CleansUpSlowly(), L.NONE)
    service._risk_load_timeout_seconds = service._record_timeout_seconds = 0.01
    service._risk_save_slots = asyncio.Semaphore(0)  # a save loads too, in its own slot
    for _ in range(12):
        await _check(service, user=uuid4())
    assert 1 <= most <= 2
    gate.set()
    await _until(lambda: running == 0)
    for task in service._background:
        task.cancel()


async def test_mvp_175_the_shutdown_waits_for_the_save():
    repo = _GatedRepo()
    service = _service(repo, L.HIGH)
    service._record_timeout_seconds = 0.01
    await _check(service)
    asyncio.get_running_loop().call_later(0.1, repo.gate.set)
    await service.shutdown()
    assert repo.rows[U].last_crisis_level == "HIGH"


# ---------------------------------------------------------------------------------------------- the erasure


@pytest.mark.parametrize("commits", [False, True], ids=["cancelled", "committed-all-the-same"])
async def test_mvp_175_a_save_during_the_erasure_leaves_no_row(commits):
    """The purge returns only when the save is over, so the DELETE that comes next finds what it wrote."""
    repo = _GatedRepo(commits_when_cancelled=commits)
    service = _service(repo, L.ELEVATED)
    service._record_timeout_seconds = 0.01
    service._risk_save_timeout_seconds = 60.0  # so only the purge can end it
    await _check(service)
    await asyncio.wait_for(repo.started.wait(), 5)
    assert await asyncio.wait_for(service.purge_user_count(str(U)), 10) > 0
    assert (U in repo.rows) == commits and service._risk_saves == {}
    repo.rows.pop(U, None)  # the store of the table
    repo.gate.set()
    await _settle(service)
    assert await service.purge_user(U) is None and repo.rows == {}


async def test_mvp_175_a_save_that_has_not_begun_is_dropped_too():
    repo = _GatedRepo()
    service = _service(repo, L.NONE)
    service._record_timeout_seconds = 0.0
    service._risk_save_slots = asyncio.Semaphore(0)
    await _check(service)
    await asyncio.wait_for(service.purge_user_count(U), 10)
    assert service._risk_saves == {} and service._user_risk_history == {}


async def test_mvp_175_a_check_during_the_erasure_makes_it_try_again():
    """Its row can come after the DELETE. The next delivery of the event finds nothing in memory, and deletes the row."""
    repo = _Repo()
    service = _service(repo, L.LOW)
    await _check(service)
    await service.purge_user_count(U)
    await _check(service)
    with capture_logs() as logs, pytest.raises(RuntimeError, match="during the erasure"):
        await service.purge_user(U)
    assert "safety_erasure_found_late_risk_state" in [entry["event"] for entry in logs]
    assert service._user_risk_history == {} and await service.purge_user(U) is None


@pytest.mark.parametrize("step", ["purge_user_count", "pseudonymize_user"])
async def test_mvp_175_a_check_during_the_last_step_makes_the_erasure_try_again(step):
    """It starts while ``purge_user`` waits for the database, so its row comes after every DELETE."""
    repo, escalations = _Repo(), InMemoryEscalationRepository()
    service = _service(repo, L.LOW, escalations=escalations)
    owner = service if step == "purge_user_count" else service._escalation_manager
    original, checks = getattr(owner, step), 1

    async def with_a_check(user_id):
        nonlocal checks
        result = await original(user_id)
        if checks:
            checks -= 1
            await _check(service)
        return result

    setattr(owner, step, with_a_check)
    with pytest.raises(RuntimeError, match="during the erasure"):
        await service.purge_user(U)
    assert U in repo.rows  # what the next delivery of the event deletes
    await service.purge_user_count(U)
    assert await service.purge_user(U) is None and _stores_with(service, U) == []


def _stores_with(service, user):
    """The per-user stores of the service that hold ``user``, found by scanning all of its containers."""
    def holds(value):
        if isinstance(value, dict):
            return any(holds(item) for pair in value.items() for item in pair)
        if isinstance(value, list | tuple | set | deque):
            return any(map(holds, value))
        return value == user

    return [name for name, value in vars(service).items() if isinstance(value, dict | list | set | deque) and holds(value)]


@pytest.mark.parametrize("level", [L.ELEVATED, L.HIGH])
@pytest.mark.parametrize("slow", ["load", "detector"])
async def test_mvp_175_a_check_that_outlasts_the_erasure_brings_nothing_back(slow, level):
    """The model may take 1.5 s, and the whole erasure less. Nothing would look for the user afterwards."""
    repo, asked, answers = _Repo(), asyncio.Event(), asyncio.Event()
    service = _service(repo, level)
    owner, name = (repo, "load") if slow == "load" else (service._crisis_detector, "detect")
    original = getattr(owner, name)

    async def waits(*args, **kwargs):
        asked.set()
        await answers.wait()
        return await original(*args, **kwargs)

    setattr(owner, name, waits)
    check = asyncio.create_task(_check(service, turn=uuid4()))
    await asyncio.wait_for(asked.wait(), 5)
    assert "_user_risk_history" in _stores_with(service, U)  # the scan sees it
    await service.purge_user_count(U)
    await service.purge_user(U)
    answers.set()
    assert await check == level
    await _settle(service)
    assert repo.rows == {} and _stores_with(service, U) == []


async def test_mvp_175_a_save_that_fails_when_the_erasure_ends_it_is_not_planned_again():
    class _LosesTheConnection(_GatedRepo):
        async def save(self, state):
            try:
                await super().save(state)
            except asyncio.CancelledError:
                raise ConnectionError("synthetic detail") from None

    repo = _LosesTheConnection()
    service = _service(repo, L.LOW)
    service._record_timeout_seconds = 0.01
    await _check(service)
    await asyncio.wait_for(repo.started.wait(), 5)
    await asyncio.wait_for(service.purge_user_count(U), 10)
    assert _stores_with(service, U) == []


async def test_mvp_175_the_erasure_forgets_a_save_that_waits_for_its_next_attempt():
    repo = _Repo()
    repo.save_error = ConnectionError("synthetic detail")
    service = _service(repo, L.LOW)
    service._record_retry_backoff_base = 0.0
    await _check(service)
    assert "_unsaved_risks" in _stores_with(service, U)
    await service.purge_user_count(U)
    assert _stores_with(service, U) == []
    repo.save_error = None
    service.start_due_records()
    await _settle(service)
    assert repo.rows == {}


async def test_mvp_175_the_erasure_of_somebody_else_changes_nothing():
    repo = _Repo()
    service = _service(repo, L.HIGH)
    await _check(service)
    assert await service.purge_user_count(V) == 0
    await service.purge_user(V)
    assert set(service._user_risk_history) == {U} and set(repo.rows) == {U}


# ---------------------------------------------------------------------------------------------- the composition


def test_mvp_175_the_factory_needs_a_pool():
    assert build_risk_state_repository(None) is None
    assert isinstance(build_risk_state_repository(object()), PostgresRiskStateRepository)


def test_mvp_175_the_domain_does_not_import_the_infrastructure():
    assert "infrastructure" not in {name.split(".")[-1] for name in vars(risk_state_module)}
    assert RiskState(U) == RiskState(U, None, None, 0, ())


def test_mvp_175_a_service_with_a_pool_stores_the_state(strict_composition, monkeypatch):  # noqa: F811 - the fixture
    async def no_bridge(**kwargs):
        return None

    monkeypatch.setattr(strict_composition.event_bridge, "initialize_notification_bridge", no_bridge)
    with TestClient(strict_composition.main.app):
        service = strict_composition.main.app.state.safety_service
        assert isinstance(service._risk_state_repository, PostgresRiskStateRepository)


def test_mvp_175_development_without_a_pool_keeps_it_in_memory(adopted_dev_app):  # noqa: F811 - the fixture
    with TestClient(adopted_dev_app.app):
        assert adopted_dev_app.app.state.safety_service._risk_state_repository is None


async def test_mvp_175_the_repository_acts_as_the_user_and_only_there():
    """RLS hides the row from anybody else, and an empty answer would look like "no history"."""
    from solace_common.request_context import acting_as_user, get_current_user_id
    seen = []

    class _Connection:
        async def fetchrow(self, sql, *args):
            return None

        async def execute(self, sql, *args):
            return "INSERT 0 1"

    @asynccontextmanager
    async def acquire():
        seen.append(get_current_user_id())
        yield _Connection()

    repo = PostgresRiskStateRepository(acquire=acquire)
    with acting_as_user(V):
        assert await repo.load(U) is None
        await repo.save(RiskState(U))
        assert get_current_user_id() == str(V)
    assert seen == [str(U)] * 2


class _SilentConnection:
    """As asyncpg on a connection that went silent: a statement can be cancelled, but the next one waits for the answer to
    that, until ``terminate`` or another cancellation."""

    def __init__(self, silent_from):
        self.closed, self.silent_from, self.statements = asyncio.Event(), silent_from, 0

    async def statement(self):
        self.statements += 1
        if self.closed.is_set():
            raise ConnectionError("synthetic: closed")
        if self.statements < self.silent_from:
            return
        await self.closed.wait()
        raise ConnectionError("synthetic: closed")

    async def fetchrow(self, sql, *args):
        await self.statement()

    async def execute(self, sql, *args):
        await self.statement()
        return "DELETE 0"

    def terminate(self):
        self.closed.set()


def _pool_of(conn, given_back):
    """``acquire`` as ConnectionPoolManager does it: a reset that fails or is cancelled closes the connection."""
    @asynccontextmanager
    async def acquire():
        try:
            try:
                await conn.statement()
                yield conn
            finally:
                try:
                    await conn.statement()
                except BaseException:
                    conn.terminate()
                    raise
        finally:
            given_back.append(conn.closed.is_set())

    return acquire


@pytest.mark.parametrize("silent_from", [1, 2, 3], ids=["the-user-is-set", "the-statement", "the-reset"])
@pytest.mark.parametrize("operation", ["load", "save", "delete"])
async def test_mvp_175_a_silent_connection_is_closed_soon(monkeypatch, operation, silent_from):
    """The pool has eight, and the crisis records use the same ones."""
    monkeypatch.setattr(repository_module, "_CLEAN_UP_TIMEOUT_SECONDS", 0.05, raising=False)
    given_back = []
    acquire = _pool_of(_SilentConnection(silent_from), given_back)
    repo, eraser = PostgresRiskStateRepository(acquire=acquire), SafetyClinicalTablesEraser(acquire=acquire)
    call = {"load": lambda: repo.load(U), "save": lambda: repo.save(RiskState(U)),
            "delete": lambda: eraser.delete_risk_state(U)}[operation]

    async def cut_off():
        async with asyncio.timeout(0.05):
            await call()

    began, attempt = time.monotonic(), asyncio.create_task(cut_off())
    await asyncio.wait({attempt}, timeout=2)
    assert attempt.done(), "the clean-up has no limit"
    assert isinstance(attempt.exception(), TimeoutError)
    assert given_back == [True] and time.monotonic() - began < 2


async def test_mvp_175_a_second_cancellation_still_closes_the_connection():
    given_back = []
    load = asyncio.create_task(
        PostgresRiskStateRepository(acquire=_pool_of(_SilentConnection(2), given_back)).load(U))
    for _ in range(2):  # the second one comes during the clean-up, and its limit is the real one
        await asyncio.sleep(0.02)
        load.cancel()
    await asyncio.wait({load}, timeout=0.5)
    assert load.cancelled() and given_back == [True]


async def test_mvp_175_an_error_of_the_clean_up_is_not_logged_with_its_text():
    class _Fails:
        async def fetchrow(self, sql, *args):
            try:
                await asyncio.sleep(60)
            finally:
                raise ConnectionError("synthetic detail")

    @asynccontextmanager
    async def acquire():
        yield _Fails()

    logged = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: logged.append(context))
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await PostgresRiskStateRepository(acquire=acquire).load(U)
    gc.collect()
    await asyncio.sleep(0)
    assert logged == []


async def test_mvp_175_a_connection_that_answers_the_cancellation_is_kept():
    """A slow statement of a healthy database costs no new connection."""
    terminated, given_back = [], []

    class _Slow:
        async def fetchrow(self, sql, *args):
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                await asyncio.sleep(0.02)  # the answer to the cancellation
                raise

        def terminate(self):
            terminated.append(True)

    @asynccontextmanager
    async def acquire():
        try:
            yield _Slow()
        finally:
            await asyncio.sleep(0.02)  # the reset
            given_back.append(True)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await PostgresRiskStateRepository(acquire=acquire).load(U)
    assert (terminated, given_back) == ([], [True])
