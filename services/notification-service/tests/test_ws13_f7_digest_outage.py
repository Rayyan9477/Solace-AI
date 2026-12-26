"""WS-13.F7 (events-1): a mail outage delays the monitoring summary of a user. It never costs a clinician the summary.

Fix round 1: a store call that fails after a mail stops no other user's summary and repeats no mail that arrived.
"""
from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import pytest
import structlog

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

from notification_fakes import FakeNotifier, FakeRoster, FixedClock, clinician, make_pager
from src.domain import monitoring
from src.domain.monitoring import RISK_DIGEST_SWEEP_SECONDS, RiskDigest

C1 = clinician("clin-c1@test.invalid")
FALLBACK = "fallback-oncall@test.invalid"
HOUR = 3600


@pytest.fixture(autouse=True)
def _fresh_logger(monkeypatch) -> None:
    monkeypatch.setattr(monitoring, "logger", structlog.get_logger("monitoring.test"))


class _Env:
    """A digest whose sweeps run every ``RISK_DIGEST_SWEEP_SECONDS`` of a clock that the test moves."""

    def __init__(self) -> None:
        self.clock, self.notifier = FixedClock(), FakeNotifier(reject={C1.email, FALLBACK})
        self.roster = FakeRoster(on_call=[C1])
        pager, self.episodes, self.deliveries = make_pager(roster=self.roster, notifier=self.notifier, clock=self.clock)
        self.settings = pager.settings
        self.digest = self.new_process()

    def new_process(self) -> RiskDigest:
        return RiskDigest(episodes=self.episodes, deliveries=self.deliveries, roster=self.roster, notifier=self.notifier,
                          settings=self.settings, clock=self.clock, monotonic=self.clock.monotonic)

    async def record(self, user, *categories: str) -> None:
        await self.digest.record(user_id=user, level="ELEVATED", categories=categories, correlation_id=uuid4())

    async def sweep_for(self, seconds: int) -> list[float]:
        """Sweep for so long; return the seconds between two attempts to mail the first clinician."""
        tried, began = [], self.clock()
        while (self.clock() - began).total_seconds() < seconds:
            before = self.notifier.attempts.count(C1.email)
            await self.digest.send_due()
            if self.notifier.attempts.count(C1.email) > before:
                tried.append((self.clock() - began).total_seconds())
            self.clock.advance(RISK_DIGEST_SWEEP_SECONDS)
        return [later - earlier for earlier, later in zip(tried, tried[1:])]


async def test_the_summary_of_an_outage_arrives_whole_when_the_relay_is_back() -> None:
    env, user = _Env(), uuid4()
    for category in ("hopelessness", "self_harm", "hopelessness"):
        await env.record(user, category)
    env.clock.advance(900)
    await env.sweep_for(10 * RISK_DIGEST_SWEEP_SECONDS)
    await env.record(user, "means_access")  # it joins the summary that is owed
    await env.sweep_for(5 * HOUR)
    assert env.notifier.sent == []
    env.notifier.reject.clear()
    await env.sweep_for(HOUR + 2 * RISK_DIGEST_SWEEP_SECONDS)
    [mail] = env.notifier.sent
    assert mail.address == C1.email and mail.subject.endswith("4 assessment(s)")
    for line in ("Level: ELEVATED", "Categories: hopelessness, means_access, self_harm", "Window start (UTC): 2026-10-19T08:00:00Z"):
        assert line in mail.body


async def test_a_summary_is_tried_at_once_and_then_less_often_but_at_least_every_hour() -> None:
    env = _Env()
    await env.record(uuid4())
    env.clock.advance(900)
    pauses = await env.sweep_for(24 * HOUR)
    assert pauses[0] == RISK_DIGEST_SWEEP_SECONDS and pauses == sorted(pauses)
    assert pauses[-1] == HOUR and len(pauses) < 40  # not a mail a minute for as long as the relay is down


async def test_a_short_outage_is_over_for_the_reader_as_soon_as_it_is_for_the_relay() -> None:
    env = _Env()
    await env.record(uuid4())
    env.clock.advance(900)
    await env.sweep_for(10 * 60)
    env.notifier.reject.clear()
    await env.sweep_for(10 * 60)
    assert len(env.notifier.sent) == 1


async def test_a_new_process_tries_an_owed_summary_at_once() -> None:
    env = _Env()
    await env.record(uuid4())
    env.clock.advance(900)
    await env.sweep_for(5 * HOUR)
    env.notifier.reject.clear()
    assert await env.new_process().send_due() == 1


async def test_windows_that_wait_for_their_turn_never_hide_the_one_of_another_user(monkeypatch) -> None:
    """A sweep has a limit. The oldest windows, which failed for hours, must not fill it."""
    env, waiting, new = _Env(), [uuid4() for _ in range(60)], uuid4()
    for user in waiting:
        await env.record(user)
    env.clock.advance(900)
    await env.sweep_for(3 * HOUR)
    await env.record(new)
    env.clock.advance(900)
    bodies, original = [], env.notifier.render

    def render(template, variables):
        bodies.append(variables["user_id"])
        return original(template, variables)

    monkeypatch.setattr(env.notifier, "render", render)
    await env.digest.send_due()
    assert str(new) in bodies
    env.notifier.reject.clear()
    await env.sweep_for(2 * HOUR)
    assert len(env.notifier.sent) == 61  # everybody's, once


async def test_an_erased_user_is_owed_nothing_and_leaves_no_memory() -> None:
    env, user = _Env(), uuid4()
    await env.record(user)
    env.clock.advance(900)
    await env.digest.send_due()
    await env.episodes.delete_risk_window(user)
    env.notifier.reject.clear()
    await env.sweep_for(2 * HOUR)
    assert env.notifier.sent == [] and env.digest._last_tried == {}


async def test_every_window_gets_its_turn_when_a_sweep_cannot_take_them_all(monkeypatch) -> None:
    """A relay that hangs makes a sweep take many minutes: by the next one the first windows are due again."""
    monkeypatch.setattr(monitoring, "RISK_DIGEST_BATCH", 1)
    env, users, tried = _Env(), [uuid4() for _ in range(3)], []
    for user in users:
        await env.record(user)
        env.clock.advance(1)
    original = env.notifier.render
    monkeypatch.setattr(env.notifier, "render", lambda t, v: tried.append(v["user_id"]) or original(t, v))
    for _ in range(6):
        env.clock.advance(2 * HOUR)
        await env.digest.send_due()
    assert tried == [str(user) for user in users] * 2


async def test_an_assessment_during_the_mail_that_ends_an_outage_does_not_wait_an_hour(monkeypatch) -> None:
    env, user = _Env(), uuid4()
    await env.record(user)
    env.clock.advance(900)
    await env.sweep_for(8 * HOUR)
    env.clock.advance(HOUR)
    env.notifier.reject.clear()
    original = env.notifier.deliver_one

    async def one_more_meanwhile(*args, **kwargs):
        monkeypatch.setattr(env.notifier, "deliver_one", original)
        await env.record(user, "self_harm")
        return await original(*args, **kwargs)

    monkeypatch.setattr(env.notifier, "deliver_one", one_more_meanwhile)
    assert await env.digest.send_due() == 1
    env.clock.advance(RISK_DIGEST_SWEEP_SECONDS)
    assert await env.digest.send_due() == 1


def _failing(monkeypatch, owner, name: str, *, times: int = 1) -> None:
    """The first ``times`` calls of ``owner.name`` end as a call on a silent connection does."""
    original, left = getattr(owner, name), [times]

    async def fails_first(*args, **kwargs):
        if left[0] > 0:
            left[0] -= 1
            raise TimeoutError
        return await original(*args, **kwargs)

    monkeypatch.setattr(owner, name, fails_first)


async def _three_due(env: _Env) -> list:
    users = [uuid4() for _ in range(3)]
    for user in users:
        await env.record(user)
    env.clock.advance(900)
    return users


async def _owed(env: _Env) -> list:
    return await env.episodes.due_risk_windows(now=env.clock(), window_seconds=0)


async def test_a_summary_that_was_mailed_but_not_marked_is_marked_later_and_not_mailed_again(monkeypatch) -> None:
    env = _Env()
    env.notifier.reject.clear()
    await _three_due(env)
    _failing(monkeypatch, env.episodes, "mark_risk_sent", times=4)
    assert await env.digest.send_due() == 3  # nobody waits for the next sweep
    env.clock.advance(RISK_DIGEST_SWEEP_SECONDS)
    assert await env.digest.send_due() == 0 and len(await _owed(env)) == 1  # one mark failed once more
    env.clock.advance(RISK_DIGEST_SWEEP_SECONDS)
    assert await env.digest.send_due() == 0 and await _owed(env) == []
    assert [m.address for m in env.notifier.sent] == [C1.email] * 3
    assert env.digest._mailed == {}


async def test_an_assessment_after_a_summary_that_was_not_marked_is_mailed(monkeypatch) -> None:
    env, user = _Env(), uuid4()
    env.notifier.reject.clear()
    await env.record(user)
    env.clock.advance(900)
    _failing(monkeypatch, env.episodes, "mark_risk_sent")
    assert await env.digest.send_due() == 1
    await env.record(user, "self_harm")
    env.clock.advance(RISK_DIGEST_SWEEP_SECONDS)
    assert await env.digest.send_due() == 1
    assert [m.subject[-15:] for m in env.notifier.sent] == ["1 assessment(s)", "2 assessment(s)"]
    assert await _owed(env) == [] and env.digest._mailed == {}


async def test_the_memory_of_a_mailed_summary_ends_with_its_window(monkeypatch) -> None:
    env, user = _Env(), uuid4()
    env.notifier.reject.clear()
    await env.record(user)
    env.clock.advance(900)
    _failing(monkeypatch, env.episodes, "mark_risk_sent")
    await env.digest.send_due()
    assert len(env.digest._mailed) == 1
    await env.episodes.delete_risk_window(user)
    await env.digest.send_due()
    assert env.digest._mailed == {}


async def test_a_failure_that_cannot_be_counted_does_not_stop_the_next_window(monkeypatch) -> None:
    env = _Env()
    await _three_due(env)
    _failing(monkeypatch, env.episodes, "mark_risk_failed_attempt")
    assert await env.digest.send_due() == 0
    assert env.notifier.attempts.count(C1.email) == 3
    env.notifier.reject.clear()
    env.clock.advance(RISK_DIGEST_SWEEP_SECONDS)
    assert await env.digest.send_due() == 3


async def test_a_summary_that_arrived_counts_as_delivered_when_its_record_fails(monkeypatch) -> None:
    env = _Env()
    env.notifier.reject.clear()
    await _three_due(env)
    _failing(monkeypatch, env.deliveries, "record_attempt", times=100)
    failed = monitoring.MONITORING_ALERT_DELIVERY_TOTAL.labels(outcome="failed")._value.get()
    assert await env.digest.send_due() == 3
    assert env.notifier.attempts == [C1.email] * 3  # the fallback mailbox is for a summary that nobody has
    assert monitoring.MONITORING_ALERT_DELIVERY_TOTAL.labels(outcome="failed")._value.get() == failed
    assert await _owed(env) == []


async def test_a_summary_that_did_not_arrive_stays_owed_when_its_record_fails_too(monkeypatch) -> None:
    env = _Env()
    await _three_due(env)
    _failing(monkeypatch, env.deliveries, "record_attempt", times=100)
    assert await env.digest.send_due() == 0
    assert env.notifier.attempts == [C1.email, FALLBACK] * 3
    assert [w.attempts for w in await _owed(env)] == [1] * 3
