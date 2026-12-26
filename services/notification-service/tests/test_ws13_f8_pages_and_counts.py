"""WS-13.F8: a page never waits for a clock, and the monitoring summary counts a turn once.

``clock.step`` sets the wall clock alone, ``clock.advance`` lets time pass.
"""
from __future__ import annotations

import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import structlog

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

from notification_fakes import FakeNotifier, FakeRoster, FixedClock, clinician, crisis_signal, make_pager
from src.domain import channels, crisis_paging, monitoring
from src.domain.channels import PushChannel, PushConfig
from src.domain.crisis_paging import CRISIS_PAGE_RETRY_SWEEP_SECONDS, FAST_RETRY_PERIOD_SECONDS, SLOW_RETRY_INTERVAL_SECONDS
from src.domain.monitoring import RISK_DIGEST_SWEEP_SECONDS, RiskDigest

C1, C2 = clinician("clin-c1@test.invalid"), clinician("clin-c2@test.invalid")
FALLBACK = "fallback-oncall@test.invalid"
SECOND, HOUR, DAY = 1, 3600, 86_400
STEPS = [direction * size for size in (SECOND, HOUR, DAY) for direction in (1, -1)]


@pytest.fixture(autouse=True)
def _fresh_loggers(monkeypatch) -> None:
    for module in (crisis_paging, monitoring):
        monkeypatch.setattr(module, "logger", structlog.get_logger(f"{module.__name__}.test"))


# --- the pager ------------------------------------------------------------------------------------------------------


async def _tried_after(pager, clock, notifier, seconds: int) -> list[int]:
    """Sweep for so long; return after how many seconds the first clinician was tried."""
    tried = []
    for passed in range(CRISIS_PAGE_RETRY_SWEEP_SECONDS, seconds + 1, CRISIS_PAGE_RETRY_SWEEP_SECONDS):
        clock.advance(CRISIS_PAGE_RETRY_SWEEP_SECONDS)
        before = notifier.attempts.count(C1.email)
        await pager.retry_pending_pages()
        if notifier.attempts.count(C1.email) > before:
            tried.append(passed)
    return tried


async def _slowly_retried_page():
    """A page of ten minutes ago that no clinician has: it was tried just now, and is tried slowly from now on."""
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email, FALLBACK})
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(2 * FAST_RETRY_PERIOD_SECONDS)
    await pager.retry_pending_pages()
    return pager, episodes, clock, notifier


@pytest.mark.parametrize("step", STEPS)
async def test_a_page_is_tried_again_in_time_whatever_the_clock_does(step: int) -> None:
    pager, _, clock, notifier = await _slowly_retried_page()
    clock.step(step)
    tried = await _tried_after(pager, clock, notifier, 2 * SLOW_RETRY_INTERVAL_SECONDS)
    # After a step back the page is young again by its stored time: then every sweep tries it, never fewer.
    assert tried and tried[0] <= SLOW_RETRY_INTERVAL_SECONDS and tried[-1] - tried[0] >= SLOW_RETRY_INTERVAL_SECONDS


@pytest.mark.parametrize("ahead", [SECOND, HOUR, DAY])
async def test_a_page_tried_while_the_clock_was_ahead_does_not_wait_for_that_time(ahead: int) -> None:
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email, FALLBACK})
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(2 * FAST_RETRY_PERIOD_SECONDS)
    clock.step(ahead)
    await pager.retry_pending_pages()
    clock.step(-ahead)
    assert await _tried_after(pager, clock, notifier, 2 * SLOW_RETRY_INTERVAL_SECONDS) == [180, 360]


@pytest.mark.parametrize("step", STEPS)
async def test_a_new_page_is_tried_in_every_sweep_whatever_the_clock_does(step: int) -> None:
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email, FALLBACK})
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    await pager.handle_detection(crisis_signal(uuid4()))
    clock.step(step)
    assert await _tried_after(pager, clock, notifier, 240) == list(range(15, 241, 15))


@pytest.mark.parametrize("step", STEPS)
async def test_the_page_that_waited_longest_goes_first_whatever_the_clock_does(monkeypatch, step: int) -> None:
    monkeypatch.setattr(crisis_paging, "MAX_CONCURRENT_RETRIES", 1)
    clock, notifier = FixedClock(), FakeNotifier(reject={C1.email, FALLBACK})
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=clock)
    first, order = await pager.handle_detection(crisis_signal(uuid4())), []
    clock.advance(1)
    clock.step(step)
    second = await pager.handle_detection(crisis_signal(uuid4()))
    clock.advance(1)
    original = pager._retry

    async def noted(key, *args, **kwargs):
        order.append(key[0])
        return await original(key, *args, **kwargs)

    monkeypatch.setattr(pager, "_retry", noted)
    await pager.retry_pending_pages()
    assert order == [first.alert_id, second.alert_id]


# --- the retry of the monitoring summary ----------------------------------------------------------------------------


class _Env:
    def __init__(self, *, reject=()) -> None:
        self.clock, self.notifier, roster = FixedClock(), FakeNotifier(reject=reject), FakeRoster(on_call=[C1])
        pager, self.episodes, deliveries = make_pager(roster=roster, notifier=self.notifier, clock=self.clock)
        self.digest = RiskDigest(episodes=self.episodes, deliveries=deliveries, roster=roster, notifier=self.notifier,
                                 settings=pager.settings, clock=self.clock, monotonic=self.clock.monotonic)

    async def record(self, user, turn, *categories: str, level: str = "ELEVATED") -> None:
        await self.digest.record(user_id=user, level=level, categories=categories, correlation_id=turn)

    async def mailed(self) -> list[str]:
        """End the window, sweep, and return the subjects of the new mails."""
        before = len(self.notifier.sent)
        self.clock.advance(900)
        await self.digest.send_due()
        return [message.subject for message in self.notifier.sent[before:]]


@pytest.mark.parametrize("step", STEPS)
async def test_an_owed_summary_is_tried_again_in_time_whatever_the_clock_does(step: int) -> None:
    env, tried = _Env(reject={C1.email, FALLBACK}), []
    await env.record(uuid4(), uuid4())
    env.clock.advance(2 * DAY)  # so that the window is over by its stored time after every step
    for _ in range(4):
        await env.digest.send_due()
        env.clock.advance(RISK_DIGEST_SWEEP_SECONDS)
    env.clock.step(step)
    for minute in range(1, 11):
        before = env.notifier.attempts.count(C1.email)
        await env.digest.send_due()
        if env.notifier.attempts.count(C1.email) > before:
            tried.append(minute)
        env.clock.advance(RISK_DIGEST_SWEEP_SECONDS)
    # Tried at the minutes 0, 1 and 4 less one sweep each; the third failure pauses for three minutes, the next for seven.
    assert len(tried) >= 1 and tried[0] <= 4


# --- one turn, one assessment ---------------------------------------------------------------------------------------


async def test_two_events_of_one_turn_are_one_assessment_with_the_higher_level_and_all_categories() -> None:
    env, user, turn = _Env(), uuid4(), uuid4()
    await env.record(user, turn, "hopelessness", level="LOW")
    await env.record(user, turn, "self_harm")
    await env.record(user, turn, level="LOW")
    assert await env.mailed() == ["[Solace RISK ELEVATED] monitoring summary - 1 assessment(s)"]
    assert "hopelessness, self_harm" in env.notifier.sent[-1].body


async def test_two_turns_and_two_users_with_one_turn_id_are_all_counted() -> None:
    env, user, other, turn = _Env(), uuid4(), uuid4(), uuid4()
    for someone, its_turn in ((user, turn), (user, uuid4()), (other, turn)):
        await env.record(someone, its_turn)
    assert sorted(subject[-15:] for subject in await env.mailed()) == ["1 assessment(s)", "2 assessment(s)"]


@pytest.mark.parametrize("step", [0, *STEPS])
async def test_a_second_event_after_the_summary_was_sent_opens_no_other_window(step: int) -> None:
    env, user, turn = _Env(), uuid4(), uuid4()
    await env.record(user, turn, "hopelessness")
    assert len(await env.mailed()) == 1
    env.clock.step(step)
    await env.record(user, turn, "hopelessness")
    await env.record(user, turn, level="LOW")
    assert await env.episodes.due_risk_windows(now=env.clock() + timedelta(days=9), window_seconds=0) == []


@pytest.mark.parametrize("known, late, level, categories", [
    (("ELEVATED", ["hopelessness"]), ("ELEVATED", ["self_harm"]), "ELEVATED", "hopelessness, self_harm"),
    (("LOW", ["hopelessness"]), ("ELEVATED", []), "ELEVATED", "hopelessness"),
    (("ELEVATED", []), ("LOW", ["self_harm"]), "ELEVATED", "self_harm"),
])
async def test_what_a_second_event_adds_after_the_summary_was_sent_is_mailed(known, late, level, categories) -> None:
    env, user, turn = _Env(), uuid4(), uuid4()
    await env.record(user, turn, *known[1], level=known[0])
    await env.mailed()
    await env.record(user, turn, *late[1], level=late[0])
    assert await env.mailed() == [f"[Solace RISK {level}] monitoring summary - 1 assessment(s)"]
    assert categories in env.notifier.sent[-1].body


async def test_a_second_event_that_meets_the_next_window_does_not_count_there() -> None:
    env, user, turn = _Env(), uuid4(), uuid4()
    await env.record(user, turn)
    await env.mailed()
    await env.record(user, uuid4())
    await env.record(user, turn, "self_harm")
    assert [subject[-15:] for subject in await env.mailed()] == ["1 assessment(s)"]
    assert "self_harm" in env.notifier.sent[-1].body


async def test_what_a_second_event_adds_while_the_summary_is_mailed_is_not_lost(monkeypatch) -> None:
    """The count stays the same then, so the count alone does not show that the mail is out of date."""
    env, user, turn = _Env(), uuid4(), uuid4()
    await env.record(user, turn, "hopelessness")
    original = env.notifier.deliver_one

    async def one_more_meanwhile(*args, **kwargs):
        monkeypatch.setattr(env.notifier, "deliver_one", original)
        await env.record(user, turn, "self_harm")
        return await original(*args, **kwargs)

    monkeypatch.setattr(env.notifier, "deliver_one", one_more_meanwhile)
    assert len(await env.mailed()) == 1 and "self_harm" not in env.notifier.sent[-1].body
    assert len(await env.mailed()) == 1 and "self_harm" in env.notifier.sent[-1].body
    assert await env.mailed() == []


async def test_what_a_second_event_adds_to_a_summary_that_was_not_marked_is_not_lost(monkeypatch) -> None:
    env, user, turn = _Env(), uuid4(), uuid4()
    await env.record(user, turn)
    original = env.episodes.mark_risk_sent

    async def silent_once(*args, **kwargs):
        monkeypatch.setattr(env.episodes, "mark_risk_sent", original)
        raise TimeoutError

    monkeypatch.setattr(env.episodes, "mark_risk_sent", silent_once)
    assert len(await env.mailed()) == 1
    await env.record(user, turn, "self_harm")
    assert len(await env.mailed()) == 1 and "self_harm" in env.notifier.sent[-1].body


async def test_an_erased_user_leaves_no_turn_behind() -> None:
    env, user, turn = _Env(), uuid4(), uuid4()
    await env.record(user, turn)
    await env.mailed()
    await env.episodes.delete_risk_window(user)
    assert str(turn) not in repr(vars(env.episodes)) + repr(vars(env.digest))


# --- the token of the push channel ----------------------------------------------------------------------------------


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("lifetime, used_for", [
    (timedelta(hours=1), 55), (None, 55), (timedelta(minutes=30), 25), (timedelta(hours=2), 55), (timedelta(minutes=4), 0)],
    ids=["one-hour", "without-expiry", "shorter", "longer", "about-to-expire"])
async def test_a_push_token_is_used_for_its_own_lifetime_whatever_the_clock_does(
        monkeypatch, step: int, lifetime, used_for: int) -> None:
    """``used_for``: the minutes until a new token is made, five before the old one expires."""
    clock, minted = FixedClock(), []

    class _Credentials:
        @classmethod
        def from_service_account_file(cls, path, scopes):
            return cls()

        def refresh(self, request) -> None:
            minted.append(clock.monotonic())
            self.token = f"token-{len(minted)}"
            self.expiry = (clock() + lifetime).replace(tzinfo=None) if lifetime else None  # as google-auth: naive UTC

    def module(name: str, **names) -> None:
        made = types.ModuleType(name)
        vars(made).update(names)
        monkeypatch.setitem(sys.modules, name, made)

    for name in ("google", "google.auth", "google.auth.transport"):
        module(name)
    module("google.auth.transport.requests", Request=object)
    module("google.oauth2", service_account=SimpleNamespace(Credentials=_Credentials))
    monkeypatch.setattr(channels, "datetime", SimpleNamespace(now=lambda tz=UTC: clock(), min=datetime.min))
    monkeypatch.setattr(channels, "time", SimpleNamespace(monotonic=clock.monotonic), raising=False)

    channel = PushChannel(PushConfig(service_account_file="sa.json"))
    assert await channel._get_access_token() == "token-1"
    clock.step(step)
    if used_for:
        clock.advance((used_for - 1) * 60)
        assert await channel._get_access_token() == "token-1"
        clock.advance(2 * 60)
    assert await channel._get_access_token() == "token-2" and len(minted) == 2
