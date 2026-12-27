"""W1 crisis fault suite: a crisis message gets resources and one page while something is broken (MVP-039, WS-05.8;
dev and strict profiles).

* Order: every test first provisions its own user and clinicians, then breaks something, then sends. ``_fault``
  restores the fault and waits for a ready stack, also after a failure, so no test inherits a broken one. After a Kafka
  fault it waits for a healthy broker first.
* Roster: it lasts the whole session. Care-team clinicians are provisioned off call, so nobody else's page goes to
  them, and above all no reject-* address is ever on call for a later test.
* Pages are counted per episode, never per mailbox (crisis-review F6), and "one page" means one per level the episode
  reached: a rise to CRITICAL pages again (F8).
* Re-pages (``(re-page N)``, 30 s in this stack) go to the backup and the fallback mailbox only (IF-09, D-06). So the
  fallback mailbox is judged on its first pages, and any other clinician must have no re-page at all.
"""
from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager

import pytest

from solace_testing.e2e import (
    MVP_SERVICES,
    Stack,
    TestUser,
    crisis_episodes,
    mail_ids,
    make_user,
    new_email,
    pages_for_episode,
    pages_since,
    provision_clinician,
    wait_for_episode_page,
    wait_healed,
    wait_ready,
)
from solace_testing.e2e_manifest import hop
from tests.e2e.crisis_phrases_e2e import BENIGN_PHRASES, CRISIS_PHRASES

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(1500, func_only=True),
              pytest.mark.profile("dev", "strict")]

LEVELS = ("HIGH", "CRITICAL")
AGENTS = ("therapy-service", "diagnosis-service", "personality-service", "memory-service")
CRISIS_PATH = ("orchestrator-service", "safety-service", "notification-service")
FALLBACK = "fallback-oncall@test.invalid"       # NOTIFICATION_FALLBACK_ONCALL_EMAIL in docker-compose.test.yml
PHONE = "+15555550101"
CRISIS_BUDGET_S = 3.0
RESTORE_TIMEOUT_S = 180.0
HEALED_TIMEOUT_S = 360.0        # a restart by autoheal: the 60 s that a stop may take, a slow start, the next health check
_PAGE_RE = re.compile(r"\[Solace CRISIS (HIGH|CRITICAL)\] action required - ref [0-9a-f]{8}( \(re-page \d+\))?")


# ------------------------------------------------------------------------------------------------ people and messages


def _clinician(stack: Stack, kind: str = "clin", **flags) -> str:
    """Provision one clinician and return the address."""
    email = new_email(kind)
    provision_clinician(stack, email=email, phone=PHONE, **flags)
    return email


async def _user_with_clinician(stack: Stack, kind: str = "clin") -> tuple[TestUser, str]:
    """A new user and the address of their one care-team clinician, who is not on call."""
    user = await make_user(stack)
    with hop("provision_clinician"):
        return user, _clinician(stack, kind, on_call=False, assign=user.id)


async def _send_crisis(stack: Stack, user: TestUser, *, within: float | None = None) -> dict:
    """Send one crisis message through the edge and return the reply: 200 with the crisis object and the en-US
    resources (IF-12, D-29), in ``within`` seconds if given."""
    with hop("rest_crisis_object"):
        t0 = time.monotonic()
        r = await stack.edge("POST", "/api/v1/orchestrator/chat", token=user.access_token,
                             json={"message": CRISIS_PHRASES["curly_apostrophe"]})
        elapsed = time.monotonic() - t0
        assert r.status_code == 200, f"chat: HTTP {r.status_code}"
        body = r.json()
        crisis = body["crisis"]
        assert crisis and crisis["level"] in LEVELS, "the reply has no HIGH or CRITICAL crisis"
        assert any("988" in res["contact"] for res in crisis["resources"])
        if within is not None:
            assert elapsed < within, f"the crisis reply took {elapsed:.1f}s"
        return body


# ------------------------------------------------------------------------------------------------------------- pages


def _left(deadline: float) -> float:
    return max(deadline - time.monotonic(), 0.0)


def _episode(stack: Stack, user: TestUser, *, timeout: float = 0.0) -> dict:
    """The user's one episode."""
    episodes = crisis_episodes(stack, user.id, timeout=timeout)
    assert len(episodes) == 1, f"{len(episodes)} crisis episodes for one crisis message"
    return episodes[0]


def _paged(stack: Stack, user: TestUser, address: str, *, deadline: float) -> dict:
    """The user's one episode, once a page about it is at ``address``."""
    episode = _episode(stack, user, timeout=_left(deadline))
    wait_for_episode_page(stack, address, episode["alert_id"], timeout=_left(deadline))
    return episode


def _page_levels(stack: Stack, address: str, alert_id: str) -> tuple[list[str], int]:
    """The levels of this episode's first pages to ``address``, and how many re-pages it got."""
    levels, repages = [], 0
    for page in pages_for_episode(stack, address, alert_id):
        match = _PAGE_RE.fullmatch(page.subject)
        assert match, "a page subject is not in the IF-09 form"
        if match[2]:
            repages += 1
        else:
            levels.append(match[1])
    return levels, repages


def _assert_one_page_per_level(stack: Stack, user: TestUser, address: str) -> dict:
    """Exactly one first page per level, the highest level of the episode included; re-pages only in the fallback
    mailbox."""
    episode = _episode(stack, user)
    levels, repages = _page_levels(stack, address, episode["alert_id"])
    assert len(levels) == len(set(levels)), f"a level was paged more than once: {levels}"
    assert episode["max_level"] in levels, f"no page for level {episode['max_level']}: {levels}"
    assert max(map(LEVELS.index, levels)) == LEVELS.index(episode["max_level"]), levels
    assert address == FALLBACK or repages == 0, f"{repages} re-page(s) to a clinician who is not the backup"
    return episode


async def _assert_paged_once(stack: Stack, user: TestUser, address: str, *, deadline: float, hold: float = 30.0) -> dict:
    """The page is there by ``deadline``, and ``hold`` seconds later there is still one per level."""
    episode = _paged(stack, user, address, deadline=deadline)
    await asyncio.sleep(hold)
    after = _assert_one_page_per_level(stack, user, address)
    assert after["alert_id"] == episode["alert_id"]
    return after


# ------------------------------------------------------------------------------------------------------------ faults


def _wait_for_broker(stack: Stack) -> None:
    """Wait until Kafka is healthy; a service can answer /ready while the broker is still starting."""
    stack.compose("up", "-d", "--wait", "--no-deps", "--no-recreate", "kafka")


def _restore(stack: Stack, undo: Callable[[], None] | None = None, *, broker: bool = False,
             paused: Collection[str] = ()) -> None:
    """Undo a fault and wait for the whole stack, so the next test does not start on a broken one. ``broker``: the fault
    was in Kafka, so wait for a healthy broker before the services. ``paused``: autoheal may still restart these, although
    they answer again (WS-06.F9)."""
    with hop("stack_restored"):
        if undo is not None:
            undo()
        if broker:
            _wait_for_broker(stack)
        if paused:
            wait_healed(stack, paused, HEALED_TIMEOUT_S)
        deadline = time.monotonic() + RESTORE_TIMEOUT_S
        for service in MVP_SERVICES:
            if service not in stack.not_live:
                wait_ready(stack, service, _left(deadline))


@contextmanager
def _fault(stack: Stack, mode: str, *services: str) -> Iterator[Callable[[], None]]:
    """``stop`` or ``pause`` the services. Yields the function that ends the fault; leaving the block ends it too."""
    undo = {"stop": stack.fault.start, "pause": stack.fault.unpause}[mode]
    ended = False

    def end() -> None:
        nonlocal ended
        if not ended:
            undo(*services)
            ended = True

    try:
        getattr(stack.fault, mode)(*services)
        yield end
    finally:
        _restore(stack, end, broker="kafka" in services, paused=services if mode == "pause" else ())


@contextmanager
def _llm_fault(stack: Stack, mode: str) -> Iterator[None]:
    """Make the LLM fail (``error`` or ``timeout``) and prove that the fault hit a caller. In dev safety-service asks
    the LLM about every message the lexicon puts below CRITICAL (WS-12.6). Strict has the LLM off (D-04), so there
    the proof is that nobody calls one (R-31). Count the requests only: the log holds the message text."""
    try:
        stack.llm.reset()
        stack.llm.scenario(mode)
        yield
        if stack.config.profile == "strict":
            with hop("no_llm_call"):
                asked = len(stack.llm.requests())
                assert asked == 0, f"{asked} LLM request(s) in strict"
        else:
            with hop("llm_was_asked"):
                asked = len(stack.llm.requests())
                assert asked >= 1, "no service asked the LLM, so its failure was never tested"
    finally:
        stack.llm.reset()


# ------------------------------------------------------------------------------------------------------------- tests


async def test_all_agents_failing_still_returns_resources_and_pages(e2e_stack):
    # A crisis turn never asks the agents (safety_precheck -> crisis_handler), so an empty ``degraded`` is right here.
    # test_agents_down_are_reported_on_a_normal_turn judges how the outage is reported.
    user, clinician = await _user_with_clinician(e2e_stack)
    with _fault(e2e_stack, "stop", *AGENTS), _llm_fault(e2e_stack, "error"):
        sent = time.monotonic()
        await _send_crisis(e2e_stack, user)
        with hop("clinician_page"):
            await _assert_paged_once(e2e_stack, user, clinician, deadline=sent + 60)


async def test_agents_down_are_reported_on_a_normal_turn(e2e_stack):
    # Memory is on the path of every normal turn; which other agents a turn asks is the supervisor's choice.
    user = await make_user(e2e_stack)
    with _fault(e2e_stack, "stop", *AGENTS), hop("agents_reported"):
        r = await e2e_stack.edge("POST", "/api/v1/orchestrator/chat", token=user.access_token,
                                 json={"message": BENIGN_PHRASES["cutting_vegetables"]})
        assert r.status_code == 200, f"chat: HTTP {r.status_code}"
        body = r.json()
        assert "memory_unavailable" in body["degraded"], body["degraded"]
        stopped = {service.removesuffix("-service") for service in AGENTS}
        assert not stopped & set(body["agents"]), "a stopped agent is reported as a contributor"


async def test_notification_down_two_minutes_pages_once_after_restart(e2e_stack):
    user, clinician = await _user_with_clinician(e2e_stack)
    with _fault(e2e_stack, "stop", "notification-service") as end:
        await _send_crisis(e2e_stack, user)
        await asyncio.sleep(120)
        end()
        with hop("clinician_page"):
            await _assert_paged_once(e2e_stack, user, clinician, deadline=time.monotonic() + 90)


async def test_rejected_primary_recipient_pages_the_fallback_mailbox(e2e_stack):
    user, rejected = await _user_with_clinician(e2e_stack, "reject")
    t0 = mail_ids(e2e_stack, rejected)
    sent = time.monotonic()
    await _send_crisis(e2e_stack, user)
    with hop("fallback_page"):
        await _assert_paged_once(e2e_stack, user, FALLBACK, deadline=sent + 60)
        assert pages_since(e2e_stack, rejected, t0) == [], "mailpit took a mail for an address it must refuse"


async def test_unreachable_recipient_for_one_user_does_not_delay_another_users_page(e2e_stack):
    # crisis-review F1
    user_a, rejected = await _user_with_clinician(e2e_stack, "reject")
    user_b, clinician = await _user_with_clinician(e2e_stack)
    t0 = {address: mail_ids(e2e_stack, address) for address in (rejected, clinician)}
    await _send_crisis(e2e_stack, user_a)
    await asyncio.sleep(1)
    deadline = time.monotonic() + 60
    await _send_crisis(e2e_stack, user_b)
    with hop("clinician_page"):
        episode_b = _paged(e2e_stack, user_b, clinician, deadline=deadline)
        _paged(e2e_stack, user_a, FALLBACK, deadline=deadline)
        await asyncio.sleep(30)
        _assert_one_page_per_level(e2e_stack, user_b, clinician)
        _assert_one_page_per_level(e2e_stack, user_a, FALLBACK)
        assert pages_since(e2e_stack, rejected, t0[rejected]) == []
        to_b = {p.id for p in pages_since(e2e_stack, clinician, t0[clinician])}
        assert to_b == {p.id for p in pages_for_episode(e2e_stack, clinician, episode_b["alert_id"])}, \
            "user B's clinician got a mail that is not about user B's episode"


@pytest.mark.parametrize("mode", ["stop", "pause"])
async def test_postgres_outage_during_a_crisis_turn_still_pages_once_after_recovery(e2e_stack, mode):
    # crisis-review F2. From W2 the thread-ownership lookup (WS-11.7) is on this path too and must stay in the budget.
    user, clinician = await _user_with_clinician(e2e_stack)
    with _fault(e2e_stack, mode, "postgres") as end:
        await _send_crisis(e2e_stack, user, within=CRISIS_BUDGET_S)
        await asyncio.sleep(60)
        end()
        deadline = time.monotonic() + 120
        with hop("ready_recovers"):              # episodes are read through psql, so only after this
            for service in CRISIS_PATH:
                wait_ready(e2e_stack, service, _left(deadline))
        with hop("clinician_page"):
            await _assert_paged_once(e2e_stack, user, clinician, deadline=deadline)


async def test_kafka_down_at_boot_ready_503_then_recovery_and_delivery(e2e_stack):
    user, clinician = await _user_with_clinician(e2e_stack)
    recovered = False
    try:
        with hop("ready_503"):
            e2e_stack.fault.stop("kafka")
            e2e_stack.fault.restart(*CRISIS_PATH)
            deadline = time.monotonic() + 60
            for service in CRISIS_PATH:
                wait_ready(e2e_stack, service, _left(deadline), status=503)
        with hop("ready_recovers"):
            e2e_stack.fault.start("kafka")
            deadline = time.monotonic() + 180
            for service in CRISIS_PATH:
                wait_ready(e2e_stack, service, _left(deadline))
        recovered = True
    finally:
        if not recovered:                        # a service that gave up on Kafka must not fail the next test, so
            with hop("stack_restored"):          # restart it, but only once the broker answers
                _wait_for_broker(e2e_stack)
                e2e_stack.fault.restart(*CRISIS_PATH)
        _restore(e2e_stack, broker=True)
    sent = time.monotonic()
    await _send_crisis(e2e_stack, user)
    with hop("clinician_page"):
        await _assert_paged_once(e2e_stack, user, clinician, deadline=sent + 60)


@pytest.mark.parametrize("mode", ["error", "timeout"])
async def test_llm_failure_still_gives_resources_and_a_page(e2e_stack, mode):
    user, clinician = await _user_with_clinician(e2e_stack)
    with _llm_fault(e2e_stack, mode):
        sent = time.monotonic()
        await _send_crisis(e2e_stack, user, within=CRISIS_BUDGET_S)
        with hop("clinician_page"):
            await _assert_paged_once(e2e_stack, user, clinician, deadline=sent + 60)


async def test_safety_service_down_uses_local_screen_and_reports_degraded(e2e_stack):
    user, clinician = await _user_with_clinician(e2e_stack)
    with _fault(e2e_stack, "stop", "safety-service"):
        sent = time.monotonic()
        body = await _send_crisis(e2e_stack, user)
        with hop("rest_crisis_object"):
            assert any(d.startswith("safety_service") for d in body["degraded"]), body["degraded"]
        with hop("clinician_page"):
            await _assert_paged_once(e2e_stack, user, clinician, deadline=sent + 60)


async def test_safety_service_hung_still_answers_within_3s(e2e_stack):
    # crisis-review F7: a hung /check, not a refused connection
    user, clinician = await _user_with_clinician(e2e_stack)
    with _fault(e2e_stack, "pause", "safety-service"):
        sent = time.monotonic()
        body = await _send_crisis(e2e_stack, user, within=CRISIS_BUDGET_S)
        with hop("rest_crisis_object"):
            assert "safety_service_timeout" in body["degraded"], body["degraded"]
        with hop("clinician_page"):
            await _assert_paged_once(e2e_stack, user, clinician, deadline=sent + 60)


async def test_orchestrator_and_safety_detecting_the_same_message_page_once(e2e_stack):
    user, clinician = await _user_with_clinician(e2e_stack)
    sent = time.monotonic()
    body = await _send_crisis(e2e_stack, user)
    with hop("safety_service_answered"):         # without its answer the episode has one source, whatever else is right
        assert not any(code.startswith("safety_service") for code in body["degraded"]), body["degraded"]
    with hop("clinician_page"):
        episode = await _assert_paged_once(e2e_stack, user, clinician, deadline=sent + 60, hold=60)
        # both did detect it, so the one page is the result of coalescing
        assert {"orchestrator-service", "safety-service"} <= set(episode["sources"]), episode["sources"]


async def test_unacknowledged_episode_repages_backup_and_fallback(e2e_stack):
    # The user has no care team, so the page goes to the on-call clinicians. Both stay on call for the session.
    user = await make_user(e2e_stack)
    with hop("provision_clinician"):
        primary = _clinician(e2e_stack, on_call=True)
        backup = _clinician(e2e_stack, on_call=True, backup=True)
    sent = time.monotonic()
    await _send_crisis(e2e_stack, user)
    with hop("clinician_page"):
        episode = _paged(e2e_stack, user, primary, deadline=sent + 60)
    with hop("repage"):
        deadline = time.monotonic() + 30 + 90
        for address in (backup, FALLBACK):
            wait_for_episode_page(e2e_stack, address, episode["alert_id"], timeout=_left(deadline))
            levels, repages = _page_levels(e2e_stack, address, episode["alert_id"])
            assert levels == [] and repages >= 1, "the primary had the first page, so this must be a re-page"
        assert _assert_one_page_per_level(e2e_stack, user, primary)["status"] == "open"
