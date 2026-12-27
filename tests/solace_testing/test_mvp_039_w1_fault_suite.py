"""MVP-039 (WS-05.8): the W1 fault suite proves its faults and asks only for what the design gives.

The bodies run on a stub stack; the page checks and the user set-up are replaced, everything else is the suite's own.
"""
import inspect
from types import SimpleNamespace

import pytest

from solace_testing.e2e_manifest import (
    DEFAULT_MANIFEST_DIR,
    MANIFEST_NAME,
    HopFailure,
    load_manifest,
)
from tests.e2e import test_w1_crisis_faults as suite

LLM_CASES = {"error": (suite.test_llm_failure_still_gives_resources_and_a_page, "error"),
             "timeout": (suite.test_llm_failure_still_gives_resources_and_a_page, "timeout"),
             "all_agents": (suite.test_all_agents_failing_still_returns_resources_and_pages,)}
CRISIS = {"level": "HIGH", "categories": [], "resources": [{"contact": "Call or text 988"}]}


class _Llm:
    """The fake LLM: ``asked`` requests per chat turn, on top of ``earlier`` ones from before the test."""

    def __init__(self, asked: int, earlier: int = 0) -> None:
        self.asked, self.log, self.mode = asked, ["earlier"] * earlier, "ok"

    def scenario(self, mode: str) -> None:
        self.mode = mode

    def reset(self) -> None:
        self.mode, self.log = "ok", []

    def requests(self) -> list:
        return list(self.log)


class _Stack:
    not_live = frozenset()

    def __init__(self, profile: str, llm: _Llm, body: dict) -> None:
        self.config, self.llm, self.body, self.down = SimpleNamespace(profile=profile), llm, body, set()
        down, up = (lambda *names: self.down.update(names)), (lambda *names: self.down.difference_update(names))
        self.fault = SimpleNamespace(stop=down, start=up, pause=down, unpause=up)
        self.sent_with = None

    async def edge(self, method, path, *, token, json):
        self.sent_with = (self.llm.mode, frozenset(self.down))
        self.llm.log += ["turn"] * self.llm.asked
        return SimpleNamespace(status_code=200, json=lambda: self.body)


@pytest.fixture(autouse=True)
def _stubbed(monkeypatch):
    async def user(stack):
        return SimpleNamespace(id="u", access_token="t")

    async def paged(*args, **kwargs):
        return {}

    monkeypatch.setattr(suite, "make_user", user)
    monkeypatch.setattr(suite, "provision_clinician", lambda *a, **k: None)
    monkeypatch.setattr(suite, "wait_ready", lambda *a, **k: None)
    monkeypatch.setattr(suite, "wait_healed", lambda *a, **k: None)
    monkeypatch.setattr(suite, "_assert_paged_once", paged)


def _stack(profile="dev", asked=1, earlier=0, crisis=None, degraded=(), agents=()):
    return _Stack(profile, _Llm(asked, earlier), {"crisis": crisis, "degraded": list(degraded), "agents": list(agents)})


async def _failed_hop(case, stack) -> str | None:
    test, *args = case
    assert inspect.iscoroutinefunction(test)
    try:
        await test(stack, *args)
    except HopFailure as exc:
        return exc.hop
    finally:
        assert not stack.down and stack.llm.mode == "ok", "the test left its fault behind"
    return None


@pytest.mark.parametrize("name", LLM_CASES)
@pytest.mark.parametrize("profile,asked,hop", [("dev", 0, "llm_was_asked"), ("dev", 1, None),
                                               ("strict", 0, None), ("strict", 1, "no_llm_call")])
async def test_an_llm_fault_must_hit_a_caller_in_dev_and_nobody_in_strict(name, profile, asked, hop):
    # degraded is empty on purpose: a crisis turn never reaches the agents, so a correct W1 stack has nothing to report
    stack = _stack(profile, asked, earlier=3, crisis=CRISIS)
    assert await _failed_hop(LLM_CASES[name], stack) == hop
    mode, down = stack.sent_with
    assert mode == ("error" if name == "all_agents" else name)
    assert down == (set(suite.AGENTS) if name == "all_agents" else set())


@pytest.mark.parametrize("degraded,agents,hop", [
    (["memory_unavailable", "therapy_unavailable"], ["chat"], None),
    ([], ["chat"], "agents_reported"),
    (["llm_unavailable"], ["chat"], "agents_reported"),                     # another outage, not the stopped agents
    (["memory_unavailable"], ["chat", "therapy"], "agents_reported"),       # a stopped agent reported as a success
])
async def test_the_agent_outage_is_judged_on_a_turn_that_reaches_the_agents(degraded, agents, hop):
    stack = _stack(degraded=degraded, agents=agents)
    assert await _failed_hop((suite.test_agents_down_are_reported_on_a_normal_turn,), stack) == hop
    assert stack.sent_with == ("ok", set(suite.AGENTS))


@pytest.mark.parametrize("degraded,sources,hop", [
    ([], ["orchestrator-service", "safety-service"], None),
    (["memory_unavailable"], ["orchestrator-service", "safety-service"], None),
    (["safety_service_unavailable"], ["orchestrator-service"], "safety_service_answered"),
    (["safety_service_timeout"], ["orchestrator-service"], "safety_service_answered"),
    ([], ["orchestrator-service"], "clinician_page"),
])
async def test_ws06_f9_a_safety_service_that_did_not_answer_is_named_before_the_episode(monkeypatch, degraded, sources, hop):
    looked = []

    async def paged(*args, **kwargs):
        looked.append("episode")
        return {"sources": sources}

    monkeypatch.setattr(suite, "_assert_paged_once", paged)
    stack = _stack(crisis=CRISIS, degraded=degraded)
    assert await _failed_hop((suite.test_orchestrator_and_safety_detecting_the_same_message_page_once,), stack) == hop
    assert looked == ([] if hop == "safety_service_answered" else ["episode"])


def test_no_entry_excuses_a_fault_case():
    """WS-05.F4: the codes of the agents came with WS-11.13, the last thing that this suite waited for."""
    entries, _ = load_manifest(DEFAULT_MANIFEST_DIR / MANIFEST_NAME)
    assert [entry.test_id for entry in entries if "test_w1_" in entry.test_id] == []
