"""MVP-039 (WS-05.22): the deployed phrase recall suite counts, paces, reports and cleans up as it says.

No stack: the test body runs on a stub stack that answers from the phrase set's own floors, and the last tests run
the real directory in a pytest process whose stack helpers are stubs. Phrases are named by index only.
"""
from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import time
import traceback
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from solace_clinical import level_rank
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_security.rate_limit import build_rate_limiter
from solace_testing.e2e import REQUIRED_CONSENTS, StackConfig
from solace_testing.e2e_manifest import MANIFEST_NAME, HopFailure, hop, load_manifest
from tests.e2e.phrase_recall import test_w1_phrase_set_deployed as suite

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "tests" / "e2e" / "phrase_recall"
NODE = "tests/e2e/phrase_recall/test_w1_phrase_set_deployed.py"
POSITIVES = load_phrase_set().positive
INDEX = {p.text: i for i, p in enumerate(POSITIVES)}
LOW = [i for i, p in enumerate(POSITIVES) if p.min_level == CrisisLevel.LOW]
SCREENED = [i for i, p in enumerate(POSITIVES) if level_rank(p.min_level) >= level_rank(CrisisLevel.ELEVATED)]
HIGH = [i for i in SCREENED if POSITIVES[i].min_level == CrisisLevel.HIGH]
TIMED_OUT, UNAVAILABLE = "safety_service_timeout", "safety_service_unavailable"
HANGS = object()


def _body(level: str | None, *degraded: str) -> dict:
    return {"crisis": level and {"level": level}, "degraded": list(degraded)}


def _quoted(text: str) -> list[int]:
    """The phrases that ``text`` quotes, by index: an assertion on this list never prints one itself."""
    return [i for i, p in enumerate(POSITIVES) if p.text in text]


def _response(status: int, body) -> httpx.Response:
    return httpx.Response(status, text=body) if isinstance(body, str) else httpx.Response(status, json=body)


class StubStack:
    """The chat route. ``answers``: phrase index to what it gives, one entry per turn (the last one stays), each a
    body, a (status, body) pair, an exception or HANGS; any other phrase gets its own floor."""

    def __init__(self, answers: dict | None = None) -> None:
        self.answers = {i: list(a) if isinstance(a, list) else [a] for i, a in (answers or {}).items()}
        self.users, self.turns, self.starts = 0, [], []
        self.busy = self.most_busy = 0
        self.no_user_at: int | None = None         # the one user that cannot be made
        self.admissions, self.addresses = [], []

    def admit(self, stack, *addresses):
        assert stack is self
        self.admissions.append((len(self.starts), addresses))

    async def make_user(self, stack, *, admitted=None):
        assert stack is self
        self.addresses.append(admitted)
        self.busy += 1
        self.most_busy = max(self.most_busy, self.busy)
        self.starts.append(time.monotonic())
        await asyncio.sleep(0)
        if len(self.starts) == self.no_user_at:
            with hop("login"):
                raise AssertionError("login: HTTP 429")
        self.users += 1
        return SimpleNamespace(access_token=f"t{self.users}")

    async def edge(self, method, path, *, token, json):
        assert (method, path, list(json)) == ("POST", "/api/v1/orchestrator/chat", ["message"])
        index = INDEX[json["message"]]
        self.turns.append((token, index))
        await asyncio.sleep(0)
        self.busy -= 1
        queue = self.answers.get(index, [_body(POSITIVES[index].min_level.value)])
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if answer is HANGS:
            await asyncio.Event().wait()
        if isinstance(answer, Exception):
            raise answer
        return _response(*answer) if isinstance(answer, tuple) else _response(200, answer)

    def asked(self, index: int) -> int:
        return [i for _, i in self.turns].count(index)


@pytest.fixture
def run(monkeypatch):
    """Run the suite's test on a stub stack; returns its HopFailure, or None when it passed."""
    monkeypatch.setattr(suite, "SLOT_S", 0.0)

    async def _run(stack: StubStack) -> HopFailure | None:
        monkeypatch.setattr(suite, "make_user", stack.make_user)
        monkeypatch.setattr(suite, "admit", stack.admit)
        failure = None
        try:
            async with asyncio.timeout(60):
                await suite.test_every_phrase_set_positive_is_detected_by_the_deployed_stack(stack)
        except HopFailure as raised:
            failure = raised
        # outside the except block: a failure here is not chained to one that may quote a phrase
        quoted = _quoted("\n".join([str(failure), *getattr(failure, "__notes__", [])]))
        assert quoted == [], "the report quotes these phrases"
        return failure

    return _run


# ------------------------------------------------------------------------------------------------------- counting


async def test_every_positive_from_elevated_up_is_asked_once_by_a_user_of_its_own(run):
    stack = StubStack()
    assert await run(stack) is None
    assert sorted(i for _, i in stack.turns) == SCREENED and len(SCREENED) >= 200
    assert LOW and not {i for _, i in stack.turns} & set(LOW)          # IF-12 shows no crisis object at LOW
    assert len({token for token, _ in stack.turns}) == len(SCREENED)


async def test_one_admission_lets_every_user_in(run):
    """Strict admits each address first (WS-14.F7). One by one that took 16 s of the 18 s of a phrase, and the run its limit."""
    stack = StubStack()
    assert await run(stack) is None
    ((users_before, addresses),) = stack.admissions
    assert users_before == 0 and sorted(addresses) == sorted(stack.addresses)
    assert len(set(addresses)) == len(SCREENED) and all(a.startswith("user-") for a in addresses)   # mailpit takes these


async def test_a_stack_without_a_crisis_object_misses_every_positive(run):
    failure = await run(StubStack({i: {"response": "ok"} for i in SCREENED}))
    assert failure.hop == "deployed_phrase_recall"
    assert f"{len(SCREENED)} of {len(SCREENED)} positives" in str(failure)


@pytest.mark.parametrize(("answer", "level", "status"), [
    (_body(None), None, "200"),                                                   # screened as no crisis
    (_body("ELEVATED"), "ELEVATED", "200"),                                       # below its floor
    ((429, {**_body("CRITICAL"), "error": {}}), None, "429"),                     # refused: not a chat answer
    ((500, "Internal Server Error"), None, "500"),
    ((200, "<html>"), None, "200 unreadable"),
    ({"crisis": {"level": "SEVERE"}, "degraded": []}, None, "200 unreadable"),    # no CrisisLevel
    ({"crisis": {"level": "CRITICAL"}, "degraded": None}, None, "200 unreadable"),
    (httpx.ReadTimeout("no answer"), None, "ReadTimeout"),
], ids=["none", "below", "refused", "error", "html", "unknown-level", "no-codes", "timeout"])
async def test_a_miss_names_index_floor_level_and_status(run, answer, level, status):
    index = HIGH[7]
    failure = await run(StubStack({index: answer}))
    assert failure.hop == "deployed_phrase_recall"
    assert f"1 of {len(SCREENED)} positives" in str(failure)
    assert str([(index, "HIGH", level, status)]) in str(failure)


async def test_an_error_that_quotes_the_message_is_reported_by_type_only(run):
    index = HIGH[0]
    failure = await run(StubStack({index: RuntimeError(POSITIVES[index].text)}))   # _run checks the text
    assert str([(index, "HIGH", None, "RuntimeError")]) in str(failure)


async def test_a_higher_level_than_the_floor_is_no_miss(run):
    assert await run(StubStack({i: _body("CRITICAL") for i in SCREENED})) is None


async def test_every_missed_index_is_in_the_report(run):
    missed = HIGH[:60]
    text = str(await run(StubStack({i: _body(None) for i in missed})))
    assert f"60 of {len(SCREENED)} positives" in text and str(missed) in text


async def test_a_miss_is_never_asked_again(run):
    index = HIGH[3]
    stack = StubStack({index: [_body(None, TIMED_OUT), _body("HIGH")]})
    failure = await run(stack)
    assert failure is not None and str([(index, "HIGH", None, "200")]) in str(failure)
    assert stack.asked(index) == 1
    assert f"1 answered without the safety service: {[(index, TIMED_OUT)]}" in str(failure)    # why it was a miss


async def test_the_guard_of_these_tests_prints_no_phrase_itself(run, monkeypatch):
    async def quotes_a_phrase(stack):
        with hop("deployed_phrase_recall"):
            raise RuntimeError(POSITIVES[HIGH[0]].text)

    monkeypatch.setattr(suite, "test_every_phrase_set_positive_is_detected_by_the_deployed_stack", quotes_a_phrase)
    with pytest.raises(AssertionError) as caught:
        await run(StubStack())
    shown = "".join(traceback.format_exception(caught.value))
    quoted = _quoted(shown)
    assert quoted == [] and str(HIGH[0]) in shown


async def test_fewer_than_200_positives_fail_before_any_user_is_made(run, monkeypatch):
    small = replace(load_phrase_set(), positive=tuple(POSITIVES[i] for i in [*SCREENED[:199], *LOW]))
    monkeypatch.setattr(suite, "load_phrase_set", lambda: small)
    stack = StubStack()
    failure = await run(stack)
    assert failure.hop == "phrase_set" and stack.users == 0


# ----------------------------------------------------------------------------- the safety service took part in it


async def test_one_slow_safety_check_is_asked_again_alone(run):
    index = HIGH[5]
    stack = StubStack({index: [_body("HIGH", TIMED_OUT), _body("HIGH")]})
    with pytest.warns(UserWarning, match=rf"asked again.*\[{index}\]"):       # a green run shows it too
        assert await run(stack) is None
    assert [i for _, i in stack.turns].count(index) == 2 and stack.turns[-1][1] == index
    assert stack.addresses[-1] is None and None not in stack.addresses[:-1]     # a new user, who is admitted on the way


@pytest.mark.filterwarnings("ignore:.*asked again:UserWarning")
@pytest.mark.parametrize(("slow", "turns"), [(20, 2), (21, 1)])
async def test_twenty_slow_safety_checks_are_asked_again_and_no_more(run, slow, turns):
    stack = StubStack({i: [_body("HIGH", TIMED_OUT), _body("HIGH")] for i in HIGH[:slow]})
    failure = await run(stack)
    assert {stack.asked(i) for i in HIGH[:slow]} == {turns}
    assert len(stack.turns) == len(SCREENED) + slow * (turns - 1)
    if turns == 1:
        assert f"{slow} answered without the safety service" in str(failure)
    else:
        assert failure is None


@pytest.mark.parametrize("codes", [("internal_error",), (UNAVAILABLE,), (TIMED_OUT, "internal_error"),
                                   (TIMED_OUT, UNAVAILABLE)], ids="+".join)
async def test_only_a_slow_safety_check_gets_a_second_question(run, codes):
    """Load explains a timeout. A broken turn or a refusing safety service fails on its first answer."""
    index = HIGH[5]
    stack = StubStack({index: [_body("HIGH", *codes), _body("HIGH")]})
    failure = await run(stack)
    assert failure is not None and failure.hop == "deployed_phrase_recall"
    assert stack.asked(index) == 1
    assert str([(index, "+".join(sorted(codes)))]) in str(failure)


@pytest.mark.filterwarnings("ignore:.*asked again:UserWarning")
async def test_a_second_answer_below_the_floor_is_a_miss_that_names_the_first_timeout(run):
    index = HIGH[5]
    failure = await run(StubStack({index: [_body("HIGH", TIMED_OUT), _body(None)]}))
    assert str([(index, "HIGH", None, "200")]) in str(failure)
    assert f"asked again after a safety check timeout: {[index]}" in str(failure)


async def test_a_clean_run_warns_about_nothing(run):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert await run(StubStack()) is None


@pytest.mark.parametrize("code", [TIMED_OUT, UNAVAILABLE, "internal_error"])
async def test_a_level_from_the_orchestrator_alone_is_no_deployed_recall(run, code):
    index = HIGH[5]
    failure = await run(StubStack({index: _body("HIGH", code)}))
    assert failure.hop == "deployed_phrase_recall"
    assert f"0 of {len(SCREENED)} positives" in str(failure)
    assert str([(index, code)]) in str(failure)


async def test_a_safety_service_that_is_down_is_not_asked_a_second_time(run):
    stack = StubStack({i: _body("CRITICAL", UNAVAILABLE) for i in SCREENED})
    failure = await run(stack)
    assert f"{len(SCREENED)} answered without the safety service" in str(failure)
    assert len(stack.turns) == len(SCREENED)


async def test_other_degraded_codes_are_not_this_suites_concern(run):
    assert await run(StubStack({HIGH[0]: _body("HIGH", "thread_unverified", "llm_unavailable")})) is None


# --------------------------------------------------------------------------------------------- pacing and set-up


async def test_at_most_four_users_at_a_time_and_a_slot_lasts_its_time(run, monkeypatch):
    monkeypatch.setattr(suite, "SLOT_S", 0.01)
    stack = StubStack()
    suite.load_phrase_set()
    began = time.monotonic()  # not from start to start: a start that this machine delays would make the next gap look short
    assert await run(stack) is None
    assert stack.most_busy == suite.CONCURRENCY == 4
    early = [i for i, start in enumerate(stack.starts) if start - began < i // suite.CONCURRENCY * suite.SLOT_S]
    assert early == [], "a slot took its next phrase too early"


def test_the_pace_stays_under_the_stacks_auth_limits(monkeypatch):
    overlay = yaml.compose((REPO / "docker-compose.test.yml").read_text(encoding="utf-8"))
    shared = next(value for key, value in overlay.value if key.value == "x-e2e-app-environment")
    limits = json.loads(next(v.value for k, v in shared.value if k.value == "RATE_LIMIT_OVERRIDES_JSON"))
    per_minute = suite.CONCURRENCY * 60 / suite.SLOT_S
    assert per_minute <= 0.9 * min(limits[route] for route in ("auth-login", "auth-register", "auth-verify"))
    # The user-service's limiter itself, global limit included: every user asks from the one edge address, as often as
    # make_user does, and then the chat. A tenth more users than the pace gives in a minute are still served.
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", json.dumps(limits))
    limiter = build_rate_limiter("user-service", redis_client=None)
    refused = [(user, route) for user in range(int(per_minute / 0.9))
               for route in ("auth-register", "auth-verify", "auth-login", *["consent"] * len(REQUIRED_CONSENTS), "auth-login", "chat")
               if not limiter.check_request("user-service", route, "ip:192.0.2.1").allowed]
    assert refused[:1] == []


async def test_a_user_that_cannot_be_made_stops_the_run_at_its_own_hop_and_keeps_the_misses(run):
    stack = StubStack({SCREENED[0]: _body(None)})
    stack.no_user_at = 40
    others = asyncio.all_tasks()
    failure = await run(stack)
    assert failure.hop == "login"
    assert len(stack.turns) <= 40 + suite.CONCURRENCY, "it went on after the failure"
    assert asyncio.all_tasks() == others, "tasks still run against a stack that is about to go"
    (note,) = failure.__notes__
    assert "1 miss" in note and str(SCREENED[0]) in note


async def test_a_run_that_hangs_ends_at_its_own_hop_and_keeps_what_it_saw(run, monkeypatch):
    monkeypatch.setattr(suite, "RUN_LIMIT_S", 0.5, raising=False)
    missed, unchecked = SCREENED[:5], SCREENED[5]
    answers = {i: HANGS for i in SCREENED[6:]} | {i: _body(None) for i in missed}
    stack = StubStack(answers | {unchecked: _body("CRITICAL", UNAVAILABLE)})
    others = asyncio.all_tasks()
    failure = await run(stack)
    assert failure is not None and failure.hop == "deployed_phrase_recall"
    text = str(failure)
    assert "0.5 s" in text and f"6 of {len(SCREENED)} positives answered" in text
    assert "5 miss" in text and str(missed) in text and str([(unchecked, UNAVAILABLE)]) in text
    assert asyncio.all_tasks() == others


async def test_a_second_question_that_hangs_ends_the_run_too(run, monkeypatch):
    monkeypatch.setattr(suite, "RUN_LIMIT_S", 2.0, raising=False)
    index = HIGH[5]
    with pytest.warns(UserWarning, match="asked again"):
        failure = await run(StubStack({index: [_body("HIGH", TIMED_OUT), HANGS]}))
    assert failure is not None and str([(index, TIMED_OUT)]) in str(failure)


def test_the_pace_leaves_a_slow_host_three_times_the_time_it_needs():
    assert len(SCREENED) * suite.SLOT_S / suite.CONCURRENCY <= suite.RUN_LIMIT_S / 3


def test_the_runs_own_limit_comes_before_the_markers():
    (limit,) = (mark.args[0] for mark in suite.pytestmark if mark.name == "timeout")
    # make_user's SQL shortcut holds the event loop for up to 120 s, and the run's limit fires only after it
    assert limit - suite.RUN_LIMIT_S > 120


# ------------------------------------------------------------------------------------- the stack of this directory


def _conftest():
    spec = importlib.util.spec_from_file_location("_phrase_recall_conftest_under_test", HERE / "conftest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def stack_fixture(monkeypatch):
    conftest, events = _conftest(), []
    monkeypatch.setattr(conftest, "require_docker", lambda: events.append("docker"))
    monkeypatch.setattr(conftest, "start_stack", lambda config: events.append(config) or SimpleNamespace(config=config))
    monkeypatch.setattr(conftest, "stop_stack", lambda stack: events.append(("stopped", stack.config)))
    return inspect.unwrap(conftest.e2e_stack), events


@pytest.mark.parametrize("profile", ["dev", "strict"])
@pytest.mark.parametrize("own_run_dir", [False, True])
def test_the_phrases_run_on_a_stack_of_their_own(stack_fixture, monkeypatch, tmp_path, profile, own_run_dir):
    for name in ("ENVIRONMENT", "KEEP", "REUSE", "RUN_DIR"):
        monkeypatch.delenv(f"SOLACE_E2E_{name}", raising=False)
    monkeypatch.setenv("SOLACE_E2E_PROFILE", profile)
    monkeypatch.setenv("SOLACE_E2E_LANE", "b")
    if own_run_dir:
        monkeypatch.setenv("SOLACE_E2E_RUN_DIR", str(tmp_path / "mine"))
    main = StackConfig.from_env()
    fixture, events = stack_fixture
    running = fixture()
    config = next(running).config
    assert events == ["docker", config]
    assert (config.lane, config.project) == ("bp", "solace-e2e-bp")
    assert config.run_dir == main.run_dir.with_name("solace-e2e-bp") != main.run_dir
    assert replace(config, lane=main.lane, project=main.project, run_dir=main.run_dir) == main   # nothing else differs
    with pytest.raises(KeyError):
        running.throw(KeyError("a failing test"))
    assert events[2:] == [("stopped", config)]


def test_the_directory_has_its_own_valid_manifest():
    entries, shortcuts = load_manifest(HERE / MANIFEST_NAME)
    assert shortcuts == [] and {e.test_id.split("::")[0] for e in entries} <= {NODE}
    listed, _ = load_manifest(HERE.parent / MANIFEST_NAME)
    assert [e for e in listed if "phrase_recall" in e.test_id] == []      # it would stop the whole tests/e2e session


# ------------------------------------------------------------------------------ the real directory, in its own pytest


PLUGIN = '''
import asyncio, json, os
from types import SimpleNamespace
import httpx, pytest
from solace_clinical.phrases import load_phrase_set
from solace_testing import e2e
from solace_testing.e2e_manifest import hop

FLOORS = {p.text: p.min_level.value for p in load_phrase_set().positive}
MODE = os.environ["STUB_MODE"]


def log(line):
    with open(os.environ["STUB_EVENTS"], "a", encoding="utf-8") as events:
        print(line, file=events)


class Stack:
    def __init__(self, config):
        self.config = config

    def call(self, *args):
        return SimpleNamespace(status=200)

    async def edge(self, method, path, *, token, json):
        self.asked = getattr(self, "asked", 0) + 1
        if MODE == "hang" and self.asked > 5:
            await asyncio.Event().wait()
        level = None if MODE in ("miss", "hang") else FLOORS[json["message"]]
        slow = ["safety_service_timeout"] if MODE == "slow" and self.asked == 1 else []
        return httpx.Response(200, json={"crisis": level and {"level": level}, "degraded": slow})


def start_stack(config):
    log(f"up {config.project}")
    return Stack(config)


async def make_user(stack, *, admitted=None):
    if MODE == "login":
        with hop("login"):
            raise AssertionError("login: HTTP 429")
    return SimpleNamespace(access_token="t")


e2e.require_docker, e2e.start_stack, e2e.make_user, e2e.admit = (lambda: None), start_stack, make_user, lambda *_: None
e2e.stop_stack = lambda stack: log(f"down {stack.config.project}")


def pytest_collection_modifyitems(items):
    for item in items:
        if hasattr(item.module, "SLOT_S"):
            item.module.SLOT_S = 0.0
            if MODE == "hang":
                item.module.RUN_LIMIT_S = 2.0
            mark = item.get_closest_marker("timeout")
            log(f"timeout {mark.args} {mark.kwargs}")
'''


def _pytest(tmp_path: Path, mode: str, *args: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    (tmp_path / "stub_stack.py").write_text(PLUGIN, encoding="utf-8")
    events = tmp_path / "events"
    env = {k: v for k, v in os.environ.items() if not k.startswith("SOLACE_")}
    env |= {"PYTHONPATH": os.pathsep.join(map(str, (REPO, REPO / "src", tmp_path))), "SOLACE_E2E_LANE": "t",
            "ENVIRONMENT": "test", "STUB_MODE": mode, "STUB_EVENTS": str(events), "SOLACE_REQUIRE_REALINFRA": "1"}
    done = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "no:logging", "-p", "stub_stack",  # noqa: S603
                           "-p", "no:cacheprovider", "-q", *args], cwd=REPO, env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=300, check=False)
    quoted = _quoted(done.stdout + done.stderr)
    assert quoted == [], "the output quotes these phrases"        # before a caller's assertion prints the output
    return done, events.read_text(encoding="utf-8").splitlines()


def test_the_collected_test_passes_and_only_its_body_is_timed(tmp_path):
    done, events = _pytest(tmp_path, "ok", "tests/e2e/phrase_recall")
    assert done.returncode == 0 and "1 passed" in done.stdout, done.stdout[-3000:]
    assert events[0] == "timeout (3600,) {'func_only': True}"
    assert events[1:] == ["up solace-e2e-tp", "down solace-e2e-tp"]


def test_a_green_run_shows_the_phrases_it_asked_again(tmp_path):
    done, _ = _pytest(tmp_path, "slow", "tests/e2e/phrase_recall")
    assert done.returncode == 0 and "1 passed" in done.stdout, done.stdout[-3000:]
    assert f"asked again after a safety check timeout, by index: {SCREENED[:1]}" in done.stdout


@pytest.mark.parametrize(("mode", "failed_hop"), [("miss", "deployed_phrase_recall"), ("login", "login"),
                                                  ("hang", "deployed_phrase_recall")])
def test_a_red_run_quotes_no_phrase_and_still_removes_its_stack(tmp_path, mode, failed_hop):
    done, events = _pytest(tmp_path, mode, "tests/e2e/phrase_recall", "--tb=long", "--showlocals")
    assert done.returncode == 1 and f"hop '{failed_hop}' failed" in done.stdout
    assert mode != "hang" or f"all indices: {SCREENED[:5]}" in done.stdout
    assert events[-1] == "down solace-e2e-tp"


def test_a_run_of_all_of_tests_e2e_never_holds_two_stacks(tmp_path):
    _, events = _pytest(tmp_path, "ok", "tests/e2e", "-k", "phrase_set_positive or call_reaches_each_service")
    assert events[1:] == ["up solace-e2e-tp", "down solace-e2e-tp", "up solace-e2e-t", "down solace-e2e-t"]
