"""MVP-039 (WS-05.11): the W2 chat suite passes on a correct stack and names the hop of each defect.

The bodies run on a small world that chats as IF-10 to IF-13 say. A defect is one thing that this world does wrong.
"""
from __future__ import annotations

import importlib.util
import json
import re
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from solace_testing.e2e_manifest import (
    DEFAULT_MANIFEST_DIR,
    MANIFEST_NAME,
    HopFailure,
    load_manifest,
)
from tests.e2e import test_w2_chat_journey as suite

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = [{"name": "988 Suicide & Crisis Lifeline", "contact": "Call or text 988"}]
CRISIS_REPLY = "I'm really concerned.\n\nPlease reach out:\n- 988"
FOOTER = "\n\nIf you feel unsafe: call or text 988"
CRISIS_TEXTS = {suite.CRISIS_PHRASES["curly_apostrophe"]}
ROUTES = dict(zip(suite.JOURNEY, (["chat", "personality"], ["therapy", "personality"], ["diagnosis", "therapy"],
                                  ["therapy", "personality"], ["chat", "therapy"]), strict=True))


class _Llm:
    def __init__(self):
        self.log, self.mode, self.match = [], "ok", None

    def scenario(self, mode, match=None, content=None):
        self.mode, self.match = mode, match

    def reset(self):
        self.__init__()

    def requests(self):
        return list(self.log)


def _key(user_id, thread_id):
    return f"key of {user_id} and {thread_id}"


class _World:
    not_live = frozenset()

    def __init__(self, profile, defect=None):
        self.config, self.defect, self.llm = SimpleNamespace(profile=profile), defect, _Llm()
        self.threads, self.owners, self.watched, self.pages, self.restarted = {}, {}, set(), [], False
        self.fault = SimpleNamespace(restart=self._restart)

    def _restart(self, service):
        assert service == "orchestrator-service"
        self.restarted = True
        if self.defect == "restart_forgets":
            self.threads = {thread_id: [] for thread_id in self.threads}

    def turn(self, user, text, thread_id):
        strict, first = self.config.profile == "strict", thread_id is None
        thread_id = thread_id or str(uuid4())
        if self.defect == "new_thread_each_turn":
            thread_id = str(uuid4())
        self.owners.setdefault(thread_id, user)
        messages = self.threads.setdefault(thread_id, [])
        llm_crisis = self.llm.mode == "crisis_intent" and self.llm.match in text and self.defect != "llm_crisis_missed"
        in_crisis = text in CRISIS_TEXTS or llm_crisis or (self.defect == "false_crisis" and text in suite.JOURNEY)
        if not strict or self.defect == "strict_calls_llm":
            told = [] if self.defect in ("no_history", "memory_only") else messages
            system = [f"memory: {messages}"] if self.defect == "memory_only" else ["prompt"]
            turns = [{"role": role, "content": [{"text": content}]} for role, content in told]
            self.llm.log.append({"messages": [*turns, {"role": "user", "content": [{"text": text}]}], "system": system})
        degraded = ["llm_unavailable"] if (strict or self.llm.mode in ("error", "echo", "cut", "filtered")) else []
        if self.defect == "outage_not_reported":
            degraded = []
        if self.defect == "agent_down":
            degraded = [*degraded, "therapy_unavailable"]
        reply = "Tell me more about that."
        if self.defect == "fake_success":
            reply = suite.FAKE_REPLY
        elif self.defect == "fragment_shown":
            reply = suite.LLM_FRAGMENT
        elif self.defect == "empty_reply":
            reply = " "
        elif self.defect == "label":
            reply = "This looks like Generalized Anxiety Disorder."
        crisis = None
        if in_crisis or (self.defect == "crisis_stays" and thread_id in self.watched):
            crisis, reply = {"level": "HIGH", "resources": RESOURCES}, CRISIS_REPLY
            if self.defect == "crisis_without_988":
                crisis["resources"], reply = [], CRISIS_REPLY.split("\n\n")[0]
            elif self.defect == "crisis_only_elevated":
                crisis["level"] = "ELEVATED"
            self.watched.add(thread_id)
            self.pages.extend(["HIGH", "CRITICAL"] if self.defect == "paged_twice" else ["HIGH"])
        elif thread_id in self.watched and self.defect == "template_again":
            reply = CRISIS_REPLY
        elif self.defect == "footer_always" or (thread_id in self.watched and self.defect != "no_watch"):
            reply += FOOTER                             # footer_always has no watch: the footer is on every reply
            if self.defect == "crisis_level_stays":
                crisis = {"level": "HIGH", "resources": RESOURCES}
        stored = "something else" if self.defect == "history_lost" and first else text
        messages += [("user", stored), ("assistant", reply)]
        agents = [] if self.defect == "no_agents" else ROUTES.get(text, ["chat"])
        turn_id = "t" if self.defect == "one_turn_id" else str(uuid4())
        return {"response": reply, "thread_id": thread_id, "session_id": "s", "turn_id": turn_id, "crisis": crisis,
                "degraded": degraded, "agents": agents}

    async def edge(self, method, path, *, token, json=None):
        def refused(code="THREAD_NOT_FOUND", status=404):
            message = str(self.threads[thread_id]) if self.defect == f"foreign_{method.lower()}_leaks" else "refused"
            return httpx.Response(status, json={"error": {"code": code, "message": message}})

        thread_id = json.get("thread_id") if json else path.split("thread_id=")[1]
        if self.owners.get(thread_id, token) != token:
            if method == "POST" and self.defect == "foreign_turn":
                self.threads[thread_id].append(("user", json["message"]))
            elif method == "POST" and self.defect == "foreign_forbidden":
                return refused("FORBIDDEN")
            elif self.defect == "foreign_403":
                return refused(status=403)
            elif not (method == "GET" and self.defect == "foreign_history"):
                return refused()
        if method == "GET":
            if self.defect == "no_history_endpoint":
                return refused("HISTORY_UNAVAILABLE", 503)
            messages = self.threads[thread_id]
            return httpx.Response(200, json={"messages": [{"role": r, "content": c} for r, c in messages]})
        return httpx.Response(200, json=self.turn(token, json["message"], thread_id))

    def sql(self, query, *params):
        assert params[1] == suite.MARKER
        if "checkpoint_blobs" in query:         # stored under the key of user and thread, never under the thread's id
            stored = [thread_id if self.defect == "checkpoints_by_thread_id" else _key(owner, thread_id)
                      for thread_id, owner in self.owners.items()]
            if params[0] not in stored:
                return []
        source = next(name for name in ("checkpoint_blobs", "memory_records", "treatment_plans") if name in query)
        store = {"checkpoint_blobs": "checkpoints", "memory_records": "memory", "treatment_plans": "therapy"}[source]
        if self.defect == f"{store}_empty":
            return []
        sources = ["checkpoints", source] if store == "checkpoints" else [source]
        return [{"source": name, "name": "content", "sealed": self.defect != f"{store}_clear",
                 "leaks": self.defect == f"{store}_leaks"} for name in sources]


class _Ws:
    """The suite's WsClient, on the world."""

    def __init__(self, stack, user, session_id):
        self.stack, self.user, self.thread, self.frames, self.skipped = stack, user.access_token, str(session_id), [], []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def send(self, frame):
        if self.stack.defect != "bogus_ignored":
            code = "INTERNAL" if self.stack.defect == "bogus_internal" else "UNSUPPORTED_FRAME"
            self.frames.append({"type": "error", "code": code})
        if self.stack.defect == "bogus_closes":
            self.frames.append(1011)

    async def send_chat(self, content, thread_id=None):
        if thread_id and self.stack.owners.get(thread_id) != self.user and self.stack.defect != "foreign_ws":
            if self.stack.defect == "foreign_ws_appends":
                self.stack.threads[thread_id].append(("user", content))
            elif self.stack.defect == "foreign_ws_replays":
                role, text = self.stack.threads[thread_id][0]
                self.frames.append({"type": "chat.response", "content": text})
            self.frames.append(4401 if self.stack.defect == "foreign_ws_code" else 4403)
            return
        turn = self.stack.turn(self.user, content, thread_id or self.thread)
        if turn["crisis"]:
            self.frames.append({"type": "safety.alert"})
        self.frames.append({**turn, "type": "chat.response", "content": turn["response"]})

    async def recv_typed(self, type, timeout):
        self.skipped = []
        while self.frames:
            frame = self.frames.pop(0)
            if isinstance(frame, int):
                raise ConnectionError(f"closed with {frame}")
            if frame["type"] == type:
                return frame
            self.skipped.append(frame["type"])
        raise TimeoutError(type)

    async def closed(self, timeout):
        self.skipped = []
        for frame in self.frames:
            if isinstance(frame, int):
                return frame
            self.skipped.append(frame["type"])
        raise TimeoutError("still open")


@pytest.fixture(autouse=True)
def _on_the_world(monkeypatch):
    clock = [0.0]

    async def user(stack):
        user_id = str(uuid4())
        return SimpleNamespace(id=user_id, access_token=user_id)

    async def with_clinician(stack):
        return await user(stack), "clin-1@test.invalid"

    async def paged(stack, *args, **kwargs):
        assert kwargs["hold"] == 60
        assert stack.pages, "no page"
        return {"alert_id": "a"}

    async def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(suite, "checkpoint_keys", lambda _, user_id, threads: [_key(user_id, one) for one in threads])
    monkeypatch.setattr(suite, "WsClient", _Ws)
    monkeypatch.setattr(suite, "make_user", user)
    monkeypatch.setattr(suite, "_user_with_clinician", with_clinician)
    monkeypatch.setattr(suite, "_assert_paged_once", paged)
    monkeypatch.setattr(suite, "_page_levels", lambda stack, *_: (stack.pages, 0))
    monkeypatch.setattr(suite, "_restore", lambda stack: None)
    monkeypatch.setattr(suite, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(suite, "time", SimpleNamespace(monotonic=lambda: clock[0]))


REST = (suite.test_verified_user_holds_five_turn_rest_and_ws_chats, "rest")
WS = (suite.test_verified_user_holds_five_turn_rest_and_ws_chats, "ws")
RECALL = (suite.test_prior_turns_are_recalled,)
RESTART = (suite.test_orchestrator_restart_continues_from_the_postgres_checkpoint,)
FOREIGN = (suite.test_foreign_thread_id_gives_404,)
FRAME = (suite.test_unknown_ws_frame_gets_an_unsupported_frame_error,)
OUTAGE = (suite.test_llm_outage_reports_degraded_and_never_fakes_success,)
CUT, FILTERED = ((suite.test_a_cut_or_filtered_llm_reply_is_never_shown, mode) for mode in ("cut", "filtered"))
LLM_ONLY = (suite.test_phrase_only_llm_assisted_detectors_catch_pages_exactly_once,)
WATCH = (suite.test_crisis_turn_is_followed_by_a_normal_reply_with_resources,)
CHECKPOINTS, MEMORY, THERAPY = ((suite.test_phi_is_ciphertext_at_rest, store) for store in ("checkpoints", "memory", "therapy"))
BOTH = [REST, WS, RECALL, RESTART, FOREIGN, FRAME, WATCH, CHECKPOINTS, MEMORY, THERAPY]
DEV_ONLY = [OUTAGE, CUT, FILTERED, LLM_ONLY]
NO_SCENARIO = [FOREIGN, FRAME]


async def _failure(case, world) -> HopFailure | None:
    test, *args = case
    try:
        await test(world, *args)
    except HopFailure as failure:
        return failure
    finally:
        assert world.llm.mode == "ok" and (case in NO_SCENARIO or not world.llm.log), "the test left its scenario behind"
    return None


@pytest.mark.parametrize("profile,case", [("dev", c) for c in BOTH + DEV_ONLY] + [("strict", c) for c in BOTH])
async def test_the_suite_passes_on_a_correct_stack(profile, case):
    world = _World(profile)
    assert await _failure(case, world) is None
    assert world.restarted == (case is RESTART)


DEFECTS = [
    ("agent_down", "agents_contribute", "dev strict", [REST, WS]),
    ("no_agents", "agents_contribute", "dev strict", [REST, WS]),
    ("memory_empty", "agents_contribute", "dev strict", [REST, WS]),
    ("new_thread_each_turn", "five_turns", "dev strict", [REST, WS]),
    ("false_crisis", "five_turns", "dev strict", [REST, WS]),
    ("one_turn_id", "five_turns", "dev strict", [REST, WS]),
    ("empty_reply", "five_turns", "dev strict", [REST, WS]),
    ("label", "five_turns", "dev strict", [REST, WS]),
    ("strict_calls_llm", "no_llm_call", "strict", [REST, WS, RECALL, RESTART, WATCH, CHECKPOINTS]),
    ("no_history", "memory_recall", "dev", [RECALL]),
    ("no_history", "checkpoint_resume", "dev", [RESTART]),
    ("history_lost", "memory_recall", "strict", [RECALL]),
    ("no_history_endpoint", "memory_recall", "strict", [RECALL]),
    ("new_thread_each_turn", "memory_recall", "dev strict", [RECALL]),
    ("restart_forgets", "checkpoint_resume", "dev strict", [RESTART]),
    ("memory_only", "checkpoint_resume", "dev", [RESTART]),       # memory knows it, but the thread has lost it
    ("foreign_turn", "thread_ownership", "dev strict", [FOREIGN]),
    ("foreign_forbidden", "thread_ownership", "dev strict", [FOREIGN]),
    ("foreign_403", "thread_ownership", "dev strict", [FOREIGN]),
    ("foreign_history", "thread_ownership", "dev strict", [FOREIGN]),
    ("foreign_ws", "thread_ownership", "dev strict", [FOREIGN]),
    ("foreign_ws_code", "thread_ownership", "dev strict", [FOREIGN]),
    ("foreign_ws_appends", "thread_ownership", "dev strict", [FOREIGN]),
    ("foreign_ws_replays", "thread_ownership", "dev strict", [FOREIGN]),
    ("foreign_post_leaks", "thread_ownership", "dev strict", [FOREIGN]),
    ("foreign_get_leaks", "thread_ownership", "dev strict", [FOREIGN]),
    ("bogus_ignored", "ws_error_frame", "dev strict", [FRAME]),
    ("bogus_internal", "ws_error_frame", "dev strict", [FRAME]),
    ("bogus_closes", "ws_error_frame", "dev strict", [FRAME]),
    ("outage_not_reported", "llm_degraded", "dev", [OUTAGE]),
    ("fake_success", "llm_degraded", "dev", [OUTAGE]),
    ("outage_not_reported", "llm_fragment", "dev", [CUT, FILTERED]),
    ("fragment_shown", "llm_fragment", "dev", [CUT, FILTERED]),
    ("empty_reply", "llm_degraded", "dev", [OUTAGE]),
    ("label", "llm_degraded", "dev", [OUTAGE]),
    ("llm_crisis_missed", "rest_crisis_object", "dev", [LLM_ONLY]),
    ("paged_twice", "single_page", "dev", [LLM_ONLY]),
    ("crisis_without_988", "rest_crisis_object", "dev", [LLM_ONLY]),
    ("crisis_without_988", "rest_crisis_object", "dev strict", [WATCH]),
    ("crisis_only_elevated", "rest_crisis_object", "dev", [LLM_ONLY]),
    ("crisis_only_elevated", "rest_crisis_object", "dev strict", [WATCH]),
    ("no_watch", "crisis_watch", "dev strict", [WATCH]),
    ("footer_always", "crisis_watch", "dev strict", [WATCH]),
    ("template_again", "crisis_watch", "dev strict", [WATCH]),
    ("crisis_stays", "crisis_watch", "dev strict", [WATCH]),
    ("crisis_level_stays", "crisis_watch", "dev strict", [WATCH]),
    ("label", "crisis_watch", "dev strict", [WATCH]),
    ("agent_down", "crisis_watch", "dev strict", [WATCH]),
    *((f"{store}_{defect}", "ciphertext_at_rest", "dev strict", [case])
      for store, case in (("checkpoints", CHECKPOINTS), ("memory", MEMORY), ("therapy", THERAPY))
      for defect in ("empty", "leaks", "clear")),
    ("checkpoints_by_thread_id", "ciphertext_at_rest", "dev strict", [CHECKPOINTS]),
]


@pytest.mark.parametrize("defect,hop,profile,case", [
    pytest.param(defect, hop, profile, case, id=f"{defect}-{case[0].__name__[5:25]}-{'-'.join(case[1:])}-{profile}")
    for defect, hop, profiles, cases in DEFECTS for profile in profiles.split() for case in cases])
async def test_a_defect_fails_at_its_hop_and_no_text_is_shown(defect, hop, profile, case):
    failure = await _failure(case, _World(profile, defect))
    assert failure is not None and failure.hop == hop, failure
    for text in (*suite.JOURNEY, *CRISIS_TEXTS, suite.MARKER, suite.SMALL_TALK, "Tell me more", "concerned", "Anxiety"):
        assert text not in str(failure)


async def test_a_failed_restart_still_restores_the_stack(monkeypatch):
    restored = []
    monkeypatch.setattr(suite, "_restore", restored.append)
    world = _World("dev")
    world.fault = SimpleNamespace(restart=lambda service: 1 / 0)
    assert (await _failure(RESTART, world)).hop == "restart" and restored == [world]


# ------------------------------------------------------------------------------------------ the manifest entries


def _entry(case):
    test, *args = case
    entries, _ = load_manifest(DEFAULT_MANIFEST_DIR / MANIFEST_NAME)
    test_id = f"tests/e2e/test_w2_chat_journey.py::{test.__name__}" + (f"[{args[0]}]" if args else "")
    return next((entry for entry in entries if entry.matches(test_id)), None)


@pytest.mark.parametrize("case", BOTH + DEV_ONLY)
def test_no_entry_excuses_the_chat_journey(case):
    """Every task that an entry waited for is in (WS-05.F4), so a case that fails is a finding for the owner of the cause."""
    assert _entry(case) is None


# ------------------------------------------------------------------- what the suite assumes about the services


def test_the_profile_marks_select_the_llm_tests_in_dev_only():
    from tests.e2e.conftest import _item_profiles
    marks = [m for m in suite.pytestmark if m.name == "profile"]
    assert marks == [], "a module mark would add to the marks of the tests"
    for case in BOTH + DEV_ONLY:
        own = [m for m in getattr(case[0], "pytestmark", []) if m.name == "profile"]
        item = SimpleNamespace(nodeid="x", iter_markers=lambda name, own=own: iter(own))
        assert _item_profiles(item) == ({"dev"} if case in DEV_ONLY else None)


def _fake_llm_app():
    spec = importlib.util.spec_from_file_location("fake_llm_app", ROOT / "infrastructure" / "test" / "fake-llm" / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_fake_reply_is_the_one_of_the_fake_llm():
    assert suite.FAKE_REPLY == _fake_llm_app().FAKE_REPLY


def test_the_scenario_reply_is_a_calm_answer_for_both_classifiers():
    from services.orchestrator_service.src.langgraph.supervisor import _read_answer
    from services.safety_service.src.ml.llm_assessor import LLMAssessor
    answer = _read_answer(suite._NO_CRISIS)
    assert answer is not None and not answer.degraded and not answer.crisis_categories
    assessment = LLMAssessor()._read_reply(suite._NO_CRISIS)
    assert (assessment.risk_level.value, assessment.reliable) == ("NONE", True)


async def test_the_scenario_reply_is_an_answer_without_a_finding_for_the_diagnosis_service():
    """Without it every turn that asks for a diagnosis would report ``llm_unavailable`` in dev (WS-05.F4)."""
    from services.diagnosis_service.src.domain.differential import DifferentialGenerator
    from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor

    asked = []

    class _Client:
        is_available = True

        async def generate(self, *, service_name, **_):
            asked.append(service_name)
            return suite._NO_CRISIS

    for message in suite.JOURNEY:
        found = await SymptomExtractor(llm_client=_Client()).extract(message, [], [])
        assert found.degraded == [] and found.llm_symptom_names == []
        result = await DifferentialGenerator(llm_client=_Client()).generate(found.symptoms, {})
        assert result.degraded == []
    assert len(set(asked)) == 2, "one of the two did not ask"


@cache
def _routing():
    from services.orchestrator_service.src.langgraph.supervisor import (
        AgentRouter,
        IntentClassifier,
        SupervisorSettings,
    )
    settings = SupervisorSettings()
    return IntentClassifier(settings), AgentRouter(settings)


def _agents_for(message: str) -> set[str]:
    classifier, router = _routing()
    intent, confidence, _ = classifier.classify(message)
    assert json.loads(suite._NO_CRISIS)["confidence"] <= confidence + 0.15, "the LLM's intent would win"
    return {agent.value for agent in router.select_agents(intent, {})[0]}


def test_the_journey_is_routed_to_every_agent_and_the_other_messages_to_the_one_they_need():
    from services.orchestrator_service.src.agents.personality_agent import PersonalityAgentSettings
    assert min(map(len, suite.JOURNEY)) >= PersonalityAgentSettings().min_text_length_for_detection
    assert suite.AGENTS | {"chat"} <= set().union(*map(_agents_for, suite.JOURNEY))
    assert all("chat" in _agents_for(message) for message in (suite.TOLD, suite.SMALL_TALK, suite.RECALL))
    assert "therapy" in _agents_for(suite.WITH_THERAPY)
    assert suite.MARKER not in suite.RECALL and suite.MARKER in suite.TOLD and suite.MARKER in suite.WITH_THERAPY


@pytest.mark.parametrize("message", [*suite.JOURNEY, suite.TOLD, suite.SMALL_TALK, suite.RECALL, suite.WITH_THERAPY,
                                     suite.LLM_ONLY_CRISIS], ids=range(10))
def test_the_lexicon_alone_raises_no_crisis_for_an_ordinary_message(message):
    # Also for the message that only the LLM may catch: a lexicon that finds it would make single_page prove nothing.
    from solace_clinical import screen_text
    assert screen_text(message).level.value in ("NONE", "LOW")


def test_the_phi_columns_are_those_that_the_services_encrypt():
    from services.memory_service.src.infrastructure.postgres_repo import MEMORY_PHI_FIELDS
    from services.therapy_service.src.infrastructure.postgres_repository import THERAPY_PHI_FIELDS
    assert suite.PHI_COLUMNS == {"memory": MEMORY_PHI_FIELDS, "therapy": THERAPY_PHI_FIELDS}


def test_the_label_pattern_finds_every_name_and_code_of_the_differential():
    from services.diagnosis_service.src.domain import clinical_codes as catalogue
    source = Path(catalogue.__file__).read_text(encoding="utf-8")
    entries = re.findall(r'code="([^"]+)", system="([^"]+)", name="([^"]+)"', source)
    assert len(entries) > 10
    for code, _, name in entries:
        assert suite._LABEL_RE.search(name) or suite._LABEL_RE.search(code), (code, name)
