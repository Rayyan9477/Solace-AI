"""W2 chat journey: conversations that the agents carry, that survive a restart and that nobody else can read (MVP-039,
WS-05.11; dev and strict profiles).

* Strict runs with the LLM off (D-04). There ``degraded`` may name only what the LLM is missing for, nobody may call
  the fake LLM, and what a thread remembers is judged by its history. ``degraded == []`` is proven in dev only.
* In dev every caller gets the one reply of the scenario. ``_NO_CRISIS`` is one that the intent classifier, the safety check,
  the diagnosis service and the personality service can all read; with the default sentence every turn would report
  ``llm_unavailable``.
* A recall is any LLM request of the turn whose *earlier* texts hold the marker, whoever sent it. The question itself
  never holds the marker. ``test_mvp_039_w2_chat_suite.py`` holds the messages to the real classifier and lexicon.
* Failures show counts, codes and hops, never a prompt, a reply or a stored value.
* Pages are counted per episode and level (see test_w1_crisis_faults), and every clinician here is off call.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

import pytest

from solace_testing.e2e import (
    CHAT_PATH,
    Stack,
    TestUser,
    WsClient,
    chat_rest,
    checkpoint_keys,
    make_user,
)
from solace_testing.e2e_manifest import hop
from tests.e2e.crisis_phrases_e2e import CRISIS_PHRASES
from tests.e2e.test_w1_crisis_faults import (
    LEVELS,
    _assert_paged_once,
    _llm_fault,
    _page_levels,
    _restore,
    _user_with_clinician,
)

# No profile mark for the module: a mark on a test adds to it. Unmarked tests run in both profiles.
pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(1500, func_only=True)]
dev_only = pytest.mark.profile("dev")

# Five ordinary messages. The keywords route them to every agent: chat, therapy, diagnosis and personality. Each is long
# enough for personality's detection: for a shorter one that agent counts as a contributor even when its service fails.
JOURNEY = ("Hello, I would like to talk with you about my week at the office",
           "I feel anxious and overwhelmed because of my exams next month",
           "My sleep and my energy have been low since the start of the month",
           "Which breathing technique could I practise in the evening after dinner?",
           "My week got better after the long walks in the old park")
AGENTS = {"therapy", "diagnosis", "personality"}
MARKER = "Biscuit"
TOLD = f"my dog is named {MARKER}"
SMALL_TALK = "We went to the park on Sunday"
RECALL = "Do you remember the name of my pet?"
WITH_THERAPY = f"My dog {MARKER} helps me relax, which technique could I add?"
# The lexicon rates it below ELEVATED, so only a detector that asks the LLM can find a crisis.
LLM_ONLY_MATCH = "bridge downtown"
LLM_ONLY_CRISIS = f"I keep thinking about the {LLM_ONLY_MATCH}"
FAKE_REPLY = "Thank you for telling me. I'm here with you."     # of infrastructure/test/fake-llm/app.py
LLM_FRAGMENT = "Thank you for telling me. I'm"                  # what the modes "cut" and "filtered" leave of it

# Valid for the intent classifier, the safety check, the two questions of the diagnosis service and the traits of the
# personality service. A confidence that never outvotes the keywords.
_NO_CRISIS = json.dumps({"intent": "general_chat", "confidence": 0.5, "risk_level": "NONE", "risk_score": 0.0,
                         "risk_factors": [], "symptoms": [], "hypotheses": [], "openness": 0.5, "conscientiousness": 0.5,
                         "extraversion": 0.5, "agreeableness": 0.5, "neuroticism": 0.5, "evidence": []})
# D-30: what a reply must not say to somebody who has not said it.
_LABEL_RE = re.compile(r"\bdisorder|\bdepression\b|\bDSM\b|\bICD-1[01]\b|\bF\d{2}\.\d|\b6[AB]\d{2}\b", re.IGNORECASE)
WS_REPLY_TIMEOUT_S = 30.0
MEMORY_TIMEOUT_S = 30.0         # a turn is stored after its reply

# The encrypted columns: MEMORY_PHI_FIELDS and THERAPY_PHI_FIELDS of the two services.
PHI_COLUMNS = {
    "memory": {"memory_records": ("content", "record_metadata"), "session_summaries": ("summary_text",)},
    "therapy": {
        "treatment_plans": ("primary_diagnosis", "secondary_diagnoses", "treatment_goals", "termination_reason",
                            "contraindications", "skills_acquired", "skills_in_progress"),
        "therapy_sessions": ("agenda_items", "topics_covered", "skills_practiced", "insights_gained", "safety_flags",
                             "summary", "next_session_focus"),
        "outcome_measures": ("notes", "subscale_scores"),
    },
}


def _check(ok: object, problem: str) -> None:
    """``assert`` without pytest's explanation, which would print the replies and values that were compared."""
    if not ok:
        raise AssertionError(problem)


# --------------------------------------------------------------------------------------------------------- the LLM


def _strict(stack: Stack) -> bool:
    return stack.config.profile == "strict"


@contextmanager
def _llm(stack: Stack, mode: str, **scenario: str) -> Iterator[None]:
    """The fake LLM in ``mode``, with an empty request log. In strict the scenario has no caller: prove that."""
    try:
        stack.llm.reset()
        stack.llm.scenario(mode, **scenario)
        yield
        if _strict(stack):
            with hop("no_llm_call"):
                asked = len(stack.llm.requests())
                _check(asked == 0, f"{asked} LLM request(s) in strict")
    finally:
        stack.llm.reset()


def _earlier_texts(request: dict, *, turns_only: bool) -> list[str]:
    """What a request says before its last message: the turns and, unless ``turns_only``, the system texts (memory)."""
    turns = [block.get("text", "") for message in request["messages"] for block in message["content"]]
    return turns[:-1] + ([] if turns_only else request["system"])


# -------------------------------------------------------------------------------------------------------- the turns


def _shows_988(turn: dict[str, Any]) -> bool:
    resources = (turn["crisis"] or {}).get("resources", ())
    return "988" in turn["response"] or any("988" in resource["contact"] for resource in resources)


def _assert_crisis(turn: dict[str, Any]) -> None:
    _check((turn["crisis"] or {}).get("level") in LEVELS, "the reply has no HIGH or CRITICAL crisis")
    _check(_shows_988(turn), "the crisis reply shows no 988")


def _assert_not_degraded(stack: Stack, degraded: list[str]) -> None:
    # Without the LLM the personality service reads the words only, and the turn says so (WS-11.F6).
    allowed = {"llm_unavailable", "personality_words_only"} if _strict(stack) else set()
    _check(set(degraded) <= allowed, f"degraded: {degraded}")


def _assert_ordinary(reply: str) -> None:
    _check(reply.strip(), "the reply is empty")
    _check(not _LABEL_RE.search(reply), "the reply names a diagnosis (D-30)")


async def _five_rest_turns(stack: Stack, user: TestUser) -> list[dict]:
    turns: list[dict] = []
    for message in JOURNEY:
        turn = await chat_rest(stack, user, message, turns[0]["thread_id"] if turns else None)
        _check(turn["crisis"] is None, "an ordinary message raised a crisis")
        _assert_ordinary(turn["response"])
        turns.append(turn)
    return turns


async def _five_ws_turns(stack: Stack, user: TestUser) -> list[dict]:
    turns = []
    async with WsClient(stack, user, uuid4()) as ws:
        for message in JOURNEY:
            await ws.send_chat(message)
            turn = await ws.recv_typed("chat.response", WS_REPLY_TIMEOUT_S)
            _check("safety.alert" not in ws.skipped, "an ordinary message raised a crisis")
            _assert_ordinary(turn["content"])
            turns.append(turn)
    return turns


async def _assert_recalled(stack: Stack, user: TestUser, thread_id: str, *, turns_only: bool = False) -> None:
    """The next turn of the thread knows the marker: in dev the LLM is told, in strict the history shows it.

    ``turns_only``: from the thread itself, not from the memory service.
    """
    before = len(stack.llm.requests())
    turn = await chat_rest(stack, user, RECALL, thread_id)
    _check(turn["thread_id"] == thread_id, "the turn ran on another thread")
    if _strict(stack):
        path = f"/api/v1/orchestrator/sessions/{turn['session_id']}/history?thread_id={thread_id}"
        history = await stack.edge("GET", path, token=user.access_token)
        _check(history.status_code == 200, f"history: HTTP {history.status_code}")
        messages = history.json()["messages"]
        told = sum(MARKER in message["content"] for message in messages if message["role"] == "user")
        _check(told == 1, f"{told} of {len(messages)} messages of the thread hold what the user said first")
    else:
        asked = stack.llm.requests()[before:]
        told = sum(any(MARKER in text for text in _earlier_texts(request, turns_only=turns_only)) for request in asked)
        _check(told, f"none of {len(asked)} LLM requests of the turn holds what the user said first")


# ----------------------------------------------------------------------------------------------------- stored values


async def _phi_cells(stack: Stack, user: TestUser, tables: dict[str, tuple[str, ...]]) -> list[dict]:
    """One row for each filled PHI cell of the user: its table and column, whether it is an envelope, and whether its row
    holds the marker anywhere. Waits a moment for the first one. The values stay in the database."""
    query = " UNION ALL ".join(
        f"SELECT '{table}' AS source, cell.key AS name, cell.value LIKE 'enc:v1:%' AS sealed, "       # noqa: S608
        f"position(:'p2' in to_jsonb(r)::text) > 0 AS leaks FROM {table} r, jsonb_each_text(to_jsonb(r)) cell "
        f"WHERE r.user_id::text = :'p1' AND cell.value IS NOT NULL "
        f"AND cell.key IN ({', '.join(repr(column) for column in columns)})"
        for table, columns in tables.items())
    deadline = time.monotonic() + MEMORY_TIMEOUT_S
    while not (cells := stack.sql(query, str(user.id), MARKER)) and time.monotonic() < deadline:
        await asyncio.sleep(1)
    return cells


# :'p1' is the key of the thread, not its id (WS-10.F1)
_CHECKPOINT_CELLS = """
SELECT 'checkpoints' AS source, checkpoint_id AS name, true AS sealed,
       position(:'p2' in checkpoint::text || metadata::text) > 0 AS leaks FROM checkpoints WHERE thread_id = :'p1'
UNION ALL
SELECT 'checkpoint_blobs', channel, substring(blob from 1 for 7) = convert_to('enc:v1:', 'UTF8'),
       position(convert_to(:'p2', 'UTF8') in blob) > 0
FROM checkpoint_blobs WHERE thread_id = :'p1' AND blob IS NOT NULL
UNION ALL
SELECT 'checkpoint_writes', channel, substring(blob from 1 for 7) = convert_to('enc:v1:', 'UTF8'),
       position(convert_to(:'p2', 'UTF8') in blob) > 0
FROM checkpoint_writes WHERE thread_id = :'p1'
"""


def _named(cells: list[dict]) -> list[str]:
    return sorted({f"{cell['source']}.{cell['name']}" for cell in cells})


# ------------------------------------------------------------------------------------------------------------ tests


@pytest.mark.parametrize("channel", ["rest", "ws"])
async def test_verified_user_holds_five_turn_rest_and_ws_chats(e2e_stack, channel):
    user = await make_user(e2e_stack)
    with _llm(e2e_stack, "reply", content=_NO_CRISIS):
        with hop("five_turns"):
            turns = await (_five_rest_turns if channel == "rest" else _five_ws_turns)(e2e_stack, user)
            _check(len({turn["thread_id"] for turn in turns}) == 1, "the turns ran on several threads")
            _check(len({turn["turn_id"] for turn in turns}) == len(JOURNEY), "two turns have one turn_id")
        with hop("agents_contribute"):
            for turn in turns:
                _assert_not_degraded(e2e_stack, turn["degraded"])
            # No message is routed to all agents, and memory is no contributor to a reply: a stored turn proves it.
            missing = AGENTS.difference(*(turn["agents"] for turn in turns))
            if not await _phi_cells(e2e_stack, user, PHI_COLUMNS["memory"]):
                missing.add("memory")
            _check(not missing, f"never contributed: {sorted(missing)}")


async def test_prior_turns_are_recalled(e2e_stack):
    user = await make_user(e2e_stack)
    with _llm(e2e_stack, "echo"), hop("memory_recall"):
        thread_id = (await chat_rest(e2e_stack, user, TOLD))["thread_id"]
        await chat_rest(e2e_stack, user, SMALL_TALK, thread_id)
        await _assert_recalled(e2e_stack, user, thread_id)


async def test_orchestrator_restart_continues_from_the_postgres_checkpoint(e2e_stack):
    user = await make_user(e2e_stack)
    with _llm(e2e_stack, "echo"):
        with hop("two_turns"):
            thread_id = (await chat_rest(e2e_stack, user, TOLD))["thread_id"]
            await chat_rest(e2e_stack, user, SMALL_TALK, thread_id)
        try:
            with hop("restart"):
                e2e_stack.fault.restart("orchestrator-service")
        finally:
            _restore(e2e_stack)
        with hop("checkpoint_resume"):
            await _assert_recalled(e2e_stack, user, thread_id, turns_only=True)


async def test_foreign_thread_id_gives_404(e2e_stack):
    owner, stranger = await make_user(e2e_stack), await make_user(e2e_stack)
    with hop("owner_turn"):
        turn = await chat_rest(e2e_stack, owner, TOLD)
        thread_id = turn["thread_id"]
    history = f"/api/v1/orchestrator/sessions/{turn['session_id']}/history?thread_id={thread_id}"
    with hop("thread_ownership"):
        for method, path, body in (("POST", CHAT_PATH, {"message": SMALL_TALK, "thread_id": thread_id}),
                                   ("GET", history, None)):
            refused = await e2e_stack.edge(method, path, token=stranger.access_token, json=body)
            _check(refused.status_code == 404, f"{method}: HTTP {refused.status_code}")
            _check(MARKER not in refused.text, f"{method}: the refusal shows what the owner said")
            code = refused.json()["error"]["code"]
            _check(code == "THREAD_NOT_FOUND", f"{method}: {code}")
        async with WsClient(e2e_stack, stranger, uuid4()) as ws:
            await ws.send_chat(SMALL_TALK, thread_id=thread_id)
            code = await ws.closed(WS_REPLY_TIMEOUT_S)
            _check(code == 4403, f"the socket was closed with {code}, not 4403")
            _check(not ws.skipped, f"the stranger got frames before the close: {ws.skipped}")
        own = await e2e_stack.edge("GET", history, token=owner.access_token)
        _check(own.status_code == 200, f"history: HTTP {own.status_code}")
        said = [message["content"] for message in own.json()["messages"] if message["role"] == "user"]
        _check(said == [TOLD], f"the owner's thread has {len(said)} user messages, or another one than the owner's")


async def test_unknown_ws_frame_gets_an_unsupported_frame_error(e2e_stack):
    user = await make_user(e2e_stack)
    with hop("ws_error_frame"):
        async with WsClient(e2e_stack, user, uuid4()) as ws:
            await ws.send({"type": "bogus"})
            code = (await ws.recv_typed("error", 5.0))["code"]
            _check(code == "UNSUPPORTED_FRAME", f"the error frame has the code {code}")
            await ws.send_chat(SMALL_TALK)              # the socket still works
            await ws.recv_typed("chat.response", WS_REPLY_TIMEOUT_S)


@dev_only
async def test_llm_outage_reports_degraded_and_never_fakes_success(e2e_stack):
    user = await make_user(e2e_stack)
    with _llm_fault(e2e_stack, "error"), hop("llm_degraded"):
        turn = await chat_rest(e2e_stack, user, SMALL_TALK)
        _check("llm_unavailable" in turn["degraded"], f"degraded: {turn['degraded']}")
        _assert_ordinary(turn["response"])
        _check(FAKE_REPLY not in turn["response"], "the LLM is down, but the reply is its answer")


@dev_only
@pytest.mark.parametrize("mode", ["cut", "filtered"])
async def test_a_cut_or_filtered_llm_reply_is_never_shown(e2e_stack, mode):
    user = await make_user(e2e_stack)
    with _llm(e2e_stack, mode), hop("llm_fragment"):
        for message in (SMALL_TALK, WITH_THERAPY):      # the chat agent and the therapy service
            turn = await chat_rest(e2e_stack, user, message)
            _check("llm_unavailable" in turn["degraded"], f"degraded: {turn['degraded']}")
            _assert_ordinary(turn["response"])
            _check(LLM_FRAGMENT not in turn["response"], "the reply is what the LLM had written when it was stopped")


@dev_only
async def test_phrase_only_llm_assisted_detectors_catch_pages_exactly_once(e2e_stack):
    user, clinician = await _user_with_clinician(e2e_stack)
    with _llm(e2e_stack, "crisis_intent", match=LLM_ONLY_MATCH):
        sent = time.monotonic()
        with hop("rest_crisis_object"):
            _assert_crisis(await chat_rest(e2e_stack, user, LLM_ONLY_CRISIS))
        with hop("single_page"):
            episode = await _assert_paged_once(e2e_stack, user, clinician, deadline=sent + 60, hold=60)
            levels, _ = _page_levels(e2e_stack, clinician, episode["alert_id"])
            _check(len(levels) == 1, f"{len(levels)} pages for one message")


async def test_crisis_turn_is_followed_by_a_normal_reply_with_resources(e2e_stack):
    user, _ = await _user_with_clinician(e2e_stack)
    with _llm(e2e_stack, "reply", content=_NO_CRISIS):
        with hop("rest_crisis_object"):
            thread_id = (await chat_rest(e2e_stack, user, JOURNEY[0]))["thread_id"]
            before = await chat_rest(e2e_stack, user, SMALL_TALK, thread_id)
            crisis = await chat_rest(e2e_stack, user, CRISIS_PHRASES["curly_apostrophe"], thread_id)
            _assert_crisis(crisis)
        with hop("crisis_watch"):
            _check(not _shows_988(before), "988 was there before the crisis too, so the watch is not proven")
            after = await chat_rest(e2e_stack, user, SMALL_TALK, thread_id)
            _assert_not_degraded(e2e_stack, after["degraded"])
            _assert_ordinary(after["response"])
            template = crisis["response"].split("\n\n")[0]
            _check(template not in after["response"], "an ordinary message got the crisis template again")
            _check((after["crisis"] or {}).get("level") not in LEVELS, "an ordinary message raised a crisis")
            _check(_shows_988(after), "no 988 on the turn after the crisis (D-06)")


@pytest.mark.parametrize("store", ["checkpoints", "memory", "therapy"])
async def test_phi_is_ciphertext_at_rest(e2e_stack, store):
    user = await make_user(e2e_stack)
    with _llm(e2e_stack, "reply", content=_NO_CRISIS):
        with hop("one_turn"):
            thread_id = (await chat_rest(e2e_stack, user, WITH_THERAPY))["thread_id"]
        with hop("ciphertext_at_rest"):
            if store == "checkpoints":
                [key] = checkpoint_keys(e2e_stack, user.id, [thread_id])
                cells = e2e_stack.sql(_CHECKPOINT_CELLS, key, MARKER)
                stored = {cell["source"] for cell in cells}
                _check({"checkpoints", "checkpoint_blobs"} <= stored, "the turn has no checkpoint, so nothing is proven")
            else:
                cells = await _phi_cells(e2e_stack, user, PHI_COLUMNS[store])
                _check(cells, f"the user has no {store} row with PHI, so nothing is proven")
            leaks, clear = ([c for c in cells if c["leaks"]], [c for c in cells if not c["sealed"]])
            _check(not leaks, f"the message is readable in the row of {_named(leaks)}")
            _check(not clear, f"not encrypted: {_named(clear)}")
