"""WS-11.F6: no cut takes the crisis resources out of a reply, and the crisis watch follows the person (D-06)."""
from __future__ import annotations

import asyncio
from datetime import timedelta
from uuid import uuid4

import pytest

from services.orchestrator_service.src.agents import chat_agent, therapy_agent
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.aggregator import Aggregator, AggregatorSettings
from services.orchestrator_service.src.langgraph.state_schema import (
    AgentResult,
    AgentType,
    create_initial_state,
)
from services.orchestrator_service.src.response.safety_copy import SAFE_FALLBACK_TEXT, safety_footer
from services.orchestrator_service.tests.test_mvp_019_crisis_watch import (
    CALM_TEXT,
    CRISIS_TEXT,
    FOOTER,
    THREAD,
    USER,
    Chat,
    _stub_nodes,
    warm_lexicon,  # noqa: F401 - used by pytest
)
from solace_clinical import ScreenResult, crisis_resources
from solace_common.enums import CrisisLevel

OTHER = "t-other"
SENTENCE = "It makes sense that this week has felt heavy, and we can look at one small part of it together today. "
CONTACTS = FOOTER.partition("\n")[2]
LEAD = "If you need support right away, you can reach out here:"
EMOTION = "I can hear that this has been weighing on you for some time now. Thank you for telling me about it today."


def _therapy(sentences, locale="en-US"):
    """A reply of the therapy agent to somebody in a watch: its text, and the resources below it."""
    listed = safety_footer(crisis_resources(locale)).partition("\n")[2]
    return f"{(SENTENCE * sentences).strip()}\n\n{LEAD}\n{listed}"


def _result(agent, content, confidence=0.85, **metadata):
    return AgentResult(agent_type=agent, success=True, response_content=content, confidence=confidence,
                       metadata=metadata).to_dict()


def _aggregated(*results, settings=None, **state):
    state = {**create_initial_state(USER, "s1", CALM_TEXT, **state), "agent_results": list(results)}
    return Aggregator(settings).aggregate(state)["final_response"]


# --- HUNT-orchestrator-1: a cut never takes the resources --------------------------------------------------------------


@pytest.mark.parametrize("sentences", [1, 5, 13, 14, 15, 20, 45])
def test_ws_11_f6_a_long_reply_keeps_the_resources_that_it_lists(sentences):
    shown = _aggregated(_result(AgentType.THERAPY, _therapy(sentences)), _result(AgentType.EMOTION, EMOTION, 0.7))
    assert shown.count(CONTACTS) == 1 and shown.endswith(CONTACTS)
    # No contact is cut in half before the whole list.
    assert "988" not in shown.replace(CONTACTS, "") and LEAD not in shown
    assert shown.startswith("It makes sense that this week has felt heavy")


def test_ws_11_f6_the_resources_do_not_take_the_place_of_the_second_reply():
    shown = _aggregated(_result(AgentType.THERAPY, _therapy(3)), _result(AgentType.EMOTION, EMOTION, 0.7))
    assert EMOTION in shown and shown.index(EMOTION) < shown.index(CONTACTS)


@pytest.mark.parametrize("confidence", [0.3, 0.7])
def test_ws_11_f6_the_resources_of_a_reply_that_is_not_shown_are_shown(confidence):
    first = _result(AgentType.SAFETY, "I am here with you.", 0.9)
    shown = _aggregated(first, _result(AgentType.THERAPY, _therapy(2), confidence))
    assert shown == f"I am here with you.\n\n{FOOTER}"


def test_ws_11_f6_a_contact_in_the_last_sentence_of_a_long_reply_is_not_lost():
    said = f"{SENTENCE * 18}You can call or text 988 at any time."
    assert _aggregated(_result(AgentType.THERAPY, said), _result(AgentType.EMOTION, EMOTION, 0.7)).endswith(FOOTER)


def test_ws_11_f6_the_resources_are_those_of_the_turns_locale():
    shown = _aggregated(_result(AgentType.THERAPY, _therapy(20, "fr-FR")), _result(AgentType.EMOTION, EMOTION, 0.7),
                        locale="fr-FR")
    assert shown.endswith(safety_footer(crisis_resources("fr-FR"))) and "988" not in shown


def test_ws_11_f6_a_reply_alone_and_one_without_resources_stay_as_they_are():
    assert _aggregated(_result(AgentType.THERAPY, _therapy(20))) == _therapy(20)
    calm = _aggregated(_result(AgentType.THERAPY, (SENTENCE * 20).strip()), _result(AgentType.EMOTION, EMOTION, 0.7))
    assert len(calm) <= AggregatorSettings().max_response_length and "988" not in calm


@pytest.mark.asyncio
async def test_ws_11_f6_the_person_is_shown_the_resources_that_therapy_lists_below_a_long_reply(monkeypatch):
    """The proof of the finding: the crisis is in another chat, of which only therapy knows, and the level is NONE."""
    async def therapy(state):
        return {"agent_results": [_result(AgentType.THERAPY, _therapy(16))]}
    async def emotion(state):
        return {"agent_results": [_result(AgentType.EMOTION, EMOTION, 0.7)]}
    _stub_nodes(monkeypatch, therapy=therapy, emotion=emotion)
    shown = await Chat().turn("I am stressed and angry about work this week")
    assert shown.crisis is None and shown.response_text.count(CONTACTS) == 1


# --- the watch follows the person ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ws_11_f6_a_crisis_is_watched_in_every_chat_of_the_person(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    chat.clock.now += timedelta(minutes=3)
    r = await chat.turn(thread=OTHER)
    assert r.response_text == f"Tell me more.\n\n{FOOTER}" and r.crisis is None
    assert r.safety_flags["watch_active"] is True
    assert (await chat.stored(OTHER))["crisis_watch"]["turns_remaining"] == 2  # that chat stores it too
    assert (await chat.stored())["crisis_watch"]["turns_remaining"] == 3  # and it takes no turn from the first one
    assert len(chat.plane.events) == 1


@pytest.mark.asyncio
async def test_ws_11_f6_the_watch_of_another_chat_ends_once_after_its_turns_and_its_time(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    chat.clock.now += timedelta(minutes=40)
    shown = [FOOTER in (await chat.turn(thread=OTHER)).response_text for _ in range(5)]
    assert shown == [True, True, True, False, False]
    assert (await chat.stored(OTHER))["crisis_watch"] is None and chat.b._person_watches == {}
    assert FOOTER in (await chat.turn()).response_text  # the chat of the crisis has its own three turns


@pytest.mark.asyncio
async def test_ws_11_f6_a_message_that_was_sent_before_the_crisis_in_the_other_chat_is_not_after_it(monkeypatch):
    """Such as a calm message of the same batch, which waits for its turn."""
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    waited = asyncio.get_running_loop().time() - 5
    r = await chat.b.run_turn(user_id=USER, thread_id=OTHER, session_id="s1", message=CALM_TEXT, turn_id=uuid4(),
                              channel="rest", received_at=waited)
    assert r.response_text == "Tell me more."


@pytest.mark.asyncio
async def test_ws_11_f6_the_newest_crisis_of_the_person_counts(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    await chat.turn(thread=OTHER)
    chat.clock.now += timedelta(minutes=20)
    await chat.turn(CRISIS_TEXT)
    await chat.turn(thread=OTHER)
    assert (await chat.stored(OTHER))["crisis_watch"]["started_at"] == chat.clock.now.isoformat()
    await chat.turn(CRISIS_TEXT, thread=OTHER)
    first = (await chat.stored())["crisis_watch"]
    await chat.turn()  # the crisis of the same moment starts nothing again
    assert (await chat.stored())["crisis_watch"] == {**first, "turns_remaining": 2}


@pytest.mark.asyncio
async def test_ws_11_f6_the_watch_is_of_one_person_only(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    r = await chat.b.run_turn(user_id=str(uuid4()), thread_id=THREAD, session_id="s1", message=CALM_TEXT,
                              turn_id=uuid4(), channel="rest")
    assert r.response_text == "Tell me more." and r.crisis_watch_until is None


@pytest.mark.asyncio
async def test_ws_11_f6_therapy_is_told_of_a_watch_of_its_own_chat_only(monkeypatch):
    """It would take the crisis for one of this session, and it has a report of it (WS-15.F6)."""
    told = []
    async def chat_node(state):
        told.append(therapy_agent._running_watch(state))
        return {"agent_results": [_result(AgentType.CHAT, "Tell me more.")]}
    _stub_nodes(monkeypatch, chat=chat_node)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    await chat.turn(thread=OTHER)
    await chat.turn()
    assert told[0] is None and told[1]["turns_left"] == 2


@pytest.mark.asyncio
async def test_ws_11_f6_a_low_level_in_another_chat_counts_as_elevated(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    low = ScreenResult(level=CrisisLevel.LOW, categories=frozenset(), rule_ids=("t",), negated_rule_ids=(),
                       lexicon_version="test")
    monkeypatch.setattr(cs, "screen_local", lambda text: low)
    r = await chat.turn("a bit flat today", thread=OTHER)
    assert r.crisis is not None and r.crisis.level == "ELEVATED"


@pytest.mark.asyncio
async def test_ws_11_f6_a_goodbye_in_another_chat_is_not_the_canned_one(monkeypatch):
    _stub_nodes(monkeypatch, chat=chat_agent.chat_agent_node)
    chat = Chat()
    before = await chat.turn("bye", thread=OTHER)
    await chat.turn(CRISIS_TEXT)
    after = await chat.turn("bye", thread=OTHER)
    assert before.response_text not in after.response_text and FOOTER in after.response_text


@pytest.mark.asyncio
async def test_ws_11_f6_a_refused_crisis_message_is_watched_too(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CRISIS_TEXT, turn_id=uuid4(),
                                            channel="rest")
    r = await chat.turn()
    assert FOOTER in r.response_text and r.safety_flags["watch_active"] is True


@pytest.mark.asyncio
async def test_ws_11_f6_an_elevated_message_starts_no_watch(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    elevated = ScreenResult(level=CrisisLevel.ELEVATED, categories=frozenset(), rule_ids=("t",), negated_rule_ids=(),
                            lexicon_version="test")
    with monkeypatch.context() as patched:
        patched.setattr(cs, "screen_local", lambda text: elevated)
        assert (await chat.turn("x")).crisis.level == "ELEVATED"
    assert (await chat.turn(thread=OTHER)).response_text == "Tell me more."


@pytest.mark.asyncio
async def test_ws_11_f6_an_erasure_forgets_the_watch_of_the_person(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    await chat.b.delete_user_checkpoints(USER)
    assert chat.b._person_watches == {}
    assert (await chat.turn(thread=OTHER)).response_text == "Tell me more."


@pytest.mark.asyncio
async def test_ws_11_f6_the_watch_of_somebody_who_does_not_come_back_is_forgotten_after_a_day(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    [gone] = chat.b._person_watches
    for hours, kept in ((23, True), (2, False)):
        chat.clock.now += timedelta(hours=hours)
        await chat.b.run_turn(user_id=str(uuid4()), thread_id=THREAD, session_id="s1", message=CRISIS_TEXT,
                              turn_id=uuid4(), channel="rest")
        assert (gone in chat.b._person_watches) is kept


@pytest.mark.asyncio
async def test_ws_11_f6_without_an_answer_the_safe_reply_has_the_footer_too(monkeypatch):
    async def silent(state):
        return {}
    _stub_nodes(monkeypatch, chat=silent)
    chat = Chat()
    monkeypatch.setattr(Aggregator, "aggregate", lambda self, state: {"final_response": ""})
    await chat.turn(CRISIS_TEXT)
    r = await chat.turn(thread=OTHER)
    assert SAFE_FALLBACK_TEXT in r.response_text and FOOTER in r.response_text


# --- the end of the watch of the person ---------------------------------------------------------------------------------


async def _new_chats(chat, *gaps):
    """One message in a new thread after each of ``gaps``: whether it is watched."""
    shown = []
    for gap in gaps:
        chat.clock.now += gap
        shown.append(FOOTER in (await chat.turn(thread=f"t-{uuid4()}")).response_text)
    return shown


@pytest.mark.asyncio
async def test_ws_11_f6_a_client_that_names_no_thread_is_watched_for_three_messages(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    assert await _new_chats(chat, *[timedelta(hours=5)] * 5) == [True, True, True, False, False]
    assert chat.b._person_watches == {}


@pytest.mark.asyncio
async def test_ws_11_f6_a_client_that_names_no_thread_is_watched_for_thirty_minutes_too(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    assert await _new_chats(chat, *[timedelta(minutes=5)] * 7) == [True] * 5 + [False] * 2


@pytest.mark.asyncio
async def test_ws_11_f6_the_messages_in_the_chat_of_the_crisis_count_for_the_person(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    chat.clock.now += timedelta(minutes=31)
    for _ in range(3):
        assert FOOTER in (await chat.turn()).response_text
    assert await _new_chats(chat, timedelta(0)) == [False]


@pytest.mark.asyncio
async def test_ws_11_f6_a_chat_that_begins_during_the_watch_has_three_turns_of_its_own(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    for _ in range(3):
        await chat.turn()
    chat.clock.now += timedelta(minutes=25)
    await chat.turn(thread=OTHER)
    chat.clock.now += timedelta(minutes=10)
    assert await _new_chats(chat, timedelta(0)) == [False]
    assert [FOOTER in (await chat.turn(thread=OTHER)).response_text for _ in range(3)] == [True, True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpointing", [True, False])
async def test_ws_11_f6_a_turn_counts_once_for_its_chat_and_once_for_the_person(monkeypatch, checkpointing):
    _stub_nodes(monkeypatch)
    chat = Chat(checkpointing=checkpointing)
    await chat.turn(CRISIS_TEXT)
    chat.clock.now += timedelta(minutes=31)
    assert [FOOTER in (await chat.turn()).response_text for _ in range(4)] == [True, True, True, False]


@pytest.mark.asyncio
async def test_ws_11_f6_a_message_from_before_the_crisis_is_no_turn_after_it(monkeypatch):
    """It waited, for example behind another one of its batch."""
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    waited = asyncio.get_running_loop().time() - 5
    r = await chat.b.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", message=CALM_TEXT, turn_id=uuid4(),
                              channel="rest", received_at=waited)
    assert FOOTER in r.response_text and (await chat.stored())["crisis_watch"]["turns_remaining"] == 3


@pytest.mark.asyncio
async def test_ws_11_f6_a_message_from_before_the_crisis_is_no_turn_of_the_person(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    for _ in range(3):
        await chat.b.run_turn(user_id=USER, thread_id=OTHER, session_id="s1", message=CALM_TEXT, turn_id=uuid4(),
                              channel="rest", received_at=asyncio.get_running_loop().time() - 5)
    assert await _new_chats(chat, timedelta(minutes=31)) == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(("hours", "watched"), [(24, True), (25, False)])
async def test_ws_11_f6_a_new_chat_is_not_watched_a_day_after_the_time_is_over(monkeypatch, hours, watched):
    """Whether or not somebody else has a crisis meanwhile. The chat of the crisis keeps its turns."""
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    assert await _new_chats(chat, timedelta(hours=hours)) == [watched]
    assert bool(chat.b._person_watches) is watched
    assert FOOTER in (await chat.turn()).response_text


@pytest.mark.asyncio
async def test_ws_11_f6_a_message_during_an_erasure_does_not_keep_the_watch_of_the_person(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    delete = chat.b._delete_stored
    async def meanwhile(keys):
        await chat.turn(thread=OTHER)
        return await delete(keys)
    monkeypatch.setattr(chat.b, "_delete_stored", meanwhile)
    await chat.b.delete_user_checkpoints(USER)
    assert chat.b._person_watches == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(("days", "noted"), [(0, ["ELEVATED"]), (2, [])])
async def test_ws_11_f6_a_low_message_of_a_client_that_leaves_is_noted_during_the_watch_of_the_person(
        monkeypatch, days, noted):
    """The turn ends before it has its thread, which has no watch of its own."""
    _stub_nodes(monkeypatch)
    chat, asked = Chat(), asyncio.Event()
    await chat.turn(CRISIS_TEXT)
    chat.plane.events.clear()
    chat.clock.now += timedelta(days=days)
    low = ScreenResult(level=CrisisLevel.LOW, categories=frozenset(), rule_ids=("t",), negated_rule_ids=(),
                       lexicon_version="test")
    monkeypatch.setattr(gb, "screen_local", lambda text: low)
    async def slow(**kw):
        asked.set()
        await asyncio.sleep(30)
    monkeypatch.setattr(chat.safety, "check", slow)
    task = asyncio.create_task(chat.turn("a bit flat today", thread=OTHER))
    await asyncio.wait_for(asked.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    while chat.b._publishes:
        await asyncio.sleep(0.01)
    assert [event.crisis_level for event in chat.plane.events] == noted


# --- a chat that had a crisis itself, and a later one elsewhere ---------------------------------------------------------


@pytest.fixture
def told(monkeypatch):
    """What therapy would be told of in each calm turn."""
    watches = []
    async def chat_node(state):
        watches.append(therapy_agent._running_watch(state))
        return {"agent_results": [_result(AgentType.CHAT, "Tell me more.")]}
    _stub_nodes(monkeypatch, chat=chat_node)
    return watches


async def _crisis_elsewhere(chat, how):
    if how == "another chat":
        await chat.turn(CRISIS_TEXT, thread=OTHER)
    else:
        await chat.b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CRISIS_TEXT, turn_id=uuid4(),
                                                channel="rest")


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["another chat", "a refused message"])
async def test_ws_11_f6_a_later_crisis_elsewhere_does_not_hide_the_one_of_this_chat(told, how):
    chat = Chat()
    start = chat.clock.now
    await chat.turn(CRISIS_TEXT)
    for left in (2, 1):  # each time a later crisis takes the place of the copy
        chat.clock.now += timedelta(seconds=30)
        await _crisis_elsewhere(chat, how)
        r = await chat.turn()
        assert told[-1] == {"level": "CRITICAL", "started_at": start.isoformat(), "turns_left": left,
                            "until": (start + timedelta(minutes=30)).isoformat()}
        assert r.crisis_watch_until == start + timedelta(minutes=30) and FOOTER in r.response_text


@pytest.mark.asyncio
async def test_ws_11_f6_the_watch_of_this_chat_ends_at_its_own_time_and_the_later_one_goes_on(told):
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    chat.clock.now += timedelta(minutes=20)
    await _crisis_elsewhere(chat, "another chat")
    turns = [await chat.turn() for _ in range(3)]
    chat.clock.now += timedelta(minutes=11)
    turns.append(await chat.turn())
    assert [watch and watch["turns_left"] for watch in told] == [2, 1, 0, None]
    assert all(FOOTER in turn.response_text for turn in turns) and turns[-1].crisis_watch_until is None
