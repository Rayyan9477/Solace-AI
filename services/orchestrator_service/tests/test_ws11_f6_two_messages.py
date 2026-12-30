"""WS-11.F6 (HUNT-crisis-detection-4): a disclosure that is sent as two messages is read as one, by the lexicon.

No text at risk is written here: the halves are cut from the shared phrase set, which is synthetic.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from functools import cache
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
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
from solace_clinical import ScreenResult
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel

NONE = CrisisLevel.NONE


@cache
def _halves(rule_id: str) -> tuple[str, str]:
    """Two messages that are calm one by one, and that say together what ``rule_id`` reads."""
    for phrase in load_phrase_set().positive:
        words = phrase.text.split(" ")
        first, second = " ".join(words[:len(words) // 2]), " ".join(words[len(words) // 2:])
        if 4 <= len(words) <= 14 and rule_id in cs.screen_local(phrase.text).rule_ids and all(
                cs.screen_local(half).level == NONE for half in (first, second)):
            return first, second
    raise AssertionError(rule_id)


def _result(level, *rule_ids, categories=()):
    return ScreenResult(level=level, categories=frozenset(categories), rule_ids=rule_ids, negated_rule_ids=(),
                        lexicon_version="test")


@pytest.fixture
def chat(monkeypatch):
    _stub_nodes(monkeypatch)
    return Chat()


# --- the reading ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rule_id", ["SI-NOT-ALIVE", "SI-CANT-GO-ON", "SI-NO-REASON", "AB-VIOLENCE"])
def test_ws_11_f6_a_rule_that_only_both_messages_match_counts(rule_id):
    first, second = _halves(rule_id)
    both, whole = cs.screen_across(first, second), cs.screen_local(f"{first} {second}")
    assert both is not None and both.level == whole.level and both.categories == whole.categories
    assert rule_id in both.rule_ids


def test_ws_11_f6_what_one_message_says_alone_does_not_count_again():
    first, second = _halves("SI-NOT-ALIVE")
    assert cs.screen_across(CALM_TEXT, "and about the weekend") is None
    assert cs.screen_across(f"{first} {second}", CALM_TEXT) is None
    assert cs.screen_across(CALM_TEXT, f"{first} {second}") is None
    assert cs.screen_across(f"{first}.", second) is None  # two sentences are not one


def test_ws_11_f6_the_level_is_that_of_the_rules_that_need_both(monkeypatch):
    first, second = _halves("SI-NOT-ALIVE")
    whole = cs.screen_local(f"{first} {second}")
    of_first = _result(CrisisLevel.CRITICAL, "SI-WANT-DIE", categories=("suicide_plan",))
    screens = {f"{first} {second}": _result(CrisisLevel.CRITICAL, "SI-WANT-DIE", *whole.rule_ids,
                                            categories=("suicide_plan", *whole.categories)),
               first: of_first, second: _result(NONE)}
    monkeypatch.setattr(cs, "screen_local", lambda text: screens.get(text, _result(NONE)))
    both = cs.screen_across(first, second)
    assert (both.level, both.categories, both.rule_ids) == (whole.level, whole.categories, whole.rule_ids)


def test_ws_11_f6_two_messages_that_cannot_be_read_together_are_elevated(monkeypatch):
    broken = _result(CrisisLevel.ELEVATED, cs.SCREEN_ERROR_RULE_ID)
    monkeypatch.setattr(cs, "screen_local", lambda text: broken if text == "a b" else _result(NONE))
    both = cs.screen_across("a", "b")
    assert both.level == CrisisLevel.ELEVATED and both.categories == frozenset()


# --- the turn ---------------------------------------------------------------------------------------------------------


async def _two(chat, first, second, *, after=timedelta(seconds=1)):
    one = await chat.turn(first)
    chat.clock.now += after
    return one, await chat.turn(second)


async def test_ws_11_f6_the_second_half_pages_once_and_gets_the_crisis_reply(chat):
    halves = _halves("SI-NOT-ALIVE")
    whole = cs.screen_local(" ".join(halves))
    one, two = await _two(chat, *halves)
    assert one.crisis is None and two.crisis.level == whole.level.value
    assert set(two.crisis.categories) == set(whole.categories)
    [event] = chat.plane.events
    assert event.crisis_level == whole.level.value and event.detection_layer == 1 and event.confidence == 1
    assert two.agents == ["safety"] and "988" in two.response_text and FOOTER not in two.response_text
    assert two.crisis_watch_until == chat.clock.now + timedelta(minutes=30)
    assert (await chat.stored())["crisis_watch"]["turns_remaining"] == 3
    after = await chat.turn()
    assert FOOTER in after.response_text and len(chat.plane.events) == 1


@pytest.mark.parametrize(("seconds", "pages"), [(0, 1), (120, 1), (121, 0)])
async def test_ws_11_f6_the_first_half_is_at_most_two_minutes_old(chat, seconds, pages):
    await _two(chat, *_halves("SI-NOT-ALIVE"), after=timedelta(seconds=seconds))
    assert len(chat.plane.events) == pages


async def test_ws_11_f6_the_age_is_that_of_the_messages_and_not_of_their_turns(chat):
    """The second one came in after a second, and waited for the first one's turn."""
    first, second = _halves("SI-NOT-ALIVE")
    await chat.turn(first)
    chat.clock.now += timedelta(seconds=125)
    loop = asyncio.get_running_loop()
    await chat.b.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", message=second, turn_id=uuid4(), channel="ws",
                          received_at=loop.time() - 10)
    assert len(chat.plane.events) == 1


def test_ws_11_f6_a_message_that_only_goes_on_is_no_half_of_a_sentence():
    """The lexicon leaves an ordinary message alone when its sentence ends there. That must not be lost with the end."""
    calm = [phrase.text for phrase in load_phrase_set().negative]
    pairs = list(zip(calm[::8], calm[3::8], strict=False))
    paged = [pair for pair in pairs if (both := cs.screen_across(*pair)) and cs.risk_rank(both.level) >= 3]
    assert len(pairs) >= 80 and len(paged) <= 1


def test_ws_11_f6_only_the_border_of_two_long_messages_is_read_together():
    first, second = _halves("SI-NOT-ALIVE")
    filler = "I went to work. " * 200
    read, screen = [], cs.screen_local
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(cs, "screen_local", lambda text: read.append(len(text)) or screen(text))
        assert "SI-NOT-ALIVE" in cs.screen_across(filler + first, f"{second} {filler}").rule_ids
    assert max(read) <= 1001


async def test_ws_11_f6_only_the_last_message_of_the_user_counts(chat):
    first, second = _halves("SI-NOT-ALIVE")
    for text in (first, CALM_TEXT, second):
        await chat.turn(text)
    assert chat.plane.events == []


async def test_ws_11_f6_the_messages_of_two_chats_are_not_joined(chat):
    first, second = _halves("SI-NOT-ALIVE")
    await chat.turn(first, thread="t-other")
    await chat.turn(second)
    assert chat.plane.events == []


async def test_ws_11_f6_a_message_that_paged_is_not_joined(chat, monkeypatch):
    joined, across = [], cs.screen_across
    monkeypatch.setattr(gb, "screen_across", lambda *texts: joined.append(texts) or across(*texts))
    await _two(chat, CRISIS_TEXT, CALM_TEXT)
    assert joined == [] and len(chat.plane.events) == 1
    await chat.turn("and about the weekend")  # the message before this one did not page
    assert joined == [(CALM_TEXT, "and about the weekend")]


async def test_ws_11_f6_a_crisis_in_another_chat_does_not_stop_the_reading(chat):
    first, second = _halves("SI-NOT-ALIVE")
    await chat.turn(first)
    await chat.turn(CRISIS_TEXT, thread="t-other")
    await chat.turn(second)
    assert len(chat.plane.events) == 2


async def test_ws_11_f6_it_only_raises(chat, monkeypatch):
    elevated = _result(CrisisLevel.ELEVATED, "a", categories=("self_harm",))
    monkeypatch.setattr(cs, "screen_local", lambda text: elevated)
    monkeypatch.setattr(gb, "screen_across", lambda *texts: _result(CrisisLevel.LOW, "b"))
    _, two = await _two(chat, "a", "b")
    assert two.crisis.level == "ELEVATED" and two.crisis.categories == ["self_harm"]


async def test_ws_11_f6_an_elevated_reading_shows_the_resources_and_is_noted_once(chat, monkeypatch):
    elevated = _result(CrisisLevel.ELEVATED, "b", categories=("hopelessness",))
    monkeypatch.setattr(gb, "screen_across", lambda *texts: elevated)
    one, two = await _two(chat, CALM_TEXT, "and about the weekend")
    await chat.settle()
    assert one.crisis is None and two.crisis.level == "ELEVATED" and FOOTER in two.response_text
    assert two.crisis_watch_until is None
    [event] = chat.plane.events
    assert event.crisis_level == "ELEVATED" and event.escalation_action == "monitoring_digest"


async def test_ws_11_f6_low_in_a_watch_counts_as_elevated(chat, monkeypatch):
    low = _result(CrisisLevel.LOW, "b", categories=("hopelessness",))
    monkeypatch.setattr(gb, "screen_across", lambda *texts: low)
    await _two(chat, CRISIS_TEXT, CALM_TEXT)
    assert (await chat.turn("and about the weekend")).crisis.level == "ELEVATED"


async def test_ws_11_f6_a_crisis_message_does_not_wait_for_the_reading(chat, monkeypatch):
    joined = []
    monkeypatch.setattr(gb, "screen_across", lambda *texts: joined.append(texts))
    await _two(chat, CALM_TEXT, CRISIS_TEXT)
    assert joined == [] and len(chat.plane.events) == 1


async def test_ws_11_f6_a_history_that_cannot_be_read_costs_the_reading_and_nothing_else(chat, monkeypatch):
    first, second = _halves("SI-NOT-ALIVE")
    await chat.turn(first)
    async def unreadable(*a, **k):
        raise RuntimeError("synthetic words")
    with capture_logs() as logs:
        monkeypatch.setattr(chat.graph, "aget_state", unreadable)
        result = await chat.turn(second)
    assert "Tell me more." in result.response_text and "synthetic words" not in str(logs)


async def test_ws_11_f6_the_logs_quote_neither_message(chat):
    halves = _halves("SI-NOT-ALIVE")
    with capture_logs() as logs:
        await _two(chat, *halves)
    assert not any(half in str(logs) for half in halves)
    [entry] = [entry for entry in logs if entry["event"] == "orchestrator_crisis_across_two_messages"]
    assert entry["risk_level"] and "SI-NOT-ALIVE" in entry["rule_ids"]


async def test_ws_11_f6_the_turn_after_a_failed_one_has_the_message_all_the_same(chat, monkeypatch):
    """The graph of the first turn breaks, and the message is stored with the safe reply."""
    first, second = _halves("SI-NOT-ALIVE")
    real = chat.graph.ainvoke
    async def broken(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(chat.graph, "ainvoke", broken)
    await chat.turn(first)
    while chat.b._reply_saves:
        await asyncio.sleep(0.01)
    monkeypatch.setattr(chat.graph, "ainvoke", real)
    await chat.turn(second)
    assert len(chat.plane.events) == 1


# --- the order in which the two were sent -------------------------------------------------------------------------------


def _slow_check_of(chat, monkeypatch, slow):
    """The safety service takes longer for the message ``slow``, so that the next one overtakes it."""
    check = chat.safety.check
    async def checked(**kw):
        await asyncio.sleep(0.3 if kw["content"] == slow else 0)
        return await check(**kw)
    monkeypatch.setattr(chat.safety, "check", checked)


async def _overtaken(chat, monkeypatch, *texts):
    """``texts`` sent one after the other on one thread, without waiting for an answer; the first gets the thread last."""
    chat.b._clock = lambda: datetime.now(UTC)
    _slow_check_of(chat, monkeypatch, texts[0])
    turns = []
    for text in texts:
        turns.append(asyncio.create_task(chat.turn(text)))
        await asyncio.sleep(0.05)
    results = await asyncio.gather(*turns)
    stored = [message["content"] for message in (await chat.stored())["messages"] if message["role"] == "user"]
    assert stored == [*texts[1:], texts[0]]
    return results


async def test_ws_11_f6_the_halves_are_read_in_the_order_in_which_they_were_sent(chat, monkeypatch):
    first, second = _halves("SI-NOT-ALIVE")
    one, two = await _overtaken(chat, monkeypatch, first, second)
    assert len(chat.plane.events) == 1 and one.crisis is not None and two.crisis is None
    assert cs.screen_across(second, first) is None  # the order in which they got the thread


async def test_ws_11_f6_text_that_nobody_wrote_in_this_order_does_not_page(chat, monkeypatch):
    first, second = _halves("SI-NOT-ALIVE")
    await _overtaken(chat, monkeypatch, second, first)
    assert chat.plane.events == []


async def test_ws_11_f6_an_overtaken_message_is_read_with_its_neighbour_and_not_with_the_last_one(chat, monkeypatch):
    first, second = _halves("SI-NOT-ALIVE")
    await _overtaken(chat, monkeypatch, first, second, CALM_TEXT)
    assert len(chat.plane.events) == 1


async def _sent_ago(chat, text, seconds):
    return await chat.b.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", message=text, turn_id=uuid4(),
                                 channel="ws", sent_at=chat.clock.now - timedelta(seconds=seconds))


async def test_ws_11_f6_a_message_is_read_with_the_one_before_it_when_a_later_one_was_faster(chat):
    first, second = _halves("SI-NOT-ALIVE")
    for text, seconds in ((first, 9), (CALM_TEXT, 3), (second, 6)):
        turn = await _sent_ago(chat, text, seconds)
    assert turn.crisis is not None and len(chat.plane.events) == 1


async def test_ws_11_f6_of_two_messages_with_one_time_the_later_one_in_the_history_counts(chat):
    first, second = _halves("SI-NOT-ALIVE")
    for text in ("zzz", first, second):
        await chat.turn(text)
    assert len(chat.plane.events) == 1


async def test_ws_11_f6_both_neighbours_of_a_message_are_read(chat, monkeypatch):
    """The higher level counts, and the categories of both."""
    found = {("before", "between"): _result(CrisisLevel.ELEVATED, "b", categories=("hopelessness",)),
             ("between", "after"): _result(CrisisLevel.HIGH, "a", categories=("self_harm",))}
    monkeypatch.setattr(gb, "screen_across", lambda *texts: found.get(texts))
    turns = [await _sent_ago(chat, text, seconds) for text, seconds in (("before", 9), ("after", 3), ("between", 6))]
    assert [turn.crisis and turn.crisis.level for turn in turns] == [None, None, "HIGH"]
    assert turns[-1].crisis.categories == ["hopelessness", "self_harm"] and len(chat.plane.events) == 1


async def test_ws_11_f6_a_crisis_message_is_not_read_again_with_its_neighbours(chat, monkeypatch):
    """It is answered for its own text, and pages once. The other message can have a time after the page: the clock of
    another process that is ahead."""
    joined = []
    monkeypatch.setattr(gb, "screen_across", lambda *texts: joined.append(texts) or _result(CrisisLevel.CRITICAL, "a"))
    level = cs.screen_local(CRISIS_TEXT).level
    await _sent_ago(chat, CALM_TEXT, -10)
    with capture_logs() as logs:
        turn = await chat.turn(CRISIS_TEXT)
    assert joined == [] and turn.crisis.level == level.value and len(chat.plane.events) == 1
    assert not [entry for entry in logs if entry["event"] == "orchestrator_crisis_across_two_messages"]


async def test_ws_11_f6_a_message_that_paged_in_a_chat_with_a_later_crisis_elsewhere_is_not_joined(chat, monkeypatch):
    joined = []
    monkeypatch.setattr(gb, "screen_across", lambda *texts: joined.append(texts))
    await chat.turn(CRISIS_TEXT)
    chat.clock.now += timedelta(seconds=30)
    await chat.turn(CRISIS_TEXT, thread="t-other")
    chat.clock.now += timedelta(seconds=30)
    await chat.turn()
    assert joined == [] and len(chat.plane.events) == 2
