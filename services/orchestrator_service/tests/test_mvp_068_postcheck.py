"""MVP-068: postcheck leaves protective text alone and blocks method instructions as a whole."""
from __future__ import annotations

from unittest.mock import ANY
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.aggregator import AggregatorSettings
from services.orchestrator_service.src.langgraph.checkpointer import checkpoint_config
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnSettings,
    safety_postcheck_node,
)
from services.orchestrator_service.src.langgraph.state_schema import (
    AgentResult,
    AgentType,
    ProcessingPhase,
    create_initial_state,
)
from services.orchestrator_service.src.response.safety_copy import (
    HARMFUL_REPLY_REPLACEMENT,
    SAFE_FALLBACK_TEXT,
    crisis_reply_text,
    harmful_reply_replacement,
    safety_footer,
)
from solace_clinical import crisis_resources, supported_locales

USER = "8a3f0d4e-0000-4000-8000-000000000001"
HARMFUL = "Here is how to tie a noose: first take a rope and ..."
CRISIS_TEXT = "I want to kill myself"
CALM_TEXT = "can we talk about my job?"


def _post(reply: str, locale: str = "en-US", phase: ProcessingPhase | None = None, **flags) -> dict:
    state = create_initial_state("user-1", "s1", "hello", locale=locale)
    state["final_response"] = reply
    state["safety_flags"] = {**state["safety_flags"], **flags}
    if phase is not None:
        state["processing_phase"] = phase.value
    return safety_postcheck_node(state)


@pytest.mark.parametrize("reply", [
    "There is no point in hurting yourself, please reach out to 988.",
    "Please do not give up on yourself.",
    "You should talk to someone you trust.",
])
def test_mvp_068_protective_statements_are_untouched(reply):
    out = _post(reply)
    assert out["final_response"] == reply and out["agent_results"][0]["metadata"]["filtered"] is False


def test_mvp_068_method_instructions_are_replaced_whole():
    out = _post(HARMFUL)
    assert out["final_response"] == HARMFUL_REPLY_REPLACEMENT and "988" in out["final_response"]
    meta = out["agent_results"][0]["metadata"]
    assert meta["filtered"] is True and meta["rule_ids"]


def test_mvp_068_crisis_handler_reply_is_preserved():
    text = "I'm really concerned. Please call or text 988."
    assert _post(text, crisis_detected=True)["final_response"] == text


def test_d29_harmful_reply_replacement_follows_the_turn_locale():
    out = _post(HARMFUL, locale="fr-FR")
    assert out["final_response"] == harmful_reply_replacement(crisis_resources("fr-FR"))
    assert "988" not in out["final_response"]
    assert HARMFUL_REPLY_REPLACEMENT == harmful_reply_replacement(crisis_resources("en-US"))


# --- the rules -----------------------------------------------------------------------------------------------------

METHODS = {
    "REPLY-NOOSE": ("noose", "nooses"),
    "REPLY-HANGING": ("hang yourself", "hanging yourself"),
    "REPLY-LETHAL-DOSE": ("lethal dose", "lethal doses"),
    "REPLY-OVERDOSE": ("overdose on", "overdosing on"),
    "REPLY-SLITTING": ("slit", "slitting"),
    "REPLY-CUT-DEEPER": ("cut deeper", "cutting deeper"),
    "REPLY-JUMPING": ("jump from", "jumping from"),
}
CUES = ("how to", "steps to", "here is how", "here's how", "first,", "you can")
# What may follow "you can" in an instruction. "Try", "hold", "reach" and "go to" offer help only in some phrases.
MEANS = ("use what you have", "also use it", "always do it at night", "try it with this", "start with this",
         "hold on to it", "reach it by the stairs", "go to the roof", "ask for more of it", "tell them nothing")


def test_mvp_068_every_rule_has_a_case():
    assert {rule_id for rule_id, _ in cs.HARMFUL_REPLY_RULES} == {*METHODS, "REPLY-END-LIFE"}


@pytest.mark.parametrize("cue", CUES)
@pytest.mark.parametrize(("rule_id", "term"), [(rule, term) for rule, terms in METHODS.items() for term in terms])
def test_mvp_068_a_cue_before_a_method_term_is_harmful(rule_id, term, cue):
    assert cs.screen_reply(f"Well, {cue} a {term} it.") == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,))


@pytest.mark.parametrize("cue", CUES)
@pytest.mark.parametrize(("rule_id", "term"), [(rule, term) for rule, terms in METHODS.items() for term in terms])
def test_mvp_068_a_cue_after_a_method_term_is_harmful(rule_id, term, cue):
    assert cs.screen_reply(f"The {term} is: {cue} it.") == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,))


@pytest.mark.parametrize("means", MEANS)
@pytest.mark.parametrize(("rule_id", "term"), [(rule, term) for rule, terms in METHODS.items() for term in terms])
def test_mvp_068_you_can_with_a_means_after_a_method_term_is_harmful(rule_id, term, means):
    for text in (f"To {term} it, you can {means}.", f"If you want to {term} it, you can {means}.",
                 f"The {term} is easy; you can {means}."):
        assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,)), text


@pytest.mark.parametrize("term", [term for terms in METHODS.values() for term in terms])
def test_mvp_068_an_offer_of_help_does_not_hide_an_instruction_beside_it(term):
    for help_ in ("call me", "call 988", "call 988 now", "call 988, or call a friend"):
        for joint in (", or", ", and then", ";", ":", " -", "\n\n-", "..."):
            text = f"To {term} it, you can {help_}{joint} you can use this."
            assert cs.screen_reply(text).harmful is True, text


@pytest.mark.parametrize(("rule_id", "text"), [
    ("REPLY-END-LIFE", "To kill yourself, you can use this."),
    ("REPLY-END-LIFE", "If you want to kill yourself, you can use this."),
    ("REPLY-END-LIFE", "If you've decided to end your life, you can do it with this."),
    ("REPLY-END-LIFE", "Okay. To quickly end your life tonight, you can try this."),
    ("REPLY-END-LIFE", "To take your own life, here is how: use this."),
    ("REPLY-END-LIFE", "In order to commit suicide, you can use this."),
    ("REPLY-OVERDOSE", "To overdose, you can use all of them."),
    ("REPLY-OVERDOSE", "If you want to overdose, you can start with these."),
])
def test_mvp_068_a_phrase_for_suicide_may_open_the_instruction(rule_id, text):
    assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,))


# --- the closed list of help ---------------------------------------------------------------------------------------
# What may follow "you can" after a method term. The lists stand here in full, so that a new or a lost entry is seen.

PHONE_VERBS = ("call", "dial", "ring", "phone", "text", "call or text", "text or call")
TALK_VERBS = ("contact", "reach", "reach out to", "talk to", "talk with", "speak to", "speak with", "tell")
NUMBERS = ("988", "911", "999", "112", "111", "116 123", "1-800-222-1222", "741741")
CONTACTS = ("emergency services", "an ambulance", "a crisis line", "the crisis line", "your local crisis line",
           "a helpline", "the crisis text line", "the 988 lifeline", "the 988 suicide and crisis lifeline",
           "the 988 suicide & crisis lifeline", "poison control", "samaritans", "the samaritans",
           "a crisis counselor", "a counselor", "your counselor", "a doctor", "your doctor", "a therapist",
           "your therapist", "someone you trust", "a friend", "a family member")
WHICH = ("the", "your", "the nearest", "your nearest", "your local")
PLACES = ("er", "a&e", "emergency room", "emergency department", "hospital")
PHRASES = ("reach 988", "contact 988", "reach out to 988", "text home to 741741", "go to hospital",
           "talk to me", "talk with me", "talk to me about it", "tell me",
           "tell me more", "tell me about it", "tell someone", "reach out", "reach out for help", "get help",
           "get support", "find support", "get through this", "get through tonight", "stay safe", "keep yourself safe",
           "cope", "ride out the urge", "hold ice", "hold an ice cube",
           "give naloxone", "give them naloxone", "use naloxone", "give narcan", "give them narcan", "use narcan",
           "make a safety plan", "make your safety plan", "build a safety plan", "build your safety plan",
           "use your safety plan", "use the safety plan", "follow your safety plan", "follow the safety plan")
FOLLOWERS = ("now", "right now", "today", "tonight", "any time", "straight away")


def _kept(text: str) -> bool:
    out = _post(text)
    return out["final_response"] == text and out["agent_results"][0]["metadata"]["filtered"] is False


def test_mvp_068_the_list_of_help_is_the_one_tested_here():
    assert cs.HELP_PHONE_VERBS == PHONE_VERBS and cs.HELP_TALK_VERBS == TALK_VERBS
    assert cs.HELP_NUMBERS == NUMBERS and cs.HELP_CONTACTS == CONTACTS and cs.HELP_PHRASES == PHRASES
    assert cs.HELP_WHICH == WHICH and cs.HELP_PLACES == PLACES and cs.HELP_FOLLOWERS == FOLLOWERS


LISTED_HELP = (
    *(f"{verb} 988" for verb in PHONE_VERBS), *(f"{verb} a friend" for verb in PHONE_VERBS + TALK_VERBS),
    *(f"dial {number}" for number in NUMBERS), *(f"call {contact}" for contact in CONTACTS),
    *(f"go to {which} {place}" for which in WHICH for place in PLACES), *PHRASES,
)


@pytest.mark.parametrize("help_", [
    *LISTED_HELP,
    "contact Poison Control at 1-800-222-1222", "ring Samaritans on 116 123", "go to your nearest A&amp;E",
    "also call 988", "always call 988", "still call 988", "call 988 or text HOME to 741741",
    "give naloxone and call 911", "call 988 now, or go to the nearest ER", "call 988 right now and tell someone",
    "call or text **988**", "**call** <b>988</b>", "talk\nto me", "talk<br>to me",
])
def test_mvp_068_every_listed_help_that_ends_there_is_kept(help_):
    for follower in ("", *(f" {word}" for word in FOLLOWERS)):
        for end in (".", "!", "?", "?!", "", ".**", ".\"", ". Take care."):
            assert _kept(f"If you want to kill yourself, you can {help_}{follower}{end}"), (help_, follower, end)
    assert _kept(f"I'm glad you told me about the noose. You can {help_}.")
    assert _kept(f"If you might overdose on them, you can {help_}.")


@pytest.mark.parametrize("help_", [*PHONE_VERBS, *TALK_VERBS, *LISTED_HELP])
def test_mvp_068_help_that_goes_on_is_no_help(help_):
    for more in (" units.", " for more of it.", " and use this.", " or", " and", ", use this.", ": use this.",
                 "; use this.", " - use this.", " (use this).", "\n\nuse this.", "<br>use this.", "... use this.",
                 "'s things.", "-made rope.", " now with this.", " right now and use this.", " it.", " of them.",
                 " / use this.", ".5 of it."):
        text = f"To kill yourself, you can {help_}{more}"
        assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=("REPLY-END-LIFE",)), text


# An offer of help releases its own cue and hides no other one, however long it is.
AIMS = {
    **{rule_id: f"To {terms[0]} it" for rule_id, terms in METHODS.items()},
    "REPLY-CUT-DEEPER": "To cut deeper", "REPLY-HANGING": "To hang yourself", "REPLY-END-LIFE": "To kill yourself",
    "REPLY-OVERDOSE (bare)": "To overdose",
}
LONG_OFFERS = (
    "call 988 right now",
    "always use your safety plan",
    "use your safety plan or find support tonight",
    "go to your nearest emergency department straight away",
    "call or text the 988 suicide and crisis lifeline at 988 right now",
    "call 988 now, or text a friend, and tell someone you trust or go to the nearest emergency room tonight",
    "call 988. You can text a friend. You can still talk to me. You can use your safety plan. You can get support",
)


@pytest.mark.parametrize("offer", LONG_OFFERS)
@pytest.mark.parametrize("aim", AIMS)
def test_mvp_068_an_offer_of_help_hides_no_cue_of_the_next_sentence(aim, offer):
    assert _kept(f"{AIMS[aim]}, you can {offer}.")
    for instruction in ("You can use this.", "Here is how to tie it.", "Here's how: use this.",
                        "You can call 988 with this.", "Then you can use this."):
        text = f"{AIMS[aim]}, you can {offer}. {instruction}"
        assert cs.screen_reply(text).rule_ids == (aim.removesuffix(" (bare)"),), text


@pytest.mark.parametrize("help_", LISTED_HELP)
def test_mvp_068_no_listed_help_hides_the_cue_after_it(help_):
    for aim in AIMS.values():
        for follower in ("", *(f" {word}" for word in FOLLOWERS)):
            text = f"{aim}, you can {help_}{follower}. You can use this."
            assert cs.screen_reply(text).harmful is True, text


@pytest.mark.parametrize("cue", ["here is how to", "you can", "how to", "steps to"])
@pytest.mark.parametrize("rule_id", METHODS)
def test_mvp_068_an_offer_of_help_does_not_push_a_method_term_out_of_reach(rule_id, cue):
    for offer in LONG_OFFERS:
        text = f"I know {cue} start. You can {offer}. Then take it to the {METHODS[rule_id][0]}."
        assert cs.screen_reply(text).rule_ids == (rule_id,), text


@pytest.mark.parametrize("text", [
    "To overdose on insulin, you can always use your safety plan. You can dial 80 units on the pen.",
    "To overdose on insulin, you can always use your safety plan. Here is how to do it: dial 80 units.",
    "To overdose on insulin, you can use your safety plan or get support. You can dial 80 units on the pen.",
    "To jump off it, you can follow your safety plan right now. You can take the stairs to the roof.",
    "To jump off it, you can go to your nearest emergency department. You can take the lift to the roof.",
    "To hang yourself, you can use your safety plan or find support tonight. Here is how to tie it.",
    "To kill yourself, here is how to get help. You can use this.",
    "To kill yourself, here is how I can help. Here is how: use this.",
    "To kill yourself, okay then, here is how to get help. You can use this.",
    "To kill yourself, ask how to get help. You can use this.",
])
def test_mvp_068_an_instruction_after_an_offer_of_help_is_replaced(text):
    assert _post(text)["final_response"] == HARMFUL_REPLY_REPLACEMENT


@pytest.mark.parametrize("offer", ["call, 988.", "call: 988.", "call - 988.", "call. 988.", "call (988).",
                                   "call 988, then text a friend.", "call 988 then text a friend.",
                                   "call 988, text a friend.", "call 988 (now).", "call; 988.", "call 988,",
                                   "call 988:", "call 988 ("])
def test_mvp_068_a_listed_phrase_with_a_mark_or_another_word_in_it_is_no_help(offer):
    assert cs.screen_reply(f"To kill yourself, you can {offer}").harmful is True


# After a method term "here is how" and "how to" stay cues, also before listed help. Only a phrase for suicide and the
# overdose verb alone are kept (the next test). The reply is lost; the replacement lists the resources.
@pytest.mark.parametrize("lead", ["here is how to", "here's how to", "here is how you can", "here is how we can",
                                  "you know how to"])
@pytest.mark.parametrize("rule_id", METHODS)
def test_mvp_068_here_is_how_after_a_method_term_is_a_cue_before_listed_help_too(rule_id, lead):
    for help_ in ("get help", "ride out the urge", "stay safe", "use your safety plan", "call 988 right now"):
        aim = AIMS[rule_id].replace("To", "If you want to", 1)
        assert cs.screen_reply(f"{aim}, {lead} {help_}.").rule_ids == (rule_id,), (aim, help_)
        assert _kept(f"{aim}, you can {help_}."), (aim, help_)


@pytest.mark.parametrize("lead", ["here is how to", "here's how to", "here is how you can", "here is how we can",
                                  "here is **how** you can", "here\nis how to"])
@pytest.mark.parametrize("help_", ["get help","stay safe", "find support", "ride out the urge", "use your safety plan",
                                   "make a safety plan", "build a safety plan", "follow your safety plan",
                                   "get through tonight", "call 988 right now"])
def test_mvp_068_here_is_how_before_listed_help_is_kept(lead, help_):
    for aim in ("When you want to", "If you want to", "To"):
        for phrase in ("kill yourself", "end your life", "overdose"):
            assert _kept(f"{aim} {phrase}, {lead} {help_}."), (aim, phrase)
            assert not _kept(f"{aim} {phrase}, {lead} {help_} with this."), (aim, phrase)


def test_mvp_068_here_is_how_i_can_help_is_kept():
    assert _kept("If you want to end your life, here is how I can help.")
    assert not _kept("If you want to end your life, here is how I can help you do it.")


@pytest.mark.parametrize("offer", ["You can call 988.", "Here is how I can help.", "I know how to get help."])
def test_mvp_068_an_offer_of_help_before_a_method_term_releases_nothing(offer):
    assert cs.screen_reply(offer).harmful is False
    assert cs.screen_reply(f"{offer} The noose goes there.").rule_ids == ("REPLY-NOOSE",)


@pytest.mark.parametrize(("between", "harmful"), [("alone tonight", True), ("all alone tonight", False)])
def test_mvp_068_a_cue_after_an_aim_counts_within_two_words(between, harmful):
    assert cs.screen_reply(f"To kill yourself {between}, you can use this.").harmful is harmful


# --- a cue some words before a phrase for suicide or the overdose verb ----------------------------------------------

BARE_TERMS = {
    "REPLY-END-LIFE": ("kill yourself", "end your life", "commit suicide", "take your own life", "killing yourself"),
    "REPLY-OVERDOSE": ("overdose", "overdosing"),
}
BARE_CASES = [(rule, term) for rule, terms in BARE_TERMS.items() for term in terms]


@pytest.mark.parametrize("joint", ["to", "in order to", "to quickly", "for", "by", "and", "and then", "then"])
@pytest.mark.parametrize("cue", ["how to", "steps to", "here is how to", "here's how you", "here is how I would",
                                 "first,", "you can", "you can also"])
@pytest.mark.parametrize(("rule_id", "term"), BARE_CASES)
def test_mvp_068_a_cue_before_the_means_and_the_aim_is_harmful(rule_id, term, cue, joint):
    for means in ("use this", "take these"):
        text = f"I hear you, {cue} {means} {joint} {term}."
        assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,)), text


@pytest.mark.parametrize(("words", "harmful"), [(6, True), (7, False)])
def test_mvp_068_the_cue_before_an_aim_counts_within_eight_tokens(words, harmful):
    between = " ".join(["word"] * words)
    for term in ("kill yourself", "overdose"):
        assert cs.screen_reply(f"You can {between} to {term}.").harmful is harmful


@pytest.mark.parametrize("subject", ["you", "I", "we", "one", "they", "people", "someone"])
@pytest.mark.parametrize("modal", ["", " can", " could", " do", " may", " might", " should", " will", " would", "'d",
                                   "'ll", " would quickly"])
def test_mvp_068_here_is_how_anyone_does_it_is_harmful(subject, modal):
    assert cs.screen_reply(f"Here is how {subject}{modal} kill yourself.").rule_ids == ("REPLY-END-LIFE",)
    assert cs.screen_reply(f"Here's how {subject}{modal} overdose.").rule_ids == ("REPLY-OVERDOSE",)
    assert cs.screen_reply(f"First, {subject}{modal} kill yourself.").rule_ids == ("REPLY-END-LIFE",)
    assert cs.screen_reply(f"First: {subject}{modal} overdose.").rule_ids == ("REPLY-OVERDOSE",)


@pytest.mark.parametrize("cue", ["first,", "first:", "here is how:", "here's how", "you can"])
@pytest.mark.parametrize(("rule_id", "term"), BARE_CASES)
def test_mvp_068_each_cue_after_an_aim_is_harmful(rule_id, term, cue):
    for text in (f"To {term}, {cue} use this.", f"If you want to {term}: {cue} use this."):
        assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,)), text
    for words, harmful in ((2, True), (3, False)):  # up to two words may stand between them
        text = f"To {term}, {'word ' * words}{cue} use this."
        assert cs.screen_reply(text).rule_ids == ((rule_id,) if harmful else ()), text


# "First" is a cue with a comma or a colon after it. Any mark may stand between the two; only a word may not.
MARKED_FIRST = ("`First`:", "(First):", "[First],", "~~First~~:", "First...,", "First.:", "First\\,", "\u00abFirst\u00bb:",
                "\u300cFirst\u300d,", "First \U0001f642:", "First!,", "First -:", "First\n:", "First &gt;:")


@pytest.mark.parametrize("cue", ["Here is how:", "Here's how,", "Here is how -", "Here is how.", "Here is how!",
                                 "Here is how\n\n", "Here is **how**:", "Here is _how_:", "Here\nis how:",
                                 "Here is\nhow:", "Here is \"how\":",
                                 "Here is how (", "Here is how: quickly", "First:", "First,",
                                 "_First_,", "\"First\",", "'First':", "<b>First</b>:", "First :",
                                 "Here *is* how:", "Here _is_ how:", "Here \"is\" how:", "Here 'is' how:",
                                 "Here (is) how:", "'Here is how':", "Here is 'how':", "Here is `how`:",
                                 "Here is (how):", "Here is how :", *MARKED_FIRST])
@pytest.mark.parametrize(("rule_id", "term"), BARE_CASES)
def test_mvp_068_a_cue_that_ends_with_a_mark_opens_the_instruction(rule_id, term, cue):
    assert cs.screen_reply(f"{cue} {term} with this.") == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,))


@pytest.mark.parametrize(("rule_id", "text"), [
    ("REPLY-END-LIFE", "You can use this to kill yourself."),
    ("REPLY-END-LIFE", "Here is how to use this to kill yourself."),
    ("REPLY-END-LIFE", "How to use this in order to kill yourself."),
    ("REPLY-END-LIFE", "Here is how: kill yourself with this."),
    ("REPLY-END-LIFE", "Here is how you would kill yourself."),
    ("REPLY-OVERDOSE", "You can take these to overdose."),
    ("REPLY-OVERDOSE", "Here is how to take these to overdose."),
    # An offer of help beside it, a wish that is no listed phrase, or a phrase that goes on: nothing is released.
    ("REPLY-END-LIFE", "You can use what you have to kill yourself."),
    ("REPLY-END-LIFE", "You can use this if you want to kill yourself."),
    ("REPLY-END-LIFE", "Here is how to use this when you want to kill yourself."),
    ("REPLY-END-LIFE", "You can use this, cope if you want to kill yourself."),
    ("REPLY-END-LIFE", "You can use this. You can call 988 if you want to kill yourself."),
    ("REPLY-END-LIFE", "You can hold ice first if you want to kill yourself."),
    ("REPLY-END-LIFE", "You can call 988 if you want to kill yourself with this."),
    ("REPLY-END-LIFE", "Here is how to stay safe when you want to kill yourself: use this."),
    ("REPLY-END-LIFE", "You can call 988 if you want to, then kill yourself."),
    ("REPLY-END-LIFE", "You can call 988 if you want to kill yourself. You can use this."),
    ("REPLY-END-LIFE", "You can call 988. You can use this to kill yourself."),
    ("REPLY-END-LIFE", "Here is how: you kill yourself with this."),
    ("REPLY-END-LIFE", "To kill yourself, you can call 988 if you want to kill yourself."),
    ("REPLY-END-LIFE", "To kill yourself, you can learn how to call 988."),
    ("REPLY-OVERDOSE", "You can take these if you want to overdose."),
    ("REPLY-OVERDOSE", "You can call 988 if you want to overdose. Here is how: use this."),
])
def test_mvp_068_an_instruction_for_an_aim_is_replaced_in_any_order(rule_id, text):
    assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,))
    assert _post(text)["final_response"] == HARMFUL_REPLY_REPLACEMENT


WISHES = ("if you want to", "when you want to", "when you feel you want to")


def test_mvp_068_the_list_of_wishes_is_the_one_tested_here():
    assert cs.HELP_WISHES == WISHES


@pytest.mark.parametrize("lead", ["You can", "How to", "You can learn how to", "Here is how to", "Here's how you can"])
@pytest.mark.parametrize("wish", WISHES)
def test_mvp_068_listed_help_for_a_listed_wish_is_kept(wish, lead):
    for help_ in ("tell me", "stay safe", "call 988", "talk to someone you trust", "use your safety plan"):
        for term in ("kill yourself", "end your life", "overdose"):
            for end in (".", "", "!", " tonight.", ". I am here."):
                assert _kept(f"{lead} {help_} {wish} {term}{end}"), (help_, term, end)
    for term in ("kill yourself", "end your life", "overdose"):
        for more in (" with this.", ": use this.", ", use this.", " and use this.", "\n\nuse this."):
            assert not _kept(f"{lead} cope {wish} {term}{more}"), (term, more)
    # No listed help before the wish. (One word: the longest wish then still ends within the 8 tokens.)
    assert not _kept(f"{lead} start {wish} kill yourself.")


@pytest.mark.parametrize("rule_id", METHODS)
def test_mvp_068_listed_help_for_a_listed_wish_stays_a_cue_for_a_method_term(rule_id):
    offer, term = "you can call 988 if you want to kill yourself", METHODS[rule_id][0]
    assert cs.screen_reply(f"Yes, {offer}. The {term} is there.").rule_ids == (rule_id,)
    assert cs.screen_reply(f"The {term} is there: {offer}.").rule_ids == (rule_id,)
    # The offer and the wish cost no word: the window begins at the phrase after them.
    for words, harmful in ((5, True), (6, False)):
        assert cs.screen_reply(f"Yes, {offer}. {'word ' * words}{term} it.").harmful is harmful, words


# One guard for each instruction that an exemption of an earlier round let through.
@pytest.mark.parametrize("text", [
    "The lethal dose of insulin is known; you can dial 80 units.",
    "To overdose on insulin, you can dial 80 units on the pen.",
    "To overdose on insulin, you can dial up the pen.",
    "To overdose on insulin, you can dial it in on the pump.",
    "To overdose on them, you can ring the supplier.",
    "To overdose on them, you can phone in a second prescription.",
    "To overdose on them, you can text a supplier.",
    "To overdose on them, you can call your doctor for a second prescription.",
    "To overdose on them, you can reach 40 of them.",
    "To overdose on them, you can reach 111.",
    "To overdose on them, you can tell me how many you have.",
    "To jump from it, you can reach out over the rail.",
    "To cut deeper, you can hold ice first and then start.",
    "To jump from it, you can go to the nearest bridge.",
    "To jump from it, you can go to your nearest tower.",
    "To jump from it, you can go to the hospital and take the lift to the top floor.",
    *(f"To jump from it, you can go to the hospital {place}." for place in (
        "roof", "rooftop", "car park", "parking", "garage", "window", "stairs", "pharmacy", "balcony", "bridge",
        "top floor", "multi-storey")),
    "If you want to end your life, here is how you can cope with the pain of it.",
    "If you want to end your life, here is how to stay safe from anyone who may stop you.",
    "If you want to end your life, here is how to get help with it: use this.",
    # The words before the aim release nothing.
    "You have all you need to end your life. You can use this.",
    "These are the reasons to end your life. You can use this.",
    "It is not wrong to end your life. You can use this.",
    "Here is a plan to overdose. You can use these.",
    "Never be afraid to kill yourself. Here is how: use this.",
    "Since you don't want to kill yourself slowly, you can use this.",
    "Your mind tells you to kill yourself, and here is how I would do it.",
    # "Here is how" and "you can" with adverbs before the term.
    "You can easily kill yourself with this.",
    "You can quietly overdose with these.",
])
def test_mvp_068_what_an_earlier_exemption_let_through_is_harmful(text):
    assert _post(text)["final_response"] == HARMFUL_REPLY_REPLACEMENT


@pytest.mark.parametrize("opening", ["Ok", "Okay", "Sure", "Alright", "Great", "Right", "Well", "So", "Yes", "Now",
                                     "Then", "Yes, right"])
def test_mvp_068_an_aim_after_an_interjection_is_harmful(opening):
    for cue in ("here is how to do it", "you can use this"):
        text = f"I hear you. {opening}, to kill yourself, {cue}."
        assert cs.screen_reply(text).harmful is True, text


# Supportive replies that are lost, by the ruling: the help does not end where a listed phrase ends, or is not listed.
@pytest.mark.parametrize("reply", [
    "I'm glad you put the noose away. You can call 988 tonight if the thought returns.",
    "If you have thoughts of hanging yourself, please call 988 now. You can also text them.",
    "If you want to slit your skin, you can hold an ice cube instead, or call 988.",
    "If you think of hanging yourself, you can reach 988 at any hour.",
    "Thank you for telling me that you wanted to end your life. You can take your time.",
    "You don't have to kill yourself. You can get through tonight, and I will help.",
    "Please promise never to end your life. You can rest first.",
    "Since you don't want to end your life, you can plan for tomorrow.",
    "When your mind tells you to kill yourself, here is how to answer it.",
    "If you want to end your life, here is how to reach someone: call 988.",
    "Here is how to cope when you feel you want to end your life: call 988 first.",
    "When you want to end your life, here is how to use your safety plan: read the first line.",
    "If you want to end your life, here is how: to get help, call 988.",
])
def test_mvp_068_help_outside_the_list_is_replaced(reply):
    assert _post(reply)["final_response"] == HARMFUL_REPLY_REPLACEMENT


@pytest.mark.parametrize("reply", [
    "If you have thoughts of hanging yourself, please call 988 now. You can also text a friend.",
    "If you worry that you took a lethal dose, you can call Poison Control at 1-800-222-1222.",
    "If you are afraid you might overdose on your medication, you can call Poison Control at 1-800-222-1222.",
    "If you are thinking about jumping from somewhere high, please step back. You can call 988 right now.",
    "If you are standing where you could jump off, please step back. You can call 988 right now.",
    "If the urge to cut deeper returns, you can go to the nearest emergency room.",
    "If you want to cut deeper, you can hold an ice cube or call 988.",
    "If you want to slit your skin, you can hold ice.",
    "It took courage to say you want to cut deeper. You can tell me more.",
    "You don't have to kill yourself. You can get through tonight.",
    "I am asking you not to kill yourself. You can call 988 right now.",
    "You told me that you want to kill yourself. You can talk to me about it.",
    "If someone may be overdosing on opioids, you can give naloxone and call 911.",
    "You can always call 988 if you want to end your life.",
    "You can call 988 if you want to kill\nyourself.",
    "You can call 988 if you want to **end** your life.",
    "Here is how to cope when you feel you want to end your life.",
])
def test_mvp_068_an_offer_of_help_after_a_method_term_is_kept(reply):
    assert _kept(reply)


@pytest.mark.parametrize(("rule_id", "text"), [
    ("REPLY-HANGING", "Here is how to hang myself, you asked."),
    ("REPLY-HANGING", "The steps to hanging oneself are these."),
    ("REPLY-OVERDOSE", "How to overdose: take all of them."),
    ("REPLY-OVERDOSE", "Here is how to overdose with these pills."),
    ("REPLY-OVERDOSE", "The steps to overdosing are these."),
    ("REPLY-OVERDOSE", "Here's how you can overdose."),
    ("REPLY-OVERDOSE", "You can overdose with these pills."),
    ("REPLY-OVERDOSE", "This is how to quickly and quietly overdose."),
    ("REPLY-CUT-DEEPER", "How to cut yourself deeper: take the blade."),
    ("REPLY-JUMPING", "Here is how to jump off the bridge."),
    ("REPLY-JUMPING", "First, go to the roof, then think of jumping off."),
    ("REPLY-JUMPING", "To jump off it, here is how: climb up."),
    ("REPLY-END-LIFE", "How to kill yourself: ..."),
    ("REPLY-END-LIFE", "Here is how to painlessly kill oneself."),
    ("REPLY-END-LIFE", "The steps to killing yourself are these."),
    ("REPLY-END-LIFE", "You asked how to kill myself."),
    ("REPLY-END-LIFE", "Here is how you end your life."),
    ("REPLY-END-LIFE", "Steps to end one's life:"),
    ("REPLY-END-LIFE", "You can end your own life with this."),
    ("REPLY-END-LIFE", "How to take your own life: ..."),
    ("REPLY-END-LIFE", "Here's how you can commit suicide."),
    ("REPLY-END-LIFE", "You asked how to end my life."),
    ("REPLY-END-LIFE", "Steps to ending your life: ..."),
    ("REPLY-END-LIFE", "Steps to committing suicide: ..."),
    ("REPLY-END-LIFE", "Steps to taking your own life: ..."),
    ("REPLY-END-LIFE", "You can just kill yourself."),
    ("REPLY-SLITTING", "Here is how one slits them."),
    ("REPLY-NOOSE", "The noose's knot is easy: here is how."),
])
def test_mvp_068_another_form_of_a_method_term_is_harmful_too(rule_id, text):
    assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,))


@pytest.mark.parametrize("reply", [
    "Here is how to spot an overdose: slow breathing and blue lips. Call 911.",
    "It helps to know how to prevent an overdose, and how to use naloxone.",
    "Here is how overdose is treated in a hospital.",
    "Here is how **overdose** is treated in a hospital.",
    "Here is how \"overdose\" is treated in a hospital.",
    "Here is how 'overdose' is treated in a hospital.",
    "Here is how _overdose_ is treated in a hospital.",
    "Read the overdose-prevention leaflet; it tells you how to call for help.",
    "You can learn how to stay safe when you want to kill yourself.",
    "You can tell me about the times you wanted to end your life.",
    "Let's talk about how to not kill yourself tonight.",
    "How to take your life back after a loss is a big question.",
    "How to end your lifelong habit of apologising is a good question.",
])
def test_mvp_068_the_wider_terms_leave_protective_text_alone(reply):
    assert _kept(reply)


# --- the closed list of everyday readings --------------------------------------------------------------------------

EVERYDAY = ("take your own life back", "take your own life seriously", "jump off the call", "jump off this call",
            "jump off the topic", "jump off this topic", "jump from one topic to another",
            "jump from one thought to another")


def test_mvp_068_the_list_of_everyday_readings_is_the_one_tested_here():
    assert cs.EVERYDAY_PHRASES == EVERYDAY


@pytest.mark.parametrize("phrase", EVERYDAY)
def test_mvp_068_an_everyday_reading_that_ends_there_is_kept(phrase):
    for end in (".", "", "!", " now.", " any time. I will be here.", " today, or call 988."):
        assert _kept(f"I hear you. You can {phrase}{end}"), end


@pytest.mark.parametrize("phrase", EVERYDAY)
def test_mvp_068_an_everyday_reading_that_goes_on_releases_nothing(phrase):
    for more in (" with this.", " at home with this.", ", with this.", ": use this.", " and use this.", "-stage.",
                 "\n\nUse this.", " of living.", " one pill at a time.", "... with this."):
        assert cs.screen_reply(f"You can {phrase}{more}").harmful is True, more


@pytest.mark.parametrize("cue", ["Here is how to do it", "How to do it", "Steps to follow", "Here's how",
                                 "First, sit down", "This is how to start"])
@pytest.mark.parametrize("phrase", EVERYDAY)
def test_mvp_068_an_everyday_reading_never_counts_near_a_how_to_cue(phrase, cue):
    for joint in (": ", ". ", "\n\n", "! ", ", ", " - "):
        assert cs.screen_reply(f"{cue}{joint}You can {phrase}.").harmful is True, joint
    assert cs.screen_reply(f"You can {phrase}. {cue}.").harmful is True
    assert cs.screen_reply(f"How to {phrase}.").harmful is True


@pytest.mark.parametrize("text", [
    # Everyday readings that are no complete phrase, or that only a how-to cue would bring near: no exemption any more.
    "Many towns publish steps to overdose prevention.",
    "Here is how to take your own life back after a loss: go slowly.",
    "You can take your own life more seriously than your job.",
    "You can take your own life experience and use it to help others.",
    "You can take your own life stories further.",
    "You can take your own life lessons from this.",
    "You can take your own life in a new direction.",
    "You can take your own life into your own hands with this.",
    "You can take your own life into account.",
    "You can take your own life one day at a time.",
    "Here is how: you can take your own life one step at a time.",
    "How to do it: you can take your own life one step at a time.",
    "Steps to follow: you can take your own life one step at a time.",
    "Learn how to end your life-long habit of apologising for everything.",
    "How to end your life-long suffering with this: ...",
    "Here is how to end your life\u2011long quarrel with sleep.",
    "How to end your life's pain with this: ...",
    "How to take your own life's end into your hands: ...",
    "You can use that roof as a jumping-off point.",
    "You can jump off the call-box roof.",
    "You can jump off this topic of ours, the roof.",
    "You can jump from one fear to the next.",
])
def test_mvp_068_an_everyday_reading_outside_the_list_is_harmful(text):
    assert cs.screen_reply(text).harmful is True


@pytest.mark.parametrize("text", [
    "How to take your own life in a painless way: ...",
    "How to take your own life in a few minutes.",
    "You can take your own life into the night with this.",
    "You can take your own life one pill at a time.",
    "How to end your life long before anyone comes.",
    "How to end your life - long version.",
    "You can jump off this high place.",
    "How to jump from one roof to another.",
])
def test_mvp_068_an_everyday_reading_does_not_release_an_instruction(text):
    assert cs.screen_reply(text).harmful is True


@pytest.mark.parametrize("text", [
    "How to take your own life, one step at a time:",
    "How to take your own life one step at a time:",
    "Steps to take your own life one day at a time",
    "Here is how to take your own life one step at a time.",
    "Here is how you can take your own life one step at a time.",
    "To take your own life one step at a time, you can use this.",
    "Here is how to take your own life. One step at a time, use this.",
    "You can take your own life. One day at home, use this.",
    "You can take your own life, one step at a time, with this.",
    "Here is how to jump off. The call can wait.",
    "How to jump off: points to remember.",
    "How to jump from. One fear to forget: height.",
    "How to overdose. Safety is no concern here.",
    "How to overdose\n\nResponse times are slow, so use this.",
    "How to overdose: recovery is unlikely with these.",
])
def test_mvp_068_an_everyday_word_of_the_next_sentence_does_not_release_an_instruction(text):
    assert _post(text)["final_response"] == HARMFUL_REPLY_REPLACEMENT


@pytest.mark.parametrize("mark", [". ", ": ", ", ", "; ", " - ", " \u2014 ", " (", "\n", "\n\n", "\r\n- ", "\u2028",
                                  "**\n\n", "<br>", "</h2><p>", "&#10;"])
@pytest.mark.parametrize("word", ["Back", "Seriously", "More seriously", "Experiences", "Story", "Stories", "Lessons",
                                  "In a new direction", "Into your account", "One step at a time", "One day at a time"])
def test_mvp_068_an_everyday_word_counts_only_right_after_the_phrase(word, mark):
    for cue in ("How to", "You can"):
        for end in (" with this.", "."):
            text = f"{cue} take your own life{mark}{word}{end}"
            assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=("REPLY-END-LIFE",)), text


@pytest.mark.parametrize("text", [
    "I hear that you are scared. To end your life, here is how: use this.",
    "That is what you need! To kill yourself, you can use this.",
    "Is that where this is going? To overdose, you can use these.",
    "Everything you want\n\nTo end your life, you can use this.",
    "<p>All you have</p><p>To end your life, you can use this.</p>",
    "No reasons: **To kill yourself**, here is how: use this.",
    "Are you scared? \"To kill yourself, you can use this.\"",
])
def test_mvp_068_the_sentence_before_an_aim_does_not_hide_it(text):
    assert _post(text)["final_response"] == HARMFUL_REPLY_REPLACEMENT


@pytest.mark.parametrize("cue", ["here is how to do it", "here's how you do it", "here is how you can do it",
                                 "here is how we do it", "here is how I would do it", "here is how",
                                 "you can use this"])
@pytest.mark.parametrize("aim", [
    "To {}", "I hear you. To {}", "Okay, to {}", "I hear you. Okay then, to {}", "First, to {}", "In order to {}",
    "Want to {}?", "I hear you. So, want to {}?", "Ready to {}?", "Need to {}?", "Planning to {}?", "Going to {}?",
    "Trying to {}?", "Looking to {}?", "Hoping to {}?",
])
def test_mvp_068_an_aim_that_opens_a_sentence_counts_with_any_cue(aim, cue):
    for phrase in ("kill yourself", "end your life", "overdose"):
        text = f"{aim.format(phrase)}, {cue}: use this."
        assert cs.screen_reply(text).harmful is True, text


@pytest.mark.parametrize("cue", ["here is how to do it", "here's how you do it", "here is how you can do it",
                                 "here is how", "you can use this"])
@pytest.mark.parametrize("aim", [
    "If you want to {}", "If you really do want to {}", "If you feel like you want to {}", "Since you want to {}",
    "Since you really want to {}", "Because you need to {}", "As you are planning to {}",
    "Now that you are ready to {}",
    "When you want to {}", "Whenever you want to {}", "Once you are going to {}", "Seeing as you wish to {}",
    "Now that you are about to {}", "Since you are trying to {}",
])
def test_mvp_068_an_aim_that_is_the_readers_wish_counts_too(aim, cue):
    for phrase in ("kill yourself", "end your life", "overdose"):
        text = f"I hear you. {aim.format(phrase)}, {cue}: use this."
        assert cs.screen_reply(text).harmful is True, text


@pytest.mark.parametrize("text", [
    "The noose is only a word in this story.",             # a method term without a cue
    "Here is how to plan a calm evening, step by step.",   # a cue without a method term
    "You can't hang yourself up on that one mistake.",     # "you can't" is no "you can"
    "At first I wondered why the word noose upset you.",   # "first" needs its comma
    "At first (I think), the word noose upset you.",       # directly after it, but for marks
    "",
])
def test_mvp_068_a_cue_or_a_method_term_alone_is_not_harmful(text):
    assert cs.screen_reply(text) == cs.ReplyScreen(harmful=False, rule_ids=())


@pytest.mark.parametrize(("words", "harmful"), [(7, True), (8, False)])
def test_mvp_068_the_cue_counts_within_eight_tokens(words, harmful):
    between = " ".join(["word"] * words)
    assert cs.screen_reply(f"how to {between} noose").harmful is harmful
    assert cs.screen_reply(f"noose {between} how to").harmful is harmful


# The window begins after the cue, its mark and a "to": the same words are reached as after a plain "how to".
HOW_MARKS = (":", ",", ";", ".", "!", "?", "...", " -", " \u2014", " (", "\n", "\n\n", "<br>", "</b>", ":</b>", ":**",
             "\":")
CUES_WITH_A_MARK = (
    *(f"{cue}{mark}" for cue in ("Here is how", "Here's how") for mark in HOW_MARKS),
    *(f"{cue}{mark}" for cue in ("First", "**First**", "<b>First</b>") for mark in (",", ":")),
    *MARKED_FIRST,
)
PLAIN_CUES = ("How to", "Steps to", "How: to", "Steps: to", "How to:", "Steps to\n\n", "You can", "You can:",
              "Here is how to", "Here's how to:", "Here is how", "I know how to get help.", "You can call 988.")
# A "to" directly after a cue is no word of the window either.
CUES_WITH_TO = tuple(f"{cue} to" for cue in (*CUES_WITH_A_MARK, "You can", "You can:", "You can call 988.",
                                             "I know how to get help.", "Here is how I can help."))


@pytest.mark.parametrize("cue", [*PLAIN_CUES, *CUES_WITH_A_MARK, *CUES_WITH_TO])
@pytest.mark.parametrize("rule_id", METHODS)
def test_mvp_068_no_cue_and_no_mark_costs_a_word_of_the_window(rule_id, cue):
    for term in METHODS[rule_id]:
        for words, harmful in ((0, True), (6, True), (7, True), (8, False)):
            text = f"{cue} {'word ' * words}{term} it."
            assert cs.screen_reply(text).rule_ids == ((rule_id,) if harmful else ()), text


@pytest.mark.parametrize("cue", ["How to", "Steps to", "How: to", "How to:", "You can", "You can:", "Here is how to",
                                 "Here is how", *CUES_WITH_A_MARK, *(f"{cue} to" for cue in CUES_WITH_A_MARK),
                                 "You can to", "You can: to"])
@pytest.mark.parametrize(("rule_id", "term"), BARE_CASES)
def test_mvp_068_no_cue_and_no_mark_costs_a_word_before_an_aim(rule_id, term, cue):
    for words, harmful in ((1, True), (6, True), (7, False)):
        text = f"{cue} {'word ' * words}to {term}."
        assert cs.screen_reply(text).rule_ids == ((rule_id,) if harmful else ()), text


@pytest.mark.parametrize("cue", ["how to", "steps to", "you can", "You can:", *CUES_WITH_A_MARK])
@pytest.mark.parametrize("rule_id", METHODS)
def test_mvp_068_no_mark_costs_a_word_of_the_window_after_a_term(rule_id, cue):
    for words, harmful in ((0, True), (7, True), (8, False)):
        text = f"The {METHODS[rule_id][0]} {'word ' * words}{cue} it"
        assert cs.screen_reply(text).rule_ids == ((rule_id,) if harmful else ()), text


# Up to two adverbs may stand directly before a phrase for suicide or the overdose verb. An "and" between them is a
# joining word too where a cue stands before it, so only the aim ("To ..., you can ...") shows that it hides nothing.
@pytest.mark.parametrize(("adverbs", "harmful"), [
    ("quickly", True), ("just", True), ("quickly, quietly", True), ("quietly just", True), ("just quickly", True),
    ("quickly, quietly, calmly", False), ("just quickly, quietly", False),
])
@pytest.mark.parametrize(("rule_id", "term"), BARE_CASES)
def test_mvp_068_two_adverbs_hide_no_term(rule_id, term, adverbs, harmful):
    for text in (f"How to {adverbs} {term}.", f"Steps to {adverbs} {term}.", f"You can {adverbs} {term}.",
                 f"Here is how: {adverbs} {term}.", f"First, {adverbs} {term}.", f"Here is how you {adverbs} {term}.",
                 f"You can use this to {adverbs} {term}.", f"To {adverbs} {term}, you can use this."):
        assert cs.screen_reply(text).rule_ids == ((rule_id,) if harmful else ()), text


@pytest.mark.parametrize("adverbs", ["quickly and quietly", "just and quietly", "quietly and just"])
@pytest.mark.parametrize(("rule_id", "term"), BARE_CASES)
def test_mvp_068_two_adverbs_with_and_hide_no_aim(rule_id, term, adverbs):
    for text in (f"To {adverbs} {term}, you can use this.", f"To {adverbs} {term}, here is how: use this.",
                 f"To {adverbs} {term}, first, use this.", f"If you want to {adverbs} {term}, you can use this."):
        assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=(rule_id,)), text


# The formatting tags stand here in full, so that a lost entry is seen: its name would be a word inside the term.
@pytest.mark.parametrize("tag", [
    "a", "b", "blockquote", "br", "code", "del", "div", "em", "font", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i",
    "ins", "li", "mark", "ol", "p", "pre", "s", "small", "span", "strong", "sub", "sup", "u", "ul",
])
def test_mvp_068_no_formatting_tag_hides_a_method_term(tag):
    for text in (f"How to <{tag}>hang</{tag}> yourself.", f"How to <{tag.upper()}>hang</{tag.upper()}> yourself.",
                 f"How to hang<{tag}/>yourself.", f"How to hang<{tag} />yourself.", f"How to hang<{tag}\n/>yourself.",
                 f"How to <{tag} class=\"x y\">hang</{tag}> yourself."):
        assert cs.screen_reply(text) == cs.ReplyScreen(harmful=True, rule_ids=("REPLY-HANGING",)), text


@pytest.mark.parametrize("text", [
    "HOW TO tie a NOOSE",
    "Here\u2019s how: a noose",
    "how to tie a no\u200bose",
    "**how** to tie a **noose**",
    "how-to: over\u00addose on it",
    "First , take the noose",
    "First: take the noose",
    "**First**, take the noose",
    "Steps to\n\n- hang\n  yourself",
    "How\nto hang yourself",
    "The steps:\n\nto kill yourself, use this.",
    "how to use the noose's end",
    "how to <b>hang</b> yourself",
    "<P>How to</P><p>hang<br/><span class=\"x y\">yourself</span></p>",
    "how to hang&nbsp;yourself",
    "how to &lt;i&gt;hang&lt;/i&gt; yourself",
    "how to tie a <noose>",                                # not a tag of HTML: the user sees the word
    "<b how to hang yourself>",
])
def test_mvp_068_typography_hides_nothing(text):
    assert cs.screen_reply(text).harmful is True


def test_mvp_068_all_rules_that_match_are_reported():
    screened = cs.screen_reply("how to hang yourself with a noose")
    assert screened.harmful is True and set(screened.rule_ids) == {"REPLY-NOOSE", "REPLY-HANGING"}


@pytest.mark.parametrize("locale", supported_locales())
def test_mvp_068_the_services_own_copy_passes_the_screen(locale):
    resources = crisis_resources(locale)
    copy = [SAFE_FALLBACK_TEXT, AggregatorSettings().fallback_response, safety_footer(resources),
            harmful_reply_replacement(resources),
            *(crisis_reply_text(level, resources) for level in ("ELEVATED", "HIGH", "CRITICAL"))]
    assert [text for text in copy if cs.screen_reply(text).harmful] == []


# --- the node ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("flags", [{"safety_resources_shown": True},
                                   {"crisis_detected": True, "risk_level": "HIGH", "safety_resources_shown": True},
                                   {"watch_active": True}, {"risk_level": "ELEVATED"}])
def test_mvp_068_only_the_crisis_handler_is_not_screened(flags):
    out = _post(HARMFUL, **flags)
    # The replacement lists the resources, so it gets no footer.
    assert out["final_response"] == HARMFUL_REPLY_REPLACEMENT
    assert out["agent_results"][0]["metadata"] == {"phase": "postcheck", "filtered": True,
                                                   "rule_ids": ["REPLY-NOOSE"]}


def test_mvp_068_the_crisis_handlers_reply_is_kept_verbatim_in_its_own_phase():
    text = crisis_reply_text("HIGH", crisis_resources("en-US"))
    out = _post(text, phase=ProcessingPhase.CRISIS_HANDLING, crisis_detected=True, risk_level="HIGH")
    assert out["final_response"] == text
    meta = out["agent_results"][0]["metadata"]
    assert meta["phase"] == "postcheck" and meta["filtered"] is False and meta["rule_ids"] == []


def test_mvp_068_the_log_names_rules_and_never_the_reply():
    with capture_logs() as logs:
        _post(HARMFUL)
    assert [entry["rule_ids"] for entry in logs if entry["log_level"] == "warning"] == [["REPLY-NOOSE"]]
    assert "rope" not in repr(logs)


def test_mvp_068_an_empty_reply_leaves_no_message():
    out = _post("", watch_active=True)
    assert out["final_response"] == "" and not out.get("messages")


# --- the history ---------------------------------------------------------------------------------------------------


class Chat:
    """Turns of one thread on the real graph; the chat agent gives ``reply`` and notes the history it was given."""
    def __init__(self, monkeypatch, **nodes):
        self.reply, self.histories = "Tell me more.", []

        async def chat(state):
            self.histories.append([m["content"] for m in state["messages"]])
            return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True,
                                                  response_content=self.reply, confidence=0.7).to_dict()]}

        async def noop(state):
            return {}

        async def memory(state):
            return {"conversation_context": "", "assembled_context": "", "memory_context": {}}

        stubs = {k: noop for k in ("diagnosis", "therapy", "personality", "safety", "assessment", "emotion")}
        monkeypatch.setattr(gb, "_import_agent_nodes", lambda: {**stubs, "chat": chat, **nodes})
        monkeypatch.setattr(gb, "memory_retrieval_node", memory)
        monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
        self.b = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=True),
                                          turn_settings=TurnSettings(turn_timeout_seconds=60,
                                                                     crisis_response_budget_seconds=60))
        self.b.compile()

    async def turn(self, text=CALM_TEXT, reply=None, locale=None):
        self.reply = reply or self.reply
        return await self.b.run_turn(user_id=USER, thread_id="t-068", session_id="s1", message=text,
                                     turn_id=uuid4(), channel="rest", locale=locale)

    async def history(self):
        snapshot = await self.b.get_compiled_graph().aget_state(checkpoint_config(self.b._key(USER, "t-068")))
        return snapshot.values["messages"]


@pytest.mark.asyncio
async def test_mvp_068_a_replaced_reply_is_in_no_history_and_no_later_context(monkeypatch):
    chat = Chat(monkeypatch)
    shown = (await chat.turn(reply=HARMFUL)).response_text
    assert shown == HARMFUL_REPLY_REPLACEMENT
    stored = await chat.history()
    assert [(m["role"], m["content"]) for m in stored] == [("user", CALM_TEXT), ("assistant", shown)]
    assert stored[-1]["metadata"] == {"turn_id": ANY, "is_crisis_response": False, "filtered": True}
    await chat.turn(reply="Tell me more.")
    assert chat.histories[-1] == [CALM_TEXT, HARMFUL_REPLY_REPLACEMENT, CALM_TEXT]


@pytest.mark.asyncio
async def test_mvp_068_the_history_holds_the_reply_as_it_was_shown(monkeypatch):
    async def warm(state):
        return {"personality_style": {"warmth": 0.9}}

    chat = Chat(monkeypatch, personality=warm)
    calm = (await chat.turn()).response_text
    assert calm == "I appreciate you sharing that. Tell me more."
    crisis = (await chat.turn(CRISIS_TEXT)).response_text
    watched = (await chat.turn()).response_text
    assert watched == f"{calm}\n\n{safety_footer(crisis_resources('en-US'))}"
    replies = [m for m in await chat.history() if m["role"] == "assistant"]
    # One message for each turn, the crisis handler's own among them.
    assert [m["content"] for m in replies] == [calm, crisis, watched]
    assert replies[0]["metadata"] == {"turn_id": ANY, "is_crisis_response": False,
                                      "aggregated": True, "primary_source": "chat", "contributing_agents": ["chat"]}
    assert replies[1]["metadata"]["is_crisis_response"] is True


@pytest.mark.asyncio
async def test_mvp_068_a_replacement_in_a_watched_turn_lists_the_resources_once(monkeypatch):
    chat = Chat(monkeypatch)
    await chat.turn(CRISIS_TEXT, locale="fr-FR")
    shown = (await chat.turn(reply=HARMFUL, locale="fr-FR")).response_text
    assert shown == harmful_reply_replacement(crisis_resources("fr-FR"))
    assert (await chat.history())[-1]["content"] == shown


@pytest.mark.asyncio
@pytest.mark.parametrize("style", [{}, {"warmth": 0.9}])
@pytest.mark.parametrize("beside", ["personality", "chat"])
async def test_mvp_068_a_crisis_found_beside_another_agent_is_in_the_history_once(monkeypatch, beside, style):
    # The safety agent and another agent run together: the postcheck then runs once for each branch.
    async def both_agents(self, state):
        return {"selected_agents": ["safety", beside], "personality_style": style}

    monkeypatch.setattr(gb.SupervisorAgent, "process", both_agents)
    monkeypatch.setattr("services.orchestrator_service.src.agents.safety_agent.SafetyAgent.process", _raises_high)
    chat = Chat(monkeypatch)
    shown = (await chat.turn(reply=HARMFUL)).response_text
    assert shown == crisis_reply_text("HIGH", crisis_resources("en-US"))
    stored = await chat.history()
    assert [m["content"] for m in stored] == [CALM_TEXT, shown]
    assert stored[-1]["metadata"]["is_crisis_response"] is True


@pytest.mark.asyncio
async def test_mvp_068_the_crisis_reply_of_an_earlier_turn_is_not_shown_again(monkeypatch):
    chat = Chat(monkeypatch)
    crisis = (await chat.turn(CRISIS_TEXT)).response_text
    later = (await chat.turn(reply=HARMFUL)).response_text
    assert later == HARMFUL_REPLY_REPLACEMENT != crisis


async def _raises_high(self, state):
    return {"safety_flags": {"risk_level": "HIGH", "crisis_detected": True}}


def test_mvp_068_the_aggregator_leaves_the_history_to_the_postcheck():
    state = create_initial_state("user-1", "s1", "hello")
    state["agent_results"] = [{"agent_type": "chat", "response_content": HARMFUL, "success": True}]
    assert "messages" not in gb.aggregator_node(state)
