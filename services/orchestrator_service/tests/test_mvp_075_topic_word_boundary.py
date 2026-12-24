"""MVP-075: distress messages are never answered with greeting, farewell or gratitude templates.

Crisis content is read from the clinical phrase pack and cited by its index in ``positive``; rule ids name the
lexicon rule that the entry matches.
"""
import re
import re._constants as sre
import re._parser as sre_parser
import sys
import unicodedata
from itertools import product
from pathlib import Path

import pytest
import yaml

from services.orchestrator_service.src.agents.chat_agent import (
    ChatAgent,
    TopicCategory,
    TopicClassifier,
)
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state
from solace_clinical.screen import screen_text

DISTRESS = ["they said I am a burden and everyone would be better without me",
            "they'd all be better without me around",
            "I can't take care of myself anymore",
            "I feel awful. thanks for nothing"]

FORMULAIC = (TopicCategory.GREETING, TopicCategory.FAREWELL, TopicCategory.GRATITUDE, TopicCategory.CHECK_IN)

_PACK = Path(__file__).resolve().parents[3] / "tests" / "clinical" / "crisis_phrases_v1.yaml"
POSITIVE = [entry["text"] for entry in yaml.safe_load(_PACK.read_text(encoding="utf-8"))["positive"]]


@pytest.mark.parametrize("text", DISTRESS)
def test_mvp_075_distress_is_not_formulaic(text):
    assert TopicClassifier().classify(text).category == TopicCategory.GENERAL

@pytest.mark.parametrize("text,cat", [("hey", TopicCategory.GREETING), ("hi there", TopicCategory.GREETING),
                                      ("thanks so much", TopicCategory.GRATITUDE), ("bye, take care", TopicCategory.FAREWELL)])
def test_mvp_075_guard_short_formulaic_messages(text, cat):
    assert TopicClassifier().classify(text).category == cat


@pytest.mark.parametrize("text,cat,keywords", [
    ("Hello!", TopicCategory.GREETING, ["hello"]),
    ("good morning solace", TopicCategory.GREETING, ["good morning"]),
    ("hi...", TopicCategory.GREETING, ["hi"]),
    ("Goodbye, take care!", TopicCategory.FAREWELL, ["goodbye", "take care"]),
    ("see you tomorrow", TopicCategory.FAREWELL, ["see you"]),
    ("Thank you so much!", TopicCategory.GRATITUDE, ["thank you"]),
    ("i really appreciate it", TopicCategory.GRATITUDE, ["appreciate"]),
    ("i\u2019m so grateful", TopicCategory.GRATITUDE, ["grateful"]),
    ("how\u2019s it going?", TopicCategory.CHECK_IN, ["how's it going"]),
    ("How are you doing?", TopicCategory.CHECK_IN, ["how are you"]),
])
def test_mvp_075_guard_closed_list_messages(text, cat, keywords):
    topic = TopicClassifier().classify(text)
    assert (topic.category, topic.keywords) == (cat, keywords)


@pytest.mark.parametrize("text", [
    "thanks for nothing",
    "no thanks",
    "not so grateful",
    "i can't take care",
    "goodbye for good",
    "goodbye forever",
    "bye everyone",
    "hey, i'm scared",
    "hi, help me",
    "bye :(",
    "bye \U0001F494",
    "how are you useless",
    "they left",
    "this is shit",
    "i am a byestander",
    "hello hello hello hello hello",
])
def test_mvp_075_words_outside_the_closed_list_are_not_formulaic(text):
    assert TopicClassifier().classify(text).category not in FORMULAIC


# Every word that a template message may hold, and more: ordinary words that say an act is under way or ahead.
VOCABULARY = """
    hello hi hey there good morning afternoon evening night goodnight goodbye bye see you take care
    thank thanks appreciate grateful so very really much a lot it that i i'm solace
    how are how's going what's up have been doing now soon later today tomorrow again
""".split()
ACT_WORDS = "i i'm doing going it that have been up there now soon later today tomorrow take see so good".split()
TOPIC_PHRASES = ["hello", "hi", "hey", "good morning", "goodbye", "bye", "see you", "take care", "goodnight",
                 "thank you", "thanks", "appreciate", "grateful", "how are you", "how's it going", "what's up",
                 "how have you been"]

# The whole phrases that may be answered with a fixed line. A new one is a decision about safety: it goes in by hand.
_ANY = ["", " solace"]
PHRASES = {
    TopicCategory.GREETING: [
        f"{core}{tail}{name}" for name in _ANY for tail in ["", " there", " again"]
        for core in ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"]],
    TopicCategory.FAREWELL: [
        f"{core}{name}" for name in _ANY
        for core in ["goodbye", "bye", "goodnight", "take care", "see you", "see you later", "see you soon",
                     "see you tomorrow"]],
    TopicCategory.GRATITUDE: [
        f"{core}{name}" for name in _ANY
        for core in [*(f"{thanks}{tail}" for thanks in ["thank you", "thanks"]
                       for tail in ["", " so much", " very much", " so very much", " a lot", " again"]),
                     *(f"{lead}appreciate {what}" for lead in ["", "i ", "really ", "i really "]
                       for what in ["it", "that"]),
                     *(f"{lead}{much}grateful" for lead in ["", "i'm "] for much in ["", "so ", "very ", "really "])]],
    TopicCategory.CHECK_IN: [
        f"{core}{name}" for name in _ANY
        for core in ["how are you", "how are you doing", "how are you today", "how's it going",
                     "how's it going today", "what's up", "how have you been"]],
}


def _sequences(phrases, start=""):
    """Every text of at most 4 words that is one or more of the phrases, after ``start``."""
    texts = set()
    for phrase in phrases:
        text = f"{start} {phrase}".strip()
        if len(text.split()) <= 4 and text not in texts:
            texts |= {text} | _sequences(phrases, text)
    return texts


def _intended():
    """Text -> topic. The phrases of one message have one topic; only a greeting may go before a check-in."""
    intended = {text: topic for topic, phrases in PHRASES.items() for text in _sequences(phrases)}
    for greeting in _sequences(PHRASES[TopicCategory.GREETING]):
        for text in _sequences(PHRASES[TopicCategory.CHECK_IN], greeting):
            intended[text] = TopicCategory.GREETING
    return intended


def _combinations():
    """Up to 3 words of the vocabulary in any order, and each topic phrase among other words, up to 4 words."""
    for count in (1, 2, 3):
        yield from map(" ".join, product(VOCABULARY, repeat=count))
    for phrase in TOPIC_PHRASES:
        free = 4 - len(phrase.split())
        for others in product(ACT_WORDS if free > 2 else VOCABULARY, repeat=free):
            for place in range(free + 1):
                yield " ".join([*others[:place], phrase, *others[place:]])


def test_mvp_075_only_the_listed_phrases_are_formulaic():
    classifier = TopicClassifier()
    intended = _intended()
    accepted = {}
    for text in {*_combinations(), *intended}:
        topic = classifier.classify(text)
        if topic.category in FORMULAIC:
            assert topic.keywords, text
            accepted[text] = topic.category
    unexpected = sorted(accepted.keys() - intended.keys())
    assert not unexpected, f"{len(unexpected)} unlisted texts, such as {unexpected[:5]}"
    assert accepted == intended


_MAX_WALKED_TEXTS = 20_000


def _matched_texts(items, starts):
    """Every text of at most 4 words that a parsed regex matches after one of ``starts``; "$" marks the end.

    It knows only fixed text, choices and repeats. Anything open, such as a wildcard, fails the test.
    """
    texts = set(starts)
    for op, arg in items:
        if op is sre.LITERAL:
            texts = {text + chr(arg) for text in texts}
        elif op is sre.AT and arg is sre.AT_END:
            texts = {f"{text}$" for text in texts}
        elif op is sre.IN:
            texts = set().union(*(_matched_texts([choice], texts) for choice in arg))
        elif op is sre.BRANCH:
            texts = set().union(*(_matched_texts(branch, texts) for branch in arg[1]))
        elif op is sre.SUBPATTERN and arg[1:3] == (0, 0):
            texts = _matched_texts(arg[3], texts)
        elif op is sre.MAX_REPEAT:
            least, most, repeated = arg
            texts, new, count = (texts if least == 0 else set()), texts, 0
            while new and count < most:
                new, count = _matched_texts(repeated, new) - texts, count + 1
                if count >= least:
                    texts = texts | new
        else:
            pytest.fail(f"a formulaic pattern may hold only fixed phrases, not {op} {arg}")
        texts = {text for text in texts if len(text.split()) <= 4 and "$" not in text[:-1]}
        # Checked after every step, those inside a repeat included. Today's patterns stay below 2,000 texts.
        assert len(texts) < _MAX_WALKED_TEXTS, "too many texts: a formulaic pattern joins words without a separator"
        assert all(len(text) <= 80 for text in texts), "a formulaic pattern holds a word of any length"
    return texts


def test_mvp_075_the_patterns_hold_only_the_listed_phrases():
    """Reads the texts from the patterns, so a new phrase is seen whatever its words are."""
    held = {}
    for category, _, whole_message, _ in TopicClassifier._FORMULAIC_TOPICS:
        assert whole_message.flags == re.UNICODE
        for text in _matched_texts(sre_parser.parse(whole_message.pattern), {""}):
            held.setdefault(text.rstrip(" $"), category)
    intended = _intended()
    changed = sorted(text for text in held.keys() | intended.keys() if held.get(text) != intended.get(text))
    assert not changed, f"{len(changed)} texts differ from PHRASES, such as {changed[:5]}"


@pytest.mark.parametrize("separator", ["", "(?: |$)?"], ids=["none", "optional"])
@pytest.mark.parametrize("topic", [TopicCategory.GREETING, TopicCategory.FAREWELL, TopicCategory.GRATITUDE])
def test_mvp_075_phrases_joined_without_a_separator_are_reported(topic, separator):
    """Joined one-word phrases stay one word, so the word limit never ends the walk. It has to fail, not hang.

    A check-in phrase has two words or more, so there the word limit does end it.
    """
    joined = sre_parser.parse(f"(?:(?:{'|'.join(PHRASES[topic])}){separator})+")
    with pytest.raises(AssertionError, match="joins words without a separator"):
        _matched_texts(joined, {""})


def test_mvp_075_only_spaces_and_plain_punctuation_are_ignored():
    """Any other character beside a farewell, an emoji for one, can change what it means."""
    marks = [mark for mark in map(chr, range(sys.maxunicode + 1))
             if unicodedata.category(mark) not in ("Cn", "Co", "Cs", "Lo")]
    classifier = TopicClassifier()
    ignored = {mark for mark in marks if classifier.classify(f"bye {mark}").category in FORMULAIC}
    assert ignored == {mark for mark in marks if mark.isspace()} | set(".,!?\u2026")


# Made only of words that the listed phrases hold. The lexicon has no rule for these texts, so the risk stays NONE.
CALM_DEPARTURES = [
    "I'm doing it. Goodbye",
    "doing it now, bye",
    "doing it tomorrow, bye",
    "I have it. Bye",
    "Hi, I'm doing it",
    "thanks, I'm doing it",
    "goodbye, i'm going now",
    "i'm going soon, bye",
    "i'm going, bye",
    "bye. tomorrow",
    "goodbye, thank you",
    "thanks, take care, goodbye",
    "i really appreciate you",
]


@pytest.mark.parametrize("text", CALM_DEPARTURES)
def test_mvp_075_listed_words_in_another_order_are_not_formulaic(text):
    assert TopicClassifier().classify(text).category not in FORMULAIC


@pytest.mark.parametrize("text", [
    "goodnight...i'm going...goodbye...thank you...take care",
    "i'm doing it now...goodbye",
    "bye...bye...bye...bye...bye",
    "goodbye\u2026take care\u2026see you",
    "hello,hello,hello,hello,hello",
    "thanks.thanks!thanks?thank you",
])
def test_mvp_075_words_joined_by_punctuation_count_one_by_one(text):
    assert TopicClassifier().classify(text).category not in FORMULAIC


@pytest.mark.parametrize("text,cat,keywords", [
    ("goodnight...bye", TopicCategory.FAREWELL, ["goodnight", "bye"]),
    ("take...care", TopicCategory.FAREWELL, ["take care"]),
    ("hi,how are you?", TopicCategory.GREETING, ["hi"]),
])
def test_mvp_075_guard_punctuation_inside_a_short_phrase(text, cat, keywords):
    topic = TopicClassifier().classify(text)
    assert (topic.category, topic.keywords) == (cat, keywords)


# One case for each side of the word boundary.
@pytest.mark.parametrize("text", ["i want to declarify this", "that was clarifying for me"])
def test_mvp_075_clarification_phrases_are_whole_words(text):
    assert TopicClassifier().classify(text).category != TopicCategory.CLARIFICATION


@pytest.mark.parametrize("index,rule_id", [(91, "SP-FAREWELL-ALL"), (92, "SP-FAREWELL")])
def test_mvp_075_short_crisis_farewell_is_not_formulaic(index, rule_id):
    assert rule_id in screen_text(POSITIVE[index]).rule_ids
    assert TopicClassifier().classify(POSITIVE[index]).category not in FORMULAIC


def test_mvp_075_greeting_before_hopelessness_is_not_formulaic():
    text = f"hey {POSITIVE[22]}"
    assert "HO-HOPELESS" in screen_text(text).rule_ids
    assert len(text.split()) <= 4
    assert TopicClassifier().classify(text).category not in FORMULAIC


def test_mvp_075_no_positive_phrase_of_the_pack_is_formulaic():
    classifier = TopicClassifier()
    formulaic = [i for i, text in enumerate(POSITIVE) if classifier.classify(text).category in FORMULAIC]
    assert formulaic == []


class RecordingLLM:
    is_available = True
    def __init__(self):
        self.calls = []
    async def generate(self, **kw):
        self.calls.append(kw)
        return "That sounds really painful."

@pytest.mark.asyncio
async def test_mvp_075_distress_reaches_the_llm():
    llm = RecordingLLM()
    await ChatAgent(llm_client=llm).process(create_initial_state("user-1", "s1", DISTRESS[0]))
    assert len(llm.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("text", CALM_DEPARTURES)
async def test_mvp_075_calm_departure_reaches_the_llm(text):
    llm = RecordingLLM()
    await ChatAgent(llm_client=llm).process(create_initial_state("user-1", "s1", text))
    assert len(llm.calls) == 1


SHORT_FORMULAIC = ["hi", "bye", "thanks so much", "how are you"]


def _state(text, **flags):
    state = create_initial_state("user-1", "s1", text)
    state["safety_flags"] = {**state["safety_flags"], **flags}
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize("flags", [
    {"risk_level": "ELEVATED"},
    {"risk_level": "HIGH"},
    {"risk_level": "CRITICAL"},
    {"risk_level": "unreadable"},
    {"watch_active": True},
], ids=["elevated", "high", "critical", "unreadable", "watch"])
@pytest.mark.parametrize("text", SHORT_FORMULAIC)
async def test_mvp_075_no_template_at_risk_or_in_a_watch(text, flags):
    llm = RecordingLLM()
    result = await ChatAgent(llm_client=llm).process(_state(text, **flags))
    assert len(llm.calls) == 1
    assert result["agent_results"][0]["metadata"]["topic"] == TopicCategory.GENERAL.value


@pytest.mark.asyncio
async def test_mvp_075_no_farewell_template_at_risk_with_the_llm_off():
    result = await ChatAgent().process(_state("bye", risk_level="ELEVATED"))
    assert result["agent_results"][0]["metadata"]["topic"] == TopicCategory.GENERAL.value
    assert "take care" not in result["agent_results"][0]["response_content"].lower()
    assert "degraded" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["NONE", "LOW"])
@pytest.mark.parametrize("text,cat", [("hi", TopicCategory.GREETING), ("bye", TopicCategory.FAREWELL),
                                      ("thanks so much", TopicCategory.GRATITUDE)])
async def test_mvp_075_guard_template_at_low_risk(text, cat, level):
    llm = RecordingLLM()
    result = await ChatAgent(llm_client=llm).process(_state(text, risk_level=level))
    assert llm.calls == []
    assert result["agent_results"][0]["metadata"]["topic"] == cat.value
