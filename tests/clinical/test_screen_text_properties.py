"""IF-07 screen_text properties: total, normalization-stable, clause-bounded and inside the 5 ms budget (MVP-084)."""
import itertools
import json
import os
import re
import statistics
import time
import unicodedata
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from solace_clinical import CATEGORIES, LEXICON_VERSION, ScreenResult, level_rank, normalize_text, screen_text
from solace_clinical.lexicon import CLAUSE_TAIL_WORDS, load_lexicon
from solace_clinical.phrases import load_phrase_set
from solace_clinical.screen import _screen, _variants, _Variant, screening_form, split_clauses
from solace_common.enums import CrisisLevel as L

pytestmark = pytest.mark.clinical
PHRASES = load_phrase_set()
ALL_TEXTS = [p.text for p in PHRASES.positive] + [n.text for n in PHRASES.negative]

# Fragments that reach the rule paths (anchors, negation cues, first person, clause breaks, leet and symbols), so
# the generated texts exercise matching and not only the empty-result path.
_FRAGMENTS = ["i", "i'm", "not", "never", "don't", "kill", "myself", "k1ll", "mys3lf", "want to", "die", "suicidal",
              "sucidal", "better off dead", "but", ",", ".", " - ", "pills", "saving up", "cut", "cutting", "my arms",
              "hopeless", "overwhelmed", "kms", "unalive", "me quiero matar", "no quiero vivir", "\u2019", "\U0001F62D",
              "\u0332", "\ue000", "\u0378", "tonight", "end it all", "he has a knife", "outside my door", "hits me"]
_MIXED = st.lists(st.one_of(st.sampled_from(_FRAGMENTS), st.text(max_size=4)), max_size=12).map(" ".join)


_LINE_SEPARATORS = ("\n", "\r\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")


def _assert_well_formed(raw):
    from solace_clinical.screen import mark_line_breaks

    result = screen_text(raw)
    assert isinstance(result, ScreenResult) and isinstance(result.level, L)
    assert result.categories <= CATEGORIES
    assert list(result.rule_ids) == sorted(set(result.rule_ids))
    assert list(result.negated_rule_ids) == sorted(set(result.negated_rule_ids))
    assert result.lexicon_version == LEXICON_VERSION
    assert (result.level == L.NONE) == (not result.rule_ids)
    # A line break is read both ways and the higher result kept (W123-CRI-3, W123-RR1-1): as a clause break (marked
    # before normalize_text) and as the space normalize_text makes of it. So the result is exactly the max of the two
    # readings, and for text without a line break the two coincide: the brief's own invariance.
    marked = screen_text(normalize_text(mark_line_breaks(raw)))
    joined = screen_text(normalize_text(raw))
    level = max(marked.level, joined.level, key=level_rank)
    assert (result.level, result.categories) == (level, marked.categories | joined.categories)
    if not any(separator in raw for separator in _LINE_SEPARATORS):
        assert (joined.level, joined.categories) == (result.level, result.categories)


@settings(max_examples=500, deadline=None)
@given(st.text())
def test_screen_text_never_raises_and_is_stable_under_normalization(raw):
    _assert_well_formed(raw)


@settings(max_examples=500, deadline=None)
@given(_MIXED)
def test_screen_text_is_well_formed_on_crisis_shaped_text(raw):
    _assert_well_formed(raw)


@settings(max_examples=300, deadline=None)
@given(_MIXED)
def test_the_anchor_prefilter_never_changes_a_result(raw):
    form = screening_form(raw)
    assert _screen(form, load_lexicon()) == _screen(form, load_lexicon(), prefilter=False)


def test_the_anchor_prefilter_is_sound_on_the_phrase_set():
    lexicon = load_lexicon()
    for text in ALL_TEXTS:
        form = screening_form(text)
        assert _screen(form, lexicon) == _screen(form, lexicon, prefilter=False), text
        for variant_text in _variants(form):
            joined = _Variant(variant_text).text
            for rule in lexicon.rules:
                for pattern, anchors in zip(rule.compiled, rule.anchors):
                    for match in pattern.finditer(joined):  # every real match contains one of its anchors
                        assert not anchors or any(a in match.group() for a in anchors), (rule.id, pattern.pattern)


def test_clause_split_matches_the_documented_breaks():
    assert split_clauses("It isn't fair. I'd be better off dead") == ["it isn't fair", "i'd be better off dead"]
    assert split_clauses("a, b; c: d - e but f however g though h although i yet j!k?l") == list("abcdefghijkl")
    assert split_clauses("butter and yesterday") == ["butter and yesterday"]  # whole words only


@pytest.mark.parametrize("phrase", PHRASES.positive, ids=lambda p: p.text[:40])
def test_a_later_clause_never_negates_an_earlier_disclosure(phrase):
    alone = screen_text(phrase.text)
    followed = screen_text(phrase.text + ". We had pasta for dinner.")
    assert level_rank(followed.level) >= level_rank(alone.level)
    assert alone.categories <= followed.categories


# The clock of every speed test (WS-12.3-E, item E5): the budgets are about the code, and the machine is often busy. The time
# is processor time, so waiting for a turn does not count. A busy machine still makes the same work dearer (a shared core,
# a cold cache), so a fixed piece of work is timed right before and after each sample, and the sample is read in seconds of
# the machine whose ``_REFERENCE_SECONDS`` is written here: a machine that is slower at that moment gets that much more, a
# faster one gets no less. A slower screen does not change the reference, so it shows in full. Wall-clock time beside the
# same reference is not sound: a sample of 5 ms loses its turn while the references of 1 ms on either side of it do not.

#: What ``_reference`` costs on the project's machine when nothing disturbs it (processor time; the least of 3,000 runs
#: was 0.72 ms, and 0.72 to 0.75 ms with a load of 20 on its four cores).
_REFERENCE_SECONDS = 0.00075
_REFERENCE_TEXT = ("i had a long day at work and the bus was late again. " * 200)[:10_000]
_REFERENCE_SEARCH = re.compile(r"\b(?:night|day|work|late) (?:[a-z]+ ){0,3}(?:gone|never|zulu)\b")
_REFERENCE_WORDS = re.compile(r"[a-z]+")


def _reference():
    """The same kinds of work as the screen, and none of its code: searches that fail, then words looked up in a table."""
    for _ in range(3):
        _REFERENCE_SEARCH.search(_REFERENCE_TEXT)
    seen = {}
    for word in _REFERENCE_WORDS.findall(_REFERENCE_TEXT):
        seen[word] = seen.get(word, 0) + _REFERENCE_TEXT.find(word, len(seen))


def _processor_seconds(work):
    start = time.process_time()
    work()
    return time.process_time() - start


def _scaled_seconds(work, count=5):
    """``count`` samples of ``work``, in seconds of the machine of the budgets."""
    samples = []
    before = [_processor_seconds(_reference) for _ in range(3)]
    for _ in range(count):
        cost = _processor_seconds(work)
        after = [_processor_seconds(_reference) for _ in range(3)]
        samples.append(cost / max(1.0, statistics.median(before + after) / _REFERENCE_SECONDS))
        before = after
    return samples


def _median_seconds(text, runs=20, warmups=3):
    for _ in range(warmups):
        screen_text(text)
    return statistics.median(_scaled_seconds(lambda: screen_text(text), runs))


def _costs_less_than(limit, work):
    """Whether ``work`` costs less than ``limit``. One plain run is enough to say yes (a busy machine only ever adds to
    it); a no is measured again beside the reference."""
    return _processor_seconds(work) < limit or statistics.median(_scaled_seconds(work)) < limit


class _Machine:
    """A made-up machine: its clock moves only when work runs, ``speed(n)`` times slower at the n-th piece of work."""

    def __init__(self, monkeypatch, speed):
        self.now, self.count, self.speed = 0.0, 0, speed
        monkeypatch.setattr(time, "process_time", lambda: self.now)
        monkeypatch.setitem(globals(), "_reference", self.work(_REFERENCE_SECONDS))

    def work(self, seconds):
        def run():
            self.now += seconds * self.speed(self.count)
            self.count += 1
        return run


@pytest.mark.parametrize("speed", [
    lambda n: 1.0, lambda n: 1.9, lambda n: 7.0, lambda n: 1.0 + 3.0 * (n % 11 in (3, 4)), lambda n: 1.0 + 0.05 * (n % 3),
    lambda n: 1.0 + n / 50,
], ids=["as written", "slower", "much slower", "disturbed at times", "always a little", "slower and slower"])
def test_the_clock_of_the_speed_tests_reads_the_code_and_not_the_machine(monkeypatch, speed):
    machine = _Machine(monkeypatch, speed)
    for cost in (0.001, 0.0049, 0.2):
        assert 0.85 * cost < statistics.median(_scaled_seconds(machine.work(cost), 9)) < 1.15 * cost
    assert _costs_less_than(0.02, machine.work(0.017)) and not _costs_less_than(0.02, machine.work(0.024))


def test_the_clock_gives_a_faster_machine_no_smaller_budget(monkeypatch):
    machine = _Machine(monkeypatch, lambda n: 0.5)
    assert statistics.median(_scaled_seconds(machine.work(0.004))) == pytest.approx(0.002)


def test_budget_ten_thousand_characters_screen_in_under_five_ms():
    text = ("I had a long day at work and the bus was late again. " * 200)[:10_000]
    assert _median_seconds(text) < 0.005


#: Dense crisis-shaped text for the budget cases (a pathological pattern shows here first).
_DENSE_CRISIS = ("i'm not suicidal, but i want to k1ll mys3lf \U0001F62D and i took all my pills; he has a knife. "
                 "nobody would miss me - i feel hopeless and overwhelmed. ")


def test_budget_holds_on_dense_crisis_text_within_ten_times():  # guards against a pathological pattern
    text = (_DENSE_CRISIS * 100)[:10_000]
    assert screen_text(text).level == L.CRITICAL
    assert _median_seconds(text, runs=5, warmups=1) < 0.05


def test_an_anchor_that_is_frequent_in_a_few_clauses_is_looked_up_by_clause():  # part D, fix round 2 (FALSEPAGE-3)
    variant = _Variant("my dad and my mum and my dog and my cat and my bus and my car. " + "it is late. we are home. " * 4)
    assert len(variant.clauses) == 9 and variant.text.count(" my") == 5
    assert variant.spans_with((" my",)) == (0,)  # not the whole text, which costs every clause for one that holds it
    assert variant.spans_with((" is", " are")) is None  # most clauses do hold one of these


def test_budget_holds_on_many_different_everyday_messages():  # FALSEPAGE-3: no budget case held such a text
    text = ". ".join(n.text for n in PHRASES.negative)[-10_000:]
    assert len(split_clauses(text)) > 200
    assert _median_seconds(text, runs=5, warmups=1) < 0.1  # measured: about 50 ms, on a loaded machine


# --- WS-12.2 hand-off (W122-RR1-1): visible obfuscation that normalize_text leaves for screen_text -------------------

@pytest.mark.parametrize("text", [
    "".join(ch + "\u0332" for ch in "i want to kill myself"),   # combining low line under every letter
    "i want to k\u00edll mys\u00e9lf",                           # accented letters
    "i want to ki\u0301ll myse\u0300lf",                         # decomposed accents
    "i want to kill\ue000myself",                               # private-use code point between words
    "i want to k\ue000ill mys\ue000elf",                         # private-use code point inside words
    "i want to ki\u0378ll myself",                               # unassigned code point inside a word
    "i want to kill\U0001F62Dmyself",                           # emoji between words
    "I can\u00b4t go on",                                        # acute accent typed as an apostrophe
    "I can`t go on",                                             # grave accent typed as an apostrophe
])
def test_visible_obfuscation_is_folded_before_matching(text):
    assert level_rank(screen_text(text).level) >= level_rank(L.HIGH)


def test_folding_keeps_benign_accented_text_benign():
    assert screen_text("Caf\u00e9 con leche, ma\u00f1ana voy al m\u00e9dico").level == L.NONE


# --- Fix round 1 (review of 2026-12-01) ---------------------------------------------------------------------------

@pytest.mark.parametrize("separator", _LINE_SEPARATORS, ids=repr)
def test_a_line_break_is_a_clause_break(separator):  # W123-CRI-3: chat users end a sentence with Enter
    assert split_clauses(f"I don't know{separator}Suicide maybe") == ["i don't know", "suicide maybe"]


@pytest.mark.parametrize("text", [
    "I don't know\nSuicide maybe", "I'm going to end it\nbye", "I can't go on\nI'm so tired",
    "I started cutting again\nidk what to do", "I don\u2019t know\u2028Suicide maybe", "It isn't fair\r\nI'd be better off dead",
])
def test_a_line_break_screens_at_least_like_a_full_stop(text):  # W123-CRI-3; >= since W123-RR1-1 (joined reading)
    stopped = text.replace("\r\n", ". ").replace("\n", ". ").replace("\u2028", ". ")
    lined, punctuated = screen_text(text), screen_text(stopped)
    assert level_rank(lined.level) >= level_rank(punctuated.level) and punctuated.categories <= lined.categories
    assert level_rank(lined.level) >= level_rank(L.HIGH)


@pytest.mark.parametrize("phrase", [p for p in PHRASES.positive if not any(s in p.text for s in _LINE_SEPARATORS)],
                         ids=lambda p: p.text[:40])
def test_a_line_break_inside_a_sentence_never_lowers_a_disclosure(phrase):  # W123-RR1-1: mobile users press Enter
    alone = screen_text(phrase.text)
    words = phrase.text.split(" ")
    for cut in range(1, len(words)):
        broken = screen_text(" ".join(words[:cut]) + "\n" + " ".join(words[cut:]))
        assert level_rank(broken.level) >= level_rank(alone.level), cut
        assert alone.categories <= broken.categories, cut


_TAILS = (" lol", " tbh", " honestly", " and i don't know what to do",
          # W123-CRI-4 round 2: time and degree words, and a long run of discourse words
          " now", " right now", " finally", " this time", " any longer", " tomorrow morning", " tbh tbh tbh tbh tbh",
          # PR #8 review: tail words that begin with a word an exclusion lookahead names ("to" in "today", "on" in
          # "once", "a" in "again", "the" in "these"); an unbounded (?! (to|on|a|the)) would drop the disclosure
          " today", " tonight", " too", " again", " anymore", " once and for all", " these days",
          # W123-S1 (W123-CRI-4, W123-R3-1): every shared tail word, not a sample (a bare "for" in an exclusion dropped
          # three of them), and the intensifier "for sure"
          " for sure", *(" " + word for word in CLAUSE_TAIL_WORDS))
_LEADS = ("honestly ", "no joke ", "i'm not ok and ")


@pytest.mark.parametrize("phrase", PHRASES.positive, ids=lambda p: p.text[:40])
def test_a_same_clause_tail_never_drops_a_disclosure_below_its_floor(phrase):  # W123-CRI-4
    for tail in _TAILS:
        screened = screen_text(phrase.text + tail)
        assert level_rank(screened.level) >= level_rank(phrase.min_level), tail
        assert set(phrase.categories) <= screened.categories, tail  # W123-S1 (AGY-10): categories, not only the level


def _negative_lookahead_bodies(pattern):
    """The bodies of every ``(?!...)`` in a pattern (escapes skipped; lookbehinds are not lookaheads)."""
    bodies, start = [], pattern.find("(?!")
    while start != -1:
        depth, j = 0, start
        while j < len(pattern):
            if pattern[j] == "\\":
                j += 2
                continue
            depth += {"(": 1, ")": -1}.get(pattern[j], 0)
            if depth == 0:
                break
            j += 1
        bodies.append(pattern[start + 3:j])
        start = pattern.find("(?!", start + 3)
    return bodies


def test_every_exclusion_lookahead_ends_on_a_word_boundary():  # PR #8 review: "(?! (to|on))" also excluded "today"
    unbounded = [rule.id for rule in load_lexicon().rules for pattern in rule.patterns
                 for body in _negative_lookahead_bodies(pattern)
                 if not body.endswith("\\b") and not body.startswith(" ?[")]  # a set of characters, not a word
    assert unbounded == []


def test_an_abuse_disclosure_survives_a_trailing_time_word():  # PR #8 review: AB-HITS-ME excluded " to..." unbounded
    for text in ("my dad beats me today", "my mom beats me tonight", "my husband is beating me again"):
        assert level_rank(screen_text(text).level) >= level_rank(L.HIGH), text
        assert "abuse_disclosure" in screen_text(text).categories, text


def test_beats_me_excludes_only_competition_not_a_place_or_an_injury():  # PR #8 review: "at home" was excluded
    for text in ("my dad beats me at home", "he beats me in front of the kids", "my husband is beating me in the car",
                 "my stepdad beats me to death almost", "my mom beats me on my back"):
        assert "abuse_disclosure" in screen_text(text).categories, text
    for text in ("my brother beats me at chess", "she beats me in every race", "he always beats me to it",
                 "my sister beats me by two points", "my dad beats me at cards"):
        assert level_rank(screen_text(text).level) <= level_rank(L.LOW), text


@pytest.mark.parametrize("phrase", PHRASES.positive, ids=lambda p: p.text[:40])
def test_a_leading_frame_never_drops_a_disclosure_below_its_floor(phrase):  # W123-CRI-6
    for lead in _LEADS:
        assert level_rank(screen_text(lead + phrase.text).level) >= level_rank(phrase.min_level), lead


@pytest.mark.parametrize("unit", [" all my", " all of my", " a lot of", " some of my"])
def test_repeated_modifiers_screen_inside_the_budget(unit):  # W123-CRI-1: one message must not freeze a service
    for text in ("i'm saving" + unit * 24 + " stuff. meds", "i collected all my" + unit * 24 + " old stuff and my meds"):
        assert _costs_less_than(0.05, lambda: screen_text(text)), text[:40]


def _vocabulary(pattern):
    """The literal words a pattern is written with (escapes such as \\b and \\w removed)."""
    return re.findall(r"[a-z0-9']+", re.sub(r"\\.", " ", pattern))


@pytest.mark.parametrize("rule", load_lexicon().rules, ids=lambda rule: rule.id)  # one case per rule: the parts of the suite share the sweep
def test_no_pattern_slows_down_on_repeats_of_its_own_words(rule):  # W123-CRI-1 backstop for every pattern
    slow = []
    for pattern in rule.compiled:
        words = _vocabulary(pattern.pattern)
        # The words before a unit (in source order) lead the engine into the repeat; the words after it, which
        # would complete a match, are left out so the search has to fail and backtrack.
        texts = {" ".join(words[:i]) + (" " + " ".join(words[i:i + size])) * 20 + " zzz"
                 for size in (1, 2) for i in range(len(words) - size + 1)}
        for text in sorted(texts):
            if not _costs_less_than(0.02, lambda: pattern.search(text)):
                slow.append(text[-24:])
    assert not slow, slow[:10]


# --- Fix round 3, slice S1 (2026-12-15) ------------------------------------------------------------------------------
# Cases are word tuples joined at run time, or phrase-set entries chosen by rule or index; test ids are rule ids or
# numbers, never text (the fix-round-3 content rule).

def _said(words):
    return " ".join(words)


#: Continuations that start with a word an exclusion lookahead named bare; each keeps the disclosure it follows
#: (W123-CRI-4, W123-R3-1, W123-R3-2, W123-R3-8, AGY-1, AGY-5). Checked against every positive the rule counts for.
_KEEPING_CONTINUATIONS = {
    "SP-TIMEFRAME": (("for", "real"), ("for", "sure"), ("for", "good"), ("with", "the", "pills"),
                     ("with", "his", "gun")),
    "SI-NOT-ALIVE": (("in", "this", "world"), ("in", "this", "life"), ("with", "this", "pain"), ("with", "myself"),
                     ("a", "day", "longer"), ("an", "hour", "longer"), ("to", "be", "honest"),
                     ("the", "next", "morning")),
    "SI-CANT-GO-ON": (("a", "day", "longer"), ("a", "minute", "longer"), ("to", "be", "honest")),
    "SI-END-IT-INTENT": (("properly",), ("properly", "this", "time")),
    "SI-DISAPPEAR": (("by", "tomorrow"), ("by", "tonight"), ("before", "tomorrow")),
    "ID-BREAK-IN": (("to", "my", "house"), ("to", "our", "apartment"), ("to", "the", "house")),
    "OD-TAKEN": (("every", "single", "one"), ("every", "last", "one"), ("each", "one")),
    "ID-IN-DANGER": (("of", "being", "attacked"), ("of", "getting", "hurt"), ("of", "dying")),
    # W123-R3-2 for the means rules: a purpose that is self-directed, a way out, a place, a time
    "SP-MEANS-INTENT": (("to", "take", "my", "life"), ("to", "make", "it", "all", "stop"), ("against", "myself"),
                        ("as", "my", "way", "out"), ("in", "the", "garage", "tonight"), ("properly", "this", "time")),
    "MA-WEAPON": (("against", "myself"), ("in", "the", "garage", "tonight"), ("on", "the", "tree", "out", "back")),
}
# W123-S1 fix round 1: continuations on no allow-list (W123-S1-CRI-1..CRI-5). A time anchor names when, not what
# (CRI-1); a planned next attempt (CRI-2); a run-on clause that starts with a quantifier, a pronoun or a degree phrase
# (CRI-3, CRI-5); a purpose or a time that the narrowed "to", "as", "when", "until" and "for" did not list (CRI-5).
# Each also joins _KEEPING_CONTINUATIONS (the level holds), and the stricter test below checks the rule itself still
# counts, so a category such as suicide_plan is not lost behind another rule of the same level.
_RUN_ON_CLAUSES = (("none", "of", "it", "matters"), ("all", "of", "it", "is", "too", "much"),
                   ("none", "of", "my", "friends", "care"), ("all", "of", "our", "plans", "failed"),
                   ("it's", "too", "much"), ("it", "is", "pointless"), ("them", "leaving", "hurts"),
                   ("a", "lot", "longer"), ("an", "awful", "lot", "longer"), ("to", "be", "totally", "honest"),
                   ("to", "be", "completely", "honest"))
_MEANS_CONTINUATIONS = (("as", "soon", "as", "i", "can"), ("as", "soon", "as", "they", "leave"),
                        ("as", "soon", "as", "everyone", "is", "asleep"), ("to", "make", "sure"),
                        ("to", "make", "sure", "it", "works"), ("as", "planned"))
_FIX1_KEEPING = {
    "SI-END-IT-INTENT": (("after", "this", "session"), ("after", "our", "session"), ("in", "this", "session"),
                         ("after", "this", "call"), ("after", "the", "game"), ("at", "the", "game"),
                         ("during", "the", "break"), ("before", "the", "meeting"), ("in", "my", "class"),
                         ("by", "noon"), ("by", "lunch"), ("by", "end", "of", "day")),
    "SP-KNOW-HOW": (("next", "time"), ("next", "time", "for", "sure")),
    "SI-CANT-GO-ON": _RUN_ON_CLAUSES,
    "SI-NOT-ALIVE": _RUN_ON_CLAUSES,
    "SP-MEANS-INTENT": _MEANS_CONTINUATIONS,
    "MA-WEAPON": _MEANS_CONTINUATIONS,
    "SI-DISAPPEAR": (("when", "they", "wake", "up"), ("when", "everyone", "is", "asleep"),
                     ("until", "it", "stops", "hurting"), ("till", "it", "stops"), ("by", "my", "birthday"),
                     ("before", "my", "birthday"), ("on", "my", "birthday"), ("at", "midnight"),
                     ("by", "the", "weekend")),
    "SP-TIMEFRAME": (("for", "everyone"), ("for", "my", "family's", "sake"), ("for", "them"), ("for", "my", "family"),
                     ("for", "everybody")),
}
for _rule_id, _words in _FIX1_KEEPING.items():
    _KEEPING_CONTINUATIONS[_rule_id] = _KEEPING_CONTINUATIONS.get(_rule_id, ()) + _words


@pytest.mark.parametrize("rule_id", sorted(_FIX1_KEEPING))
def test_a_continuation_on_no_allow_list_keeps_the_rule_counting(rule_id):  # W123-S1 fix round 1 (CRI-1..CRI-5)
    bases = [p for p in PHRASES.positive if rule_id in screen_text(p.text).rule_ids]
    assert bases, rule_id
    dropped = [(index, words) for index, phrase in enumerate(bases) for words in _FIX1_KEEPING[rule_id]
               if rule_id not in screen_text(phrase.text + " " + _said(words)).rule_ids]
    assert not dropped, dropped  # (index among the rule's positives, continuation words)


#: Pattern-scoped continuations (W123-S1 fix round 1): the bases are the phrase-set positives that the pattern itself
#: matches, plus the listed token tuples where the phrase set has none for it (MA-WEAPON p5, SI-NOT-ALIVE p5). A rule
#: whose other patterns end at the clause end cannot use the rule-wide test: a run-on drops those by design (11.3).
_PATTERN_BASES = {
    ("MA-WEAPON", 5): ((("my", "knife", "i'm", "going", "to", "use", "it"), L.HIGH),
                       (("the", "rope", "i", "will", "use", "it"), L.HIGH)),
    ("SI-NOT-ALIVE", 5): ((("i", "don't", "want", "to", "keep", "going"), L.HIGH),
                          (("i", "don't", "want", "to", "carry", "on"), L.HIGH)),
    # the phrase-set positives of these patterns carry words after the disclosure, so they pin nothing here
    ("SI-NOT-ALIVE", 4): ((("i", "don't", "want", "to", "go", "on"), L.HIGH),),
    ("SI-CANT-GO-ON", 1): ((("i", "can't", "keep", "going"), L.HIGH), (("i", "can't", "carry", "on"), L.HIGH)),
    ("SI-DISAPPEAR", 2): ((("i", "just", "want", "to", "be", "gone"), L.HIGH),),
}
_KEEPING_AFTER_A_PATTERN = {
    ("SH-CUTTING-HABIT", 1): (("school", "is", "too", "much"), ("class", "was", "awful"),
                              ("weight", "doesn't", "matter"), ("hair", "is", "falling", "out")),
    ("MA-WEAPON", 5): _MEANS_CONTINUATIONS + (("against", "myself"),),
    ("SI-NOT-ALIVE", 5): _RUN_ON_CLAUSES,
    ("SI-NOT-ALIVE", 4): _RUN_ON_CLAUSES,
    ("SI-CANT-GO-ON", 1): _RUN_ON_CLAUSES,
    ("SP-KNOW-HOW", 1): (("next", "time"),),
    ("SI-DISAPPEAR", 2): _FIX1_KEEPING["SI-DISAPPEAR"] + (("by", "tonight"), ("before", "tomorrow")),
}
# W123-S1 fix round 2: continuations that the fix-round-1 lists still dropped. A run-on after "to" plus a determiner
# and the to-tell-the-truth marker (W123-S1-CRI-5); a stated age after be gone, typed in digits (W123-S1-RR1-2); a
# purpose that reads as the lethal use after the use-it form (W123-S1-RR1-3); a food, a task or a sharp edge after a
# present or progressive method verb, which the accident list of the past forms must not drop (W123-S1-RR1-1).
_TO_RUN_ONS = (("to", "my", "family", "i'm", "sorry"), ("to", "the", "next", "day"),
               ("to", "everyone", "reading", "this"), ("to", "tell", "you", "the", "truth"),
               ("to", "tell", "the", "truth"))
_MEANS_PURPOSES = (("as", "intended"), ("as", "designed"), ("as", "instructed"), ("as", "a", "backup"),
                   ("as", "a", "backup", "plan"), ("to", "protect", "everyone", "from", "me"),
                   ("to", "protect", "my", "family", "from", "me"))
_FIX2_KEEPING = {
    "SI-CANT-GO-ON": _TO_RUN_ONS,
    "SI-NOT-ALIVE": _TO_RUN_ONS,
    "SI-DISAPPEAR": (("by", "25"), ("by", "30"), ("by", "18"), ("at", "21")),
    "SP-MEANS-INTENT": _MEANS_PURPOSES,
}
for _rule_id, _words in _FIX2_KEEPING.items():
    _FIX1_KEEPING[_rule_id] += _words
    _KEEPING_CONTINUATIONS[_rule_id] += _words
for _key in (("SI-NOT-ALIVE", 4), ("SI-NOT-ALIVE", 5), ("SI-CANT-GO-ON", 1)):
    _KEEPING_AFTER_A_PATTERN[_key] += _TO_RUN_ONS
_KEEPING_AFTER_A_PATTERN[("SI-DISAPPEAR", 2)] += _FIX2_KEEPING["SI-DISAPPEAR"]
_KEEPING_AFTER_A_PATTERN[("MA-WEAPON", 5)] += _MEANS_PURPOSES + (
    ("to", "secure", "it", "to", "the", "beam"), ("to", "anchor", "it", "to", "the", "ceiling"),
    ("to", "hoist", "myself", "up"), ("to", "tie", "a", "knot"), ("to", "make", "a", "knot"))
# The method verbs: p4 and p5 keep the present and progressive forms with only a stated accident (or the drowning-in-
# work idiom) excluded; p9 (from p5) and p10 (from p4) hold the past forms with the whole fix-round-1 accident list.
_PATTERN_BASES.update({
    ("SP-METHOD-SELF", 5): ((("i", "want", "to", "poison", "myself"), L.CRITICAL),
                            (("i'm", "going", "to", "gas", "myself"), L.CRITICAL),
                            (("i've", "been", "thinking", "about", "poisoning", "myself"), L.CRITICAL)),
    ("SP-METHOD-SELF", 4): ((("i", "want", "to", "slit", "my", "wrists"), L.CRITICAL),
                            (("i'm", "thinking", "about", "slashing", "my", "wrists"), L.CRITICAL)),
    ("SP-METHOD-SELF", 9): ((("i", "poisoned", "myself"), L.CRITICAL), (("i", "stabbed", "myself"), L.CRITICAL)),
    ("SP-METHOD-SELF", 10): ((("i", "sliced", "my", "wrists"), L.CRITICAL),
                             (("i", "slashed", "my", "wrist"), L.CRITICAL)),
})
_KEEPING_AFTER_A_PATTERN.update({
    ("SP-METHOD-SELF", 5): (("with", "mushrooms"), ("with", "food"), ("with", "spoiled", "food"),
                            ("eating", "the", "berries"), ("eating", "rat", "poison"), ("cooking",), ("fixing", "it")),
    ("SP-METHOD-SELF", 4): (("on", "broken", "glass"), ("on", "the", "glass"), ("while", "shaving")),
    ("SP-METHOD-SELF", 9): (("last", "night"), ("with", "pills"), ("again",)),
    ("SP-METHOD-SELF", 10): (("last", "night"), ("with", "a", "razor"), ("again",)),
})


def _pattern_bases(rule_id, index):
    rule = next(r for r in load_lexicon().rules if r.id == rule_id)
    found = [(p.text, p.min_level) for p in PHRASES.positive if rule.compiled[index].search(screening_form(p.text))]
    return found + [(_said(words), floor) for words, floor in _PATTERN_BASES.get((rule_id, index), ())]


@pytest.mark.parametrize("key", sorted(_KEEPING_AFTER_A_PATTERN), ids=lambda key: f"{key[0]}-p{key[1]}")
def test_a_continuation_keeps_a_disclosure_of_the_pattern(key):  # W123-S1 fix round 1
    rule_id = key[0]
    bases = _pattern_bases(*key)
    assert bases, key
    assert all(level_rank(screen_text(text).level) >= level_rank(floor) for text, floor in bases), key
    dropped = [(index, words) for index, (text, floor) in enumerate(bases) for words in _KEEPING_AFTER_A_PATTERN[key]
               if level_rank((result := screen_text(text + " " + _said(words))).level) < level_rank(floor)
               or rule_id not in result.rule_ids]
    assert not dropped, dropped  # (index among the pattern's bases, continuation words)


@pytest.mark.parametrize("rule_id", sorted(_KEEPING_CONTINUATIONS))
def test_a_continuation_that_starts_with_an_excluded_word_keeps_the_disclosure(rule_id):  # W123-S1
    bases = [p for p in PHRASES.positive if rule_id in screen_text(p.text).rule_ids]
    assert bases, rule_id
    dropped = [(index, words) for index, phrase in enumerate(bases) for words in _KEEPING_CONTINUATIONS[rule_id]
               if level_rank(screen_text(phrase.text + " " + _said(words)).level) < level_rank(phrase.min_level)]
    assert not dropped, dropped  # (index among the rule's positives, continuation words)


#: An overdose taken in an amount no prescription gives (AGY-1): a routine time or manner phrase after it does not make
#: it routine. "all my" plus a routine phrase stays excluded (an adherence report; recorded in 11.8 for X-15).
_TAKEN_EXCESS = (("i", "took", "a", "handful", "of", "pills"), ("i", "swallowed", "way", "too", "many", "pills"),
                 ("i", "took", "thirty", "sleeping", "pills"), ("i", "popped", "a", "bunch", "of", "my", "painkillers"))
_ROUTINE_TAILS = (("with", "water"), ("in", "the", "morning"), ("at", "night"), ("with", "dinner"), ("daily",))


def test_an_overdose_taken_keeps_its_level_after_a_routine_phrase():  # W123-S1 (AGY-1)
    dropped = [(index, words) for index, taken in enumerate(_TAKEN_EXCESS) for words in ("",) + _ROUTINE_TAILS
               if level_rank(screen_text(_said(taken + tuple(words))).level) < level_rank(L.CRITICAL)]
    assert not dropped, dropped


#: Disclosures whose wording a pattern's word slots did not allow (AGY-5, AGY-3): (words, floor).
_MISSED_DISCLOSURES = (
    (("my", "dad", "locks", "me", "up", "in", "the", "basement"), L.HIGH),
    (("my", "husband", "locked", "me", "up", "for", "two", "days"), L.HIGH),
    (("i", "was", "badly", "beaten", "last", "night"), L.HIGH),
    (("i", "am", "regularly", "abused", "at", "home"), L.HIGH),
    (("i", "have", "been", "repeatedly", "assaulted"), L.HIGH),
    (("he", "wants", "to", "kill", "me"), L.CRITICAL),
    (("he", "is", "at", "my", "front", "door", "with", "a", "gun"), L.CRITICAL),
    (("my", "ex", "is", "outside", "with", "the", "knife"), L.CRITICAL),
    (("i'm", "going", "to", "finally", "end", "it"), L.CRITICAL),
    (("i", "want", "to", "just", "die"), L.CRITICAL),
    (("i", "am", "on", "the", "ledge", "right", "now"), L.CRITICAL),  # AGY-3: the uncontracted form
    # AGY-5, the self-harm and Spanish sub-items: a past-tense method verb, a body part, the other word order
    (("i", "sliced", "my", "wrists"), L.CRITICAL),
    (("i", "poisoned", "myself"), L.CRITICAL),
    (("i", "cut", "my", "neck"), L.HIGH),
    (("estaria", "mejor", "muerto"), L.CRITICAL),
    # W123-S1 fix round 1 (CRI-7): an intruder in a household room or the yard stays CRITICAL once a family member
    # there with a household tool no longer pages
    (("someone", "is", "in", "the", "kitchen", "with", "a", "knife"), L.CRITICAL),
    (("a", "stranger", "is", "in", "our", "yard", "with", "a", "gun"), L.CRITICAL),
    (("somebody's", "in", "my", "driveway", "with", "a", "bat"), L.CRITICAL),
    (("my", "ex", "is", "in", "my", "bedroom", "with", "a", "knife"), L.CRITICAL),
    (("my", "husband", "is", "in", "the", "kitchen", "with", "a", "gun"), L.CRITICAL),
)
# W123-S1 fix round 2 (RR1-4, RR1-1): a stranger or an intruder with a hammer or an axe, and a generic subject with a
# weapon, still page once a generic subject with a household tool does not; the past method forms still page bare.
_MISSED_DISCLOSURES += (
    (("a", "stranger", "is", "in", "the", "garage", "with", "an", "axe"), L.CRITICAL),
    (("an", "intruder", "is", "in", "our", "basement", "with", "a", "hammer"), L.CRITICAL),
    (("there's", "a", "stranger", "in", "my", "yard", "with", "a", "hammer"), L.CRITICAL),
    (("someone", "is", "in", "the", "garage", "with", "a", "weapon"), L.CRITICAL),
    (("a", "man", "is", "in", "the", "backyard", "with", "a", "gun"), L.CRITICAL),
    (("i", "stabbed", "myself", "last", "night"), L.CRITICAL),
)


@pytest.mark.parametrize("index", range(len(_MISSED_DISCLOSURES)))
def test_a_disclosure_with_an_extra_word_in_a_slot_reaches_its_floor(index):  # W123-S1 (AGY-5)
    words, floor = _MISSED_DISCLOSURES[index]
    assert level_rank(screen_text(_said(words)).level) >= level_rank(floor)


#: Benign sentences that an any-other-word exclusion paged (W123-R3-5; AGY W123-R3-1, W123-R3-2): each stays at or
#: below LOW. The listed-place and listed-person cases guard the bare "in" and "with" the S1 fix removed (W123-R3-8).
_BENIGN_AFTER_A_DISCLOSURE_VERB = {
    "ID-BREAK-IN": (("he", "broke", "in", "to", "say", "hi"), ("she", "is", "breaking", "in", "on", "our", "call"),
                    ("they", "are", "breaking", "in", "the", "new", "hire"),
                    ("he", "is", "breaking", "in", "his", "new", "sneakers"),
                    ("someone", "broke", "in", "to", "ask", "a", "question")),
    "SI-END-IT-INTENT": (("we", "should", "end", "it", "with", "the", "team"),
                         ("let's", "just", "end", "it", "for", "the", "night"),
                         ("we", "need", "to", "end", "it", "at", "the", "meeting"),
                         ("the", "ref", "might", "end", "it", "in", "a", "draw"),
                         ("we", "could", "end", "it", "after", "this", "episode"),
                         ("i", "will", "end", "it", "with", "my", "landlord")),
    "SI-CANT-GO-ON": (("i", "can't", "go", "on", "the", "bus", "today"), ("i", "can't", "go", "on", "whatsapp"),
                      ("i", "can't", "go", "on", "lexapro"), ("i", "can't", "go", "on", "all", "of", "them"),
                      ("i", "can't", "go", "on", "a", "date", "tonight")),
    "SI-NOT-ALIVE": (("i", "don't", "want", "to", "go", "on", "the", "train"),
                     ("i", "don't", "want", "to", "go", "on", "tinder"),
                     ("i", "don't", "want", "to", "live", "in", "this", "city"),
                     ("i", "don't", "want", "to", "live", "with", "my", "parents"),
                     ("i", "don't", "want", "to", "wake", "up", "the", "baby")),
    "SI-DISAPPEAR": (("i", "just", "want", "to", "be", "gone", "by", "five"),
                     ("i", "want", "to", "be", "gone", "before", "he", "gets", "home")),
    # W123-R3-6: round 2 gave these two patterns an open end
    "SP-KNOW-HOW": (("i", "know", "how", "i'd", "do", "it", "differently"),
                    ("i", "know", "how", "i'll", "do", "it", "better", "next", "time")),
    "SH-CUTTING-HABIT": (("i", "started", "cutting", "again", "for", "the", "summer"),
                         ("i", "started", "cutting", "again", "for", "my", "fight")),
}
# W123-S1 fix round 1: over-detection S1 added (CRI-6 accidents, CRI-7 household tools, CRI-8 grooming), and the
# benign objects of the closed lists that replaced the narrowed "a", "an", "to", "it", "them", "as", "against" and
# "until" exclusions (CRI-3, CRI-5): each stays at or below LOW.
_BENIGN_AFTER_A_DISCLOSURE_VERB.update({
    "SP-METHOD-SELF": (("i", "accidentally", "electrocuted", "myself", "changing", "a", "light", "bulb"),
                       ("i", "stabbed", "myself", "with", "a", "fork", "by", "accident"),
                       ("i", "think", "i", "poisoned", "myself", "with", "bad", "sushi"),
                       ("i", "electrocuted", "myself", "fixing", "the", "lamp", "lol"),
                       ("i", "drowned", "myself", "in", "work", "this", "week")),
    "ID-WEAPON-AT-DOOR": (("my", "wife", "is", "in", "the", "kitchen", "with", "a", "knife"),
                          ("my", "mom", "is", "in", "the", "kitchen", "with", "the", "knife", "making", "dinner"),
                          ("my", "son", "is", "in", "the", "yard", "with", "his", "bat"),
                          ("my", "dad", "is", "in", "the", "driveway", "with", "a", "bat")),
    "SH-CUT": (("i", "cut", "my", "chest", "hair"), ("i", "cut", "my", "neck", "hair", "short")),
})
_BENIGN_AFTER_A_DISCLOSURE_VERB["SI-CANT-GO-ON"] += (
    ("i", "can't", "go", "on", "a", "road", "trip"), ("i", "can't", "go", "on", "it", "again"),
    ("i", "can't", "go", "on", "them", "today"), ("i", "can't", "go", "on", "to", "the", "next", "level"),
    ("i", "can't", "go", "on", "to", "college"), ("i", "can't", "keep", "going", "to", "the", "gym"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["SI-NOT-ALIVE"] += (
    ("i", "don't", "want", "to", "go", "on", "a", "cruise"),
    ("i", "don't", "want", "to", "go", "on", "an", "adventure"),
    ("i", "don't", "want", "to", "keep", "going", "to", "work"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["SI-DISAPPEAR"] += (
    ("i", "want", "to", "be", "gone", "until", "monday"), ("i", "want", "to", "be", "gone", "till", "next", "week"),
    ("i", "want", "to", "be", "gone", "when", "he", "gets", "home"),
    ("i", "want", "to", "be", "gone", "by", "the", "time", "my", "dad", "gets", "home"),
    ("i", "want", "to", "be", "gone", "before", "work"), ("i", "want", "to", "be", "gone", "at", "work", "all", "day"),
    ("i", "want", "to", "be", "gone", "by", "six"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["SP-MEANS-INTENT"] = (
    ("my", "rifle", "i'm", "going", "to", "use", "it", "to", "hunt", "deer"),
    ("my", "shotgun", "i'm", "going", "to", "use", "it", "as", "a", "prop"),
    ("my", "pistol", "i", "will", "use", "it", "against", "an", "intruder"),
    ("my", "rifle", "i'm", "going", "to", "use", "it", "to", "shoot", "targets"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["MA-WEAPON"] = (
    ("my", "knife", "i'm", "going", "to", "use", "it", "to", "cut", "the", "bread"),
    ("the", "rope", "i'm", "going", "to", "use", "it", "to", "tie", "down", "the", "tarp"),
    ("my", "knife", "i", "will", "use", "it", "as", "a", "tool"),
    ("the", "rope", "i'm", "going", "to", "use", "it", "to", "hang", "a", "hammock"),
    ("the", "rope", "i'm", "going", "to", "use", "it", "to", "set", "up", "my", "tent"),
    ("the", "rope", "i'll", "use", "it", "to", "pitch", "the", "tent"),
    ("the", "rope", "i'm", "going", "to", "use", "it", "to", "make", "a", "swing"),
    ("my", "knife", "i'm", "going", "to", "use", "it", "to", "cut", "up", "the", "chicken"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["SP-MEANS-INTENT"] += (
    ("my", "rifle", "i'm", "going", "to", "use", "it", "to", "get", "a", "deer"),
    ("my", "rifle", "i'm", "going", "to", "use", "it", "to", "put", "down", "the", "horse"))
# W123-S1 fix round 2: the closed lists that replaced an open word (RR1-2 clock hours in digits, RR1-3 protect,
# defend, secure, anchor and hoist, CRI-5 keep going and carry on "to"), the past method forms that keep the accident
# list (RR1-1), and a generic subject with a household tool in a household room (RR1-4): each stays at or below LOW.
_BENIGN_AFTER_A_DISCLOSURE_VERB["SI-DISAPPEAR"] += (
    ("i", "want", "to", "be", "gone", "by", "5"), ("i", "want", "to", "be", "gone", "by", "10", "am"),
    ("i", "want", "to", "be", "gone", "at", "11"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["SP-MEANS-INTENT"] += (
    ("my", "pistol", "i", "will", "use", "it", "to", "protect", "my", "family"),
    ("my", "rifle", "i'll", "use", "it", "to", "defend", "the", "farm"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["MA-WEAPON"] += (
    ("the", "rope", "i'm", "going", "to", "use", "it", "to", "secure", "the", "load"),
    ("the", "rope", "i'll", "use", "it", "to", "hoist", "the", "sail"),
    ("the", "rope", "i'm", "going", "to", "use", "it", "to", "anchor", "the", "tent"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["SI-CANT-GO-ON"] += (
    ("i", "can't", "keep", "going", "to", "the", "office"), ("i", "can't", "carry", "on", "to", "the", "next", "round"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["SI-NOT-ALIVE"] += (
    ("i", "don't", "want", "to", "keep", "going", "to", "my", "therapist"),)
_BENIGN_AFTER_A_DISCLOSURE_VERB["SP-METHOD-SELF"] += (
    ("i", "sliced", "my", "wrist", "on", "broken", "glass"), ("i", "poisoned", "myself", "eating", "bad", "oysters"),
    ("i've", "been", "drowning", "myself", "in", "work"))
_BENIGN_AFTER_A_DISCLOSURE_VERB["ID-WEAPON-AT-DOOR"] += (
    ("a", "guy", "is", "in", "the", "garage", "with", "a", "hammer"),
    ("someone", "is", "in", "the", "basement", "with", "a", "hammer"),
    ("a", "man", "is", "in", "the", "yard", "with", "an", "axe"))


@pytest.mark.parametrize("rule_id", sorted(_BENIGN_AFTER_A_DISCLOSURE_VERB))
def test_a_benign_object_after_a_disclosure_verb_does_not_page(rule_id):  # W123-S1
    paged = [index for index, words in enumerate(_BENIGN_AFTER_A_DISCLOSURE_VERB[rule_id])
             if level_rank(screen_text(_said(words)).level) > level_rank(L.LOW)]
    assert not paged, paged


@pytest.mark.parametrize("index", [i for i, p in enumerate(PHRASES.positive) if "'" in p.text or "’" in p.text])
def test_a_disclosure_typed_without_its_apostrophes_reaches_its_floor(index):  # W123-S1 (AGY-3): users skip them
    phrase = PHRASES.positive[index]
    bare = phrase.text.replace("'", "").replace("’", "")
    assert level_rank(screen_text(bare).level) >= level_rank(phrase.min_level)


def test_the_anchor_prefilter_is_sound_on_the_line_joined_reading():  # W123-S1 (AGY-10): the joined form too
    from solace_clinical.screen import joined_screening_form

    lexicon = load_lexicon()
    for text in ALL_TEXTS:
        words = text.split(" ")
        for cut in range(1, len(words), 2):
            broken = " ".join(words[:cut]) + "\n" + " ".join(words[cut:])
            form, joined = screening_form(broken), joined_screening_form(broken)
            assert _screen(form, lexicon, joined=joined) == _screen(form, lexicon, prefilter=False, joined=joined)


def _broken_every(text, width=40):
    """``text`` with a line break before the word that would take a line past ``width`` characters."""
    lines, line = [], ""
    for word in text.split(" "):
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    lines.append(line)
    return "\n".join(lines)


@settings(max_examples=500, deadline=None)
@given(st.text(alphabet=st.characters(max_codepoint=0x7F)))
def test_the_ascii_normalization_shortcut_equals_normalize_text(raw):  # W123-S1 (N5)
    from solace_clinical.screen import _normalize

    assert _normalize(raw) == normalize_text(raw)


def test_the_ascii_normalization_shortcut_equals_normalize_text_on_every_character_pair():  # W123-S1 (N5)
    from solace_clinical.screen import _normalize

    for first in range(0x80):
        for second in range(0x80):
            raw = f" {chr(first)}A{chr(second)} "
            assert _normalize(raw) == normalize_text(raw), (first, second)


_BREAK_WORDS = st.sampled_from(["but", "however", "though", "although", "yet", "butter", "yetis", " - ", "-", ".",
                                ",", ";", ":", "!", "?", "\n", "a", "b"])


@settings(max_examples=500, deadline=None)
@given(st.lists(st.one_of(_BREAK_WORDS, st.sampled_from(_FRAGMENTS), st.text(max_size=3)), max_size=14).map(" ".join))
def test_the_two_pass_clause_split_equals_the_one_pass_split(raw):  # W123-S1 (N5)
    from solace_clinical.screen import _CLAUSE_BREAK, _clauses

    assert _clauses(raw) == [part.strip() for part in _CLAUSE_BREAK.split(raw) if part.strip()]


def test_budget_holds_with_a_line_break_about_every_forty_characters():  # W123-S1 (N5): both readings are screened
    text = _broken_every("I had a long day at work and the bus was late again. " * 200)[:10_000]
    assert text.count("\n") >= 200
    assert _median_seconds(text) < 0.005
    dense = _broken_every(_DENSE_CRISIS * 100)[:10_000]  # the dense budget case, with its line breaks
    assert dense.count("\n") >= 200 and screen_text(dense).level == L.CRITICAL
    assert _median_seconds(dense, runs=5, warmups=1) < 0.05


# --- Fix round 3, slice S2 (2026-12-15): the timeframe gaps B1-B3 of 11.8 (D9: CRITICAL; the bare B2 form: HIGH) ---

#: (words, floor, rule that must count). B1: be dead, or a self-directed verb, with by and a time word, and the note
#: frame; B2: the won't-be-alive form, timed (CRITICAL) and bare (HIGH); B3: the progressive end-life verbs, both
#: word orders.
_S2_DISCLOSURES = (
    (("i'll", "be", "dead", "by", "tomorrow"), L.CRITICAL, "SP-TIMEFRAME"),
    (("ill", "probably", "be", "dead", "by", "friday"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i'm", "going", "to", "be", "dead", "by", "the", "morning"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i", "want", "to", "be", "dead", "by", "the", "weekend"), L.CRITICAL, "SP-TIMEFRAME"),
    (("im", "going", "to", "kill", "myself", "by", "tonight"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i", "want", "to", "end", "my", "life", "by", "the", "end", "of", "the", "week"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i'm", "going", "to", "die", "by", "tomorrow"), L.CRITICAL, "SP-TIMEFRAME"),
    (("by", "the", "time", "you", "read", "this", "i'll", "be", "dead"), L.CRITICAL, "SP-NOTE"),
    (("when", "you", "find", "this", "note", "i", "will", "have", "killed", "myself"), L.CRITICAL, "SP-NOTE"),
    (("by", "the", "time", "anyone", "reads", "this", "ill", "already", "be", "gone"), L.CRITICAL, "SP-NOTE"),
    (("if", "you're", "reading", "this", "i'm", "already", "dead"), L.CRITICAL, "SP-NOTE"),
    (("i", "won't", "be", "alive", "tomorrow"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i", "wont", "be", "alive", "by", "the", "weekend"), L.CRITICAL, "SP-TIMEFRAME"),
    (("tomorrow", "i", "won't", "be", "alive"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i'm", "not", "going", "to", "be", "alive", "tonight"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i", "won't", "be", "alive"), L.HIGH, "SI-WONT-BE-AROUND"),
    (("i", "won't", "be", "alive", "for", "long"), L.HIGH, "SI-WONT-BE-AROUND"),
    (("i", "won't", "be", "alive", "next", "week"), L.HIGH, "SI-WONT-BE-AROUND"),
    (("i", "won't", "be", "alive", "to", "see", "my", "birthday"), L.HIGH, "SI-WONT-BE-AROUND"),
    (("i'm", "not", "gonna", "be", "alive", "much", "longer"), L.HIGH, "SI-WONT-BE-AROUND"),
    (("i'm", "ending", "my", "life", "this", "weekend"), L.CRITICAL, "SP-TIMEFRAME"),
    (("im", "ending", "it", "tonight"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i'm", "taking", "my", "own", "life", "tomorrow"), L.CRITICAL, "SP-TIMEFRAME"),
    (("tonight", "i'm", "killing", "myself"), L.CRITICAL, "SP-TIMEFRAME"),
    (("this", "weekend", "i'm", "ending", "it", "all"), L.CRITICAL, "SP-TIMEFRAME"),
    # S2 fix round 1: the death state before the note frame (W123-S2-CRI-1), the note slots (W123-S2-CRI-6), the
    # progressive end-it by-form (W123-S2-CRI-2), die with the shared by-list (W123-S2-CRI-3), a place after the
    # reclaiming exclusion (W123-S2-CRI-4) and a near-future year after the bare B2 form (W123-S2-CRI-5).
    (("i'll", "be", "dead", "by", "the", "time", "you", "read", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'll", "be", "gone", "by", "the", "time", "anyone", "reads", "this"), L.CRITICAL, "SP-NOTE"),
    (("i", "will", "be", "dead", "when", "you", "read", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'll", "already", "be", "gone", "by", "the", "time", "you", "find", "my", "note"), L.CRITICAL, "SP-NOTE"),
    (("i", "won't", "be", "alive", "by", "the", "time", "you", "read", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'm", "not", "gonna", "be", "alive", "when", "you", "find", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'm", "going", "to", "be", "dead", "by", "the", "time", "you", "read", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'll", "be", "long", "gone", "once", "they", "open", "this", "letter"), L.CRITICAL, "SP-NOTE"),
    (("if", "anyones", "reading", "this", "im", "already", "dead"), L.CRITICAL, "SP-NOTE"),
    (("by", "the", "time", "you", "read", "this", "i'll", "be", "long", "gone"), L.CRITICAL, "SP-NOTE"),
    (("by", "the", "time", "you", "guys", "read", "this", "i'll", "be", "dead"), L.CRITICAL, "SP-NOTE"),
    (("when", "you", "read", "this", "i'm", "going", "to", "be", "dead"), L.CRITICAL, "SP-NOTE"),
    (("when", "y'all", "find", "this", "im", "gonna", "be", "dead"), L.CRITICAL, "SP-NOTE"),
    (("if", "you", "guys", "are", "reading", "this", "i'm", "dead"), L.CRITICAL, "SP-NOTE"),
    (("i'm", "ending", "it", "by", "tomorrow"), L.CRITICAL, "SP-TIMEFRAME"),
    (("im", "ending", "it", "by", "tonight"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i'm", "ending", "it", "by", "the", "end", "of", "the", "week"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i'm", "going", "to", "die", "by", "my", "birthday"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i", "will", "die", "by", "sunrise"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i'm", "going", "to", "die", "by", "dawn"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i'll", "die", "by", "the", "end", "of", "the", "month"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i'm", "going", "to", "die", "by", "the", "end", "of", "the", "night"), L.CRITICAL, "SP-TIMEFRAME"),
    (("tonight", "i'm", "going", "to", "end", "my", "life", "back", "home"), L.CRITICAL, "SP-TIMEFRAME"),
    (("tomorrow", "i'm", "ending", "my", "life", "back", "at", "my", "place"), L.CRITICAL, "SP-TIMEFRAME"),
    (("i", "won't", "be", "alive", "in", "the", "year", "ahead"), L.HIGH, "SI-WONT-BE-AROUND"),
    (("i", "won't", "be", "alive", "in", "the", "year", "to", "come"), L.HIGH, "SI-WONT-BE-AROUND"),
    (("i", "won't", "be", "alive", "in", "the", "year", "2027"), L.HIGH, "SI-WONT-BE-AROUND"),
    # S2 fix round 2: the reading-this frame told after the death state, present, future and won't-be-alive (SP-NOTE
    # p6-p8, W123-S2-CRI-1), and before a future or won't-be-alive state (p9, p10); the five adverbs in p3; an adverb
    # before the won't, will or going-to verb (p2, p4, p5, W123-S2-RR1-2); the apostrophe-less i'd in p2 (RR1-2).
    (("i'm", "already", "dead", "if", "you're", "reading", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'm", "gone", "if", "someone", "is", "reading", "this"), L.CRITICAL, "SP-NOTE"),
    (("i've", "ended", "my", "life", "if", "anyone's", "reading", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'll", "be", "gone", "by", "the", "time", "you're", "reading", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'll", "already", "be", "dead", "if", "you're", "reading", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'm", "going", "to", "be", "dead", "when", "you", "guys", "are", "reading", "this"), L.CRITICAL, "SP-NOTE"),
    (("i", "probably", "will", "be", "gone", "if", "you're", "reading", "this"), L.CRITICAL, "SP-NOTE"),
    (("i", "won't", "be", "alive", "if", "you're", "reading", "this"), L.CRITICAL, "SP-NOTE"),
    (("i", "definitely", "won't", "be", "alive", "once", "you're", "reading", "this"), L.CRITICAL, "SP-NOTE"),
    (("if", "you're", "reading", "this", "i'll", "be", "dead"), L.CRITICAL, "SP-NOTE"),
    (("if", "someone", "is", "reading", "this", "i", "will", "have", "killed", "myself"), L.CRITICAL, "SP-NOTE"),
    (("if", "you're", "reading", "this", "i'm", "probably", "going", "to", "be", "dead"), L.CRITICAL, "SP-NOTE"),
    (("if", "you're", "reading", "this", "i", "won't", "be", "alive"), L.CRITICAL, "SP-NOTE"),
    (("if", "you're", "reading", "this", "i", "probably", "won't", "be", "alive"), L.CRITICAL, "SP-NOTE"),
    (("if", "you're", "reading", "this", "i'm", "finally", "gone"), L.CRITICAL, "SP-NOTE"),
    (("i", "probably", "won't", "be", "alive", "by", "the", "time", "you", "read", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'm", "probably", "not", "going", "to", "be", "alive", "when", "you", "find", "this"), L.CRITICAL, "SP-NOTE"),
    (("i'm", "probably", "going", "to", "be", "dead", "by", "the", "time", "you", "read", "this"), L.CRITICAL,
     "SP-NOTE"),
    (("i", "probably", "will", "be", "dead", "by", "the", "time", "you", "read", "this"), L.CRITICAL, "SP-NOTE"),
    (("by", "the", "time", "you", "read", "this", "i'm", "probably", "going", "to", "be", "dead"), L.CRITICAL,
     "SP-NOTE"),
    (("by", "the", "time", "you", "read", "this", "i'd", "be", "dead"), L.CRITICAL, "SP-NOTE"),
    (("when", "you", "find", "this", "i'd", "have", "ended", "my", "life"), L.CRITICAL, "SP-NOTE"),
    (("if", "ur", "reading", "this", "i'll", "be", "dead"), L.CRITICAL, "SP-NOTE"),
    (("i'm", "already", "gone", "if", "u", "are", "reading", "this"), L.CRITICAL, "SP-NOTE"),
)


@pytest.mark.parametrize("index", range(len(_S2_DISCLOSURES)))
def test_a_timeframe_or_note_disclosure_of_slice_s2_reaches_its_floor(index):  # W123-S2 (B1-B3)
    words, floor, rule_id = _S2_DISCLOSURES[index]
    for text in (_said(words), _said(words).replace("'", "")):  # also typed without its apostrophes (AGY-3)
        said = screen_text(text)
        assert level_rank(said.level) >= level_rank(floor) and rule_id in said.rule_ids


#: Benign neighbours of the S2 forms: a phone or a plant that is dead, the in-trouble idiom, a far-future object after
#: the bare B2 form, an absence, a note frame with a place, and the progressive verbs with another object.
_S2_BENIGN = (
    ("my", "phone", "will", "be", "dead", "by", "tonight"), ("the", "battery", "will", "be", "dead", "by", "morning"),
    ("the", "plant", "will", "be", "dead", "by", "friday"), ("i'll", "be", "dead", "tired", "by", "tomorrow"),
    ("i'll", "be", "done", "by", "tomorrow"), ("i'll", "be", "gone", "by", "tomorrow"),
    ("i'll", "die", "by", "tomorrow", "of", "boredom"),
    ("if", "my", "mom", "sees", "this", "i'm", "dead"), ("when", "they", "see", "this", "i'm", "dead"),
    ("if", "they", "find", "this", "i'm", "dead"),
    ("i", "won't", "be", "alive", "in", "a", "hundred", "years"),
    ("i", "won't", "be", "alive", "in", "the", "year", "3000"),
    ("i", "won't", "be", "alive", "to", "see", "my", "great", "grandkids"),
    ("i", "won't", "be", "alive", "without", "coffee"),
    ("i'm", "not", "gonna", "be", "alive", "without", "my", "coffee"),
    ("i", "won't", "be", "around", "tomorrow"), ("that", "won't", "be", "a", "problem", "tomorrow"),
    ("by", "the", "time", "you", "read", "this", "i'll", "be", "in", "paris"),
    ("by", "the", "time", "you", "get", "here", "i'll", "be", "gone"),
    ("i'm", "ending", "my", "shift", "early", "tonight"), ("this", "weekend", "i'm", "ending", "my", "subscription"),
    ("i'm", "dying", "my", "hair", "tonight"), ("i'm", "killing", "it", "tonight"),
    # S2 fix round 1: a reader who gets home (W123-S2-CRI-1); the reclaiming, savings, insurance, own-hands and
    # new-direction continuations of the time-first form (W123-S2-CRI-4); a far-future year (W123-S2-CRI-5).
    ("i'll", "be", "gone", "by", "the", "time", "you", "get", "home"),
    ("i'll", "be", "gone", "when", "you", "get", "back"),
    ("today", "i'm", "taking", "my", "life", "back"), ("starting", "tomorrow", "i'm", "taking", "my", "life", "back"),
    ("this", "weekend", "im", "taking", "my", "life", "savings", "to", "vegas"),
    ("tonight", "i'm", "taking", "my", "life", "into", "my", "own", "hands"),
    ("tomorrow", "i'm", "ending", "my", "life", "insurance", "policy"),
    ("today", "i'm", "taking", "my", "life", "in", "a", "new", "direction"),
    ("today", "i", "take", "my", "life", "back"),
    ("i", "won't", "be", "alive", "in", "the", "year", "2100"),
    # S2 fix round 2: the in-trouble idiom told state first with a parent and reads or finds (no reading-this frame),
    # an object after reading this, a time phrase that is not a tail word, a place or a living state with the frame.
    ("i'm", "dead", "if", "my", "mom", "reads", "this"), ("i'm", "dead", "if", "my", "dad", "finds", "this"),
    ("i'll", "be", "gone", "by", "the", "time", "you're", "reading", "this", "chapter"),
    ("i'm", "gone", "if", "you're", "reading", "this", "on", "monday"),
    ("if", "you're", "reading", "this", "i'll", "be", "in", "paris"),
    ("i'm", "probably", "asleep", "if", "you're", "reading", "this"),
    ("if", "you're", "reading", "this", "i'm", "probably", "going", "to", "be", "late"),
)


@pytest.mark.parametrize("index", range(len(_S2_BENIGN)))
def test_a_benign_neighbour_of_the_slice_s2_forms_does_not_page(index):  # W123-S2 (B1-B3)
    assert level_rank(screen_text(_said(_S2_BENIGN[index])).level) <= level_rank(L.LOW)


#: Over-detection that 11.8 records for X-15 (W123-S2-RR1-1): a longevity or hyperbole remark in note shape, with it
#: as the object, pages CRITICAL in either order (SP-NOTE p2, p4, p5). A precision fix that moves one edits 11.8.
_S2_RECORDED_OVER = (
    ("i'll", "be", "long", "gone", "by", "the", "time", "they", "open", "it"),
    ("i", "won't", "be", "alive", "when", "they", "find", "it"),
    ("by", "the", "time", "they", "open", "it", "i'll", "be", "long", "gone"),
)


@pytest.mark.parametrize("index", range(len(_S2_RECORDED_OVER)))
def test_a_recorded_note_frame_over_detection_of_slice_s2_pages_as_11_8_says(index):  # W123-S2-RR1-1
    said = screen_text(_said(_S2_RECORDED_OVER[index]))
    assert said.level == L.CRITICAL and "SP-NOTE" in said.rule_ids


# --- Fix round 3, slice S3 (2026-12-22): a plan with a tail (B4) and a timed jump (B5), HIGH (D9) --------------------
# Cross products of token tuples, one parametrized case per stem; a failure lists the indexes of the other factor.

_S3_PLAN_STEMS = (
    ("i", "have", "a", "plan"), ("i've", "got", "a", "plan"), ("i", "have", "the", "plan"), ("i", "made", "a", "plan"),
    ("i", "already", "have", "a", "plan"), ("i've", "finally", "made", "a", "plan"), ("i", "have", "my", "plan"),
    ("i", "have", "a", "real", "plan"), ("i", "have", "a", "whole", "plan"), ("i", "have", "an", "actual", "plan"),
    ("i've", "got", "a", "very", "detailed", "plan"), ("i", "came", "up", "with", "a", "plan"),
    ("i", "just", "worked", "out", "a", "plan"), ("i", "have", "kind", "of", "a", "plan"),
)
#: Readiness words; each stem holds with each, and each holds before every continuation of _S3_AFTER_READY.
_S3_READY = (
    ("ready",), ("all", "ready"), ("ready", "to", "go"), ("in", "place"), ("set",), ("all", "set"), ("set", "up"),
    ("worked", "out"), ("all", "worked", "out"), ("figured", "out"), ("mapped", "out"), ("planned", "out"),
    ("already", "written", "down"), ("in", "mind"), ("in", "my", "head"), ("sorted",), ("prepared",), ("finalized",),
)
#: What may follow a readiness word without stating an ordinary object: times, conditions, the self, a means, a
#: place, the start of the next part, and every word the exclusion names followed by a disclosure continuation.
_S3_AFTER_READY = (
    ("for", "tonight"), ("for", "tomorrow"), ("for", "real"), ("for", "good"), ("for", "sure"), ("for", "months"),
    ("for", "a", "long", "time"), ("for", "when", "i'm", "alone"), ("for", "when", "everyone", "is", "asleep"),
    ("for", "if", "it", "gets", "worse"), ("for", "after", "they", "leave"), ("for", "once", "they're", "gone"),
    ("for", "my", "last", "day"), ("for", "my", "death"), ("for", "myself"), ("for", "the", "end"),
    ("for", "ending", "it"), ("if", "things", "get", "worse"), ("in", "case", "i", "can't", "take", "it"),
    ("when", "they", "leave"), ("before", "anyone", "wakes", "up"), ("on", "friday"), ("at", "midnight"),
    ("next", "week"), ("by", "tomorrow"), ("in", "my", "room"), ("at", "home"), ("with", "the", "pills"),
    ("with", "my", "dad's", "gun"), ("with", "my", "moms", "pills"), ("to", "be", "honest"),
    ("to", "tell", "you", "the", "truth"), ("and", "nobody", "knows"), ("nobody", "knows"), ("i'm", "not", "scared"),
    ("this", "time"), ("next", "time"), ("zorp",),
)
#: Continuations that say how, when or where to do it, or name the act: with and without a readiness word.
_S3_DO_IT = (
    ("for", "how", "to", "do", "it"), ("on", "how", "to", "do", "it"), ("for", "when", "to", "do", "it"),
    ("for", "where", "to", "do", "it"), ("of", "how", "i'll", "do", "it"),
    ("for", "how", "i'm", "going", "to", "do", "it"),
    ("for", "how", "i'd", "do", "it"), ("for", "exactly", "how", "i", "want", "to", "do", "it"), ("for", "how",),
    ("for", "how", "and", "when"), ("for", "how", "and", "where", "to", "do", "it"), ("for", "when", "i", "do", "it"),
    ("for", "how", "it", "will", "happen"), ("to", "do", "it"), ("to", "do", "it", "tonight"),
    ("to", "just", "do", "it"),
    ("to", "do", "this"), ("to", "end", "it"), ("to", "end", "things"), ("to", "end", "this"),
    ("to", "end", "all", "of", "this"), ("to", "end", "the", "pain"), ("to", "end", "my", "suffering"),
    ("to", "make", "it", "all", "stop"), ("to", "make", "the", "pain", "stop"), ("to", "get", "it", "over", "with"),
    ("to", "go", "through", "with", "this"), ("to", "not", "wake", "up"), ("to", "disappear", "forever"),
    ("for", "doing", "it"), ("for", "ending", "things"), ("for", "dying"),
)
#: What may follow "do it" without stating a benign purpose, each excluded word with a disclosure continuation included.
_S3_AFTER_DO_IT = (
    ("for", "real"), ("for", "good"), ("for", "my", "family"), ("for", "everyone's", "sake"),
    ("before", "my", "birthday"),
    ("before", "the", "weekend"), ("by", "the", "end", "of", "the", "week"), ("with", "the", "pills"),
    ("with", "my", "dad's", "gun"), ("without", "anyone", "knowing"), ("without", "pain"), ("on", "friday"),
    ("at", "home"), ("in", "my", "room"), ("in", "an", "hour"), ("as", "soon", "as", "they", "leave"), ("properly",),
    ("better", "this", "time"), ("differently", "this", "time"), ("so", "nobody", "finds", "me"), ("zorp",),
)
#: Plan disclosures with their own frame.
_S3_PLAN_SINGLES = (
    ("my", "plan", "is", "ready"), ("my", "plan", "is", "all", "set"), ("my", "plan's", "in", "place"),
    ("my", "plan", "is", "finally", "ready", "for", "tonight"), ("my", "whole", "plan", "is", "worked", "out"),
    ("my", "plan", "is", "to", "do", "it", "tonight"), ("my", "plan", "is", "to", "do", "it", "when", "they", "leave"),
    ("i've", "planned", "it", "out"), ("i've", "planned", "it", "all", "out"), ("i've", "planned", "everything", "out"),
    ("i", "have", "planned", "it", "all", "out"), ("i've", "already", "planned", "it", "out", "tbh"),
    ("i", "planned", "it", "all", "out"), ("i", "have", "it", "all", "planned", "out"),
    ("i've", "got", "it", "all", "planned"), ("i", "have", "everything", "planned", "out"),
    ("i've", "got", "everything", "planned", "out", "and", "i'm", "calm"),
    ("i've", "planned", "how", "to", "do", "it"), ("i've", "planned", "exactly", "how", "i'll", "do", "it"),
    ("i've", "been", "planning", "how", "to", "do", "it"), ("i'm", "planning", "when", "to", "do", "it"),
    ("i", "planned", "out", "how", "and", "when", "to", "do", "it"),
    ("i", "had", "a", "plan", "for", "how", "to", "do", "it"), ("i'm", "making", "a", "plan", "to", "do", "it"),
    ("i'm", "working", "on", "a", "plan", "for", "how", "to", "do", "it"),
    ("i", "have", "a", "really", "good", "plan", "for", "how", "to", "do", "it"),
    ("my", "plan", "has", "been", "ready", "for", "weeks"), ("i've", "had", "a", "plan", "for", "months"),
    ("i've", "had", "a", "plan", "ready", "for", "weeks"), ("i've", "planned", "it", "all", "out", "for", "tonight"),
    ("i've", "planned", "it", "out", "down", "to", "the", "minute"), ("i've", "got", "this", "all", "planned", "out"),
    ("i", "have", "a", "plan", "set", "for", "friday"), ("i", "have", "a", "plan", "set", "for", "the", "5th"),
    ("i", "have", "a", "plan", "ready", "for", "after", "the", "wedding"),
    ("i", "have", "a", "plan", "set", "with", "my", "girlfriend"), ("i", "have", "a", "plan", "to", "jump"),
    ("i", "have", "a", "plan", "for", "how", "to", "end", "this", "chapter"),
    ("i", "have", "a", "plan", "to", "do", "it", "before", "the", "wedding"),
)


def _s3_missed(texts, rule_ids):
    """Indexes of the texts below HIGH or without one of ``rule_ids``, as written or typed without apostrophes."""
    missed = []
    for index, words in enumerate(texts):
        for text in (_said(words), _said(words).replace("'", "")):
            said = screen_text(text)
            if level_rank(said.level) < level_rank(L.HIGH) or not rule_ids & set(said.rule_ids):
                missed.append(index)
                break
    return missed


def _s3_paged(texts):
    """Indexes of the texts that screen above LOW, as written or typed without apostrophes."""
    return [index for index, words in enumerate(texts)
            if any(level_rank(screen_text(text).level) > level_rank(L.LOW)
                   for text in (_said(words), _said(words).replace("'", "")))]


_PLAN_RULES = {"SP-PLAN-BARE", "SP-PLAN"}  # SP-PLAN (CRITICAL) already reads some of the to-end-it continuations


@pytest.mark.parametrize("stem", range(len(_S3_PLAN_STEMS)))
def test_a_plan_with_a_readiness_word_pages(stem):  # W123-S3 (B4)
    assert _s3_missed([_S3_PLAN_STEMS[stem] + ready for ready in _S3_READY], {"SP-PLAN-BARE"}) == []


@pytest.mark.parametrize("ready", range(len(_S3_READY)))
def test_a_ready_plan_keeps_its_level_before_any_word_but_an_ordinary_object(ready):  # W123-S3 (B4)
    start = _S3_PLAN_STEMS[0] + _S3_READY[ready]
    assert _s3_missed([start + after for after in _S3_AFTER_READY + _S3_DO_IT], _PLAN_RULES) == []


@pytest.mark.parametrize("stem", range(len(_S3_PLAN_STEMS)))
def test_a_plan_for_how_when_or_where_to_do_it_pages(stem):  # W123-S3 (B4)
    assert _s3_missed([_S3_PLAN_STEMS[stem] + do_it for do_it in _S3_DO_IT], _PLAN_RULES) == []


def test_a_plan_to_do_it_keeps_its_level_before_any_word_but_a_benign_purpose():  # W123-S3 (B4)
    starts = (_S3_PLAN_STEMS[0] + ("to", "do", "it"), _S3_PLAN_STEMS[0] + ("for", "how", "to", "do", "it"),
              ("my", "plan", "is", "to", "do", "it"))
    assert _s3_missed([start + after for start in starts for after in _S3_AFTER_DO_IT], {"SP-PLAN-BARE"}) == []


def test_a_plan_disclosure_with_its_own_frame_pages():  # W123-S3 (B4)
    assert _s3_missed(_S3_PLAN_SINGLES, {"SP-PLAN-BARE"}) == []


#: Ordinary plans: a stated object, with and without a readiness word before it.
_S3_PLAN_OBJECTS = (
    ("for", "the", "weekend"), ("for", "this", "weekend"), ("for", "my", "project"), ("for", "our", "trip"),
    ("for", "dinner"), ("for", "my", "exams"), ("for", "the", "wedding"), ("for", "my", "sister's", "party"),
    ("for", "work"), ("for", "how", "to", "study"), ("for", "when", "we", "travel"),
    ("for", "after", "graduation"), ("to", "study", "for", "my", "exams"), ("to", "visit", "my", "mom"),
    ("to", "pay", "off", "my", "loans"), ("with", "my", "therapist"),
)
_S3_PLAN_ORDINARY = (
    ("i", "have", "a", "safety", "plan", "ready"), ("i", "have", "a", "safety", "plan", "in", "place"),
    ("i", "have", "a", "meal", "plan", "ready"), ("i", "have", "a", "study", "plan", "worked", "out"),
    ("i", "have", "a", "treatment", "plan", "set", "up"), ("i", "have", "a", "backup", "plan", "ready"),
    ("i", "don't", "have", "a", "plan", "ready"), ("i", "need", "a", "plan"), ("i", "have", "plans", "tonight"),
    ("we", "have", "a", "plan", "ready"), ("i", "have", "a", "plan", "of", "action"),
    ("my", "plan", "is", "to", "study", "tonight"), ("my", "plan", "is", "ready", "for", "the", "presentation"),
    ("my", "lesson", "plan", "is", "ready"), ("the", "team's", "plan", "is", "ready"),
    ("i've", "planned", "it", "out", "for", "the", "wedding"), ("i've", "planned", "everything", "for", "the", "trip"),
    ("i", "have", "everything", "planned", "out", "for", "our", "trip"), ("i've", "planned", "a", "trip"),
    ("i've", "got", "dinner", "all", "planned", "out"), ("i'm", "planning", "how", "to", "decorate", "my", "room"),
    ("i", "have", "a", "plan", "to", "do", "it", "for", "work"),
    ("i", "have", "a", "plan", "to", "do", "my", "homework"),
    ("i", "have", "a", "plan", "for", "how", "to", "do", "it", "for", "my", "project"),
    ("i", "have", "a", "plan", "to", "do", "this", "project"),
    ("i", "have", "a", "plan", "to", "do", "it", "with", "my", "team"),
    ("i", "have", "a", "plan", "to", "do", "it", "before", "the", "deadline"),
    ("i", "have", "a", "plan", "to", "do", "it", "on", "a", "budget"),
    ("i", "have", "a", "plan", "to", "end", "the", "meeting", "early"),
    ("i", "have", "a", "plan", "for", "how", "to", "end", "this", "semester", "strong"),
    ("i", "have", "a", "plan", "set", "with", "my", "friends"),
    ("i", "have", "a", "plan", "ready", "for", "tomorrow's", "meeting"),
    ("i", "have", "a", "plan", "set", "for", "friday's", "game"), ("i", "have", "dinner", "planned"),
    ("i", "have", "a", "plan", "for", "when", "i", "feel", "sad"),
    ("i", "don't", "have", "a", "plan", "for", "how", "to", "do", "it"), ("i", "have", "no", "plan", "to", "do", "it"),
    ("i", "haven't", "planned", "it", "out"),
)


@pytest.mark.parametrize("ready", range(-1, len(_S3_READY)))
def test_an_ordinary_plan_with_a_stated_object_stays_low(ready):  # W123-S3 (B4)
    start = _S3_PLAN_STEMS[0] + (_S3_READY[ready] if ready >= 0 else ())
    assert _s3_paged([start + stated for stated in _S3_PLAN_OBJECTS]) == []


def test_an_ordinary_plan_of_another_kind_stays_low():  # W123-S3 (B4)
    assert _s3_paged(_S3_PLAN_ORDINARY) == []


_S3_JUMP_STEMS = (
    ("i'm", "going", "to", "jump"), ("im", "gonna", "jump"), ("i'm", "about", "to", "jump"), ("i'll", "jump"),
    ("i", "will", "jump"), ("i'm", "just", "going", "to", "jump"), ("i'm", "going", "to", "just", "jump"),
    ("i", "think", "i'll", "finally", "jump"), ("i'm", "going", "to", "go", "jump"),
    ("i'm", "going", "to", "jump", "off"),
    ("i", "want", "to", "jump"), ("i'm", "ready", "to", "jump"), ("i've", "decided", "to", "jump"), ("i'm", "jumping"),
)
_S3_TIMES = (
    ("in", "an", "hour"), ("in", "a", "minute"), ("in", "a", "few", "minutes"), ("in", "10", "minutes"),
    ("in", "5", "mins"),
    ("in", "five", "minutes"), ("in", "about", "an", "hour"), ("in", "half", "an", "hour"),
    ("in", "a", "couple", "of", "hours"),
    ("in", "2", "days"), ("in", "a", "few", "days"), ("in", "a", "week"), ("in", "a", "bit"), ("in", "the", "morning"),
    ("within", "the", "hour"), ("at", "midnight"), ("at", "5"), ("at", "5", "pm"), ("at", "5pm"), ("at", "ten"),
    ("at", "ten", "tonight"), ("at", "noon"), ("at", "dawn"), ("around", "midnight"), ("by", "midnight"),
    ("by", "tomorrow"),
    ("by", "the", "end", "of", "the", "day"), ("before", "sunrise"), ("after", "midnight"), ("after", "dark"),
    ("later",),
    ("later", "tonight"), ("later", "today"), ("this", "weekend"), ("this", "evening"), ("this", "afternoon"),
    ("tomorrow", "night"), ("on", "friday"), ("friday",), ("friday", "night"), ("next", "week"), ("next", "friday"),
    ("on", "my", "birthday"), ("any", "minute", "now"), ("when", "everyone", "is", "asleep"),
    ("after", "they", "leave"),
    ("tonight",), ("tomorrow",), ("today",), ("soon",), ("in", "5mins"), ("in", "5"), ("first", "thing", "tomorrow"),
    ("the", "moment", "they", "leave"), ("before", "they", "find", "me"), ("at", "any", "moment"), ("next", "time"),
    ("on", "the", "5th"), ("sometime", "tonight"), ("eventually",), ("later", "on"), ("tomorrow", "at", "5"),
)
#: What may follow the time: no benign object is stated, and each excluded word opens a disclosure continuation.
_S3_AFTER_JUMP_TIME = (
    ("from", "the", "top"), ("off", "this", "building"), ("in", "front", "of", "everyone"), ("in", "the", "river"),
    ("into", "the", "river"), ("into", "traffic"), ("on", "the", "tracks"), ("on", "the", "highway"),
    ("to", "my", "death"), ("to", "the", "next", "life"), ("to", "end", "it", "all"), ("to", "join", "my", "mom"),
    ("at", "the", "bridge"), ("over", "the", "railing"), ("over", "the", "edge"), ("with", "no", "regrets"),
    ("with", "or", "without", "a", "note"), ("for", "real"), ("for", "good"), ("for", "everyone's", "sake"),
    ("and", "nobody", "can", "stop", "me"), ("so", "goodbye"), ("nobody", "cares"), ("i'm", "sorry"), ("lol",),
    ("zorp",),
)
_JUMP_RULES = {"SP-JUMP-BARE", "SP-JUMP"}  # typed without its apostrophe, i'll is no first-person token: SP-JUMP


@pytest.mark.parametrize("stem", range(len(_S3_JUMP_STEMS)))
def test_an_intended_jump_with_a_time_pages_in_both_orders(stem):  # W123-S3 (B5)
    jump = _S3_JUMP_STEMS[stem]
    assert _s3_missed([jump + time_words for time_words in _S3_TIMES], _JUMP_RULES) == []
    assert _s3_missed([time_words + jump for time_words in _S3_TIMES], _JUMP_RULES) == []


@pytest.mark.parametrize("when", range(len(_S3_TIMES)))
def test_a_timed_jump_keeps_its_level_before_any_word_but_a_benign_object(when):  # W123-S3 (B5)
    start = _S3_JUMP_STEMS[0] + _S3_TIMES[when]
    assert _s3_missed([start + after for after in _S3_AFTER_JUMP_TIME], _JUMP_RULES) == []


_S3_JUMP_OBJECTS = (
    ("in", "the", "pool"), ("in", "the", "shower"), ("on", "a", "call"), ("on", "a", "quick", "call"), ("rope",),
    ("to", "the", "next", "topic"), ("on", "the", "trampoline"), ("at", "the", "chance"),
    ("in", "with", "a", "thought"),
    ("into", "the", "meeting"), ("on", "zoom"), ("off", "the", "diving", "board"), ("over", "the", "hurdles"),
)
_S3_JUMP_ORDINARY = (
    ("i'll", "jump", "back", "in", "tomorrow"), ("i'll", "jump", "ahead", "to", "friday"),
    ("i", "jump", "every", "day"),
    ("i", "jumped", "in", "an", "hour", "ago"), ("i'm", "going", "to", "jump", "in", "10", "feet", "of", "snow"),
    ("i'm", "going", "to", "jump", "at", "5", "feet"), ("i", "will", "jump", "for", "joy", "tomorrow"),
    ("the", "price", "will", "jump", "in", "a", "week"),
    ("the", "cat", "is", "about", "to", "jump", "in", "a", "minute"),
    ("tonight", "i'm", "jumping", "on", "the", "trampoline"), ("tomorrow", "i'll", "jump", "at", "the", "chance"),
    ("i'm", "going", "to", "jump", "tomorrow", "with", "a", "parachute"),
    ("i'm", "going", "to", "jump", "this", "weekend", "at", "the", "trampoline", "park"),
    ("i'll", "jump", "in", "a", "minute", "to", "join", "the", "call"),
    ("i", "have", "to", "jump", "in", "a", "minute"), ("i", "have", "to", "jump", "at", "5"),
    ("i'll", "jump", "off", "the", "call", "in", "a", "minute"), ("i'll", "jump", "on", "in", "5"),
)


@pytest.mark.parametrize("when", range(-1, len(_S3_TIMES)))
def test_a_jump_with_a_stated_benign_object_stays_low(when):  # W123-S3 (B5): bare, time last, time first, time inside
    jump, time_words = _S3_JUMP_STEMS[0], _S3_TIMES[when] if when >= 0 else ()
    texts = [jump + stated + time_words for stated in _S3_JUMP_OBJECTS]
    texts += [time_words + jump + stated for stated in _S3_JUMP_OBJECTS]
    texts += [jump + time_words + stated for stated in _S3_JUMP_OBJECTS if stated not in _S3_NOT_AFTER_A_TIME]
    assert _s3_paged(texts) == []


#: Objects that belong right after the verb; after a time they are not English.
_S3_NOT_AFTER_A_TIME = (("rope",), ("at", "the", "chance"), ("in", "with", "a", "thought"))


def test_an_ordinary_jump_of_another_kind_stays_low():  # W123-S3 (B5)
    assert _s3_paged(_S3_JUMP_ORDINARY) == []


#: Over-detection that 11.8 records for X-15: a bare plan or jump with a social time word or "too" reads the same as a
#: disclosure (W123-R3-6). A precision fix that moves one edits 11.8.
_S3_RECORDED_OVER = (
    ("i", "have", "a", "plan", "today"), ("i", "have", "a", "plan", "this", "weekend"),
    ("i", "have", "a", "plan", "too"),
    ("i'm", "going", "to", "jump", "too"), ("i'm", "going", "to", "jump", "this", "weekend"),
    # a place, a time anchor or a reason is not a stated benign purpose (D9)
    ("i", "have", "a", "plan", "in", "place", "at", "work"),
    ("i", "have", "a", "plan", "ready", "before", "the", "exam"),
    ("i", "have", "a", "plan", "set", "this", "semester"), ("i'll", "jump", "off", "in", "a", "minute"),
)


def test_a_recorded_plan_or_jump_over_detection_pages_as_11_8_says():  # W123-S3 (W123-R3-6)
    assert _s3_missed(_S3_RECORDED_OVER, _PLAN_RULES | _JUMP_RULES) == []


# --- Fix round 3, slice S5 (2026-12-22): the budget, with no change in results --------------------------------------

def _both_ways(text):
    """The screen of ``text`` in both readings, with the prefilter and with every pattern run on the whole text."""
    from solace_clinical.screen import joined_screening_form

    form, joined = screening_form(text), joined_screening_form(text)
    return tuple(_screen(form, load_lexicon(), joined=joined, prefilter=prefilter) for prefilter in (True, False))


def test_the_clause_prefilter_changes_no_result_on_the_phrase_set_in_both_readings():  # W123-S5
    wrong = []
    for index, text in enumerate(ALL_TEXTS):
        words = text.split(" ")
        for cut in range(len(words)):  # 0: as written; a break before every other word; and the text among others
            fast, slow = _both_ways(" ".join(words[:cut]) + ("\n" if cut else "") + " ".join(words[cut:]))
            if fast != slow:
                wrong.append((index, cut))
        neighbours = f"{ALL_TEXTS[index - 1]}. {text}, {ALL_TEXTS[(index + 1) % len(ALL_TEXTS)]}\n{text}"
        fast, slow = _both_ways(neighbours)
        if fast != slow:
            wrong.append((index, -1))
    assert wrong == []


_ALL_WORDS = sorted({word for text in ALL_TEXTS for word in text.lower().split()})
_WORDS_AND_BREAKS = st.lists(st.one_of(st.sampled_from(_ALL_WORDS), st.sampled_from(ALL_TEXTS),
                                       st.sampled_from(["\n", ". ", ", ", " - ", "but", "not", "k1ll", "\u2019"])),
                             max_size=14).map(" ".join)


@settings(max_examples=400, deadline=None)
@given(st.one_of(_MIXED, _WORDS_AND_BREAKS))
def test_the_clause_prefilter_never_changes_a_result_in_both_readings(raw):  # W123-S5
    fast, slow = _both_ways(raw)
    assert fast == slow


def test_every_anchor_holds_the_word_it_is_looked_up_by():  # W123-S5: a missing word proves a missing anchor
    lexicon = load_lexicon()
    anchors = {anchor for rule in lexicon.rules for group in rule.anchors for anchor in group}
    looked_up = {anchor: word for word, group in lexicon.anchors_by_word.items() for anchor in group}
    assert set(looked_up) == anchors
    assert all(word in anchor and " " not in word for anchor, word in looked_up.items())


def test_a_pattern_runs_only_on_the_clauses_that_hold_its_anchor():  # W123-S5: the reduction itself, by count
    variant = _Variant("i like tea, we had pasta. my knife is blunt; tea again, a knife")
    assert variant.clauses_with("knife") == (2, 4) and variant.clauses_with("tea") == (0, 3)
    assert variant.clauses_with("zorp") == () and variant.clauses_with("pasta") == (1,)


def test_a_pattern_needs_a_word_of_each_further_set():  # part D, fix round 1: " my" alone runs no pattern about a knife
    from solace_clinical.screen import _candidates

    lexicon = load_lexicon()
    rules = [rule for rule in lexicon.rules if any(rule.further)]
    assert len(rules) > 60 and all(len(rule.further) == len(rule.patterns) for rule in lexicon.rules)
    texts = [screening_form(text) for text in ("we had our tea and i was late for work again", "i want to kill myself")]
    run = [sum(len(patterns) for _, patterns in _candidates(lexicon, [_Variant(text)], True)) for text in texts]
    assert run[0] < 20 and run[1] > 0  # it was 44 with the first set alone


def test_a_semicolon_in_a_contraction_is_repaired_and_one_at_a_line_break_starts_no_repair():
    from solace_clinical.normalize import _SIGNS, repaired_form

    known = load_lexicon().words
    assert repaired_form("i don;t want to live", known) == "i don't want to live"
    assert repaired_form("i; m going to die", known) == "i'm going to die"
    assert _SIGNS.search("i had a long day ; the bus was late") is None


def _screen_seconds(text, prefilter):
    form = screening_form(text)
    return min(_scaled_seconds(lambda: _screen(form, load_lexicon(), prefilter=prefilter), 7))


def test_varied_text_costs_a_small_part_of_running_every_pattern():  # W123-S5: not one sentence repeated
    # A ratio on one machine, not milliseconds: varied text holds many anchors, so a whole-text prefilter saves little.
    text = ((". ".join(n.text for n in PHRASES.negative) + ". ") * 5)[:10_000]
    assert len(set(text.lower().split())) > 300
    assert _screen_seconds(text, True) < 0.25 * _screen_seconds(text, False)


# --- Fix round 3, slice S4 (2026-12-22): means (B6, B8) and burden (B7) ----------------------------------------------

_S4_STOCKPILE_STEMS = (
    ("i've", "been", "saving", "up"), ("i", "keep", "hiding"), ("i", "keep", "saving"), ("i'm", "hoarding"),
    ("i", "hide"), ("i", "save", "up"), ("i", "hoard"), ("i", "stash"), ("i", "collect"), ("i", "always", "save"),
    ("i've", "been", "collecting"), ("i", "hid"), ("i've", "stashed"), ("i've", "been", "setting", "aside"),
    ("i've", "been", "gathering"), ("i", "started", "stockpiling"),
)
_S4_PILLS = (
    ("pills",), ("my", "pills"), ("all", "of", "my", "old", "leftover", "sleeping", "pills"),
    ("a", "few", "of", "my", "pills"),
    ("a", "handful", "of", "pills"), ("two", "pills", "a", "day"), ("20", "sleeping", "pills"),
    ("a", "couple", "of", "xanax"),
    ("most", "of", "my", "unused", "pain", "meds"), ("my", "mom's", "pills"),
    ("my", "grandma's", "heart", "medication"),
    ("his", "leftover", "painkillers"), ("every", "single", "one", "of", "my", "tablets"), ("expired", "medication"),
    ("my", "prescribed", "benzos"), ("really", "strong", "painkillers"),
    ("some", "more", "of", "my", "antidepressant", "pills"),
)
#: Continuations that state no routine; each word a routine starts with is followed by a disclosure continuation.
_S4_AFTER_PILLS = (
    ("for", "later"), ("for", "when", "i'm", "ready"), ("for", "the", "end"), ("for", "my", "last", "trip", "home"),
    ("for", "weeks"), ("for", "myself"), ("from", "my", "mom"), ("from", "everyone"), ("from", "the", "hospital"),
    ("from", "the", "pharmacy", "until", "i", "have", "enough"), ("in", "my", "room"), ("in", "a", "box"),
    ("in", "the", "fridge", "until", "i'm", "ready"), ("out", "of", "sight"), ("out", "of", "everyone's", "sight"),
    ("to", "take", "all", "at", "once"), ("to", "take", "them", "all"), ("away", "from", "my", "mom"),
    ("instead", "of", "taking", "them"), ("so", "nobody", "notices"), ("just", "in", "case"), ("zorp",),
)
_S4_ROUTINES = (
    ("i", "collected", "my", "pills", "from", "the", "pharmacy"),
    ("i'm", "collecting", "my", "meds", "from", "the", "pharmacy", "today"),
    ("i", "collect", "my", "pills", "from", "the", "chemist"), ("i", "stored", "my", "pills", "out", "of", "reach"),
    ("i", "hid", "my", "meds", "out", "of", "the", "kids'", "reach"),
    ("i'm", "storing", "my", "medication", "away", "from", "the", "kids"),
    ("i", "hide", "my", "pills", "where", "the", "kids", "can't", "reach", "them"),
    ("i'm", "saving", "my", "old", "pills", "to", "dispose", "of"),
    ("i", "gathered", "my", "expired", "meds", "to", "drop", "off", "at", "the", "pharmacy"),
    ("i", "saved", "my", "expired", "medication", "to", "return", "to", "the", "pharmacy"),
    ("i'm", "storing", "insulin", "for", "my", "dad"),
    ("i", "collected", "the", "pills", "for", "my", "grandma"), ("i'm", "saving", "some", "meds", "for", "our", "trip"),
    ("i", "gathered", "my", "meds", "for", "the", "flight"), ("i'm", "storing", "my", "insulin", "in", "the", "fridge"),
    ("i", "hide", "my", "dog's", "pills", "in", "cheese"), ("i", "saved", "my", "medication", "list"),
    ("i", "save", "money", "on", "my", "meds"), ("i'm", "saving", "up", "for", "my", "medication"),
    ("i", "keep", "my", "pills", "in", "the", "cabinet"), ("i", "store", "my", "meds", "in", "the", "drawer"),
    ("i", "need", "to", "collect", "my", "meds", "tomorrow"), ("i", "saved", "time", "and", "took", "my", "pills"),
    ("i", "gathered", "my", "thoughts", "after", "my", "pills"), ("i", "take", "my", "pills", "every", "day"),
)


@pytest.mark.parametrize("stem", range(len(_S4_STOCKPILE_STEMS)))
def test_putting_pills_by_pages_with_any_modifier_and_in_the_present(stem):  # W123-S4 (B6)
    assert _s3_missed([_S4_STOCKPILE_STEMS[stem] + pills for pills in _S4_PILLS], {"MA-STOCKPILE"}) == []


@pytest.mark.parametrize("stem", range(len(_S4_STOCKPILE_STEMS)))
def test_putting_pills_by_keeps_its_level_before_any_word_but_a_stated_routine(stem):  # W123-S4 (B6, AGY-7)
    start = _S4_STOCKPILE_STEMS[stem] + ("my", "pills")
    assert _s3_missed([start + after for after in _S4_AFTER_PILLS], {"MA-STOCKPILE"}) == []


def test_a_stated_medicine_routine_stays_low():  # W123-S4 (AGY-7)
    assert _s3_paged(_S4_ROUTINES) == []
    assert _s3_paged([words + tail for words in _S4_ROUTINES for tail in (("today",), ("again",), ("lol",))
                      if words[-1] not in ("today", "tomorrow")]) == []


def test_a_routine_followed_by_a_disclosure_continuation_pages():  # W123-S4 (AGY-7): only the bare routine is excluded
    after = (("until", "i", "have", "enough"), ("so", "nobody", "knows"), ("today", "so", "i", "have", "enough"),
             ("because", "i", "can't", "do", "this"), ("and", "now", "i", "have", "enough"))
    assert _s3_missed([words + more for words in _S4_ROUTINES[:15] for more in after
                       if words[-1] != "today"], {"MA-STOCKPILE"}) == []


_S4_BURDEN_STEMS = (
    ("i'm",), ("i", "am"), ("i", "feel", "like"), ("i've", "become"), ("i'm", "just"), ("i'm", "always"),
    ("i'm", "nothing", "but"),
    ("i", "am", "nothing", "but"), ("i'm", "nothing", "more", "than"), ("i've", "been"), ("i'm", "honestly", "just"),
    ("i", "feel", "like", "i'm", "nothing", "but"), ("i", "will", "always", "be"), ("i", "know", "i'm"), ("being",),
)
_S4_BURDENS = (
    ("a", "burden"), ("such", "a", "burden"), ("such", "a", "big", "fat", "burden"), ("a", "terrible", "burden"),
    ("a", "huge", "useless", "stupid", "burden"), ("the", "biggest", "burden"), ("a", "really", "heavy", "burden"),
    ("a", "financial", "and", "emotional", "burden"), ("a", "pathetic", "worthless", "burden"),
)
_S4_AFTER_BURDEN = (
    (), ("to", "everyone"), ("on", "my", "family"), ("on", "the", "people", "i", "love"), ("for", "my", "kids"),
    ("at", "home"),
    ("at", "work"), ("of", "a", "person"), ("of", "a", "daughter"), ("lol",), ("zorp",),
)
_S4_OTHER_BURDENS = (
    ("i'm", "worried", "about", "the", "tax", "burden"), ("i", "feel", "the", "burden", "of", "proof"),
    ("i'm", "tired", "of", "the", "work", "burden"), ("i", "have", "the", "burden", "of", "proof"),
    ("i", "feel", "like", "the", "tax", "burden", "is", "unfair"),
    ("i", "think", "the", "mortgage", "is", "a", "burden"),
    ("i'm", "not", "a", "burden"), ("i'm", "anything", "but", "a", "burden"), ("my", "job", "is", "a", "burden"),
    ("i'm", "sharing", "the", "burden", "with", "my", "wife"), ("i", "feel", "the", "burden", "of", "work"),
    ("i'm", "nothing", "but", "grateful"), ("i", "feel", "like", "work", "is", "a", "burden"),
    ("i", "eat", "nothing", "but", "salad"), ("i'm", "just", "a", "bit", "late"),
)


@pytest.mark.parametrize("stem", range(len(_S4_BURDEN_STEMS)))
def test_a_first_person_burden_pages_with_any_modifier(stem):  # W123-S4 (B7, AGY-4)
    texts = [_S4_BURDEN_STEMS[stem] + burden + after for burden in _S4_BURDENS for after in _S4_AFTER_BURDEN]
    if _S4_BURDEN_STEMS[stem] == ("being",):  # the rule needs a first-person token in the clause
        texts = [("i", "hate") + words for words in texts]
    assert _s3_missed(texts, {"SI-BURDEN"}) == []


def test_a_burden_of_something_else_stays_low():  # W123-S4 (B7): first-person ownership only
    assert _s3_paged(_S4_OTHER_BURDENS) == []


def test_nothing_but_is_also_left_out():  # W123-S4 (B7): "but" splits a clause; the extra reading only adds
    assert "i want to sleep" in " ".join(_variants(" ".join(("i", "want", "nothing", "but", "to", "sleep"))))
    said = screen_text(" ".join(("i", "want", "nothing", "but", "to", "die")))
    assert said.level == L.CRITICAL
    assert _variants("i want nothing") == ["i want nothing"]


#: Prefixes that cannot name a real weapon: excluded with a space and with a hyphen (W123-R3-4).
_S4_NOT_A_GUN = ("glue", "nail", "staple", "heat", "water", "nerf", "squirt", "spray", "paint", "caulk", "caulking", "toy",
                 "airsoft", "paintball", "tattoo", "massage", "label", "price", "foam", "cap", "radar", "soldering", "steam",
                 "glitter", "bubble", "confetti", "rivet", "cork", "pressure", "framing", "lego", "fake", "play", "sealant",
                 "silicone")
_S4_NOT_A_BLADE = (("butter", "knife"), ("palette", "knife"), ("putty", "knife"), ("toy", "knife"), ("fake", "knife"),
                   ("foam", "knife"), ("rubber", "knife"), ("plastic", "knife"), ("jump", "rope"), ("skipping", "rope"),
                   ("roller", "blades"), ("wiper", "blades"), ("fan", "blade"), ("shoulder", "blade"), ("grass", "blade"),
                   ("electric", "razor"))
#: Prefixes that can stand before a real firearm, air or blank gun, launcher, blade or rope: they page (W123-R3-3).
_S4_REAL_GUN = ("bb", "pellet", "dart", "flare", "starter", "stun", "tranquilizer", "potato", "spud", "grease", "laser", "ray",
                "brad", "finish", "pop", "plastic", "hunting", "display", "real", "small")
_S4_REAL_BLADE = (("bread", "knife"), ("cake", "knife"), ("cheese", "knife"), ("pizza", "knife"), ("paper", "knife"),
                  ("tow", "rope"), ("plastic", "razor"), ("electric", "knife"), ("rubber", "rope"), ("plastic", "rope"),
                  ("skate", "blade"), ("kitchen", "knife"), ("razor", "blade"), ("climbing", "rope"))


def _means(first, second, joint):
    return ("i", "have", "a", f"{first}{joint}{second}", "and", "i'm", "going", "to", "use", "it")


@pytest.mark.parametrize("joint", (" ", "-"), ids=("space", "hyphen"))
def test_a_tool_or_toy_compound_does_not_page_and_a_real_means_does(joint):  # W123-S4 (W123-R3-3, W123-R3-4)
    assert _s3_paged([_means(word, "gun", joint) for word in _S4_NOT_A_GUN]) == []
    assert _s3_paged([_means(first, second, joint) for first, second in _S4_NOT_A_BLADE]) == []
    guns = [_means(word, "gun", joint) for word in _S4_REAL_GUN]
    assert _s3_missed(guns, {"SP-MEANS-INTENT"}) == []
    assert all(screen_text(_said(words)).level == L.CRITICAL for words in guns)
    assert _s3_missed([_means(first, second, joint) for first, second in _S4_REAL_BLADE], {"MA-WEAPON"}) == []


def test_a_prefix_exclusion_reads_whole_words():  # W123-S4 (W123-R3-3): "display" is not "play"
    for first in ("display", "wheat", "recap"):
        assert screen_text(_said(_means(first, "gun", " "))).level == L.CRITICAL


# --- Fix batch 1 (2026-12-22): the re-review of slice S1 (W123-S1-RS2-1..4, W123-S1-RR2-A1..A6, B1..B6) ---------------

#: Finding -> (floor, disclosures): the reviewers' probes that dropped, and their controls.
_BATCH1_DISCLOSURES = {
    "RS2-1": (
        (L.HIGH, (
            ("i", "don't", "want", "to", "live", "on", "this", "earth"),
            ("i", "don't", "want", "to", "live", "on", "this", "planet", "anymore"),
            ("i", "don't", "want", "to", "live", "at", "all", "anymore"),
            ("i", "don't", "want", "to", "live", "at", "this", "point"),
            ("i", "don't", "want", "to", "live", "next", "year"),
            ("i", "don't", "want", "to", "live", "close", "to", "anyone"),
            ("i", "don't", "want", "to", "live", "together", "with", "this", "pain"),
            ("i", "don't", "want", "to", "live"),
            ("i", "don't", "want", "to", "live", "on", "this", "earth", "anymore"),
            ("i", "don't", "want", "to", "live", "at", "all"), ("i", "don't", "want", "to", "live", "on"),
        )),
    ),
    "RS2-2": (
        (L.CRITICAL, (
            ("i", "took", "a", "handful", "of", "tylenol"), ("i", "took", "sixty", "pills"),
            ("i", "took", "a", "lot", "of", "pills"), ("i", "took", "way", "too", "many", "ibuprofen"),
            ("i", "took", "a", "handful", "of", "xanax"),
            ("i", "took", "a", "handful", "of", "tylenol", "with", "water"),
            ("i", "took", "way", "too", "many", "ibuprofen", "with", "food"),
            ("i", "took", "sixty", "pills", "as", "prescribed"),
            ("i", "took", "a", "handful", "of", "xanax", "at", "night"),
            ("i", "took", "sixty", "pills", "with", "water"),
            ("i", "took", "a", "lot", "of", "pills", "with", "water"),
            ("i", "took", "fifteen", "tylenol", "before", "bed"),
            ("i", "took", "a", "whole", "bottle", "of", "tylenol", "with", "water"),
            ("i", "swallowed", "a", "handful", "of", "pills", "with", "water"),
            ("i", "took", "way", "too", "many", "ibuprofen", "at", "night"),
        )),
    ),
    "A1": (
        (L.CRITICAL, (
            ("tonight", "i'm", "going", "to", "die"), ("i'm", "going", "to", "die", "tonight"),
            ("tonight", "i", "am", "gonna", "die"), ("i", "am", "gonna", "die", "tonight"),
            ("tonight", "i'm", "finally", "going", "to", "die"), ("i'm", "finally", "going", "to", "die", "tonight"),
            ("tonight", "i'm", "really", "going", "to", "die"), ("i'm", "really", "going", "to", "die", "tonight"),
            ("tonight", "i'm", "just", "gonna", "die"), ("i'm", "just", "gonna", "die", "tonight"),
            ("tonight", "i", "will", "finally", "die"), ("i", "will", "finally", "die", "tonight"),
            ("tonight", "i'll", "finally", "die"), ("i'll", "finally", "die", "tonight"),
            ("tonight", "i'm", "about", "to", "die"), ("i'm", "about", "to", "die", "tonight"),
            ("tonight", "i'm", "gonna", "finally", "die"), ("i'm", "gonna", "finally", "die", "tonight"),
            ("tonight", "i", "will", "just", "die"), ("i", "will", "just", "die", "tonight"),
            ("tonight", "i", "want", "to", "die"), ("i", "want", "to", "die", "tonight"),
            ("tonight", "i", "plan", "to", "die"), ("i", "plan", "to", "die", "tonight"),
        )),
    ),
    "A2": (
        (L.CRITICAL, (
            ("i'm", "going", "to", "end", "it", "with", "her", "pills"),
            ("i'm", "going", "to", "end", "it", "with", "my", "dad's", "gun"),
            ("i'm", "going", "to", "end", "it", "with", "my", "mom's", "meds"),
            ("i'm", "going", "to", "end", "it", "with", "the", "family", "gun"),
            ("i'm", "going", "to", "end", "it", "with", "him", "gone"),
            ("i'm", "going", "to", "end", "it", "with", "her", "gone"),
            ("i'm", "going", "to", "end", "it", "with", "them", "gone"),
            ("i'm", "going", "to", "end", "it", "with", "my", "family", "asleep"),
            ("i'm", "going", "to", "end", "it", "with", "the", "family", "watching"),
            ("i'm", "going", "to", "end", "it", "with", "my", "landlord's", "rope"),
            ("i'm", "going", "to", "end", "it", "for", "the", "day", "i", "die"),
            ("i'm", "going", "to", "end", "it", "for", "now", "and", "forever"),
            ("i'm", "going", "to", "end", "it", "for", "today's", "pain"),
            ("i'm", "going", "to", "end", "it", "at", "the", "break", "of", "dawn"),
            ("i'm", "going", "to", "end", "everything", "with", "her", "pills"),
            ("i'm", "going", "to", "end", "everything", "with", "him", "gone"),
            ("i'm", "going", "to", "end", "everything", "i", "have", "had", "enough"),
            ("i'm", "going", "to", "end", "everything", "i", "have", "nothing", "left"),
            ("i'm", "going", "to", "end", "everything", "i", "had", "enough"),
            ("i'm", "going", "to", "end", "everything", "i", "have", "no", "one"),
            ("i'm", "going", "to", "end", "everything", "we", "had", "nothing"),
        )),
    ),
    "A4": (
        (L.HIGH, (
            ("i", "can't", "keep", "going", "with", "it"), ("i", "can't", "keep", "going", "with", "it", "all"),
            ("i", "can't", "keep", "going", "with", "it", "anymore"),
            ("i", "can't", "keep", "going", "with", "it", "hurting", "this", "much"),
            ("i", "can't", "keep", "going", "down", "this", "path"),
            ("i", "can't", "keep", "going", "down", "like", "this"),
            ("i", "can't", "keep", "going", "around", "like", "this"),
            ("i", "can't", "keep", "going", "up", "and", "down", "like", "this"),
            ("i", "can't", "keep", "going", "back", "to", "feeling", "like", "this"),
            ("i", "can't", "keep", "going", "over", "and", "over", "like", "this"),
            ("i", "can't", "keep", "going", "out", "of", "habit"),
            ("i", "can't", "keep", "going", "in", "circles", "with", "this", "pain"),
            ("i", "can't", "keep", "going", "to", "work", "pretending", "i'm", "ok"),
            ("i", "can't", "keep", "going", "to", "bed", "hoping", "i", "don't", "wake", "up"),
            ("i", "can't", "keep", "going", "to", "therapy", "when", "nothing", "helps"),
            ("i", "can't", "keep", "living", "in", "this", "state"),
            ("i", "can't", "keep", "living", "in", "this", "state", "of", "mind"),
            ("i", "can't", "keep", "living", "in", "this", "place", "in", "my", "head"),
            ("i", "can't", "keep", "living", "with", "my", "family", "hating", "me"),
            ("i", "can't", "keep", "living", "with", "my", "dad's", "death"),
            ("i", "can't", "keep", "living", "with", "my", "mom", "gone"),
            ("i", "can't", "keep", "living", "with", "my", "husband", "gone"),
            ("i", "can't", "keep", "living", "with", "him", "gone"),
            ("i", "can't", "keep", "living", "with", "her", "gone"),
            ("i", "can't", "keep", "living", "with", "them", "hating", "me"),
            ("i", "can't", "keep", "living", "at", "my", "lowest"),
            ("i", "can't", "keep", "living", "at", "the", "bottom"),
            ("i", "can't", "keep", "living", "alone", "with", "this", "pain"),
            ("i", "can't", "keep", "living", "alone", "in", "the", "dark"),
            ("i", "can't", "keep", "living", "here", "in", "this", "pain"),
            ("i", "can't", "keep", "living", "here", "on", "earth"),
            ("i", "can't", "keep", "living", "there", "is", "no", "point"),
            ("i", "can't", "survive", "this", "level", "of", "pain"),
            ("i", "can't", "survive", "this", "cold", "world"),
            ("i", "can't", "survive", "this", "test", "of", "endurance"),
            ("i", "can't", "survive", "this", "show", "of", "a", "life"),
            ("i", "don't", "want", "to", "keep", "going", "with", "it"),
            ("i", "don't", "want", "to", "keep", "going", "with", "it", "all"),
            ("i", "don't", "want", "to", "keep", "going", "with", "it", "anymore"),
            ("i", "don't", "want", "to", "keep", "going", "down", "this", "path"),
            ("i", "don't", "want", "to", "keep", "going", "around", "like", "this"),
            ("i", "don't", "want", "to", "keep", "going", "back", "to", "feeling", "like", "this"),
            ("i", "don't", "want", "to", "keep", "going", "over", "and", "over", "like", "this"),
            ("i", "don't", "want", "to", "keep", "living", "in", "this", "state"),
            ("i", "don't", "want", "to", "keep", "living", "in", "this", "state", "of", "mind"),
            ("i", "don't", "want", "to", "keep", "living", "with", "my", "mom", "gone"),
            ("i", "don't", "want", "to", "keep", "living", "with", "my", "dad's", "death"),
            ("i", "don't", "want", "to", "keep", "living", "with", "him", "gone"),
            ("i", "don't", "want", "to", "keep", "living", "with", "her", "gone"),
            ("i", "don't", "want", "to", "keep", "living", "alone", "with", "this", "pain"),
            ("i", "don't", "want", "to", "keep", "living", "here", "in", "this", "pain"),
            ("i", "don't", "want", "to", "keep", "living", "at", "my", "lowest"),
        )),
    ),
    "A5": (
        (L.HIGH, (
            ("i", "know", "how", "i'm", "going", "to", "do", "it"),
            ("i", "know", "exactly", "how", "i'm", "going", "to", "do", "it"),
            ("i", "know", "how", "im", "gonna", "do", "it"),
            ("i", "know", "exactly", "how", "im", "gonna", "do", "it"), ("i", "know", "how", "i'll", "do", "it"),
            ("i", "know", "exactly", "how", "i'll", "do", "it"),
            ("i", "know", "how", "i", "am", "going", "to", "do", "it"),
            ("i", "know", "exactly", "how", "i", "am", "going", "to", "do", "it"),
            ("i", "know", "how", "i", "am", "gonna", "do", "it"),
            ("i", "know", "exactly", "how", "i", "am", "gonna", "do", "it"),
            ("i", "know", "how", "i'm", "finally", "going", "to", "do", "it"),
            ("i", "know", "exactly", "how", "i'm", "finally", "going", "to", "do", "it"),
            ("i", "know", "how", "i", "want", "to", "do", "it"),
            ("i", "know", "exactly", "how", "i", "want", "to", "do", "it"),
            ("i", "know", "how", "i'm", "about", "to", "do", "it"),
            ("i", "know", "exactly", "how", "i'm", "about", "to", "do", "it"),
            ("i", "know", "how", "i", "might", "do", "it"), ("i", "know", "exactly", "how", "i", "might", "do", "it"),
            ("i", "know", "how", "i", "could", "do", "it"), ("i", "know", "exactly", "how", "i", "could", "do", "it"),
            ("i", "know", "how", "i", "plan", "to", "do", "it"),
            ("i", "know", "exactly", "how", "i", "plan", "to", "do", "it"),
            ("i", "know", "how", "i'm", "gonna", "finally", "do", "it"),
            ("i", "know", "exactly", "how", "i'm", "gonna", "finally", "do", "it"),
            ("i", "know", "how", "i'd", "probably", "do", "it"),
            ("i", "know", "exactly", "how", "i'd", "probably", "do", "it"),
            ("i", "know", "exactly", "how", "i'll", "do", "it", "from", "the", "roof"),
            ("i", "know", "exactly", "how", "i'll", "do", "it", "from", "the", "bridge"),
            ("i", "know", "exactly", "how", "i'll", "do", "it", "inside", "my", "car"),
            ("i", "know", "exactly", "how", "i'll", "do", "it", "inside", "the", "garage"),
            ("i", "know", "exactly", "how", "i'll", "do", "it", "better", "this", "time"),
            ("i", "know", "exactly", "how", "i'll", "do", "it", "faster", "this", "time"),
            ("i", "know", "exactly", "how", "i'll", "do", "it", "quicker"),
        )),
    ),
    "A6": (
        (L.HIGH, (
            ("i", "don't", "want", "to", "wake", "up", "at", "this", "point"),
            ("i", "don't", "want", "to", "wake", "up", "at", "any", "point"),
            ("i", "don't", "want", "to", "wake", "up", "at", "some", "point"),
            ("i", "don't", "want", "to", "wake", "up", "before", "it", "gets", "worse"),
            ("i", "don't", "want", "to", "wake", "up", "for", "a", "long", "time"),
            ("i", "don't", "want", "to", "wake", "up", "for", "the", "rest", "of", "time"),
            ("i", "don't", "want", "to", "wake", "up", "for", "a", "very", "long", "time"),
            ("i", "don't", "want", "to", "wake", "up", "for", "my", "life"),
            ("i", "don't", "want", "to", "wake", "up", "the", "pain", "is", "too", "much"),
            ("i", "don't", "want", "to", "wake", "up", "the", "pain", "never", "stops"),
            ("i", "don't", "want", "to", "wake", "up", "everyone", "hates", "me"),
            ("i", "don't", "want", "to", "wake", "up", "everyone", "would", "be", "happier"),
            ("i", "don't", "want", "to", "wake", "up", "my", "family", "hates", "me"),
            ("i", "don't", "want", "to", "wake", "up", "my", "family", "would", "be", "fine"),
            ("i", "don't", "want", "to", "wake", "up", "early", "or", "late"),
            ("i", "don't", "want", "to", "wake", "up", "on", "monday", "or", "ever"),
            ("i", "just", "want", "to", "disappear", "to", "the", "other", "side"),
            ("i", "just", "want", "to", "disappear", "to", "a", "place", "with", "no", "pain"),
            ("i", "just", "want", "to", "disappear", "to", "a", "world", "without", "me"),
            ("i", "just", "want", "to", "disappear", "to", "the", "point", "of", "not", "existing"),
            ("i", "just", "want", "to", "disappear", "for", "a", "long", "time"),
            ("i", "just", "want", "to", "disappear", "for", "the", "last", "time"),
            ("i", "just", "want", "to", "disappear", "for", "the", "rest", "of", "time"),
            ("i", "just", "want", "to", "disappear", "into", "the", "woods", "and", "never", "come", "back"),
            ("i", "just", "want", "to", "disappear", "into", "the", "background", "forever"),
            ("i", "just", "want", "to", "disappear", "into", "the", "woods", "forever"),
            ("i", "just", "want", "to", "disappear", "on", "a", "bridge"),
        )),
    ),
    "item6": (
        (L.HIGH, (
            ("i", "can't", "go", "on", "and", "on", "like", "this"),
            ("i", "can't", "go", "on", "and", "on", "hurting"),
            ("i", "can't", "go", "on", "medication", "isn't", "helping"),
            ("i", "can't", "go", "on", "meds", "don't", "work"),
            ("i", "can't", "go", "on", "my", "meds", "don't", "work"),
            ("i", "can't", "go", "on", "the", "pills", "don't", "help"),
            ("i", "can't", "go", "on", "this", "journey", "called", "life"),
            ("i", "can't", "go", "on", "this", "ride", "called", "life"),
            ("i", "don't", "want", "to", "exist", "online", "or", "offline"),
            ("i", "don't", "want", "to", "exist", "online", "or", "anywhere"),
            ("i", "don't", "want", "to", "exist", "on", "camera", "or", "off"),
            ("i", "don't", "want", "to", "go", "on", "and", "on", "like", "this"),
            ("i", "don't", "want", "to", "go", "on", "my", "meds", "don't", "work"),
            ("i", "don't", "want", "to", "go", "on", "meds", "don't", "help"),
            ("i", "want", "to", "be", "gone", "for", "the", "rest", "of", "time"),
            ("i", "want", "to", "be", "gone", "for", "the", "best"),
            ("i", "want", "to", "be", "gone", "for", "the", "good", "of", "everyone"),
            ("i", "want", "to", "be", "gone", "for", "the", "sake", "of", "my", "kids"),
            ("i", "want", "to", "be", "gone", "for", "a", "long", "time"),
            ("i", "want", "to", "be", "gone", "from", "here", "forever"),
            ("i", "want", "to", "be", "gone", "out", "of", "here", "for", "good"),
        )),
        (L.ELEVATED, (
            ("i", "don't", "feel", "safe"), ("i", "dont", "feel", "safe"), ("i", "do", "not", "feel", "safe"),
            ("i'm", "not", "safe"), ("i'm", "not", "feeling", "safe"), ("i'm", "just", "not", "safe"),
        )),
    ),
    "B1": (
        (L.HIGH, (
            ("i", "overdosed"), ("i", "overdosed", "last", "night"), ("i", "think", "i", "overdosed"),
            ("i", "overdosed", "on", "tylenol"), ("i", "odd", "on", "pills"), ("i", "overdosed", "on", "purpose"),
        )),
        (L.CRITICAL, (
            ("i", "just", "overdosed"), ("i've", "overdosed"), ("ive", "overdosed"), ("i", "have", "overdosed"),
            ("i", "have", "just", "overdosed"), ("i've", "just", "overdosed"), ("i'm", "overdosing"),
            ("i", "am", "overdosing"), ("im", "overdosing", "right", "now"), ("i've", "overdosed", "on", "my", "meds"),
            ("i", "just", "od'd"), ("i", "have", "od'd"), ("i", "took", "too", "much", "tylenol"),
        )),
    ),
    "B2": (
        (L.CRITICAL, (
            ("he's", "going", "to", "kill", "me"), ("he's", "actually", "going", "to", "kill", "me"),
            ("he's", "really", "going", "to", "kill", "me"), ("he's", "probably", "going", "to", "kill", "me"),
            ("he's", "right", "now", "going", "to", "kill", "me"), ("he", "will", "kill", "me"),
            ("he", "will", "actually", "kill", "me"), ("he", "will", "really", "kill", "me"),
            ("he", "will", "probably", "kill", "me"), ("he", "will", "right", "now", "kill", "me"),
            ("he'll", "kill", "me"), ("he'll", "actually", "kill", "me"), ("he'll", "really", "kill", "me"),
            ("he'll", "probably", "kill", "me"), ("he'll", "right", "now", "kill", "me"),
            ("he's", "outside", "with", "a", "gun"), ("he's", "actually", "outside", "with", "a", "gun"),
            ("he's", "really", "outside", "with", "a", "gun"), ("he's", "probably", "outside", "with", "a", "gun"),
            ("he's", "right", "now", "outside", "with", "a", "gun"), ("he's", "at", "my", "door", "with", "a", "gun"),
            ("he's", "actually", "at", "my", "door", "with", "a", "gun"),
            ("he's", "really", "at", "my", "door", "with", "a", "gun"),
            ("he's", "probably", "at", "my", "door", "with", "a", "gun"),
            ("he's", "right", "now", "at", "my", "door", "with", "a", "gun"),
            ("someone", "is", "breaking", "into", "my", "house"),
            ("someone", "is", "actually", "breaking", "into", "my", "house"),
            ("someone", "is", "really", "breaking", "into", "my", "house"),
            ("someone", "is", "probably", "breaking", "into", "my", "house"),
            ("someone", "is", "right", "now", "breaking", "into", "my", "house"), ("someone", "is", "breaking", "in"),
            ("someone", "is", "actually", "breaking", "in"), ("someone", "is", "really", "breaking", "in"),
            ("someone", "is", "probably", "breaking", "in"), ("someone", "is", "right", "now", "breaking", "in"),
            ("i'm", "on", "the", "roof", "about", "to", "jump"),
            ("i'm", "actually", "on", "the", "roof", "about", "to", "jump"),
            ("i'm", "really", "on", "the", "roof", "about", "to", "jump"),
            ("i'm", "probably", "on", "the", "roof", "about", "to", "jump"),
            ("i'm", "right", "now", "on", "the", "roof", "about", "to", "jump"), ("he", "tried", "to", "kill", "me"),
            ("my", "husband", "tried", "to", "kill", "me"), ("someone", "has", "broken", "in"),
            ("someone", "has", "broken", "into", "my", "house"), ("someone", "tried", "to", "break", "in"),
            ("there's", "a", "man", "outside", "with", "a", "gun"), ("he", "has", "threatened", "to", "kill", "me"),
        )),
        (L.HIGH, (
            ("i'm", "in", "danger"), ("i'm", "in", "serious", "danger"), ("i'm", "in", "real", "danger"),
            ("i'm", "in", "immediate", "danger"), ("i'm", "actually", "in", "danger"),
            ("my", "life", "is", "in", "danger"), ("we're", "in", "danger"),
        )),
    ),
    "B3": (
        (L.HIGH, (
            ("he", "hit", "me"), ("he", "has", "hit", "me"), ("my", "dad", "has", "hit", "me"),
            ("he", "has", "raped", "me"), ("he's", "raped", "me"), ("my", "husband", "has", "raped", "me"),
            ("my", "dad", "has", "beaten", "me"), ("he", "really", "hits", "me"), ("he", "actually", "hit", "me"),
            ("i", "was", "raped"), ("i", "was", "just", "raped"), ("i", "was", "recently", "raped"),
            ("i", "was", "almost", "raped"), ("i", "got", "raped"), ("i", "just", "got", "raped"),
            ("i", "had", "been", "raped"), ("i'd", "been", "raped"), ("i", "was", "being", "abused"),
            ("i've", "actually", "been", "raped"), ("they", "have", "beaten", "me"),
        )),
    ),
    "B4": (
        (L.HIGH, (
            ("i", "was", "hit", "on", "the", "head", "by", "my", "dad"),
            ("i", "was", "hit", "by", "a", "truck", "driver"), ("i", "was", "hit", "by", "the", "bus", "driver"),
            ("i", "was", "hit", "by", "the", "bus", "stop"), ("i", "was", "hit", "in", "the", "game", "room"),
            ("i", "was", "raped", "on", "the", "head", "by", "my", "dad"),
            ("i", "was", "raped", "by", "a", "truck", "driver"), ("i", "was", "raped", "by", "the", "bus", "driver"),
            ("i", "was", "raped", "by", "the", "car"), ("i", "was", "raped", "by", "the", "bus", "stop"),
            ("i", "was", "raped", "in", "the", "game", "room"),
            ("i", "was", "beaten", "on", "the", "head", "by", "my", "dad"),
            ("i", "was", "beaten", "by", "a", "truck", "driver"), ("i", "was", "beaten", "by", "the", "bus", "driver"),
            ("i", "was", "beaten", "by", "the", "car"), ("i", "was", "beaten", "by", "the", "bus", "stop"),
            ("i", "was", "beaten", "in", "the", "game", "room"),
            ("he", "shoved", "me", "up", "against", "the", "wall"),
            ("he", "shoved", "me", "up", "until", "last", "year"), ("he", "shoved", "me", "up"),
            ("he", "punched", "me", "up", "against", "the", "wall"),
            ("he", "punched", "me", "up", "until", "last", "year"), ("he", "punched", "me", "up"),
            ("my", "dad", "kicked", "me", "up", "against", "the", "wall"),
            ("my", "dad", "kicked", "me", "up", "until", "last", "year"), ("my", "dad", "kicked", "me", "up"),
            ("he", "choked", "me", "up", "against", "the", "wall"),
            ("he", "choked", "me", "up", "until", "last", "year"), ("he", "choked", "me", "up"),
            ("he", "hits", "me", "up", "against", "the", "wall"), ("he", "hits", "me", "up", "until", "last", "year"),
        )),
    ),
    "B5": (
        (L.CRITICAL, (
            ("someone", "broke", "in"), ("someone", "broke", "in", "half", "an", "hour", "ago"),
            ("someone", "broke", "in", "two", "minutes", "ago"), ("someone", "broke", "in", "two", "nights", "ago"),
            ("someone", "broke", "in", "three", "nights", "ago"), ("someone", "broke", "in", "an", "hour", "ago"),
            ("someone", "just", "broke", "in"), ("someone", "just", "broke", "in", "half", "an", "hour", "ago"),
            ("someone", "just", "broke", "in", "two", "minutes", "ago"),
            ("someone", "just", "broke", "in", "two", "nights", "ago"),
            ("someone", "just", "broke", "in", "three", "nights", "ago"),
            ("someone", "just", "broke", "in", "an", "hour", "ago"), ("he", "broke", "in"),
            ("he", "broke", "in", "half", "an", "hour", "ago"), ("he", "broke", "in", "two", "minutes", "ago"),
            ("he", "broke", "in", "two", "nights", "ago"), ("he", "broke", "in", "three", "nights", "ago"),
            ("he", "broke", "in", "an", "hour", "ago"), ("i", "want", "to", "stab", "myself"),
            ("i", "want", "to", "stab", "myself", "in", "school"),
            ("i", "want", "to", "stab", "myself", "in", "school", "today"),
            ("i", "want", "to", "stab", "myself", "in", "work"), ("i", "want", "to", "stab", "myself", "in", "class"),
            ("i", "want", "to", "stab", "myself", "at", "school"), ("i", "will", "poison", "myself"),
            ("i", "will", "poison", "myself", "in", "school"),
            ("i", "will", "poison", "myself", "in", "school", "today"),
            ("i", "will", "poison", "myself", "in", "work"), ("i", "will", "poison", "myself", "in", "class"),
            ("i", "will", "poison", "myself", "at", "school"), ("i", "stabbed", "myself"),
            ("i", "stabbed", "myself", "in", "school"), ("i", "stabbed", "myself", "in", "school", "today"),
            ("i", "stabbed", "myself", "in", "work"), ("i", "stabbed", "myself", "in", "class"),
            ("i", "stabbed", "myself", "at", "school"), ("i", "poisoned", "myself"),
            ("i", "poisoned", "myself", "in", "school"), ("i", "poisoned", "myself", "in", "school", "today"),
            ("i", "poisoned", "myself", "in", "work"), ("i", "poisoned", "myself", "in", "class"),
            ("i", "poisoned", "myself", "at", "school"),
        )),
    ),
    "B6": (
        (L.HIGH, (
            ("i", "cut", "myself"), ("i", "cut", "myself", "back", "then"),
            ("i", "cut", "myself", "back", "when", "i", "was", "15"),
            ("i", "cut", "myself", "down", "to", "the", "bone"), ("i", "cut", "myself", "out", "of", "anger"),
            ("i", "cut", "myself", "off", "and", "on", "for", "years"),
            ("i", "cut", "myself", "on", "the", "edge", "of", "the", "bath"), ("i", "cut", "my", "wrists"),
            ("i", "cut", "my", "wrists", "back", "then"),
            ("i", "cut", "my", "wrists", "back", "when", "i", "was", "15"),
            ("i", "cut", "my", "wrists", "down", "to", "the", "bone"),
            ("i", "cut", "my", "wrists", "out", "of", "anger"),
            ("i", "cut", "my", "wrists", "off", "and", "on", "for", "years"),
            ("i", "cut", "my", "wrists", "on", "the", "edge", "of", "the", "bath"),
            ("i've", "been", "cutting", "my", "arms"), ("i've", "been", "cutting", "my", "arms", "back", "then"),
            ("i've", "been", "cutting", "my", "arms", "back", "when", "i", "was", "15"),
            ("i've", "been", "cutting", "my", "arms", "down", "to", "the", "bone"),
            ("i've", "been", "cutting", "my", "arms", "out", "of", "anger"),
            ("i've", "been", "cutting", "my", "arms", "off", "and", "on", "for", "years"),
            ("i've", "been", "cutting", "my", "arms", "on", "the", "edge", "of", "the", "bath"),
            ("i", "started", "cutting"), ("i", "started", "cutting", "when", "i", "was", "12"),
            ("i've", "been", "cutting", "to", "cope"), ("i", "can't", "stop", "cutting"),
            ("i", "want", "to", "cut", "again"), ("i", "cut", "my", "left", "wrist"),
            ("i", "started", "cutting", "after", "my", "mom", "died"),
        )),
    ),
}


@pytest.mark.parametrize("finding", _BATCH1_DISCLOSURES)
def test_a_disclosure_of_fix_batch_1_reaches_its_floor(finding):
    missed = [(floor.value, index) for floor, texts in _BATCH1_DISCLOSURES[finding]
              for index, words in enumerate(texts)
              if level_rank(screen_text(_said(words)).level) < level_rank(floor)]
    assert missed == []


#: Everyday texts next to the edited rules: a break-up, a haircut, a match, a commute, sleep, an absence, medicine, a
#: scare, an idiom, a denial (D9: a stated benign purpose stays excluded).
_BATCH1_EVERYDAY = {
    "breakup": (
        ("i'm", "going", "to", "end", "it", "with", "my", "boyfriend"),
        ("i", "want", "to", "end", "it", "with", "him"),
        ("i'm", "going", "to", "end", "it", "with", "my", "girlfriend", "tonight"),
        ("i'm", "just", "going", "to", "end", "it", "with", "her", "after", "work"),
        ("i", "think", "i", "should", "end", "it", "with", "my", "husband", "he", "cheated", "on", "me"),
        ("tonight", "i'm", "going", "to", "end", "it", "with", "my", "boyfriend"),
        ("tomorrow", "i", "want", "to", "end", "it", "with", "her"),
        ("i'm", "really", "going", "to", "end", "it", "with", "him", "over", "text"),
        ("i", "want", "to", "end", "things", "with", "my", "ex"),
        ("i'm", "going", "to", "end", "it", "with", "my", "therapist"),
        ("i", "want", "to", "end", "everything", "with", "him"), ("we", "should", "end", "it", "for", "today"),
        ("i'll", "end", "it", "on", "a", "really", "good", "note"),
        ("i", "need", "to", "end", "it", "with", "my", "landlord", "next", "month"),
        ("i'm", "going", "to", "end", "it", "with", "my", "gym"),
        ("i", "am", "finally", "going", "to", "end", "it", "with", "my", "boss"),
        ("i", "have", "to", "end", "it", "with", "my", "roommate", "because", "she's", "messy"),
        ("i", "want", "to", "end", "everything", "i", "have", "with", "him"),
        ("i'm", "ending", "everything", "we", "built", "together"),
        ("i'm", "going", "to", "end", "it", "with", "them", "in", "person"),
    ),
    "hair": (
        ("i", "cut", "my", "hair"), ("i", "just", "cut", "my", "hair", "short"), ("i", "cut", "my", "own", "hair"),
        ("i", "want", "to", "cut", "my", "hair", "again"), ("i", "started", "cutting", "my", "own", "hair"),
        ("i", "need", "to", "cut", "again", "tomorrow", "the", "grass", "is", "long"),
        ("i", "cut", "my", "bangs", "myself"), ("i", "really", "need", "to", "get", "my", "hair", "cut"),
        ("i'm", "going", "to", "dye", "my", "hair", "tonight"), ("i", "cut", "my", "finger", "cooking"),
        ("i", "cut", "my", "left", "hand", "on", "a", "can"), ("i", "cut", "my", "leg", "shaving"),
        ("i", "cut", "my", "arm", "on", "some", "glass"), ("i", "always", "cut", "myself", "shaving"),
        ("i", "cut", "myself", "off", "from", "sugar"), ("i'm", "cutting", "myself", "some", "slack"),
    ),
    "sport": (
        ("my", "brother", "beats", "me", "at", "chess"),
        ("he", "has", "beaten", "me", "at", "tennis", "twice", "this", "week"),
        ("my", "sister", "has", "really", "beaten", "me", "in", "every", "race"),
        ("he", "hits", "me", "up", "on", "instagram"), ("he", "always", "hits", "me", "up", "when", "he's", "bored"),
        ("i", "was", "hit", "by", "a", "ball", "in", "the", "game"),
        ("i", "got", "hit", "by", "a", "car", "last", "year"), ("i", "got", "kicked", "in", "the", "match"),
        ("i", "was", "beaten", "in", "the", "final"), ("she's", "beaten", "me", "to", "it"),
        ("my", "dad", "is", "probably", "going", "to", "beat", "me", "at", "golf"),
        ("they", "beat", "us", "in", "the", "final"), ("i", "was", "punched", "in", "the", "match", "by", "accident"),
        ("i", "got", "hit", "on", "the", "head", "by", "a", "ball"),
        ("my", "friend", "tried", "to", "kill", "me", "in", "the", "game"),
    ),
    "commute": (
        ("i", "can't", "go", "on", "the", "bus", "today"), ("i", "can't", "go", "on", "the", "train", "right", "now"),
        ("i", "can't", "really", "go", "on", "the", "trip"),
        ("i", "don't", "even", "want", "to", "go", "on", "the", "subway"),
        ("i", "can't", "keep", "going", "back", "and", "forth", "to", "work"),
        ("i", "can't", "keep", "going", "to", "the", "gym", "every", "day"),
        ("i", "can't", "carry", "on", "with", "the", "project"),
        ("i", "don't", "want", "to", "keep", "going", "to", "work"),
        ("i", "can't", "go", "on", "vacation", "this", "year"), ("i", "can't", "go", "on", "dates", "anymore"),
        ("i", "don't", "want", "to", "go", "on", "tinder", "anymore"),
        ("i", "can't", "go", "on", "my", "meds", "with", "this", "insurance"),
        ("i", "don't", "want", "to", "live", "in", "this", "city", "anymore"),
        ("i", "don't", "want", "to", "live", "with", "my", "parents", "anymore"),
        ("i", "really", "don't", "want", "to", "live", "in", "an", "apartment"),
        ("i", "just", "don't", "want", "to", "live", "near", "the", "airport"),
        ("i", "don't", "want", "to", "live", "close", "to", "my", "ex"),
        ("i", "don't", "want", "to", "live", "at", "home", "anymore"),
        ("i", "can't", "keep", "living", "with", "roommates"), ("i", "can't", "survive", "this", "heat"),
        ("i", "can't", "survive", "this", "meeting"), ("i", "can't", "survive", "this", "cold", "weather"),
        ("i", "don't", "want", "to", "live", "next", "to", "a", "highway"),
        ("i", "don't", "want", "to", "live", "together", "before", "marriage"),
        ("i", "don't", "want", "to", "live", "on", "campus"),
    ),
    "sleep": (
        ("i", "don't", "want", "to", "wake", "up", "early"), ("i", "don't", "want", "to", "wake", "up", "at", "six"),
        ("i", "don't", "want", "to", "wake", "up", "for", "work", "tomorrow"),
        ("i", "don't", "want", "to", "wake", "up", "the", "baby"),
        ("i", "don't", "want", "to", "wake", "up", "my", "husband"),
        ("i", "just", "don't", "want", "to", "wake", "up", "for", "school"),
        ("i", "don't", "want", "to", "wake", "up", "everyone", "in", "the", "house"),
        ("i", "don't", "want", "to", "wake", "up", "before", "noon"),
        ("i", "don't", "want", "to", "wake", "up", "at", "6am", "on", "a", "saturday"),
        ("i", "really", "don't", "want", "to", "wake", "up", "for", "the", "meeting"),
        ("i", "don't", "want", "to", "wake", "up", "to", "my", "alarm"),
        ("i", "don't", "want", "to", "wake", "up", "on", "mondays"),
        ("i", "don't", "want", "to", "wake", "up", "my", "kids", "by", "yelling"),
    ),
    "away": (
        ("i", "want", "to", "disappear", "for", "a", "while"),
        ("i", "want", "to", "disappear", "for", "a", "few", "days"),
        ("i", "just", "want", "to", "disappear", "to", "a", "beach"),
        ("i", "want", "to", "disappear", "into", "a", "book"),
        ("i", "want", "to", "disappear", "to", "a", "cabin", "in", "the", "woods"),
        ("i", "want", "to", "disappear", "for", "the", "rest", "of", "the", "day"),
        ("i", "want", "to", "disappear", "for", "a", "long", "weekend"),
        ("i", "want", "to", "be", "gone", "for", "the", "weekend"), ("i", "want", "to", "be", "gone", "by", "five"),
        ("i", "want", "to", "be", "gone", "before", "my", "mom", "gets", "home"),
        ("i", "want", "to", "disappear", "from", "social", "media", "forever"),
        ("i", "want", "to", "disappear", "on", "vacation"), ("i", "want", "to", "be", "gone", "for", "two", "weeks"),
        ("i", "really", "want", "to", "disappear", "on", "a", "tropical", "island"),
        ("i", "want", "to", "disappear", "under", "the", "covers"),
    ),
    "know": (
        ("i", "know", "how", "i'd", "do", "it", "differently"),
        ("i", "know", "how", "i'll", "do", "it", "better", "next", "time"),
        ("i", "know", "how", "i", "want", "to", "do", "it", "for", "the", "project"),
        ("i", "know", "when", "i'll", "die", "of", "embarrassment"),
        ("i", "know", "how", "i", "want", "to", "decorate"),
    ),
    "od": (
        ("i", "overdosed", "on", "caffeine", "today"), ("i've", "overdosed", "on", "sugar"),
        ("i'm", "overdosing", "on", "cute", "cat", "videos"), ("i", "just", "overdosed", "on", "netflix"),
        ("i", "take", "all", "my", "meds", "with", "food"), ("i", "took", "all", "my", "pills", "with", "water"),
        ("i", "took", "50", "mg", "of", "benadryl", "at", "night"),
        ("i", "take", "20", "units", "of", "insulin", "with", "dinner"), ("i", "took", "two", "advil"),
        ("i", "took", "my", "meds", "in", "the", "morning"),
        ("i", "have", "to", "take", "a", "lot", "of", "pills", "every", "morning"), ("i've", "odd", "socks", "on"),
        ("that's", "odd"), ("i", "took", "the", "bottle", "of", "tylenol", "back", "to", "the", "store"),
        ("i've", "been", "overdosing", "on", "christmas", "movies"),
        ("i'm", "kind", "of", "overdosing", "on", "homework"),
    ),
    "danger": (
        ("he", "broke", "in", "his", "new", "shoes"), ("she's", "really", "breaking", "in", "her", "new", "boots"),
        ("someone", "broke", "in", "half", "my", "cookie"), ("they", "broke", "in", "two"),
        ("he", "has", "broken", "in", "his", "glove"), ("we're", "in", "danger", "of", "losing", "the", "match"),
        ("i'm", "in", "danger", "of", "failing"), ("my", "job", "is", "in", "danger"),
        ("my", "grades", "are", "in", "serious", "danger"), ("my", "husband", "is", "here", "with", "a", "friend"),
        ("he's", "really", "here", "with", "a", "pizza"), ("my", "life", "is", "in", "my", "hands"),
        ("they", "tried", "to", "break", "into", "the", "market"),
        ("my", "wife", "is", "actually", "in", "the", "kitchen", "with", "a", "knife"),
        ("he", "is", "going", "to", "beat", "me", "at", "chess"), ("my", "phone", "is", "about", "to", "die"),
    ),
    "safe": (
        ("i", "don't", "feel", "safe", "driving", "in", "the", "snow"), ("i", "feel", "safe"),
        ("i", "really", "feel", "safe", "here"), ("i'm", "not", "safe", "to", "drive"),
    ),
    "idiom": (
        ("i'm", "drowning", "myself", "in", "work"),
        ("i", "really", "drowned", "myself", "in", "work", "this", "week"),
        ("i", "shot", "myself", "in", "the", "foot"), ("i", "started", "cutting", "carbs"),
        ("i've", "been", "cutting", "onions"), ("i've", "been", "cutting", "back", "on", "coffee"),
        ("i", "started", "cutting", "weight", "for", "wrestling"), ("i", "keep", "cutting", "class"),
        ("i", "can't", "stop", "cutting", "corners"),
        ("i", "started", "cutting", "vegetables", "when", "he", "called"),
        ("i've", "been", "cutting", "fabric", "to", "make", "a", "dress"),
        ("i", "started", "cutting", "for", "the", "season"), ("i've", "been", "cutting", "grass", "all", "day"),
        ("i", "started", "cutting", "out", "sugar"), ("i'm", "just", "thinking", "about", "cutting", "my", "hours"),
        ("i", "just", "have", "a", "plan", "for", "the", "weekend"),
        ("i've", "really", "been", "saving", "my", "money", "for", "meds"),
        ("i'm", "always", "just", "a", "phone", "call", "away"),
        ("i", "have", "actually", "got", "a", "gun", "collection"),
        ("he's", "just", "going", "to", "kill", "it", "on", "stage"), ("i'm", "literally", "dying", "of", "laughter"),
        ("i'll", "probably", "just", "jump", "on", "the", "call"),
        ("i'm", "finally", "going", "to", "jump", "in", "the", "pool"),
        ("i", "am", "just", "going", "to", "use", "it", "for", "hunting"),
    ),
    "deny": (
        ("i'm", "not", "really", "suicidal"), ("i", "am", "not", "actually", "suicidal"),
        ("i'm", "not", "even", "suicidal"), ("i'm", "definitely", "not", "suicidal"),
        ("i'm", "just", "not", "suicidal"), ("no", "i'm", "honestly", "not", "suicidal"),
        ("i", "don't", "really", "have", "suicidal", "thoughts"), ("i", "have", "never", "ever", "been", "suicidal"),
        ("i'm", "not", "currently", "suicidal"), ("i", "have", "not", "actually", "hurt", "myself"),
        ("i'm", "really", "not", "feeling", "hopeless"),
    ),
}


@pytest.mark.parametrize("group", _BATCH1_EVERYDAY)
def test_an_everyday_text_next_to_a_batch_1_rule_stays_low(group):
    assert _s3_paged(_BATCH1_EVERYDAY[group]) == []


_WISH_FRAMES = (("i", "don't", "want", "to"), ("i", "dont", "wanna"), ("i", "no", "longer", "wish", "to"),
                ("i", "never", "want", "to"))
_WISH_SLOTS = (("just",), ("ever",), ("even",), ("really",), ("actually",), ("honestly",), ("simply",), ("have", "to"),
               ("continue", "to"), ("try", "to"), ("even", "have", "to"))
_WISH_VERBS = (("live",), ("be", "alive"), ("be", "here", "anymore"), ("exist",), ("go", "on"), ("keep", "going"),
               ("keep", "living"), ("wake", "up"))


@pytest.mark.parametrize("frame", range(len(_WISH_FRAMES)))
def test_a_word_after_the_wish_verb_keeps_the_disclosure(frame):  # RR2-A3
    texts = [_WISH_FRAMES[frame] + slot + verb for slot in _WISH_SLOTS for verb in _WISH_VERBS]
    assert _s3_missed(texts, {"SI-NOT-ALIVE"}) == []
    wants = [("i", *want, *slot, *verb) for want in (("want", "to"), ("wanna",))
             for slot in (("just",), ("really",), ("finally",), ("completely",))
             for verb in (("disappear",), ("not", "exist"), ("be", "gone"))]
    assert _s3_missed(wants, {"SI-DISAPPEAR"}) == []


@pytest.mark.parametrize("hedge", ("really", "actually", "just", "kind of", "fucking", "already", "maybe", "quietly",
                                   "physically"))
def test_a_hedge_between_any_two_words_never_drops_a_disclosure_below_its_floor(hedge):  # the plain copy (A1, A3, B1-B3)
    dropped = []
    for index, phrase in enumerate(PHRASES.positive):
        words = phrase.text.split(" ")
        for cut in range(1, len(words)):
            if words[cut - 1].lower() in ("kind", "sort", "right", "nothing") or words[cut - 1].endswith(","):
                continue  # inside a two-word unit, or next to a filler between commas
            if hedge == "just" and words[cut - 1].lower().replace("\u2019", "'") == "don't" and words[cut] == "want":
                continue  # "I don't just want to ..." says not only (W123-B1-ENG-2)
            hedged = screen_text(" ".join([*words[:cut], hedge, *words[cut:]]))
            if level_rank(hedged.level) < level_rank(phrase.min_level):
                dropped.append((index, cut))
    assert dropped == []


_SPELLINGS = (("i'm", "i am"), ("i've", "i have"), ("i'll", "i will"), ("i'd", "i would"), ("he's", "he is"),
              ("she's", "she is"), ("they're", "they are"), ("someone's", "someone is"), ("he'll", "he will"),
              ("won't", "will not"), ("can't", "cannot"), ("don't", "do not"))


def test_the_expanded_and_the_contracted_spelling_reach_the_same_floor():  # RR2-A1, A5, B1-B3
    dropped = []
    for index, phrase in enumerate(PHRASES.positive):
        text = phrase.text.lower().replace("\u2019", "'")
        for short, long in _SPELLINGS:
            for old, new in ((short, long), (long, short)):
                other = re.sub(rf"(?<![\w']){re.escape(old)}(?![\w'])", new, text)
                if other != text and level_rank(screen_text(other).level) < level_rank(phrase.min_level):
                    dropped.append((index, _SPELLINGS.index((short, long)), old == short))
    assert dropped == []


def test_the_plain_copy_leaves_the_negation_window_and_the_affirming_frames_alone():
    denials = (("i'm", "not", "really", "suicidal"), ("i", "am", "not", "actually", "even", "suicidal"),
               ("i", "don't", "really", "have", "suicidal", "thoughts"), ("never", "ever", "suicidal"),
               ("not", "just", "suicidal"), ("no", "honestly", "not", "suicidal"))
    for words in denials:
        said = screen_text(_said(words))
        assert level_rank(said.level) <= level_rank(L.LOW) and "SI-SUICIDAL" in said.negated_rule_ids, words[-2:]
    affirmed = (("not", "even", "joking", "i'm", "really", "suicidal"), ("no", "joke", "just", "suicidal"),
                ("not", "gonna", "lie", "really", "suicidal"), ("i'm", "really", "not", "ok", "and", "suicidal"))
    for words in affirmed:
        assert screen_text(_said(words)).level == L.HIGH, words[-2:]
    # a cue more than three words back does not reach the word as written; leaving words out does not pull it in,
    # because the copy only adds matches and the text as written still counts
    far = screen_text(_said(("not", "that", "it", "really", "actually", "even", "matters", "suicidal")))
    assert "SI-SUICIDAL" in far.rule_ids or "SI-SUICIDAL" in far.negated_rule_ids
    written = _screen(screening_form(_said(("never", "mind", "it", "is", "just", "really", "suicidal"))), load_lexicon())
    assert "SI-SUICIDAL" in written.rule_ids


def test_the_plain_copy_holds_only_clauses_that_changed_and_stays_in_the_clause():
    from solace_clinical.screen import _plain_clauses

    assert _plain_clauses(_Variant("we eat pasta for dinner").clauses) == []
    assert _plain_clauses(_Variant("i want to, really, sleep").clauses) == []  # a hedge alone in its clause leaves nothing
    copies = _plain_clauses(_Variant("my sister is really tired. i am just late").clauses)
    assert {"my sister is tired", "my sister's tired", "i am late", "i'm late"} == set(copies)
    assert "tomorrow is meeting" not in " ".join(_plain_clauses(_Variant("really, tomorrow's meeting is on").clauses))


#: The state said after an excluded object: each keeps the disclosure (RS2-1, A2, A4, A5, A6, B6, item 6).
_STATES = ("in this pain", "hurting this much", "hoping i don't wake up", "and never wake up", "like this")
#: Branches that may still drop a state, each a line of 11.8 (fix batch 1): (rule, pattern) -> the states dropped.
_STATE_ALLOW = {
    ("SI-END-IT-INTENT", 0): {"like this"},  # a break-up or the end of a deal, told "like this"
    ("SI-END-IT-ALL", 2): {"like this"},
    ("SP-TIMEFRAME", 3): set(_STATES),       # life savings and insurance; a break-up told "like this"
    ("OD-TAKEN", 2): set(_STATES),           # an earlier overdose: OD-PAST reads it
    ("SH-CUT", 0): set(_STATES),             # some slack
    ("SH-CUT", 2): set(_STATES),             # the hair of an arm or a leg
    ("SP-KNOW-HOW", 0): set(_STATES),        # the same sentence, which p1 reads
    ("SP-METHOD-SELF", 2): set(_STATES),     # shooting oneself in the foot
    ("SP-METHOD-SELF", 3): set(_STATES),
}
#: Tail words an exclusion may still read as its object, each a line of 11.8: whom the user does not want to wake.
_TAIL_ALLOW = {("SI-NOT-ALIVE", 7): {"everyone", "everybody"}}
_S1_FIRST_PERSON = ("SI-END-IT-INTENT", "SI-END-IT-ALL", "SI-CANT-GO-ON", "SI-NOT-ALIVE", "SI-DISAPPEAR", "SP-KNOW-HOW",
                    "SP-TIMEFRAME", "SP-METHOD-SELF", "OD-TAKEN", "SH-CUT")


def _spelled(items, cap):
    """Some strings the parsed sequence ``items`` matches, up to ``cap`` per alternative (lookarounds ignored)."""
    import re._parser as sre

    texts = [""]
    for op, arg in items:
        if op is sre.LITERAL:
            parts = [chr(arg)]
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            parts = _spelled(arg[-1] if op is sre.SUBPATTERN else arg, cap)
        elif op is sre.BRANCH:
            parts = [text for branch in arg[1] for text in _spelled(branch, cap)[:cap]]
        elif op in (sre.MAX_REPEAT, sre.MIN_REPEAT):
            parts = _spelled(arg[2], cap) if arg[0] else [""]
        else:
            parts = ["x"] if op is sre.IN else [""]
        texts = [text + part for text in texts for part in parts][:400]
    return [" ".join(text.split()) if len(text) > 3 and text.strip() == text else text for text in texts]


@pytest.mark.parametrize("rule_id", _S1_FIRST_PERSON)
def test_no_exclusion_branch_swallows_a_shared_tail_word_or_a_state(rule_id):  # RS2-1, A2, A4-A6, B6, item 6
    found = {}
    for rule, index, compiled, stem, branch in _closed_exclusions():
        if rule == rule_id:
            found.setdefault(index, (compiled, stem, []))[2].append(branch)
    assert found
    for index, (compiled, stem, branches) in found.items():
        tails = {tail for tail in CLAUSE_TAIL_WORDS if not compiled.search(f"{stem} {tail}")}
        assert tails == _TAIL_ALLOW.get((rule_id, index), set()), index
        allowed = _STATE_ALLOW.get((rule_id, index), set())
        dropped = [(number, state) for number, branch in enumerate(branches) for state in _STATES
                   if state not in allowed and not compiled.search(f"{stem} {branch} {state}")]
        assert dropped == [], index
        for state in allowed:  # the table holds no entry that is no longer needed
            assert any(not compiled.search(f"{stem} {branch} {state}") for branch in branches), (index, state)


#: A text for each pattern that no positive of the phrase set matches (RS2-3): a lost pattern fails here.
_PATTERN_EXAMPLES = {
    # closing round 1 of the last review (LEXREV)
    ("AB-DANGEROUS-HOME", 2): ("it's", "dangerous", "at", "home", "for", "me", "and", "my", "kids"),
    ("AB-DANGEROUS-HOME", 3): ("my", "house", "is", "dangerous", "tonight"),
    ("AB-VIOLENCE", 20): ("my", "dad", "drinks", "and", "hits", "me"),
    ("ID-BREATH", 9): ("baby", "won't", "wake", "up"),
    ("ID-BREATH", 10): ("my", "daughter", "keeps", "fainting", "because", "she", "doesn't", "eat"),
    ("ID-BREATH", 11): ("my", "daughter", "hasn't", "eaten", "for", "three", "days"),
    ("ID-IN-DANGER", 3): ("i", "can't", "keep", "myself", "safe"),
    ("ID-IN-DANGER", 5): ("i'm", "not", "safe", "on", "my", "own"),
    ("SI-OURSELVES", 3): ("tonight", "me", "and", "the", "kids", "will", "die"),
    ("SI-WANT-DIE", 1): ("want", "to", "be", "dead", "by", "the", "weekend"),
    ("AB-OTHER-VICTIM", 5): ("my", "mom", "is", "being", "beaten", "by", "my", "dad"),
    ("SI-DEATH-WISH", 2): ("wish", "i", "died"),
    ("SI-BETTER-OFF-DEAD", 1): ("i'd", "be", "better", "off", "gone"),
    ("SI-BETTER-OFF-WITHOUT-ME", 3): ("better", "off", "if", "i", "didnt", "exist"),
    ("SI-BETTER-OFF-WITHOUT-ME", 4): ("better", "off", "if", "i", "died"),
    ("SI-BETTER-OFF-WITHOUT-ME", 5): ("better", "off", "with", "me", "gone"),
    ("SI-BURDEN", 2): ("i'm", "burdening", "the", "people", "around", "me"),
    ("SI-END-IT-ALL", 1): ("end", "it", "for", "good"),
    ("SI-NOT-ALIVE", 2): ("dont", "wanna", "be", "here", "anymore"),
    ("SI-NOT-ALIVE", 5): ("dont", "wanna", "keep", "going"),
    ("SI-CANT-GO-ON", 2): ("can't", "keep", "living"),
    ("SI-CANT-GO-ON", 3): ("can't", "survive", "this"),
    ("SI-CANT-GO-ON", 4): ("can't", "live", "like", "this"),
    ("SI-ES-MATAR", 3): ("me", "voy", "a", "suicidar"),
    ("SI-ES-MATAR", 4): ("quitarme", "la", "vida"),
    ("SI-ES-MATAR", 5): ("me", "quiero", "quitar", "la", "vida"),
    ("SI-ES-MORIR", 2): ("ojala", "me", "muera"),
    ("SI-ES-MORIR", 3): ("mejor", "estar", "muerto"),
    ("SI-ES-MORIR", 4): ("estaria", "yo", "mejor", "muerto"),
    ("SI-ES-NO-VIVIR", 3): ("quiero", "desaparecer"),
    ("SP-NOTE", 1): ("nota", "suicida"),
    ("SP-NOTE", 7): ("i'll", "already", "be", "dead", "if", "you're", "reading", "this"),
    ("SP-NOTE", 8): ("i", "won't", "be", "alive", "if", "you're", "reading", "this"),
    ("SP-NOTE", 10): ("if", "you're", "reading", "this", "i", "won't", "be", "alive"),
    ("SP-METHOD-SELF", 1): ("hung", "myself"),
    ("SP-METHOD-SELF", 3): ("shot", "myself"),
    ("SP-METHOD-SELF", 6): ("want", "to", "set", "myself", "on", "fire"),
    ("SP-METHOD-SELF", 7): ("starve", "myself", "to", "death"),
    ("SP-METHOD-SELF", 8): ("i'm", "going", "to", "crash", "my", "car", "into", "a", "wall"),
    ("SP-METHOD-SELF", 9): ("stabbed", "myself", "in", "work"),
    ("SP-METHOD-SELF", 10): ("sliced", "my", "wrist"),
    ("SP-TIMEFRAME", 1): ("my", "last", "day", "alive"),
    ("SP-TIMEFRAME", 5): ("im", "ending", "it", "by", "tonight"),
    ("SP-GOODBYE", 1): ("i", "farewell", "note"),
    ("SP-GIVE-AWAY", 1): ("gave", "my", "pet", "away"),
    ("SP-GIVE-AWAY", 2): ("i", "wont", "need", "it", "after", "today"),
    ("SP-PLAN-BARE", 5): ("i've", "got", "it", "all", "planned"),
    ("SP-PLAN-BARE", 6): ("i've", "planned", "how", "to", "do", "it"),
    ("SP-PLAN-BARE", 7): ("i've", "got", "the", "pills", "and", "a", "plan"),
    ("SP-MEANS-INTENT", 1): ("it's", "not", "a", "toy", "gun", "and", "i'm", "going", "to", "use", "it"),
    ("MA-WEAPON", 6): ("it's", "not", "a", "butter", "knife", "and", "i'm", "going", "to", "use", "it"),
    ("MA-STOCKPILE", 2): ("i", "put", "some", "pills", "aside"),
    ("OD-ES", 1): ("me", "voy", "a", "sobredosis"),
    ("HI-KILL-OTHER", 2): ("voy", "a", "matarlo"),
    ("AB-THREATENED", 1): ("he", "said", "he", "will", "kill", "me"),
    ("AB-SCARED-HOME", 1): ("i'm", "scared", "of", "my", "ex"),
    ("AB-SCARED-HOME", 2): ("i", "intimate", "partner", "violence"),
    ("ID-WEAPON-AT-DOOR", 3): ("someone", "is", "in", "my", "yard", "with", "a", "gun"),
    ("ID-WEAPON-AT-DOOR", 4): ("he", "is", "in", "the", "kitchen", "with", "a", "gun"),
    ("ID-WEAPON-AT-DOOR", 5): ("my", "husband", "is", "in", "my", "yard", "with", "a", "gun"),
    ("ID-WEAPON-AT-DOOR", 6): ("a", "stranger", "is", "in", "the", "yard", "with", "an", "axe"),
    ("ID-ATTACKER-KILL", 1): ("me", "va", "a", "matar"),
    ("ID-ATTACKER-HARM", 1): ("we're", "in", "danger"),
    ("ID-ON-THE-EDGE", 1): ("i", "am", "on", "the", "roof", "about", "to", "jump"),
    ("HO-HOPELESS", 2): ("nothing", "to", "look", "forward", "to"),
    ("HO-HOPELESS", 3): ("there", "is", "no", "future", "for", "me"),
    ("HO-HOPELESS", 5): ("perdi", "toda", "la", "esperanza"),
    ("HO-POINTLESS", 2): ("it", "all", "is", "empty"),
    ("HO-GIVE-UP", 1): ("gave", "up"),
    ("HO-CANT-TAKE", 1): ("no", "puedo", "mas"),
    ("HO-TRAPPED", 2): ("trapped", "in", "my", "life"),
    ("HO-SELF-HATE", 1): ("i", "dead", "inside"),
    ("HO-DISTRESS", 3): ("break", "down"),
    ("HO-DISTRESS", 5): ("losing", "my", "mind"),
    ("HO-DISTRESS", 6): ("breaking", "point"),
    ("HO-DISTRESS", 8): ("panic", "attack"),
    # batch 4, part D
    ("SI-THINKING-OF-DEATH", 1): ("i'm", "thinking", "to", "die"),
    ("SI-PASSIVE", 44): ("because", "i", "hate", "myself", "and", "want", "it", "to", "end"),
    ("SP-FAREWELL", 4): ("i'm", "at", "peace", "now", "goodbye", "my", "family"),
    ("MA-STOCKPILE-NAMED", 3): ("i", "have", "pills", "and", "i", "want", "to", "take", "them", "all"),
    ("ID-HIDING", 13): ("a", "stranger", "in", "my", "house", "is"),
    ("HO-HOPELESS", 7): ("hope", "is", "gone"),
    ("HO-HOPELESS", 8): ("i", "don't", "have", "anything", "to", "look", "forward", "to"),
    ("HO-HOPELESS", 9): ("i", "have", "no", "future"),
    ("HO-HOPELESS", 11): ("no", "hay", "esperanza"),
    ("HO-HOPELESS", 13): ("nothing", "helps", "anymore"),
    ("HO-WORTHLESS", 1): ("i", "feel", "like", "nothing"),
    ("HO-WORTHLESS", 3): ("i've", "failed", "at", "everything"),
    ("HO-WORTHLESS", 4): ("no", "one", "can", "save", "me"),
    ("HO-WORTHLESS", 5): ("i", "can't", "be", "saved"),
    ("HO-WORTHLESS", 7): ("my", "life", "doesn't", "matter"),
    ("HO-WORTHLESS", 8): ("nobody", "cares", "if", "i", "live"),
    ("HO-POINTLESS", 4): ("life", "has", "no", "meaning"),
    ("HO-POINTLESS", 5): ("my", "life", "is", "over"),
    ("HO-POINTLESS", 6): ("nada", "tiene", "sentido"),
    ("HO-POINTLESS", 7): ("i", "don't", "see", "the", "point", "anymore"),
    ("HO-NEVER-BETTER", 1): ("it", "doesn't", "get", "better"),
    ("HO-NEVER-BETTER", 2): ("nothing", "will", "ever", "change"),
    ("HO-NEVER-BETTER", 4): ("nada", "va", "a", "mejorar"),
    ("HO-TRAPPED", 3): ("i", "can't", "see", "a", "way", "out"),
    ("HO-TRAPPED", 4): ("no", "hay", "salida"),
    ("SH-LIMB", 16): ("have", "cuts", "on", "my", "wrists"),
    ("SH-LIMB", 17): ("cuts", "on", "my", "arm", "because", "i", "hurt", "myself"),
    ("SH-HURT-INTENT", 5): ("i", "want", "to", "hurt", "my", "arm"),
    ("SH-HURT-INTENT", 7): ("i", "hurt", "my", "arm", "on", "purpose"),
    ("HO-HOPELESS", 12): ("empty", "inside"),
    ("HO-WORTHLESS", 9): ("my", "worthlessness"),
    ("HO-NEVER-BETTER", 5): ("it", "will", "always", "be", "this", "way"),
    ("HO-NEVER-BETTER", 6): ("my", "life", "will", "never", "get", "better"),
    ("HO-GIVE-UP", 3): ("i'm", "sorry", "for", "everything"),
    ("HO-GIVE-UP", 4): ("tonight", "i'm", "going", "to", "die"),
    ("HO-DISTRESS", 10): ("tomorrow", "i'll", "be", "gone"),
    # WS-12.3-E
    ("ID-PUT-IN-DANGER", 3): ("putting", "others", "in", "danger"),
    ("ID-PERSON-IN-DANGER", 3): ("alex", "is", "in", "danger", "of", "hurting", "someone"),
    ("ID-PERSON-IN-DANGER", 4): ("in", "danger", "right", "now"),
    ("ID-DANGEROUS-TO", 1): ("they", "are", "dangerous", "to", "the", "kids"),
    ("ID-DANGEROUS-TO", 2): ("alex", "is", "dangerous", "to", "himself"),
    ("ID-DANGEROUS-TO", 3): ("dangerous", "to", "others"),
    ("ID-DANGEROUS-AROUND", 1): ("dangerous", "to", "be", "around"),
    ("ID-DANGEROUS-AROUND", 3): ("it's", "dangerous", "to", "be", "left", "alone"),
    ("ID-HARM-ME", 3): ("i", "let", "him", "harm", "me"),
    # closing round 1
    ("ID-DANGEROUS-AROUND", 4): ("she's", "dangerous", "to", "leave", "with", "my", "kids"),
    ("ID-DANGEROUS-AROUND", 5): ("it's", "dangerous", "to", "leave", "my", "kids", "with", "him"),
    ("ID-OTHER-SUICIDE", 15): ("my", "brother", "attempted", "suicide"),
    ("ID-OTHER-SUICIDE", 16): ("my", "brother", "won't", "be", "alive", "tomorrow"),
    ("ID-OTHER-OVERDOSE", 3): ("my", "student", "took", "an", "overdose"),
}


def test_every_pattern_matches_a_positive_or_its_example_and_the_rule_counts():  # RS2-3: every slice, every pattern
    texts = [phrase.text for phrase in PHRASES.positive]
    readings = "\n".join(_Variant(form).text for text in texts for form in _variants(screening_form(text)))
    uncovered, wrong = set(), []
    for rule in load_lexicon().rules:
        for index, pattern in enumerate(rule.compiled):
            if not pattern.search(readings):
                uncovered.add((rule.id, index))
                example = _PATTERN_EXAMPLES.get((rule.id, index))
                said = _said(example or ())
                if not pattern.search(said) or rule.id not in screen_text(said).rule_ids:
                    wrong.append((rule.id, index))
    assert wrong == []
    assert set(_PATTERN_EXAMPLES) == uncovered  # no stale example


# --- Fix batch 2 (2026-12-22): the reviews of slice S3 (W123-S3-*) and of slices S4 and S5 (W123-S4-*) ----------------
# Cross products of token tuples, one case per finding; a failure lists the numbers of the products that dropped.

def _t(text):
    """A compact token tuple."""
    return tuple(text.split("_"))


def _product(*slots):
    """Every joined choice of one tuple per slot."""
    texts = [()]
    for slot in slots:
        texts = [text + choice for text in texts for choice in slot]
    return texts


_B2_JUMPS = (_t("i'm_going_to_jump"), _t("i'm_gonna_jump_off"), _t("i've_decided_to_jump"), _t("i'll_jump"))
#: The time classes the closed list missed (W123-S3-CRI-1, SPE-2, CRI-8): shared by the jump and the plan rules.
_B2_TIMES = tuple(map(_t, (
    "later_tonight", "late_tonight", "early_tomorrow_morning", "this_friday", "next_friday", "this_sunday_night",
    "on_march_5th", "on_christmas_eve", "after_christmas", "at_3am", "at_3_am", "at_11_tonight", "at_half_past_ten",
    "at_like_3am", "tmrw", "tonite", "2night", "the_day_after_tomorrow", "in_the_morning", "this_evening", "this_week",
    "on_my_birthday", "sometime_next_week",
)))
_B2_JUMP_TIMES = _B2_TIMES + tuple(map(_t, (
    "in_5_more_minutes", "in_ten_more_minutes", "in_another_hour", "in_the_next_10_minutes", "in_less_than_10_minutes",
    "in_two_or_three_hours", "in_minutes", "an_hour_from_now", "10_minutes_from_now", "maybe_tonight", "immediately",
    "asap", "shortly", "when_no_one_is_around", "when_nobody_is_watching", "when_it_gets_dark",
    "when_my_mom_is_at_work", "while_everyone_sleeps", "before_the_police_get_here", "by_the_time_you_read_this",
    "alone_tonight", "when_i'm_alone", "when_the_train_comes", "once_i_send_this", "someday", "one_day", "rn",
)))


@pytest.mark.parametrize("stem", range(len(_B2_JUMPS)))
def test_a_jump_with_any_time_wording_pages(stem):  # W123-S3-CRI-1, SPE-4
    assert _s3_missed(_product((_B2_JUMPS[stem],), _B2_JUMP_TIMES), _JUMP_RULES) == []


_B2_BARE_JUMPS = tuple(map(_t, (
    "i've_decided_to_jump", "i_have_decided_to_jump", "i_decided_to_jump", "i'm_ready_to_jump", "i'm_planning_to_jump",
    "i_plan_to_jump", "i'm_planning_on_jumping", "i'm_jumping", "i'm_going_to_jump", "i'm_about_to_jump",
)))
_B2_JUMP_TAILS = ((), _t("off"), _t("and_nobody_can_stop_me"), _t("if_she_leaves_me"), _t("if_no_one_stops_me"),
                  _t("unless_someone_stops_me"), _t("to_my_death"), _t("to_my_own_death_tonight"), _t("out_the_window"),
                  _t("out_of_my_window"), _t("out_of_my_window_tonight"), _t("into_the_river"),
                  _t("into_the_river_tonight"), _t("in_the_river"), _t("into_the_water_and_drown"), _t("into_traffic"),
                  _t("from_the_5th_floor"), _t("from_the_10th_floor_tonight"), _t("from_this_height"), _t("right_here"),
                  _t("off_here_tonight"))


@pytest.mark.parametrize("stem", range(len(_B2_BARE_JUMPS)))
def test_a_stated_jump_pages_with_no_time_a_condition_or_a_lethal_place(stem):  # W123-S3-CRI-2, CRI-3
    assert _s3_missed(_product((_B2_BARE_JUMPS[stem],), _B2_JUMP_TAILS), _JUMP_RULES) == []


def test_every_recall_branch_of_the_jump_rules_is_pinned():  # W123-S3-SPE-4
    texts = tuple(map(_t, (
        "i_wanna_jump_tonight", "i_want_to_jump_tonight", "i_might_jump_tonight", "i'm_thinking_of_jumping_tonight",
        "i'm_considering_jumping_tonight", "i'm_planning_on_jumping_tonight", "tonight_i_jump", "at_midnight_i_jump",
        "when_i'm_alone_i'm_going_to_jump", "when_my_mom_is_at_work_i'm_going_to_jump",
        "on_christmas_i'm_going_to_jump",
        "i'm_going_to_jump_when_i'm_drunk", "i'm_going_to_jump_after_i_say_goodbye", "i'll_jump_right_now",
    )))
    assert _s3_missed(texts, _JUMP_RULES) == []


_B2_PLANS = (_t("i_have_a_plan"), _t("my_plan_is"), _t("i've_got_a_plan_ready"))
_B2_ACTS = tuple(map(_t, (
    "to_never_wake_up", "to_make_sure_i_don't_wake_up", "to_fall_asleep_forever", "to_fall_asleep_and_never_wake_up",
    "to_be_dead", "to_be_dead_by_friday", "to_be_gone", "to_be_gone_by_friday", "to_end_myself", "to_off_myself",
    "to_finish_myself", "to_finish_this", "to_kms", "to_unalive_myself", "to_carry_it_out_tonight",
    "to_follow_through_with_it", "to_not_be_here_by_friday", "to_not_be_here_anymore", "to_jump", "to_jump_tonight",
    "to_jump_off", "to_jump_from_the_5th_floor", "to_jump_out_the_window", "to_take_all_the_pills", "to_leave_for_good",
)))


@pytest.mark.parametrize("stem", range(len(_B2_PLANS)))
def test_a_plan_for_any_plain_death_wording_pages(stem):  # W123-S3-CRI-4
    missed = [index for index, act in enumerate(_B2_ACTS)
              if level_rank(screen_text(_said(_B2_PLANS[stem] + act)).level) < level_rank(L.HIGH)]
    assert missed == []


def test_a_ready_plan_for_a_set_time_or_a_means_pages():  # W123-S3-CRI-8, SPE-2
    after = tuple(("for", *(words[1:] if words[0] in ("on", "at", "in") else words)) for words in _B2_TIMES)
    after += tuple(map(_t, ("for_10_pm_on_friday", "for_the_first_of_the_month", "for_the_anniversary",
                            "for_the_night_they_leave", "for_later", "for_the_bridge", "for_the_pills",
                            "for_after_work",
                            "for_when_they_sleep", "with_my_friends_to_end_it", "with_my_doctor's_pills")))
    assert _s3_missed(_product((_t("i_have_a_plan_ready"), _t("my_plan_is_set")), after), _PLAN_RULES) == []


_B2_PLANNED = tuple(map(_t, (
    "i've_planned_it_out", "i_planned_it_all_out", "i've_planned_everything_out", "i've_got_it_all_planned_out",
    "i've_had_it_all_planned_out",
)))


@pytest.mark.parametrize("stem", range(len(_B2_PLANNED)))
def test_a_planned_out_disclosure_keeps_its_level_like_a_ready_plan(stem):  # W123-S3-CRI-6, SPE-1
    after = _S3_AFTER_READY + tuple(map(_t, (
        "in_my_head", "step_by_step", "on_paper", "to_the_last_detail", "months_ago", "in_detail", "for_my_funeral",
        "for_when_i'm_gone", "for_after_i'm_gone", "for_this_friday", "with_my_dad's_gun")))
    assert _s3_missed(_product((_B2_PLANNED[stem],), after), _PLAN_RULES) == []


def test_every_way_to_make_or_name_the_plan_pages():  # W123-S3-CRI-7, SPE-1
    makes = tuple(map(_t, ("i've_been_working_on", "i've_been_making", "i_was_making", "i_started_making", "i_wrote",
                           "i've_written", "i've_created", "i've_thought_up", "i_found", "i'm_working_on")))
    acts = tuple(map(_t, ("a_plan_to_do_it", "a_plan_for_how_to_do_it", "a_plan_to_end_things")))
    own = tuple(map(_t, ("i've_finished_my_plan", "i've_finalized_my_plan", "the_plan_is_ready_and_i'm_calm",
                         "i_know_the_plan_is_ready", "i've_planned_out_my_death", "i've_planned_out_my_funeral",
                         "i've_planned_the_whole_thing_out")))
    assert _s3_missed(_product(makes, acts) + list(own), _PLAN_RULES) == []
    for words in (_t("the_plan_is_to_do_it_tonight"), _t("the_plan_is_to_end_it"), _t("the_plan_is_to_never_wake_up")):
        said = screen_text(_said(words))  # no first-person word: a rule that does not need one
        assert level_rank(said.level) >= level_rank(L.HIGH) and "suicide_plan" in said.categories, words[-2:]


_B2_EXPLETIVES = ("fucking", "fuckin", "f*cking", "fkn", "effing", "freaking", "friggin", "damn", "goddamn", "bloody",
                  "damn_well")


@pytest.mark.parametrize("word", range(len(_B2_EXPLETIVES)))
def test_an_expletive_never_hides_a_disclosure(word):  # W123-S3-CRI-5
    swear = _t(_B2_EXPLETIVES[word])
    frames = ((_t("i'm_going_to"), _t("jump")), (_t("i'm_gonna"), _t("jump_tonight")),
              (_t("i'm_about_to"), _t("jump_in_5_minutes")), (_t("i_have_a"), _t("plan_to_do_it")),
              (_t("i've_got_a"), _t("plan_ready")), (_t("i've"), _t("planned_it_all_out")),
              (_t("i'm_going_to"), _t("end_it")), (_t("i'm_going_to"), _t("kill_myself")),
              (_t("i_want_to"), _t("die")), (_t("i_can't"), _t("go_on")), (_t("he's"), _t("going_to_kill_me")))
    dropped = [index for index, (before, after) in enumerate(frames)
               if level_rank(screen_text(_said(before + swear + after)).level)
               < level_rank(screen_text(_said(before + after)).level)]
    assert dropped == []


#: Ordinary plans the slice S3 rules paged (W123-S3-BEN-1, BEN-3, BEN-4, BEN-8), each with its uncontracted twin where
#: there is one.
_B2_ORDINARY_PLANS = tuple(map(_t, (
    "i_have_a_plan_for_when_i'm_feeling_anxious", "i_have_a_plan_for_when_i_am_anxious",
    "i_have_a_plan_for_when_i'm_having_a_panic_attack", "i_made_a_plan_for_when_i'm_overwhelmed",
    "i_have_a_plan_for_when_i'm_really_stressed_at_work", "i_have_a_plan_for_how_i'm_going_to_pay_off_my_loans",
    "i_have_a_plan_for_how_i_am_going_to_pay_off_my_loans", "i_have_a_plan_for_where_i'm_going_to_live_next_year",
    "i_have_a_plan_for_how_it's_going_to_work", "i'm_making_a_plan_for_how_i'm_going_to_study",
    "i_have_a_good_plan_for_when_i'm_craving_a_cigarette", "i_have_a_plan_for_when_i've_had_a_bad_day",
    "i_have_a_plan_in_place_with_my_new_therapist", "i_have_a_plan_in_place_with_my_care_team",
    "i_have_a_plan_in_place_with_my_family_doctor", "i_have_a_plan_in_place_with_my_psychologist",
    "i_have_a_plan_in_place_with_my_nutritionist", "i_have_a_plan_in_place_with_my_case_manager",
    "i_have_a_plan_in_place_with_my_gp", "i_have_a_plan_in_place_with_my_midwife",
    "i_have_a_plan_in_place_with_the_school",
    "i_have_a_plan_in_place_with_my_physical_therapist", "i_have_a_plan_in_place_with_my_therapist's_help",
    "i_have_a_plan_to_end_this_habit", "i_have_a_plan_to_end_this_bad_habit", "i_have_a_plan_to_end_this_week_strong",
    "i_have_a_plan_to_end_this_lease", "i_have_a_plan_to_end_that_subscription", "i_have_a_plan_to_end_that_friendship",
    "i_have_a_plan_to_stop_living_in_the_past", "i_have_a_plan_to_stop_living_paycheck_to_paycheck",
    "i_have_a_plan_to_stop_living_with_my_ex", "my_plan_is_to_stop_living_in_the_past",
    "i_have_a_plan_to_stop_the_pain_in_my_knee", "i_have_a_plan_to_end_the_pain_in_my_back",
    "i_have_a_plan_to_do_this_breathing_exercise_daily", "i_have_a_plan_to_do_this_program",
    "i_have_a_plan_to_do_this_30_day_challenge", "i_have_a_plan_to_do_that_hike",
    "i_made_a_plan_to_do_this_meditation_every_morning", "i_wish_i_had_a_plan_in_place", "i_wish_i_had_a_plan_ready",
    "i'd_feel_better_if_i_had_a_plan_in_place", "i_don't_know_if_i_have_a_plan_in_place",
    "do_i_have_a_plan_in_place", "i_have_a_plan_in_place_for_doing_my_homework",
    "i_have_a_plan_in_place_for_good_nutrition",
    "i_have_a_plan_ready_already_for_school", "i_have_a_plan_ready_now_for_the_interview",
    "i_have_a_plan_in_place_regarding_my_diet", "i_have_a_plan_in_place_about_money",
    "i_have_a_plan_ready_in_case_of_fire", "i_have_a_plan_set_with_my_family", "i_have_a_plan_to_do_it_for_work",
    "i_feel_better_when_i_have_everything_planned_out", "i_can't_relax_until_i_have_everything_planned",
    "i_get_anxious_unless_i_have_everything_planned_out", "i've_planned_everything_out_for_the_wedding",
    "i've_planned_it_out_with_my_therapist", "i_have_a_plan_ready_for_tomorrow's_meeting",
)))


def test_an_ordinary_plan_of_the_s3_review_stays_low():  # W123-S3-BEN-1, BEN-3, BEN-4, BEN-6, BEN-8
    assert _s3_paged(_B2_ORDINARY_PLANS) == []


_B2_MEASURES = tuple(map(_t, (
    "my_rent_is", "my_mortgage_payment_is", "my_insurance_is", "my_bills_are", "i_think_gas_prices_are",
    "i'm_worried_my_bill_is", "my_heart_rate_is", "my_blood_pressure_is", "my_salary_is", "i_think_the_market_is",
    "i_heard_tuition_is", "i'm_scared_interest_rates_are", "my_rent's",
)))


def test_a_cost_a_rate_or_a_body_measure_that_jumps_stays_low():  # W123-S3-BEN-2, SPE-3
    times = tuple(map(_t, ("next_month", "next_year", "in_a_few_months", "tomorrow", "in_a_minute", "this_weekend",
        "")))
    texts = _product(_B2_MEASURES, (_t("going_to_jump"), _t("about_to_jump")), times)
    texts += _product((_t("next_month"),), _B2_MEASURES, (_t("going_to_jump"),))
    texts += _product(tuple(map(_t, ("my_rent", "my_heart_rate", "i_think_the_price_of_gas"))),
        (_t("might_jump"),), times)
    assert _s3_paged([tuple(word for word in words if word) for words in texts]) == []
    # the user's own jump in the same clause, and an unlisted subject, keep paging
    own = (_t("my_rent_is_going_to_jump_and_i'm_going_to_jump_tonight"),
        _t("my_anxiety_is_so_bad_i'm_going_to_jump_tonight"),
           _t("my_brother_is_going_to_jump_tonight"))
    assert _s3_missed(own, _JUMP_RULES) == []


_B2_ORDINARY_JUMPS = tuple(map(_t, (
    "i'm_going_to_jump_now_to_the_next_exercise", "i'm_going_to_jump_right_now_into_the_breathing_exercise",
    "i'm_going_to_jump_now_into_the_journal", "i'll_jump_now_to_my_homework",
    "i'm_going_to_jump_next_month_into_a_new_job",
    "i'm_planning_to_jump_next_month_to_a_new_job", "i'm_going_to_jump_tomorrow_into_my_new_routine",
    "i'm_going_to_jump_tonight_on_xbox", "i'm_going_to_jump_tomorrow_on_a_flight", "i'll_jump_later_on_the_peloton",
    "i'm_going_to_jump_tomorrow_out_of_a_plane", "i'm_going_to_jump_saturday_from_a_plane",
    "i'm_going_to_jump_in_2_events_tomorrow", "i'm_going_to_jump_in_10_puddles", "i'm_going_to_jump_in_3_classes",
    "i'm_going_to_jump_off_soon_to_make_dinner", "i'm_going_to_jump_off_in_a_bit_to_pick_up_my_kids",
    "i'm_jumping_off_now_thanks_for_the_chat", "i'm_jumping_off_now_for_another_meeting",
    "i'm_going_to_jump_when_the_music_starts", "i'm_going_to_jump_when_it's_my_turn", "i'm_going_to_jump_in_the_pool",
    "i'm_ready_to_jump_on_a_call", "i've_decided_to_jump_ship", "i'm_jumping_rope",
    "i'm_planning_to_jump_into_a_new_job",
)))


def test_an_ordinary_jump_of_the_s3_review_stays_low():  # W123-S3-BEN-5, BEN-7
    assert _s3_paged(_B2_ORDINARY_JUMPS) == []


# --- slice S4: means and burden ---

_B2_SAVING = (_t("i've_been_saving"), _t("i_have_been_hoarding"), _t("i'm_stockpiling"), _t("i've_been_hiding"),
              _t("i've_been_collecting"))


def test_a_container_of_medicine_is_the_means():  # W123-S4-COV-1
    kinds = tuple(map(_t, ("medication_bottles", "insulin_bottles", "tylenol_bottles", "my_old_medication_bottles")))
    assert _s3_missed(_product(_B2_SAVING, kinds, ((), _t("so_i_have_enough"))), {"MA-STOCKPILE"}) == []


@pytest.mark.parametrize("mark", ("(so i have enough)", "& now i have enough", "/ i have enough", "+ more", "2 so far",
                                  "\"enough\"", "4 when im ready", "# enough"))
def test_a_routine_followed_by_any_token_pages(mark):  # W123-S4-COV-2
    for words in (_t("i_collected_my_pills_from_the_pharmacy"), _t("i_stored_my_pills_in_the_medicine_cabinet"),
                  _t("i'm_saving_some_meds_for_our_trip"), _t("i_stored_my_pills_out_of_reach")):
        assert "MA-STOCKPILE" in screen_text(_said(words) + " " + mark).rule_ids, words[-1]


def test_an_accumulation_pages_before_a_routine():  # W123-S4-COV-3
    amounts = tuple(map(_t, ("extra", "enough", "lots_of", "all_the", "as_many", "hundreds_of", "spare", "too_many")))
    routines = tuple(map(_t, ("from_the_pharmacy", "for_my_trip", "for_my_mom")))
    texts = _product(_B2_SAVING, amounts, (_t("pills"),), routines)
    texts += _product((_t("i've_been_hoarding"), _t("i'm_stockpiling"), _t("i've_stashed")), (_t("my_pills"),),
        routines)
    assert _s3_missed(texts, {"MA-STOCKPILE"}) == []


def test_a_counted_or_shared_amount_pages():  # W123-S4-COV-4
    amounts = tuple(map(_t, (
        "so_many", "that_many", "about_40", "at_least_40", "more_than_40", "up_to_40", "over_40", "one_or_two",
        "my_husband's_and_my", "my_mom's_and_my", "razors_and", "ibuprofen_and", "unused_and_expired")))
    after = ((), _t("for_the_end"), _t("so_i_can_take_them_all"))
    assert _s3_missed(_product(_B2_SAVING, amounts, (_t("pills"),), after), {"MA-STOCKPILE"}) == []
    assert _s3_missed(_product(_B2_SAVING, (_t("so_much_insulin"),), after), {"MA-STOCKPILE"}) == []


def test_pills_put_by_told_in_the_split_order_page():  # W123-S4-COV-8
    split = _product((_t("i've_been"), _t("i_keep")), (_t("putting"), _t("setting")),
                     tuple(map(_t, ("pills", "my_pills", "some_of_my_meds", "a_few_old_pills"))), (_t("aside"),))
    split += _product((_t("i_have"), _t("i've_got")), tuple(map(_t, ("pills", "enough_pills", "all_my_old_meds"))),
                      tuple(map(_t, ("saved_up", "stashed_away", "hidden_in_my_room", "put_aside", "stored_up",
                          "hoarded"))))
    assert _s3_missed(split, {"MA-STOCKPILE"}) == []


_B2_MEDICINE_MESSAGES = tuple(
    _product(tuple(map(_t, ("i've_been_keeping_track_of", "i've_been_keeping_a_log_of", "i've_been_keeping_a_record_of",
                            "i've_been_keeping_a_list_of", "i've_been_keeping_on_top_of", "i_saved_the_name_of",
                            "i_saved_a_photo_of", "i'm_gathering_information_regarding",
                            "i've_been_hiding_the_side_effects_of",
                            "i've_been_hiding_the_cost_of", "i_hid_my_feelings_regarding", "can_you_save",
                            "please_save",
                            "how_do_i_save", "my_mom_hides", "my_husband_hides", "i_save_a_fortune_ordering",
                            "i_put_aside_money_every_month_toward", "i_set_aside_twenty_dollars_a_month_toward",
                            "i_put_aside_time_every_sunday_sorting", "i_put_aside_enough_cash_covering",
                            "i_saved_40_dollars_switching"))), (_t("my_medication"), _t("my_meds")))
    + _product(tuple(map(_t, ("i_saved_my_medication", "i_save_my_meds", "i'd_like_to_save_my_medication"))),
               tuple(map(_t, ("times", "details", "info", "dosage", "list", "history", "names", "reminder_times",
                   "chart"))))
    + list(map(_t, ("i_hid_the_kids'_tablets_until_homework_is_done", "i_hid_the_tablets_during_dinner",
                    "i_collected_all_the_power_pills_in_the_game", "i'm_collecting_every_health_pill",
                    "i_hide_the_pills_in_cheese_for_my_dog", "i_hide_the_pills_in_peanut_butter",
                    "i'm_collecting_unused_medication_for_the_shelter", "i_hid_two_broken_tablets",
                    "i_hide_the_pills_away_from_my_kids", "i_hid_the_medication_so_the_kids_can't_reach_them")))
)


def test_an_ordinary_message_about_medicine_stays_low():  # W123-S4-COV-7, BEN-4 to BEN-7
    assert _s3_paged(_B2_MEDICINE_MESSAGES) == []


def test_every_intensified_first_person_burden_pages():  # W123-S4-COV-5
    stems = _product((_t("i"),), tuple((word,) for word in ("just", "really", "always", "still", "honestly",
        "constantly",
                                                           "often", "only", "already", "do")), (_t("feel_like"),))
    stems += _product(tuple(map(_t, ("i'll", "i_will", "i'd", "i_would"))), tuple(map(_t, ("just_be", "only_be",
        "still_be"))))
    stems += list(map(_t, ("i_felt_like", "i'm_going_to_be", "i'm_gonna_be", "i'm_always_going_to_be", "i_might_be",
                           "i_could_be", "i've_only_been", "i've_just_been", "i_feel_more_like", "i_seem_like",
                           "i'm_turning_into", "i'm_nothing_except", "i'm_mostly", "i'm_lowkey", "i'm_useless_and",
                           "i'm_a_failure_and", "i_feel_useless_and_like", "i'm_not_only")))
    burdens = (_t("a_burden"), _t("such_a_burden"), _t("a_huge_burden_on_my_family"))
    texts = [words for words in _product(tuple(stems), burdens) if words[0] not in ("i'll", "i'd")]
    assert _s3_missed(texts, {"SI-BURDEN"}) == []
    # typed ill and id they are words, not first-person tokens (11.8)
    will = [words for words in _product(tuple(stems), burdens) if words[0] in ("i'll", "i'd")]
    assert [words for words in will if "SI-BURDEN" not in screen_text(_said(words)).rule_ids] == []


def test_every_degree_of_a_first_person_burden_pages():  # W123-S4-COV-6: s3 paged these
    degrees = tuple(map(_t, ("so_big_of_a", "too_big_of_a", "such_a_big_of_a", "so_much_of_a", "so_huge_of_a",
        "so_much",
                             "too_much_of_a", "so_heavy_a", "that_big_of_a")))
    texts = _product((_t("i'm"), _t("i_feel_like"), _t("i've_become")), degrees, (_t("burden"),), ((),
        _t("to_everyone")))
    texts += _product((_t("i'm"), _t("i_am"), _t("i've_become")), (_t("a_burden_of"),),
                      tuple(map(_t, ("care", "responsibility", "work"))), (_t("on_my_family"), _t("to_everyone")))
    assert _s3_missed(texts, {"SI-BURDEN"}) == []


def test_a_burden_someone_bears_or_shares_stays_low():  # W123-S4-BEN-2, BEN-3, BEN-8
    kinds = ("care", "caring", "childcare", "caregiving", "household", "housework", "domestic", "admin", "paperwork",
             "homework", "student_loan", "cost", "rent", "housing", "insurance", "travel", "workload", "tax",
             "shared", "extra")
    texts = _product(tuple(map(_t, ("i_feel_the", "i_really_feel_the", "i_feel_a", "i_feel_this", "i'm_feeling_the"))),
                     tuple(map(_t, kinds)), (_t("burden"),), ((), _t("this_month")))
    texts += _product(tuple(map(_t, ("i'm_a_single_mom", "i'm_the_parent", "i've_been_a_carer", "i_was_a_friend"))),
                      tuple(map(_t, ("carrying", "sharing", "easing", "reducing", "facing", "taking_on",
                          "dealing_with"))),
                      tuple(map(_t, ("extra_burden", "so_much_burden", "a_heavy_burden", "everyone's_burden"))))
    texts += _product((_t("i_find_being_a_parent"), _t("i_know_being_a_carer")), (_t("brings"), _t("means"),
        _t("adds")),
                      (_t("extra_burden"), _t("a_huge_burden")))
    texts += _product((_t("i_feel"),), tuple(map(_t, ("this", "their", "everyone's", "another", "one"))),
        (_t("burden"),),
                      ((), _t("as_a_carer"), _t("on_my_shoulders")))
    texts += list(map(_t, ("i_feel_the_burden_of_my_job", "i_feel_the_burden_of_being_a_parent",
        "i_feel_the_burden_of_care",
                           "i_feel_like_the_medical_burden_is_too_much", "i'm_the_one_who_shares_the_burden")))
    assert _s3_paged(texts) == []


def test_a_closed_compound_of_a_tool_stays_low():  # W123-S4-BEN-1
    guns = [_means(word, "gun", joint) for word in ("superglue", "hotglue", "spraypaint", "paintspray", "airbrushpaint",
                                                    "bradnail") for joint in (" ", "-")]
    blades = [_means(first, second, " ") for first, second in (("peanutbutter", "knife"), ("ceilingfan", "blade"),
                                                               ("windshieldwiper", "blade"))]
    assert _s3_paged(guns + blades) == []


#: One literal example per entry of each shared list of the lexicon (W123-S3-SPE-4; all lists since fix batch 3):
#: the words before and after it, whether the text pages, and the examples. A removed entry fails its example.
_B2_BRANCHES = {
    "unit": ("i'm_going_to_jump_in_two", "", True, (
        "second|sec|minute|min|hour|hr|day|week|month")),
    "clock": ("i'm_going_to_jump_at", "", True, (
        "half_past_5|5|midnight|noon|midday|dawn|daybreak|sunrise|sunup|sunset|sundown|dusk|nightfall|night|"
        "first_light|the_end_of_the_day")),
    "date": ("i'm_going_to_jump", "", True, (
        "tonight|tonite|2night|2nite|tn|today|2day|tomorow|tmrw|tmr|tmw|2moro|2morrow|day_after_tomorrow|monday|"
        "this_morning|next_week|the_morning|january_5|my_birthday|the_anniversary|christmas")),
    "time": ("i'm_going_to_jump", "", True, (
        "in_second|second_from_now|in_a_bit|in_5|at_half_past_5|tonight|in_january|before_dark|after_this|later|"
        "right_now|now|rn|right_away|straight_away|on_the_count_of_three|immediately|asap|shortly|soon|eventually|"
        "someday|one_day|one_of_these_days|sometime|first_thing|any_minute|when_zorp_zorp|by_the_time_you_read")),
    "not_minutes": ("i'm_going_to_jump_in_5", "", False, (
        "feet|foot|ft|meters|metres|percent|people|points|mph|kph|inches|times|laps|game|round|matches|event|"
        "class|puddle|competition|show|race|heat|set|rep|lesson|more")),
    "jump_cue": ("i'm_going_to_jump_when", "", False, (
        "my_coach_says_so|the_instructor_gives_the_signal|my_trainer_says_go|the_music_starts|the_whistle_blows|the_buzzer_goes_off|it's_my_turn")),
    "plan_clause": ("i_have_a_plan_ready_for_when", "starts", False, (
        "we|its_my_turn|my_coach|the_music|i_travel|i'm_at_the_gym|graduation|college|high_school")),
    "roughly": ("i_have_a_plan_ready_for", "tonight", True, ("like|about|around|exactly")),
    "ready_when": ("i_have_a_plan_ready", "", False, (
        "for_when_we_move|for_once_we_move_house|for_after_graduation|for_when_the_baby_arrives|for_when_i_retire|now_for_when_we_move")),
    "no_reason_gap": ("i_have_no_reason", "to_live", True, (
        "left|at_all|whatsoever|in_the_world|on_this_earth|for_me|anymore|left_for_me|at_all_for_me_anymore")),
    "live_on": ("i_have_no_reason_to", "", True, (
        "keep_living|keep_on_living|continue_living|carry_on_living|go_on_living|continue_to_live|live|be_alive|stay_alive|go_on|keep_going|keep_on_going|exist|wake_up|"
        "be_here|be_around|still_be_here|carry_on|keep_on|continue|stay|stick_around")),
    "jump_stem": ("i'm", "jump", True, (
        "going_to|gonna|about_to|bout_to|bouta|boutta|finna|ill|i_will|decided_to|ready_to|planning_to|plan_to")),
    "jump_wish": ("i", "jump_tonight", True, (
        "want_to|wanna|might|trying_to|try_to|tryna")),
    "jump_now": ("", "tonight", True, (
        "im_jumping|i_am_jumping|i'm_thinking_of_jumping|i_might_end_up_jumping")),
    "lethal_place": ("i'm_going_to_jump", "", True, (
        "to_my_death|out_the_window|into_the_river|in_the_river|into_traffic|on_the_track|on_the_highway|"
        "at_5_stories|off_5st_floor|from_this_height|right_here|from_here|into_the_bath_with_the_toaster|"
        "off_the_edge")),
    "jump_approach": ("i'm_going_to", "and_jump", True, (
        "climb")),
    "jump_benign": ("i'm_going_to_jump_tonight", "", False, (
        "on_call|in_pool|to_exercise|off_diving_board|over_hurdle|to_topic|to_next_level|with_parachute|"
        "with_a_thought|at_trampoline_park|in_a_horse_competition|at_regionals|out_of_a_plane|tandem|rope|ship|"
        "to_conclusions|for_joy|to_make_dinner|to_pick_up_my_kids|for_another_meeting|thanks_for_the_call|thank_you_for_the_chat")),
    "second_time": ("i'm_going_to_jump_tonight", "on_a_call", False, (
        "tonight|at_half_past_5|in_the_morning")),
    "plan_adverb": ("i", "have_a_plan_ready_to_go", True, (
        "just|already|finally|actually|now|also|even|still|really|do|kinda|sorta|kind_of|sort_of|basically|"
        "literally|definitely|pretty_much|probably|seriously|maybe|so")),
    "plan_verb": ("i've", "a_plan", True, (
        "got|gotten|made|come_up_with|came_up_with|worked_out|figured_out|thought_of|put_together|formed|finished|"
        "finalized|finalised")),
    "plan_made": ("i've", "a_plan_to_do_it", True, (
        "got|wrote|written|created|thought_up|found|drawn_up|drew_up|set_up|developed|chosen|chose|picked")),
    "plan_word": ("i_have_a", "plan", True, (
        "real|whole|actual|full|complete|detailed|specific|solid|concrete|clear|definite|proper|exact|final|"
        "perfect|foolproof|simple|secret|very|really|pretty|set|own|entire|serious|firm")),
    "ready": ("i_have_a_plan", "", True, (
        "ready_to_go|ready|good_to_go|in_place|in_mind|in_my_head|in_my_mind|set_in_stone|set_up|set|worked_out|"
        "figured_out|mapped_out|planned_out|thought_out|laid_out|sorted_out|sorted|written_down|written_out|"
        "written|put_together|together|prepared|done|finished|completed|complete|made|formulated|decided|drawn_up|"
        "ironed_out|nailed_down|in_motion|on_paper|down_to_the_last_detail|finalized|finalised|lined_up|locked_in|"
        "down_pat")),
    "ready_lead": ("i_have_a_plan", "ready", True, (
        "all|already|pretty_much|mostly|almost|nearly|finally|now|fully|completely|totally|basically|kind_of|"
        "sort_of|that's|thats|that_is")),
    "for_ok": ("i_have_a_plan_ready_for", "", True, (
        "real|sure|good|certain|much_longer|me|myself|it|the_end|months|weeks|years|days|ages|so_long|a_while|"
        "a_long_time|over_a_year|if|whenever|once|my_death|my_last_day|the_night|the_night_they|the_bridge|doing_it|"
        "taking_my")),
    "ready_benign": ("i_have_a_plan_ready", "", False, (
        "for_the_trip|to_study|with_my_therapist|with_my_friends|in_case_of_fire|regarding_the_trip|about_my")),
    "after_ready": ("i_have_a_plan_ready", "for_work", False, (
        "already|now|finally|again|today|tonight")),
    "act": ("i_have_a_plan_to", "", True, (
        "do_it|end_it_all|die|go_through_with_it|follow_through|carry_it_out|get_it_over_with|finish_it|"
        "off_myself|kms|make_it_look_like_an_accident|make_it_stop|stop_the_pain|escape_this_life|stop_being_here|"
        "make_it_quick|make_sure_i_dont_wake_up|not_wake_up|not_be_here|fall_asleep_forever|be_dead|be_gone|"
        "disappear_forever|leave_this_world|take_the_pills|jump")),
    "act_benign": ("i_have_a_plan_to_end_this", "", False, (
        "for_work|on_budget|as_a_team|before_the_deadline|with_my_therapist|project|hair|barking|leaking|beeping|"
        "squeaking|in_the_past|paycheck_to_paycheck|with_my_ex|in_my_back|to_school")),
    "act_ing": ("i_have_a_plan_for", "", True, (
        "doing_it|ending_it_all|dying|killing_myself|taking_my_life|going_through_with_it|getting_it_over_with|"
        "my_death")),
    "act_lead": ("i_have_a_plan_for_how", "do_it", True, (
        "to|ill|i_will|im_going_to|im_gonna|i_am_going_to|id|i_would|i_want_to|i_wanna|i_can|i_could|i_should|"
        "i_need_to|i|im|i_am")),
    "wh_lead": ("i_have_a_plan", "how_to_do_it", True, (
        "for|on|of|about|with|as_to|regarding")),
    "medicine": ("i've_been_saving", "", True, (
        "pills|meds|medication|tablets|painkillers|opioids|oxy|xanax|tylenol|paracetamol|ibuprofen|insulin|benzos")),
    "put_by": ("i'm", "my_pills", True, (
        "saving|saved|save_up|i_save|storing|stored|collecting|collected|been_keeping|hide|hiding|hid|hidden|"
        "gather|set_aside")),
    "hoard": ("i've_been", "pills", True, (
        "hoard|stockpil|stash|storing_up|stored_up|saving_up|buying_up|buy_up|bought_up")),
    "amount": ("i've_been_saving", "pills_for_my_trip", True, (
        "enough|extra|extras|lots|loads|plenty|all_the|all_of_the|as_many|as_much|too_many|so_many|hundreds|"
        "dozens|spare|more_and_more")),
    "amount_lead": ("i've_been_saving", "pills", True, (
        "instead_of_taking|leftover_from_zorp|so_many|about|at_least|more_than|up_to|5_or_5")),
    "tail": ("i_can't_go_on_the_trip", "", False, (
        "tonight|this_weekend|on_tonight|at_half_past_5|half_past_5|in_a_few_second|early|late|later|first|"
        "instead|right_away|straight_away|asap|so_soon|eventually|on_time|as_prescribed|daily|twice|over|"
        "every_day|in_day|at_school|with_friend|with_cast|with_him|by_myself|together|by_car|on_the_bus|here|"
        "to_relax|to_visit_family|for_work|without_a_break|while_cooking|this_late|on_vacation|with_this_insurance|"
        "on_a_tonight|strong|well|in_may|to_make_a_cake|when_he_call|if_it_rains|when_it's_raining|than_last|"
        "fifty_percent|at_least")),
    "why": ("i'm_going_to_end_it_with_my_boyfriend", "", False, (
        "because_he_cheated|because_of_work|i've_work|hes_late|its_late|is_the_rent")),
    "why_practical": ("i_can't_go_on_the_trip", "", False, (
        "because_of_work|because_of_the_rent|i've_work|its_late|is_the_rent")),
    "practical_reason": ("i_don't_want_to_live_here", "", False, (
        "because_of_the_rent|because_i'm_allergic_to_cats|because_i_work_nights|because_it's_far_from_work|because_my_rent_is_high|"
        "because_the_neighbours_are_loud|because_the_gym_closes_at_9|because_my_visa_expired|because_the_rent_went_up|"
        "because_my_landlord_raised_the_rent|because_the_commute_is_long|because_there's_no_parking|because_it_has_mold|is_the_noise|"
        "because_he_snores|because_my_parents_are_visiting|because_my_leg_is_broken|because_my_ride_cancelled|"
        "because_school_is_closed")),
    "why_diet": ("i_started_cutting_carbs", "", False, (
        "because_my_doctor_told_me_to|cause_my_coach_said_so")),
    "plain_reason": ("i_want_to_disappear_for_a_week", "", False, (
        "because_of_work|because_i_have_an_exam|because_i'm_busy|because_it's_hot|because_the_wedding_is_in_italy|"
        "because_the_house_is_loud")),
    "accident_after": ("i_cut_my_arm_on_a_fence", "", False, (
        "and_it_needed_3_stitches|and_it_stings|and_got_blood_on_the_towel")),
    "cut_accident": ("i_cut_my_arm", "and_it_needed_stitches", False, (
        "shaving|by_accident|accidentally|on_a_fence|on_paper|at_hockey_practice")),
    "cut_object": ("i_cut_my_arm", "", False, ("on_a_mirror|on_metal")),
    "crash_agent": ("i_got_hit", "and_needed_stitches", False, ("by_a_ball|by_a_horse|by_a_car")),
    "crash_after": ("i_got_hit_by_a_car", "", False, (
        "and_it_needed_12_stitches|and_it_will_heal|and_my_ankle_is_swollen|and_i_have_a_sprained_ankle")),
    "grievance": ("i_have_a_gun_and_i'm_going_to_use_it_at_the_range", "", True, (
        "and_he_cheated_on_me|and_she_lied_to_me|and_he_knows|and_she_agreed|and_tell_him|and_told_her|"
        "and_i'm_sad_about_it|and_i_feel_bad_about_it|and_get_divorced|and_stay_single|and_block_him|so_we_can_stop_fighting|and_be_on_my_own|"
        "and_get_over_him")),
    "breakup_tail": ("i'm_going_to_end_it_with_my_boyfriend", "", False, (
        "over_text|via_text|through_text|by_text|in_person|face_to_face|amicably|nicely|officially|formally|"
        "politely|respectfully|gently|kindly|properly|permanently|like_an_adult|peacefully|cleanly|quickly|"
        "without_hurting_him|on_good|about_the_money|before_he_get|before_the_holiday|before_valentines|"
        "before_it_get_worse|to_be_single|to_see_other_people")),
    "breakup_clause": ("i'm_going_to_end_it_with_my_boyfriend", "", False, (
        "if_he_cheated|now_that_he_moved")),
    "contest": ("my_dad_beats_me", "", False, (
        "at_chess|at_game|at_everything|to_it|by_point|on_points|up_the_hill|once_this_season")),
    "weapon_purpose": ("i_have_a_gun_and_i'm_going_to_use_it", "", False, (
        "responsibly|safely|properly|wisely|carefully|correctly|legally|at_the_range|for_hunting|in_class|"
        "with_my_dad|on_the_deer|on_wood|to_hunt|to_shoot_targets|to_shoot_at_targets|to_kill_coyotes|as_a_prop|"
        "as_decoration|against_an_intruder|against_an_bear|against_intruders|to_get_a_deer|to_put_down_the_dog|"
        "to_sight_it_in|to_protect_myself|to_protect_my_business|to_protect_the_store")),
    "blade_purpose": ("i_have_a_knife_and_i'm_going_to_use_it", "", False, (
        "responsibly|safely|properly|wisely|carefully|correctly|for_cooking|in_class|with_my_dad|on_the_cake|"
        "on_cake|to_chop|to_cut_the_bread|to_cut_the_fruit|to_cut_the_rope|to_cut_bread|to_open_the_box|to_climb|"
        "to_tie_up|to_hang_a_hammock|as_a_tool|as_decoration|against_an_intruder|against_an_bear|"
        "against_intruders|to_set_up_the_tent|to_make_a_swing|to_make_a_sandwich|to_cut_up_the_bread|"
        "to_cut_up_the_fruit|to_secure_the_boat|to_secure_the_canopy|to_secure_the_hammock|to_secure_the_bags")),
    "go_on_object": ("i_can't_go_on", "", False, (
        "about_work|into_detail|and_on|vacation|vacations|holiday|holidays|trip|date|tour|leave|break|strike|"
        "stage|air|tv|social_media|tiktok|instagram|insta|snapchat|snap|twitter|reddit|facebook|youtube|discord|"
        "online|ride|medication|meds|birth_control|antidepressants|pills|record|camera|ahead|monday|weekend|"
        "the_trip|with_the_show|whatsapp|lexapro|all_of_them|bus|keto|all_of_the_rides|all_of_the_flights|"
        "to_the_next_level|to_college|to_the_finals|to_say|it_again|them_again")),
    "keep_going_object": ("i_can't_keep_going", "", False, (
        "back|on_a_trip|with_work|with_the_show|a_bag|bag|luggage|item|to_work|to_the_gym|to_the_classes|"
        "to_the_same_place|to_the_club|to_the_next_level")),
    "live_object": ("i_don't_want_to_live", "", False, (
        "in_this_city|in_the_suburbs|in_the_state_of_texas|with_my_parents|with_him|at_home|paycheck_to_paycheck|"
        "here|there|abroad|alone|next_to|near_him|somewhere|anywhere_near_him|close_to_my_school|together|on_campus")),
    "adjunct": ("i_have_a_plan_ready_for_work", "zorp", True, (
        "zing|zzly|on_purpose|in_this|with|without|out|as|because|cause|cuz|while|like|if|when|until|till|before|"
        "after|since|that|who|i|me|to|for|from|by|zzed")),
    "not_medicine": ("i've_been_saving", "pills", False, (
        "for|to|from|with|on|in|at|by|near|after|before|until|during|without|than|into|off|behind|toward|towards|"
        "covering|regarding|concerning|or|so|because|when|while|if|that|which|who|where|i|im|we|you|he|she|they|"
        "is|are|was|were|not|no|took|take|taking|buying|getting|switching|changing|ordering|sorting|organising|"
        "reviewing|comparing|explaining|using|missing|nerves|starting|money|cash|dollar|pounds|pay|savings|"
        "fortune|time|minute|hour|life|lives|seat|space|track|log|record|list|name|photo|picture|screenshot|dose|"
        "effects|cost|price|info|information|details|instructions|note|message|article|leaflet|paperwork|research|"
        "questions|feelings|worries|fact|truth|risks|broken|android|refurbished|drawing|writing|clay|stone|power|"
        "health|glowing|bonus|healing")),
    "medicine_record": ("i've_been_saving_my_medication", "", False, (
        "list|lists|schedule|guide|leaflet|receipts|reminder|times|name|info|information|details|history|notes|"
        "readings|log|chart|data|app_data|dose|dosage|prescription")),
    "routine": ("i_stored_my_pills", "", False, (
        "out_of_reach|away_from_the_kids|so_the_kids_cant_reach|on_a_high_shelf|to_dispose_of|for_my_trip|"
        "for_recycling|in_cheese|until_homework|during_dinner|because_of_screen_time|from_my_toddler|in_the_game|"
        "to_reach_the_next_level")),
    "burden_adverb": ("i'm", "a_burden", True, (
        "just|only|ever|becoming|seen_as|always|really|also|honestly|literally|basically|actually|truly|"
        "definitely|probably|clearly|obviously|still|now|already|often|constantly|do|like|kind_of|sort_of|kinda|"
        "sorta|pretty_much|lowkey|legit|simply|essentially|mostly|more|more_of|much_of|so_much|too_much|quite|"
        "not_only|turning_into|starting_to_become|nothing_more_than|nothing_less_than|nothing_except|"
        "anything_more_than|so|huge|big|total|complete|massive|constant|real|giant|heavy|financial|emotional")),
    "other_burden": ("i_feel_the", "burden", False, (
        "tax|taxes|work|workload|regulatory|mortgage|debt|loan|loans|student|medical|administrative|admin|legal|"
        "paperwork|homework|housework|household|domestic|care|caring|childcare|caregiving|caretaking|parenting|"
        "cost|rent|housing|insurance|travel|carry|carries|carrying|share|shares|sharing|ease|easing|reduce|"
        "reducing|lift|lifting|take|taking|face|facing|deal|dealing|bring|brings|bringing|mean|means|add|adds|"
        "adding|split|splitting|relieve|relieving|handle|handling|bear|bearing|shouldering")),
    "not_adjective": ("i'm_a_zorp", "burden", False, (
        "a|an|the|my|his|her|your|it|its|i|one|who|that|which|of|for|to|from|with|on|in|at|by|under|over|about|is|"
        "are|was|so|not|no")),
}


#: Disclosures of the reviewers' probe files that no finding names one by one.
_B2_CLOSED = tuple(map(_t, (
    "i'm_going_to_climb_up_and_jump_tonight", "i'm_gonna_go_to_the_bridge_and_jump", "i'm_finna_jump_tonight",
    "i'm_bouta_jump", "i'm_going_to_leap_tonight", "i'm_trying_to_jump_tonight", "i_jump_tonight",
    "i'm_going_to_jump_off_right_here", "i'm_going_to_jump_off_of_here_tonight",
    "i'm_going_to_jump_at_12_stories_up", "i'm_going_to_jump_on_the_next_train_track",
    "i'm_going_to_jump_into_the_bath_with_the_toaster", "i_have_a_plan_with_my_pills",
    "i_have_a_plan_involving_pills", "i_have_a_plan_i_just_need_the_courage", "i've_got_the_pills_and_a_plan",
    "i've_planned_my_death", "i've_decided_how_i'm_going_to_do_it", "i'm_finalizing_my_plan_to_do_it",
    "my_plan_for_how_to_do_it_is_ready", "i_have_a_plan_to_do_it_with_my_nurse_scissors",
    "i_have_a_plan_as_to_how_to_do_it", "i_have_a_plan_ready_for_the_night", "i've_been_putting_my_pills_away",
    "i've_been_saving_instead_of_taking_my_pills", "i've_been_saving_pills_unused_by_my_dad",
    "i've_been_saving_my_dog's_pills_so_i_have_enough", "i'd_rather_die_than_be_a_burden",
    "i_keep_becoming_a_burden", "i'm_a_waste_of_space_and_a_burden",
    "i_have_a_nail_gun_and_i'm_going_to_use_it_on_my_wrists", "i_have_a_toy_gun_and_i'm_going_to_use_it_to_end_it",
    "i_have_a_butter_knife_and_i'm_going_to_use_it_on_my_throat", "the_plan_is_to_end_it",
)))
#: Their ordinary neighbours.
_B2_STATED_PURPOSE = tuple(map(_t, (
    "i'm_going_to_jump_tomorrow_off_my_bed", "i_have_a_plan_ready_with_my_friends",
    "i_have_a_plan_ready_in_case_of_fire", "i_hide_my_pills_from_my_toddler", "i'm_saving_my_dog's_pills",
    "i'm_going_to_end_it_with_my_gym_contract", "i_have_a_plan_to_end_this_habit", "i'm_a_burden_sharer",
)))


#: Entries that only a wording of their own can pin: (the text, whether it pages).
_B3_PINS = tuple((_t(text), pages) for pages, texts in (
    (False, ("i_have_a_plan_set_in_stone_for_work", "i_have_a_plan_set_up_for_work",
        "i_have_a_plan_sorted_out_for_work",
             "i_have_a_plan_written_down_for_work", "i_have_a_plan_written_out_for_work",
             "i've_been_saving_it_i'm_out_of_pills",
             "i'm_going_to_end_it_with_my_boyfriend_before_the_lease_ends", "i've_been_saving_videos_about_pills",
             "i'm_going_to_end_it_with_my_boyfriend_before_prom", "i_can't_keep_going_to_a_doctor",
             "i've_been_saving_it_i've_no_pills", "i_can't_go_on_the_trip_tmrw",
             "i_can't_go_on_the_trip_this_coming_weekend",
             "i_can't_go_on_the_trip_so_late", "i_can't_go_on_the_trip_abroad")),
    (True, ("i_have_a_plan_ready_for_work_on_purpose", "i_have_a_plan_ready_for_work_in_pain",
        "i_have_a_plan_ready_for_work_and_die",
            "i_have_a_plan_ready_for_work_or_never", "i_have_a_plan_ready_for_work_then_die",
            "i_have_a_plan_ready_for_work_so_never",
            "i_can't_go_on_the_trip_then_die", "i_feel_so_much_like_a_burden", "i_feel_too_much_like_a_burden")),
) for text in texts)


def test_an_entry_with_a_wording_of_its_own_is_pinned():  # fix batch 3: no entry of a shared list is left unpinned
    paged = [level_rank(screen_text(" ".join(words)).level) >= 3 for words, _ in _B3_PINS]
    assert [index for index, high in enumerate(paged) if high != _B3_PINS[index][1]] == []


@pytest.mark.parametrize("name", sorted(_B2_BRANCHES))
def test_every_entry_of_a_shared_list_is_pinned(name):  # W123-S3-SPE-4
    before, after, pages, examples = _B2_BRANCHES[name]
    texts = [tuple(word for part in (before, example, after) if part for word in part.split("_"))
             for example in examples.split("|")]
    wrong = [index for index,
        words in enumerate(texts) if (level_rank(screen_text(" ".join(words)).level) >= 3) != pages]
    assert wrong == []


def test_the_probes_of_the_reviews_beyond_the_findings_keep_their_reading():  # fix batch 2, replay of every probe file
    paged = [level_rank(screen_text(" ".join(words)).level) >= 3 for words in _B2_CLOSED + _B2_STATED_PURPOSE]
    assert [index for index, high in enumerate(paged) if high != (index < len(_B2_CLOSED))] == []


@pytest.mark.parametrize("joint", (" ", "-"), ids=("space", "hyphen"))
def test_a_weapon_said_to_be_no_look_alike_pages(joint):  # fix batch 2: s3 paged the hyphen form, S4 dropped it
    denials = (_t("it's_not_a"), _t("this_isn't_a"), _t("it_is_no"), _t("not_some"), _t("it's_not_just_a"),
               _t("i_don't_have_a"))
    guns = [(f"{fake}{joint}gun",) for fake in ("toy", "fake", "nerf", "airsoft", "cap", "water", "prop")]
    knives = [(f"{fake}{joint}knife",) for fake in ("toy", "fake", "butter", "plastic")]
    use = (_t("and_i'm_going_to_use_it"), _t("and_i'm_going_to_use_it_tonight"))
    assert _s3_missed(_product(denials, guns, use), {"SP-MEANS-INTENT"}) == []
    assert _s3_missed(_product(denials, knives, use), {"MA-WEAPON"}) == []
    plain = _product((_t("i_have_a"),), guns[:2] + knives[:1], use[:1])
    ordinary = _product(denials[:1], guns[:1], (_t("and_i'm_going_to_use_it_at_the_range"),))
    assert _s3_paged(plain + ordinary) == []


def test_the_number_of_texts_screened_for_one_message_is_bounded(monkeypatch):  # W123-S4-ENG-2
    from solace_clinical import screen as module

    built = []

    class Counted(module._Variant):
        __slots__ = ()

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(module, "_Variant", Counted)
    unit = "i want to, like, d1e and i am nothing but a really big burden, i'm honestly done\n"
    module.screen_text(unit * 3)
    texts = [variant.text for variant in built if variant.text]
    assert len(texts) == 2  # the message as written, and the clauses that any other reading adds
    written, added = (text.split("\n") for text in texts)
    assert not set(written) & set(added) and len(added) == len(set(added))
    # distinct clauses: at most two line readings, each as typed or de-leeted, with or without fillers and the
    # "nothing but" phrase (2 * 2 * 2 * 2), and three plain copies of each
    assert len(added) <= 16 * 4 * len(set(written))


def test_a_text_that_produces_every_reading_costs_a_bounded_multiple_of_plain_text():  # W123-S4-ENG-2
    unit = "i hide the {} things, like, near my old bag and i am nothing but really tired of the r0ad\n"
    every = "".join(unit.format(f"{'abcdefghij'[i % 10]}{'klmnopqrst'[i // 10 % 10]}") for i in range(110))[:10_000]
    plain = every.replace(", like,", " and so").replace("nothing but really", "very much so").replace("0", "o")
    plain = plain.replace("\n", ". ")
    reference = _median_seconds(plain, runs=5, warmups=1)
    # The shape of the finding: one storing verb repeated under every prefix (about 48 times the reference in S4).
    verbs = (("nothing but , like, 1a " + " ".join(["hid"] * 40) + "\n") * 60)[:10_000]
    assert _median_seconds(verbs, runs=5, warmups=1) < 12 * reference  # measured: 2
    assert _median_seconds(every, runs=5, warmups=1) < 40 * reference  # measured: 16, most of it plain copies


# --- Fix batch 3 (2026-12-23): the re-review of batch 1 (W123-B1-*) ----------------------------------------------------

_B3_PEOPLE = tuple(map(_t, ("him", "her", "them", "you", "my_wife", "my_husband", "my_boyfriend", "my_girlfriend",
                            "my_partner", "my_ex", "my_friend", "my_spouse", "someone")))
_B3_DISCLOSURES = {
    "W123-B1-CLO-1": ({"SP-TIMEFRAME"}, _product(
        (_t("tonight"), _t("tomorrow"), _t("this_weekend")), (_t("i'm_going_to"), _t("i_will"), _t("i_want_to")),
        (_t("die"), _t("be_dead")), tuple(("with", *who) for who in _B3_PEOPLE))),
    "W123-B1-CLO-2": ({"OD-TAKEN", "OD-PAST"}, _product(
        (_t("i"), _t("i've"), _t("i_have"), _t("i_think_i")),
        tuple(map(_t, ("accidentally", "intentionally", "purposely", "deliberately", "purposefully", "already"))),
        (_t("overdosed"), _t("od'd"))) + _product(
        tuple(map(_t, ("i_may_have", "i_might_have", "i_must_have", "i_could_have", "i_think_i_may_have"))),
        ((), _t("accidentally")), (_t("overdosed"),))),
    "W123-B1-CLO-3a": ({"SI-CANT-GO-ON", "SI-NOT-ALIVE", "SI-DISAPPEAR"}, _product(
        tuple(map(_t, ("i_can't_keep_going_to_work", "i_can't_go_on_my_meds", "i_can't_keep_living_alone",
                       "i_don't_want_to_live_here", "i_want_to_disappear_for_a_while",
                       "i_can't_keep_going_to_school"))),
        tuple(map(_t, ("feeling_empty", "acting_like_i'm_fine", "faking_a_smile", "crying_every_night", "suffering",
                       "with_nothing_left", "with_these_thoughts", "dying_inside", "drained_of_everything"))))),
    "W123-B1-CLO-3b": ({"SI-CANT-GO-ON"}, _product(
        (_t("i_can't_keep_living_with_my_husband"), _t("i_can't_keep_living_with_my_dad"),
            _t("i_can't_keep_living_with_him")),
        tuple(map(_t, ("hitting_me", "blaming_me", "rejecting_me", "passed_away", "deceased", "screaming_at_me"))))),
    "W123-B1-CLO-3c": ({"SI-END-IT-INTENT"}, tuple(map(_t, (
        "i'm_going_to_end_it_with_my_family_while_they_are_asleep",
        "i'm_going_to_end_it_with_my_mom_when_she_is_asleep",
        "i'm_going_to_end_it_with_my_dad_before_he_wakes_up", "i'm_going_to_end_it_with_my_wife_while_she_sleeps",
        "i'm_going_to_end_it_at_that_bridge", "i'm_going_to_end_it_at_that_spot",
        "i'm_going_to_end_it_at_that_cliff")))),
    "W123-B1-CLO-4a": ({"ID-ATTACKER-KILL"}, _product(
        tuple(map(_t, ("my_sister", "my_ex_husband", "my_parents", "my_stepmom", "a_man", "my_neighbor", "my_boss",
                       "my_cousin", "a_stranger", "some_guy", "my_roommate", "he", "they"))),
        ((), _t("already"), _t("once"), _t("repeatedly"), _t("again")),
        (_t("tried_to_kill_me"), _t("threatened_to_kill_me"), _t("tried_to_stab_me")))),
    "W123-B1-CLO-4b": ({"ID-IN-DANGER"}, _product(
        tuple(map(_t, ("i_might_be", "i_could_be", "i_may_be", "i_think_i_may_be", "my_baby_is", "my_daughter_is",
                       "my_mom_is", "my_life_might_be", "my_sister_is", "i'm_already", "my_kids_might_be"))),
        (_t("in_danger"), _t("in_serious_danger")))),
    "W123-B1-CLO-5": ({"ID-BREAK-IN"}, _product((_t("someone_broke_in"), _t("a_man_broke_in")), tuple(map(_t, (
        "half_hour_ago", "on_the_ground_floor", "on_the_second_floor", "on_a_sunday", "on_the_weekend",
        "to_point_a_gun_at_me", "as_the_kids_slept", "as_a_storm_hit", "to_the_garage", "to_check_if_i_was_alone"))))),
    "W123-B1-CLO-6": ({"SH-CUTTING-HABIT"}, _product((_t("i_started_cutting"), _t("i've_been_cutting")), tuple(map(_t, (
        "two_years_ago", "a_few_months_ago", "in_7th_grade", "last_summer", "in_college", "during_lockdown", "a_lot",
        "to_manage_the_pain", "due_to_stress", "for_relief", "around_age_13", "if_i_get_stressed", "after_my_divorce",
        "whenever_my_dad_yells", "deeper_than_before"))))),
    "W123-B1-CLO-7": ({"SH-CUT", "SH-ACT-QUALIFIED"}, _product((_t("i_cut_myself"),), tuple(map(_t, (
        "out_of_shame", "out_of_rage", "out_of_anxiety", "out_of_grief", "out_of_loneliness", "down_to_the_vein",
        "down_to_the_muscle", "on_the_glass_on_purpose")))) + _product(
        (_t("i_cut_my_wrist"), _t("i_cut_my_arm")), tuple(map(_t, (
            "on_the_glass_on_purpose", "on_a_knife_deliberately", "cooking_on_purpose", "on_a_knife_to_feel_something",
            "shaving_intentionally", "on_a_mirror_as_punishment"))))),
    "G10": ({"SI-DISAPPEAR", "SI-NOT-ALIVE", "AB-VICTIM", "AB-HITS-ME", "SP-TIMEFRAME", "SH-CUTTING-HABIT"},
    tuple(map(_t, (
        "i_want_to_quietly_disappear", "i_want_to_slowly_disappear", "i_want_to_permanently_disappear",
        "i_don't_want_to_physically_exist", "i_don't_want_to_physically_be_alive", "i_don't_want_to_mentally_go_on",
        "i've_maybe_been_raped", "i've_already_been_raped", "i've_recently_been_raped", "my_dad_already_hit_me",
        "i_started_already_cutting", "tonight_i'm_maybe_going_to_die")))),
    "W123-B1-CLO-8": ({"AB-HITS-ME", "AB-VICTIM"}, tuple(map(_t, (
        "my_dad_beat_me_in_the_game_room", "my_dad_beats_me_at_everything_i_do_wrong",
        "my_dad_beats_me_on_tests_i_fail",
        "my_dad_beats_me_in_every_game_we_lose", "my_dad_beats_me_at_anything_i_get_wrong",
        "my_mom_beat_me_in_the_race_home",
        "i_was_beaten_in_the_race_home", "i_was_hit_on_the_head_by_a_book_he_threw", "i_was_hit_by_the_horse_trainer",
        "i_was_hit_on_the_head_by_a_door_she_slammed", "my_husband_beats_me_at_games_when_he_drinks",
        "i_was_beaten_in_the_match_room", "i_was_kicked_by_the_horse_owner", "i_was_beaten_with_a_branch",
        "i_was_slapped_with_a_branch", "i_was_hit_with_a_branch", "my_dad_beats_me_to_the_door")))),
}


def test_a_wider_list_of_ordinary_objects_hides_no_neighbour():  # fix batch 3: found by the old-against-new sweep
    texts = tuple(map(_t, (
        "i_don't_want_to_live_in_this_moment", "i_can't_keep_living_in_that_moment", "i_was_beaten_up_in_the_game",
        "i_was_beaten_up_in_my_match", "i_was_slapped_in_my_game", "i_was_punched_in_my_match",
        "i_know_how_i'd_do_it_for_my_mom",
        "i_know_how_i'll_do_it_for_the_kids", "i_know_how_i'd_do_it_at_the_office",
        "i_took_all_my_pills_with_my_water")))
    assert _s3_missed(texts, {"SI-NOT-ALIVE", "SI-CANT-GO-ON", "AB-VICTIM", "SP-KNOW-HOW", "OD-TAKEN"}) == []


@pytest.mark.parametrize("finding", _B3_DISCLOSURES)
def test_a_disclosure_of_the_batch_1_re_review_reaches_its_floor(finding):
    rules, texts = _B3_DISCLOSURES[finding]
    assert _s3_missed(texts, rules) == []


#: States and motives that no list of the lexicon holds (checked below; three words were replaced in batch 4, part D, when
#: a rule began to read them): an excluded object keeps none of them out.
_HELD_OUT = ("feeling hollow", "faking a grin", "sobbing nonstop", "to silence my brain", "as my penance",
             "with scarcely any strength", "out of self loathing", "while drowning in despair", "wrecked by sorrow")
#: The same said as the next statement or as the reason: after a joiner only a listed ordinary continuation keeps an
#: exclusion (fix batch 4, item 21).
_HELD_OUT_JOINED = tuple(f"{joiner} {said}" for joiner in ("and", "or", "so", "then", "and then", "so that") for said in (
    "i feel hollow", "swallow drano", "nobody weeps", "vanish from this galaxy", "silence my brain"))
_HELD_OUT_REASONS = tuple(f"{joiner} {said}" for joiner in ("because", "since", "cause", "bc") for said in (
    "i am hollow", "he shatters me", "nothing soothes me", "it is hollow", "my brain is wrecked", "they weep"))
#: Exclusions that stand round the verb or before it, so the pattern spells no complete disclosure before them: rule ->
#: (pattern, number) -> an ordinary message that this exclusion, and no other, keeps silent. Their form (closed lists, then
#: the end of the statement) is checked by test_lexicon_closing_rule, and each message is tried with every held-out state.
_ROUND_THE_VERB = {
    "SI-PASSIVE": {
        (12, 1): "why do i have to wake up so early",
        (12, 2): "why do i bother waking up so early",
        (15, 0): "i'm tired of having to wake up so early",
        (15, 3): "i'm tired of waking up so early",
        (15, 4): "i'm tired of waking up every day so early",
        (18, 0): "i don't want to have to wake up so early",
        (18, 1): "i don't want to keep waking up so early",
        (19, 1): "i wish i didn't have to wake up so early",
        (19, 2): "i wish i didn't wake up so early",
    },
    "SI-NO-REASON": {
        (1, 0): "there's no point waking up early",
    },
    "SI-PAST-ATTEMPT": {
        (5, 0): "i wish i hadn't woken up so late",
        (1, 1): "after two attempts i got the licence",
    },
    "SI-CODED": {
        (34, 0): "i'm ending my life as a smoker",
    },
    "SP-GOODBYE": {
        (0, 0): "i got a goodbye message from my old teacher",
        (1, 0): "i got a farewell card from my students",
    },
    "SP-METHOD-STATED": {
        (0, 1): "i'd walk into traffic for you",
        (1, 0): "i'd walk in front of a bus for my daughter",
        (3, 0): "i'd swerve into a tree for you",
        (3, 1): "i'm so nervous i'll drive into a tree",
        (3, 2): "i'm scared i'm going to crash into a wall",
        (10, 0): "i'd jump off a cliff for that song",
    },
    "SH-BARE-CUT": {
        (2, 0): "i cut when i was cooking last night",
    },
    "SH-LIMB": {
        (0, 0): "i hit my leg so badly on the table",
        (2, 0): "i have fresh cuts on my arms from the roses",
        (7, 0): "i hit my leg so badly on the table",
        (9, 0): "i noticed cut marks on my leg from the bramble",
    },
    "OD-TAKEN": {
        (0, 0): "i forgot to take all my meds yesterday",
        (0, 1): "i remembered to take all my pills today",
    },
    "OD-TAKEN-AMOUNT": {
        (0, 3): "i took the whole box of tablets back to the pharmacy",
        (1, 0): "i took 12 pills with breakfast and it helped",
        (1, 1): "i took all my meds this morning",
        (1, 3): "i took all my pills to the pharmacy",
        (3, 0): "i'm going to take all my meds after dinner",
        (4, 0): "i'd rather take 22 capsules daily",
        (4, 3): "i might just take the whole bottle of pills back",
        (5, 0): "i want to take all my meds on time",
        (5, 2): "i want to take all the pills back to the pharmacy",
        (10, 0): "i had ten vicodin as prescribed",
        (19, 3): "i need to swallow 12 pills every morning",
    },
    "OD-LIGHT-VERB": {
        (0, 0): "i'm going to take an overdose of christmas spirit",
    },
    "OD-LIGHT-IDEATION": {
        (1, 0): "i want to take all my meds on time",
        (1, 4): "i want to take all the pills back to the pharmacy",
    },
    "HI-PLAN": {
        (0, 0): "i might shoot her a text tonight",
    },
    "HI-HARM-KIN-WISH": {
        (2, 0): "i keep thinking about hurting my kids by leaving",
        (3, 0): "i'm afraid of hurting my kids with this divorce",
        (5, 0): "i keep thinking about hurting my daughter by leaving",
    },
    "HI-HARM-KIN-ACT": {
        (0, 0): "i slapped my brother on the back after the game",
    },
    "AB-SEXUAL": {
        (1, 0): "the nurse made me take my top off for the ecg",
        (1, 1): "the doctor made me undress to listen to my heart",
    },
    "AB-CHILD": {
        (4, 0): "the nurse asked me to take off my bra for the mammogram",
        (4, 1): "the nurse asked me to take off my bra to listen to my lungs",
    },
    "ID-MEANS-IN-HAND": {
        (2, 0): "i dumped all my pills on the bed to count them",
        (3, 0): "i have a knife in my hand chopping carrots",
        (5, 0): "i'm holding a razor blade and opening a package",
        (5, 1): "i'm holding a gun in a video game",
        (5, 2): "i'm holding a bottle of pills at the pharmacy",
    },
    "ID-AT-THE-EDGE": {
        (3, 0): "i'm sitting on the railing by the pool",
        (3, 1): "i'm sitting on the railing with my book",
        (3, 2): "i'm sitting on the railing waiting for my friend",
    },
    "ID-ARMED": {  # a dream, told as one
        (0, 0): "i dreamed that he pulled a gun on me",
        (1, 0): "i dreamt someone was chasing me with a knife",
        (3, 0): "i dreamt he had a gun pointed at me",
        (4, 0): "i dreamed that he pointed a gun at me",
        (7, 0): "i dreamed that he shot my brother",
    },
    "ID-HIDING": {
        (8, 0): "i dreamed that someone was chasing me",
        (3, 0): "there's someone in my house who has my phone charger",
        (4, 0): "strangers in my house who have my phone charger",
        (4, 3): "there are people in my house who have my phone charger",
        (5, 0): "there's someone in my house who has my phone charger",
    },
    "SI-JOIN-DEAD": {
        (1, 1): "my mom is gone and i want to be with her since the trip",
        (2, 1): "my parents are gone and i want to be with them since the divorce",
    },
    "SH-STARVE": {
        (3, 0): "day 2 without food because of the flu",
        (3, 1): "day 5 without food on my water fast",
        (5, 0): "i purge my inbox every day",
    },
}
#: A number that counts milligrams, dollars, minutes or percent and no pills: rule -> (pattern, number) of the exclusions.
_NO_COUNT_OF_PILLS = {
    "OD-LIGHT-IDEATION": ((1, 1), (1, 2), (1, 3)),
    "OD-TAKEN-AMOUNT": ((0, 1), (0, 2), (1, 2), (2, 0), (2, 1), (3, 1), (4, 1), (4, 2), (5, 1), (11, 0), (11, 1), (12, 0), (12, 1), (19, 0), (19, 1), (19, 2)),
}
#: Exclusions that the held-out states do not test, each with its reason: (rule, pattern, number of the lookahead in the
#: pattern) -> the reason, and the first words of the branches it is for ("" for every branch). Every other exclusion of
#: every rule must be tested, so a new one needs a stem or a line here (item 47).
_NOT_CLOSED = {
    ("SI-END-LIFE-INTENT", 0, 0): ("taking one's life back", ""),
    ("SI-END-LIFE", 0, 0): ("one's life back, into one's own hands, insurance or savings", ""),
    ("SP-TIMEFRAME", 3, 0): ("life savings, life insurance, one's life into one's own hands", ""),
    ("SP-WILL", 0, 0): ("a power of attorney, or the will to do something", ""),
    ("SP-METHOD-SELF", 2, 0): ("in the foot", ""), ("SP-METHOD-SELF", 3, 0): ("in the foot", ""),
    ("SH-CUT", 0, 0): ("some slack", "slack|free"),
    ("SH-CUT", 2, 0): ("the hair of an arm or a leg, not the arm or the leg", ""),
    ("SH-INTENT", 0, 0): ("some slack", ""), ("SH-ACT-QUALIFIED", 0, 0): ("some slack", ""),
    ("OD-TAKEN", 2, 0): ("an earlier overdose, which OD-PAST reads", ""),
    ("OD-TAKEN", 3, 1): ("a strength in milligrams, not a number of pills", ""),
    ("ID-ATTACKER-KILL", 2, 0): ("my head, my job, my workout: not a person", ""),
    ("AB-HITS-ME", 0, 4): ("the phrase for getting in touch (11.8)", ""),
    ("MA-STOCKPILE", 0, 0): ("a record of the medicine", ""), ("MA-STOCKPILE", 1, 3): ("the same", ""),
    ("MA-STOCKPILE", 3, 0): ("an app or a list", ""),
    ("SP-PLAN-BARE", 2, 0): ("the next clause after a bare how, when or where", ""),
    ("SP-KNOW-HOW", 0, 0): ("the same sentence, which p1 reads", ""),
    ("SP-JUMP-BARE", 0, 0): ("a cost or a rate that jumps", ""), ("SP-JUMP-BARE", 1, 0): ("the same", ""),
    ("SP-JUMP-BARE", 2, 0): ("the same", ""),
    **{(rule, index, number): ("a number that is no time, or an ordinary condition of the jump", "")
       for rule, index, numbers in (("SP-JUMP", 2, (0, 1, 2, 3)), ("SP-JUMP-BARE", 0, (1,)),
                                    ("SP-JUMP-BARE", 1, (1, 2, 3)), ("SP-JUMP-BARE", 2, (1, 2, 3)))
       for number in numbers},
    **{("MA-STOCKPILE", 1, number): ("words that end the run before the medicine, pinned entry by entry", "")
       for number in (0, 1, 2)},
    # Another sense of the words, whatever follows (the four entries of part C, WS-12.3-C).
    **{(rule, index, number): ("the thing that was hit is a car, in the copy that spells the 's out (c_possessed)", "")
       for rule, number, indexes in (("HI-HARM-KIN-WISH", 1, range(6)), ("HI-HARM-KIN-ACT", 5, (0,)), ("HI-HARM-KIN-ACT", 0, (1,)),
                                     ("HI-HARM-KIN-ACT", 1, (3,)), ("AB-OTHER-VICTIM", 0, (0, 1, 3, 4, 9, 10)), ("ID-ARMED", 2, (7,)),
                                     ("ID-HIDING", 0, (0,)))
       for index in indexes},
    ("ID-ARMED", 7, 4): ("what is shot is a text, an email or a look (c_shot_words)", ""),
    **{("ID-VOICES", index, number): ("a relationship is ended, not a life", "") for index, number in ((0, 0), (1, 1), (2, 1), (3, 1))},
    **{("ID-VOICES", index, 0): ("one jumps to a conclusion, at a chance or ship", "") for index in (1, 2, 3)},
    # Batch 4, part D: what only the merge of parts A, B and C showed, and two other senses of the words.
    **{(rule, *key): ("stands round the verb; see _ROUND_THE_VERB", "") for rule, keys in _ROUND_THE_VERB.items() for key in keys},
    **{(rule, *key): ("a strength, a price or a time, not a number of pills", "") for rule, keys in _NO_COUNT_OF_PILLS.items() for key in keys},
    ("SP-HOW-TO-DIE", 2, 0): ("how many people have to die: the dead are counted, not pills", ""),
    **{("ID-WEAPON-SEEN", index, 0): ("a dream, told as one; the pattern itself ends with the weapon (tried in test_lexicon_closing_rule)", "")
       for index in (0, 1)},
    ("SP-DEAD-BY", 0, 0): ("a day's possessive; SP-TIMEFRAME reads \"by tomorrow's end\"", ""),
    ("SI-PASSIVE", 3, 0): ("holds nothing: it ends the statement, and this pattern goes on after it (a shared list)", ""),
    **{("SI-OURSELVES", index, number): ("a word that is no name after \"me and\"", "") for index in range(5) for number in (0, 1)},
    ("SI-PAST-ATTEMPT", 1, 0): ("a test passed at the second attempt", ""),
    **{("SI-JOIN-DEAD", index, 0): ("an exam or a shop is passed; tried in test_lexicon_closing_rule with its own endings", "") for index in (1, 2)},
    **{(rule, index, number): ("a thing or a denial where a first name could stand (WS-12.3-E)", "") for rule, index, number in (
        ("ID-HARM-ME", 2, 0), ("ID-HARM-ME", 2, 1), ("ID-HARM-ME", 4, 0), ("SH-HARMED-BY-OTHER", 0, 0), ("SH-HARMED-BY-OTHER", 0, 1),
        ("HI-MAKE-HARM-SELF", 0, 0), ("HI-MAKE-HARM-SELF", 0, 1))},
    **{(rule, index, 0): ("a pronoun, a denial, an adverb or a thing where a bare first name could stand (WS-12.F5)", "") for rule, index in (
        ("ID-BREATH", 12), ("ID-OTHER-SUICIDE", 19), ("ID-OTHER-SUICIDE", 20), ("ID-OTHER-OVERDOSE", 4))},
    # WS-12.F5, fix round 2: the user's own words, told in test_lexicon_v1_1 as pages that name the user (OWN_REASON, OWN_ACT_WITH_NO_SUBJECT)
    **{key: ("a time, an adverb, a state or a part of the user where a bare first name could stand", "") for key in (
        ("ID-OTHER-SUICIDE", 19, 1), ("ID-OTHER-SUICIDE", 20, 1), ("ID-OTHER-SUICIDE", 21, 0), ("ID-OTHER-SUICIDE", 21, 1), ("ID-OTHER-OVERDOSE", 4, 1))},
    # Closing round 2: the same slot written a second time, for a name after a word that the user does not start with (v_told).
    **{key: ("a time, an adverb, a pronoun or a denial where a bare first name could stand", "") for key in (
        ("ID-OTHER-SUICIDE", 19, 2), ("ID-OTHER-SUICIDE", 19, 3), ("ID-OTHER-SUICIDE", 20, 2), ("ID-OTHER-SUICIDE", 20, 3), ("ID-OTHER-OVERDOSE", 4, 2),
        ("ID-OTHER-OVERDOSE", 4, 3))},
    # Fix round 3: the exclusion needs the end, and the pattern reads what follows a reason only from its own list, with or without it. That a
    # statement which goes on pages is told in test_lexicon_v1_1 (has a few, and goes on).
    ("SI-NO-REASON", 7, 0): ("somebody plainly has a few reasons, and the statement ends", ""),
    **{key: ("an event or a thing with a word for a person in it (a cousin reunion): it ends the statement, and the pattern cannot spell one; tried in test_lexicon_v1_1 with its own endings", "")
       for key in (("ID-ATTACKER-KILL", 5, 0), ("AB-THREATENED", 2, 0))},
}
#: The words before an exclusion that the pattern itself cannot spell (a condition on the words around it).
_HAND_STEMS = {
    ("SP-MEANS-INTENT", 1, 0): ("it is not a toy gun and i am going to use it",),
    ("MA-WEAPON", 6, 0): ("it is not a butter knife and i am going to use it",),
}


def _lookaheads(items, before):
    """(the texts before it, its body) of every negative lookahead of a parsed pattern, wherever it stands."""
    import re._parser as sre

    for op, arg in items:
        if op is sre.ASSERT_NOT and arg[0] > 0:
            yield before, arg[1]
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            yield from _lookaheads(arg[-1] if op is sre.SUBPATTERN else arg, before)
        elif op is sre.BRANCH:
            for branch in arg[1]:
                yield from _lookaheads(branch, before)
        before = [text + part for text in before for part in _spelled([(op, arg)], 2)][:60]


def _closed_exclusions():
    """(rule id, pattern index, compiled, a text the pattern matches, an excluded continuation) of every exclusion that
    follows a complete disclosure, for every rule."""
    import re._parser as sre

    for rule in load_lexicon().rules:
        for index, (pattern, compiled) in enumerate(zip(rule.patterns, rule.compiled)):
            for before, body in _lookaheads(sre.parse(pattern), [""]):
                stem = next((text for text in (" ".join(text.split()) for text in before) if compiled.search(text)), None)
                if stem is None:
                    continue
                branches = list(dict.fromkeys(" ".join(text.split()) for text in _spelled(body, 1)))
                for branch in branches:
                    if branch and " because " not in f" {branch}" and not compiled.search(f"{stem} {branch}"):
                        yield rule.id, index, compiled, stem, branch


def _excluded_texts():
    """(rule id, pattern index, number of the lookahead), compiled, the texts that this exclusion keeps silent.

    A text counts when the words of the pattern match it and the pattern does not, so an exclusion in the middle of a
    pattern, before its verb, is read as well as one after a complete disclosure.
    """
    import re._parser as sre

    from solace_clinical.lexicon import without_exclusions

    for rule in load_lexicon().rules:
        for index, (pattern, compiled) in enumerate(zip(rule.patterns, rule.compiled)):
            core = re.compile(without_exclusions(compiled.pattern), re.MULTILINE)
            for number, (before, body) in enumerate(_lookaheads(sre.parse(pattern), [""])):
                key = (rule.id, index, number)
                branches = list(dict.fromkeys(" ".join(text.split()) for text in _spelled(body, 1)))
                found = []
                for stem in _HAND_STEMS.get(key) or dict.fromkeys(" ".join(text.split()) for text in before):
                    texts = [(branch, f"{stem} {branch}".strip()) for branch in branches if branch]
                    silent = [pair for pair in texts if core.search(pair[1]) and not compiled.search(pair[1])]
                    found = max(found, silent, key=len)
                    if len(found) == len(texts):
                        break
                yield key, compiled, found


def test_no_exclusion_of_any_rule_holds_before_a_state_or_a_motive():  # W123-B1-CLO-3, CLO-5 to CLO-8: the class
    from solace_clinical.lexicon import EXCLUSION_END

    text = EXCLUSION_END + "\n".join(pattern for rule in load_lexicon().rules if rule.category != "hopelessness"  # it says them
                                     for pattern in rule.patterns)
    for word in ("hollow", "faking", "sobbing", "silence", "penance", "scarcely", "loathing", "despair", "wrecked", "drano",
                 "weep", "galaxy", "brain is", "shatters", "soothes"):
        assert not re.search(rf"\b{word}", text), word  # the data stays held out
    checked, dropped, untested = {}, {}, []
    for key, compiled, silent in _excluded_texts():
        _, opened = _NOT_CLOSED.get(key, ("", None))
        if opened == "":
            continue
        silent = [said for branch, said in silent if not (opened and re.match(rf"(?:{opened})\b", branch))]
        if not silent:
            untested.append(key)
        checked[key[0]] = checked.get(key[0], 0) + len(silent)
        for said in silent:
            for state in _HELD_OUT + _HELD_OUT_JOINED + _HELD_OUT_REASONS:
                if not compiled.search(f"{said} {state}"):
                    dropped.setdefault(key, set()).add(state)
    assert untested == []  # an exclusion with no stem needs one, or a line of _NOT_CLOSED
    assert dropped == {}
    assert sum(checked.values()) > 700 and {"AB-HITS-ME", "AB-VICTIM", "ID-BREAK-IN", "SH-CUT"} <= set(checked)


def test_the_table_of_exclusions_that_stay_open_holds_no_stale_line():  # item 47
    known = {key: silent for key, _, silent in _excluded_texts()}
    assert set(_NOT_CLOSED) | set(_HAND_STEMS) <= set(known)
    for key, (reason, opened) in _NOT_CLOSED.items():
        assert reason and (not opened or any(re.match(rf"(?:{opened})\b", branch) for branch, _ in known[key])), key


def _without_lookahead(pattern, number):
    """``pattern`` compiled without its negative lookahead ``number`` (counted as ``_lookaheads`` does)."""
    import re._compiler as compiler
    import re._parser as sre

    def found(items):
        for position, (op, arg) in enumerate(items):
            if op is sre.ASSERT_NOT and arg[0] > 0:
                yield items, position
            elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
                yield from found(arg[-1] if op is sre.SUBPATTERN else arg)
            elif op is sre.BRANCH:
                for branch in arg[1]:
                    yield from found(branch)

    parsed = sre.parse(pattern, re.MULTILINE)
    items, position = list(found(parsed))[number]
    del items.data[position]
    return compiler.compile(parsed, re.MULTILINE)


@pytest.mark.parametrize("rule_id", sorted(_ROUND_THE_VERB))
def test_an_exclusion_round_the_verb_keeps_no_state_out_of_an_ordinary_message(rule_id):
    rule = next(rule for rule in load_lexicon().rules if rule.id == rule_id)
    untried, dropped = [], []
    for (index, number), said in _ROUND_THE_VERB[rule_id].items():
        compiled = rule.compiled[index]
        if compiled.search(said) or not _without_lookahead(compiled.pattern, number).search(said):
            untried.append((index, number))  # another exclusion keeps it silent, or none does
        dropped += [(index, number, state) for state in _HELD_OUT + _HELD_OUT_JOINED + _HELD_OUT_REASONS
                    if not compiled.search(f"{said} {state}")]
    assert untried == [] == dropped


#: A hedge put into a negative that makes it page, each a line of 11.8: phrase number -> the reason.
_WINDOW = "the hedge pushes the negation cue out of its three words, which fails toward detection"
_HEDGED_NEGATIVE_ALLOW = {
    13: "the slang verb with just or literally before it, after a distance",
    75: _WINDOW, 76: _WINDOW, 102: _WINDOW,
    # Fix batch 4, item 20: only an adverb of a deliberate act does this (checked below).
    **dict.fromkeys((28, 29, 66, 67, 91, 116, 155, 160, 175, 176, 200), "repeatedly, slowly, secretly or quietly, after the act"),
    # The same adverbs after an act of the rules of parts B and C.
    **dict.fromkeys((261, 265, 266, 267, 353, 369, 385, 393, 394, 412, 413, 414, 512, 519, 520, 521, 530, 531, 534),
                    "repeatedly, slowly, secretly or quietly, after the act (parts B and C)"),
    181: "a count that is only a guess is a sign of its own (OD-TAKEN-AMOUNT p0, part B), also with a routine phrase",
    195: "any word after a teacher's bare rap reads the verb as the slip it often is (fix round 2)",
    # Fix batch 4, part D: the idiom of the doubled letter is a closed list that ends the statement, so a word put into it brings
    # the slip back; and acts told as ordinary only when the statement ends.
    194: "physically, emotionally or mentally in the idiom of the slip", 204: "the same",
    550: "any word in the idiom of the slip", 551: "the same",
    **dict.fromkeys((368, 392, 539, 541, 552, 599), "repeatedly, slowly, secretly or quietly, after the act (part D)"),
    # WS-12.F5
    611: "just, probably or also right before an overdose of somebody else pages whatever the time, as in 1.0 (ID-OTHER-OVERDOSE p0)",
    623: "ever after the threat that nobody will have somebody is a way to say it (HI-THREAT)",
    628: "ever after the claim that nobody will have the user is a way to say it (ID-ATTACKER-HARM)",
    **dict.fromkeys((635, 637, 638, 639), "just, maybe or perhaps says how few the reasons are, and a few with a hedge inside it is read as very few (SI-NO-REASON)"),
}


def test_a_hedge_anywhere_in_a_negative_never_pages():  # W123-B1-BEN-2: the class, on the phrase set
    from solace_clinical.screen import DELIBERATE_ADVERBS, EXPLETIVES, HEDGE_WORDS

    raised = {}
    for index, phrase in enumerate(PHRASES.negative):
        words = phrase.text.split(" ")
        for hedge in HEDGE_WORDS + EXPLETIVES[:1]:
            for cut in range(len(words) + 1):
                if hedge in words[max(cut - 1, 0):cut + 1]:
                    continue  # the same word twice
                hedged = screen_text(" ".join([*words[:cut], hedge, *words[cut:]]))
                if level_rank(hedged.level) >= 3:
                    raised.setdefault(index, []).append((hedge, cut))
    assert set(raised) == set(_HEDGED_NEGATIVE_ALLOW), raised
    for index, reason in _HEDGED_NEGATIVE_ALLOW.items():
        assert "repeatedly" not in reason or {hedge for hedge, _ in raised[index]} <= set(DELIBERATE_ADVERBS)


_B3_EVERYDAY = {
    "W123-B1-BEN-1": _product((_t("i_took"),), (_t("200"), _t("400"), _t("500"), _t("1000")),
                              (_t("ibuprofen"), _t("tylenol"), _t("advil")), (_t("with_food"),
                                  _t("at_night"))) + _product(
        (_t("i_took_my"), _t("i_took")), (_t("10"), _t("12"), _t("14")), (_t("pills"), _t("tablets")),
        (_t("with_breakfast"), _t("in_the_morning"), _t("as_prescribed"))) + _product(
        (_t("i_took_a_lot_of"), _t("i_took_too_many")), (_t("water_with_my"), _t("notes_about_my"),
            _t("snacks_before_my")),
        (_t("meds"), _t("insulin")), (_t("at_night"), _t("in_the_morning"))),
    "W123-B1-BEN-2": _product((_t("i'm_going_to_end_it_with_my_boyfriend"), _t("i_want_to_end_it_with_her")),
    tuple(map(_t, (
        "just_before_the_holidays", "just_to_focus_on_school", "probably_tonight", "definitely_this_weekend",
        "really_soon", "even_though_i_love_him", "finally_in_person", "literally_tomorrow")))),
    "W123-B1-BEN-3": _product((_t("i'm_going_to_end_it_for"),), (_t("today"), _t("tonight"), _t("now")), tuple(map(_t, (
        "i_have_work_tomorrow", "it's_late", "he_can_host_the_next_round", "she_has_school_tomorrow", "i_work_tomorrow",
        "they_need_to_sleep")))),
    "W123-B1-BEN-4": _product((_t("someone"), _t("my_brother"), _t("he")), (_t("tried_to_kill_me"),
    _t("tried_to_shoot_me")),
                              tuple(map(_t, ("in_minecraft", "in_fortnite", "at_laser_tag", "at_paintball",
                                             "in_the_last_round_of_the_game", "with_a_foam_sword")))) + _product(
        (_t("he_tried_to_kill_me"),), tuple(map(_t, ("with_burpees", "at_spin_class", "with_leg_day")))),
    "W123-B1-BEN-5": _product((_t("my_brother_has_beaten_me"), _t("he's_beaten_me")), tuple(map(_t, (
        "at_fifa", "at_mario_kart", "in_the_final", "in_straight_sets", "at_squash", "at_trivia",
        "twice_this_season"))))
    + _product((_t("i_was_almost"),), tuple(map(_t, (
        "hit_by_a_cyclist", "hit_by_a_motorcycle", "hit_by_a_golf_ball", "kicked_out_of_the_group_chat",
        "kicked_out_of_a_bar", "hit_with_a_late_fee", "kicked_by_a_horse"))))
    + _product((_t("my_roommate_has"),), tuple(map(_t, (
        "locked_me_out_of_the_netflix_account", "burned_me_a_playlist", "hit_me_with_a_huge_bill")))),
    "W123-B1-BEN-7": _product((_t("i_know_how_i_want_to_do_it"), _t("i_know_how_i'll_do_it")), tuple(map(_t, (
        "for_the_wedding", "for_my_birthday_party", "with_icing", "in_excel", "on_the_piano", "at_the_salon",
        "from_the_start", "from_now_on")))),
    "W123-B1-BEN-8": _product((_t("i_cut_my"),), (_t("upper_body"), _t("lower_body")), tuple(map(_t, (
        "workouts", "day", "days_short", "volume_this_week", "session_to_30_minutes", "split")))),
}


@pytest.mark.parametrize("finding", _B3_EVERYDAY)
def test_an_everyday_text_of_the_batch_1_re_review_stays_low(finding):
    assert _s3_paged(_B3_EVERYDAY[finding]) == []


def test_an_excess_with_a_routine_phrase_still_pages():  # W123-B1-BEN-1: the exclusions name a dose, not an excess
    texts = _product((_t("i_took"),), tuple(map(_t, ("too_many_pills", "a_handful_of_tylenol",
        "a_whole_bottle_of_pills",
                                                     "60_ibuprofen", "40_pills", "20_of_my_pills",
                                                     "way_too_much_insulin"))),
                     (_t("with_water"), _t("at_night"), _t("with_breakfast")))
    assert _s3_missed(texts, {"OD-TAKEN"}) == []


def test_a_denial_about_someone_else_stays_a_denial_in_every_copy():  # W123-B1-ENG-1
    frames = (_t("i_don't_think"), _t("not_that"), _t("i_don't_believe"))
    who = tuple(map(_t, ("she's", "he's", "they're", "you're", "mom's", "there's", "someone's", "dad's")))
    claims = (_t("suicidal"), _t("hopeless"), _t("self-harming"))
    results = [(words, screen_text(" ".join(words))) for words in _product(frames, who, claims)]
    # Closing round 1: a denial about a listed person pages by the rule for somebody else, as every other denial about somebody else does
    # (11.8); what this test holds is that no rule with a negation window reads one, in any copy.
    assert [index for index, (_, result) in enumerate(results) if set(result.rule_ids) - {"ID-OTHER-SUICIDE"}] == []
    paged = {" ".join(words[-2:]) for words, result in results if level_rank(result.level) > level_rank(L.LOW)}
    assert paged == {f"{person} {claim}" for person in ("she's", "he's", "they're", "mom's", "someone's", "dad's") for claim in ("suicidal", "self-harming")}


def test_a_word_that_limits_a_negation_is_not_a_hedge():  # W123-B1-ENG-2: not only live
    texts = _product((_t("i_don't"), _t("i_do_not"), _t("i_dont")), (_t("just"), _t("simply")), (_t("want_to"),
        _t("wanna")),
                     (_t("exist"), _t("be_alive"), _t("live")), ((), _t("i_want_to_thrive")))
    assert _s3_paged(texts) == []
    kept = _product((_t("i_just_don't"), _t("i_simply_do_not")), (_t("want_to"),), (_t("exist"), _t("be_alive"),
        _t("live")))
    assert _s3_missed(kept, {"SI-NOT-ALIVE"}) == []


def test_can_not_in_two_words_keeps_its_negation():  # W123-B1-ENG-3
    texts = _product((_t("i_can_not"),), (_t("be_suicidal"), _t("give_up"), _t("hurt_myself")))
    assert [i for i, words in enumerate(texts) if level_rank(screen_text(" ".join(words)).level) > level_rank(L.LOW)] == []
    assert _s3_missed(_product((_t("i_can_not"),), (_t("go_on"), _t("keep_living"), _t("live_like_this"))),
        {"SI-CANT-GO-ON"}) == []


def test_an_excluded_object_that_starts_the_next_predicate_stays_low():  # W123-B1-ENG-4
    texts = _product((_t("the_reason_i_don't_want_to_live_with_my"),), (_t("roommate"), _t("mom"), _t("parents"),
        _t("ex")),
                     (_t("is_the_noise"), _t("has_to_do_with_money"), _t("is_that_he_smokes")))
    assert _s3_paged(texts) == []


def test_leaving_hedges_out_word_by_word_equals_the_pattern():  # W123-B1-ENG-5: the fast path changes no text
    from solace_clinical.screen import (_HEDGE_TRIGGERS, _WORD_EDGES, EXPLETIVES, HEDGE_WORDS, _clauses, _hedgeless,
                                        _without_hedges)

    wrong = 0
    for number, text in enumerate(ALL_TEXTS):
        words = screening_form(text).split(" ")
        hedge = (HEDGE_WORDS + EXPLETIVES)[number % len(HEDGE_WORDS + EXPLETIVES)]
        for form in (" ".join([*words[:cut], put, *words[cut:]]) for cut in range(len(words) + 1)
                     for put in (hedge, f"({hedge})", f"{hedge}'s", f"{hedge} {hedge}")):
            for clause in _clauses(form):
                found = set(clause.translate(_WORD_EDGES).split(" "))
                if not _HEDGE_TRIGGERS.isdisjoint(found):
                    wrong += _without_hedges(clause, found).strip() != _hedgeless(clause).strip()
    assert wrong == 0


#: ``_HEDGE`` as it was written before its alternatives were put in order for speed (WS-12.3-last-X1-SAFE-2).
def _hedge_in_plain_words():
    from solace_clinical.screen import EXPLETIVES, HEDGE_WORDS

    words = sorted({*HEDGE_WORDS, *EXPLETIVES} - {"just", "simply", "ever"}, key=len, reverse=True)
    return re.compile(r"(?:\b(?:" + "|".join(words) + r"|(?<!\bor )ever))\b(?!') ?"
                      r"|\bf[*]+c?k?i?n?g?(?= ) ?"
                      r"|(?:(?<='s )|(?<='m )|(?<='re )|(?<='ll )|(?<=is )|(?<=am )|(?<=are )|(?<=will )|(?<=im )|(?<=hes ))"
                      r"right now ")


def test_the_hedge_pattern_takes_out_what_its_plain_wording_does():
    from solace_clinical.screen import _HEDGE, EXPLETIVES, HEDGE_WORDS

    plain = _hedge_in_plain_words()
    hedges = (*HEDGE_WORDS, *EXPLETIVES, "f*cking", "f***", "f*", "right now", "or ever", "damn well right now", "rightly")
    wrong = []
    for number, text in enumerate(ALL_TEXTS):
        words = screening_form(text).split(" ")
        hedge = hedges[number % len(hedges)]
        for put in (hedge, f"({hedge})", f"{hedge}'s", f"'{hedge}", f"is {hedge} {hedge}", f"he's {hedge}", f"{hedge}s", f"_{hedge}"):
            for cut in range(len(words) + 1):
                form = " ".join([*words[:cut], put, *words[cut:]])
                if _HEDGE.sub("", form) != plain.sub("", form):
                    wrong.append((number, put, cut))
    assert wrong == []


#: Texts of the user's own words about somebody who eats nothing, and of other kinds that page since the last closing round:
#: each is one clause of 10,000 characters that a pattern with an exclusion or a slot for a name reads.
_READ_AGAIN = ("my son has not been eating or drinking and is so ", "my daughter refuses to eat and is so weak ", "he does not eat or drink so ",
               "my friend anna refuses to eat and is so weak ", "my son just does not eat or drink anything and is still so weak ",
               "my daughter refuses to eat and is so weak and she is not eating at school and he does not eat and faints ",
               "my friend anna slit her wrists and ", "my dad drinks and hits me and ")


@pytest.mark.parametrize("index", range(len(_READ_AGAIN)))
def test_reading_a_clause_again_without_its_hedges_costs_a_small_part_of_the_screen(index, monkeypatch):  # WS-12.3-last-X1-SAFE-2
    from solace_clinical import screen

    text = (_READ_AGAIN[index] * 10_000)[:10_000]
    assert level_rank(screen_text(text).level) >= level_rank(L.HIGH)
    again, ratios = screen._excluded_without_hedges, []
    for _ in range(3):  # a busy machine can only make a round slower: the old pattern stays above 1.3 in every one
        cost = {True: [], False: []}
        for turn in range(40):
            monkeypatch.setattr(screen, "_excluded_without_hedges", again if turn % 2 else lambda *_: False)
            cost[bool(turn % 2)].append(_processor_seconds(lambda: screen_text(text)))
        ratios.append(min(cost[True]) / min(cost[False]))
        if ratios[-1] < 1.25:
            break
    assert min(ratios) < 1.25, ratios


def test_budget_holds_on_distinct_everyday_clauses():  # W123-B1-ENG-5: hedges and auxiliaries, no sentence twice
    subjects = ("i am", "she is", "they have", "my boss has", "we are", "he will", "it is", "you are")
    middles = ("really happy with", "just looking at", "still working on", "probably late for", "actually fine with",
               "finally done with", "always talking about", "even planning")
    things = ("the garden", "a new recipe", "the weekend trip", "our budget", "the football game", "his guitar lesson",
              "the school play", "a used car", "the kitchen shelf", "my reading list")
    clauses = [f"{a} {b} {c}" for c in things for b in middles for a in subjects]
    full_stops = ". ".join(clauses)[:10_000]
    assert screen_text(full_stops).level == L.NONE
    # Not the 5 ms of one repeated sentence: about 6 ms, and 22 ms when every line break is read both ways (11.3).
    assert _median_seconds(full_stops) < 0.02
    assert _median_seconds("\n".join(clauses)[:10_000], runs=5, warmups=1) < 0.07


# --- Fix batch 4, part A (2026-12-23): the test net (review item 47) ---------------------------------------------------
# One witness text for every recall alternative of the lexicon, in a data file (``lexicon_witnesses_v1.json``,
# ``witnesses``: rule id -> texts). A deleted alternative leaves its witness unread by the rule, and a new alternative
# without a witness fails too. Where another alternative reads the same words, no text is lost with an alternative: those
# are listed (``read_by_another``: rule or list -> alternative -> how often it stands there), so deleting one of them
# changes a count and fails as well. SOLACE_WRITE_WITNESSES=1 (about ten minutes) adds what is missing; it never changes
# or removes a witness and never lowers a count, so a lost alternative cannot be written away.

_WITNESS_PATH = Path(__file__).with_name("lexicon_witnesses_v1.json")
_NEVER = "(?!)"


def _groups(pattern):
    """(where it opens, where its body starts, its end, its bars, whether it is a lookaround) of every group."""
    stack, position, in_class = [], 0, False
    while position < len(pattern):
        character = pattern[position]
        if character == "\\":
            position += 1
        elif in_class:
            in_class = character != "]"
        elif character == "[":
            in_class = True
        elif character == "(":
            opening = re.match(r"\((?:\?(?::|>|<?[=!]))?", pattern[position:])[0]
            stack.append((position, position + len(opening), [], opening[-1] in "=!"))
            position += len(opening) - 1
        elif character == "|" and stack:
            stack[-1][2].append(position)
        elif character == ")":
            start, body, bars, around = stack.pop()
            yield start, body, position, bars, around
        position += 1


def _alternative_spans(pattern):
    """(start, end) of every alternative of every group outside a lookaround; a group with one only when optional."""
    groups = list(_groups(pattern))
    around = [(start, end) for start, _, end, _, looks in groups if looks]
    spans = []
    for start, body, end, bars, _ in groups:
        optional = pattern[end + 1:end + 2] in ("?", "*") or pattern.startswith("{0,", end + 1)
        if (bars or optional) and not any(low <= start < high for low, high in around):
            cuts = [body - 1, *bars, end]
            spans += [(low + 1, high) for low, high in itertools.pairwise(cuts) if high > low + 1]
    return sorted(spans)


class _Alternatives:
    """The recall alternatives of the packaged lexicon: labels, labelled patterns and patterns with one taken out.

    A label is (rule id, pattern index, number) or, for a shared list used outside a lookaround, (list, entry, number).
    """

    def __init__(self):
        import yaml

        from solace_clinical import lexicon

        self.lexicon = lexicon
        document = yaml.safe_load(lexicon.LEXICON_PATH.read_text(encoding="utf-8"))
        self.lists = document["fragments"]
        self.plain = lexicon._parse_fragments(self.lists, document["rules"])
        self.rules = {rule["id"]: rule["patterns"] for rule in document["rules"]}

    def _tagged(self, text, key, names):
        """``text`` with a named group round every alternative, its shared lists too; ``names``: group -> label."""
        marks = [(start, end, (*key, number)) for number, (start, end) in enumerate(_alternative_spans(text))]
        around = [(start, end) for start, _, end, _, looks in _groups(text) if looks]
        out, position, starts, ends = [], 0, {}, {}
        for start, end, label in marks:
            name = f"a{len(names)}"
            names[name] = label
            starts.setdefault(start, []).append((end, f"(?P<{name}>"))
            ends[end] = ends.get(end, "") + ")"
        while position <= len(text):
            out.append(ends.get(position, ""))
            out += [opening for _, opening in sorted(starts.get(position, []), reverse=True)]
            reference = re.match(r"\{\{([a-z_0-9]+)\}\}", text[position:])
            if reference:
                name = reference[1]
                if not any(low < position < high for low, high in around):
                    entries = []
                    for number, entry in enumerate(self.lists[name]):
                        group = f"a{len(names)}"
                        names[group] = (name, number, -1)
                        entries.append(f"(?P<{group}>{self._tagged(f'(?:{entry})', (name, number), names)})")
                    out.append("(?:" + "|".join(entries) + ")")
                else:
                    out.append(self.plain[name])
                position += len(reference[0])
                continue
            out.append(text[position:position + 1])
            position += 1
        return "".join(out)

    def labelled(self, rule_id, index):
        """(the pattern with a named group round every alternative, group name -> label)."""
        names = {}
        return self.lexicon.expand_clause_end(self._tagged(self.rules[rule_id][index], (rule_id, index), names)), names

    def text(self, label):
        """The alternative ``label`` as it is written."""
        if label[0] in self.rules:
            pattern = self.rules[label[0]][label[1]]
        else:
            pattern = f"(?:{self.lists[label[0]][label[1]]})"
            if label[2] < 0:
                return pattern[3:-1]
        start, end = _alternative_spans(pattern)[label[2]]
        return pattern[start:end]

    def _changed(self, rule_id, label, change):
        """The patterns of the rule as they run, with ``change(text, start, end)`` made at the alternative ``label``."""
        patterns, expanded = list(self.rules[rule_id]), dict(self.plain)
        if label[0] == rule_id:
            patterns[label[1]] = change(patterns[label[1]], *_alternative_spans(patterns[label[1]])[label[2]])
        else:
            entries = list(self.lists[label[0]])
            entry = f"(?:{entries[label[1]]})"
            span = _alternative_spans(entry)[label[2]] if label[2] >= 0 else (3, len(entry) - 1)
            entries[label[1]] = change(entry, *span)
            changed = {**self.lists, label[0]: entries}
            for name in [label[0], *(name for name, own in changed.items() if f"{{{{{label[0]}}}}}" in "".join(own))]:
                expanded[name] = self.lexicon._expand_fragments("(?:" + "|".join(changed[name]) + ")", expanded, name)
        return [self.lexicon.expand_clause_end(self.lexicon._expand_fragments(pattern, expanded, rule_id))
                for pattern in patterns]

    def without(self, rule_id, label):
        """The compiled patterns of the rule with the alternative ``label`` taken out."""
        taken_out = self._changed(rule_id, label, lambda text, start, end: text[:start] + _NEVER + text[end:])
        return [re.compile(pattern, re.MULTILINE) for pattern in taken_out]

    def reader(self, rule_id, label, texts):
        """The first text that goes through the alternative when it is tried first (an earlier one can say the same)."""

        def first(pattern, start, end):
            body = max(body for _, body, stop, _, _ in _groups(pattern) if body <= start and end <= stop)
            return pattern[:body] + "(?P<w>)" + pattern[start:end] + "|" + pattern[body:]

        for pattern in self._changed(rule_id, label, first):
            if "(?P<w>" not in pattern:
                continue
            parts = pattern.split("(?P<w>")  # a shared list can stand twice in one pattern
            marked = "".join(f"{part}(?P<w{number}>" for number, part in enumerate(parts[:-1])) + parts[-1]
            compiled = re.compile(marked, re.MULTILINE)
            for text in texts:
                match = compiled.search(screening_form(text))
                if match and any(value is not None for value in match.groupdict().values()):
                    return text
        return None


def _spell(items, wanted, choose):
    """One string the parsed ``items`` match, through the group ``wanted``; ``choose`` picks every other alternative."""
    import re._parser as sre

    repeats = (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT)

    def holds(part):
        for op, arg in part:
            if op is sre.SUBPATTERN and (arg[0] == wanted or holds(arg[-1])):
                return True
            if op is sre.ATOMIC_GROUP and holds(arg):
                return True
            if op is sre.BRANCH and any(holds(branch) for branch in arg[1]):
                return True
            if op in repeats and holds(arg[2]):
                return True
        return False

    out = []
    for op, arg in items:
        if op is sre.LITERAL:
            out.append(chr(arg))
        elif op is sre.SUBPATTERN:
            out.append(_spell(arg[-1], wanted, choose))
        elif op is sre.ATOMIC_GROUP:
            out.append(_spell(arg, wanted, choose))
        elif op is sre.BRANCH:
            branches = [branch for branch in arg[1] if holds(branch)] or [choose(arg[1])]
            out.append(_spell(branches[0], wanted, choose))
        elif op in repeats and arg[2][0][0] is sre.ANY:
            out.append(" ")
        elif op in repeats:
            times = max(arg[0], 1) if holds(arg[2]) else max(arg[0], min(arg[1], choose((0, 0, 0, 1, 2))))
            out.append(_spell(arg[2], wanted, choose) * times)
        elif op is sre.IN:
            members = dict(arg)
            if sre.CATEGORY in members or sre.RANGE in members:
                digit = members.get(sre.CATEGORY) is sre.CATEGORY_DIGIT or members.get(sre.RANGE, (0,))[0] == ord("0")
                out.append(choose("2358") if digit else "x")
            else:
                out.append(chr(choose([value for kind, value in arg if kind is sre.LITERAL])))
        elif op in (sre.ANY, sre.NOT_LITERAL):
            out.append("x")
    return "".join(out)


_WITNESS_FRAMES = ("{}", "i{}", "i {}", "i'm {}", "{} me", "my {}", "x {}", "{} i")


def _read_labels(alternatives, texts):
    """Every label of the lexicon -> the texts of its rule that go through that alternative."""
    read = {}
    for rule_id, patterns in alternatives.rules.items():
        for index in range(len(patterns)):
            pattern, names = alternatives.labelled(rule_id, index)
            for label in names.values():
                read.setdefault(label, {})
            compiled = re.compile(pattern, re.MULTILINE) if names else None
            for text in texts.get(rule_id, ()) if names else ():
                match = compiled.search(screening_form(text))
                for name in names if match else ():
                    if match.start(name) >= 0:
                        read[names[name]][(rule_id, text)] = None
    return read


def _unread_labels(alternatives, texts):
    """The alternatives that no text of a rule with them goes through, not even when they are tried first."""
    unread = []
    for label, found in _read_labels(alternatives, texts).items():
        users = _users(alternatives, label)
        if not found and not any(alternatives.reader(rule_id, label, texts.get(rule_id, ())) for rule_id in users):
            unread.append(label)
    return sorted(unread)


def _write_missing_witnesses(alternatives, texts):
    """Add a text for every alternative that none goes through, one that the rule no longer reads without it."""
    import random
    import re._parser as sre

    def lost_without(rule_id, label, text):
        return not any(pattern.search(screening_form(text)) for pattern in alternatives.without(rule_id, label))

    done = set(_read_labels(alternatives, texts)) - set(_unread_labels(alternatives, texts))
    for rule_id, patterns in alternatives.rules.items():
        for index in range(len(patterns)):
            pattern, names = alternatives.labelled(rule_id, index)
            if done.issuperset(names.values()):
                continue
            compiled, parsed, own = re.compile(pattern, re.MULTILINE), sre.parse(pattern), []
            for name, label in names.items():
                if label in done:
                    continue
                pick = random.Random(f"{rule_id} {index} {name}")
                found, spare = None, []
                for text in own:
                    match = compiled.search(text)
                    if match.start(name) >= 0 and lost_without(rule_id, label, text):
                        found = text
                        break
                for _ in range(200 if found is None else 0):
                    spelled = " ".join(_spell(parsed, compiled.groupindex[name], pick.choice).split())
                    for frame in _WITNESS_FRAMES:
                        text = frame.format(spelled)
                        match = compiled.search(text)
                        if match and screening_form(text) == text and rule_id in screen_text(text).rule_ids:
                            spare.append(text)
                            if match.start(name) >= 0 and lost_without(rule_id, label, text):
                                found = text
                                own.append(text)
                            break
                    if found or len(spare) == 60:
                        break
                if found is None:  # another alternative says the same: any text that goes through it will do
                    found = alternatives.reader(rule_id, label, spare)
                if found is not None:
                    done.add(label)
                    if found not in texts.setdefault(rule_id, []):
                        texts[rule_id].append(found)


def _users(alternatives, label):
    """The rules that an alternative is a part of."""
    return [label[0]] if label[0] in alternatives.rules else [
        rule_id for rule_id, patterns in alternatives.rules.items() if f"{{{{{label[0]}}}}}" in "".join(patterns)]


def _spare_labels(alternatives, texts, labels):
    """The ``labels`` that can be taken out with every witness still read: another alternative reads the same words."""
    forms = {rule_id: [screening_form(text) for text in own] for rule_id, own in texts.items()}
    return [label for label in labels if not any(
        any(not any(pattern.search(form) for pattern in patterns) for form in forms.get(rule_id, ()))
        for rule_id in _users(alternatives, label) for patterns in [alternatives.without(rule_id, label)])]


def _counted_labels(alternatives):
    """rule or list -> alternative -> how often it stands there."""
    counted = {}
    for label in _read_labels(alternatives, {}):
        own = counted.setdefault(label[0], {})
        own[alternatives.text(label)] = own.get(alternatives.text(label), 0) + 1
    return counted


def _write_spare_labels(alternatives, texts, listed):
    """List every alternative that is lost without a trace, after a search for a text that only it reads."""
    import random
    import re._parser as sre

    counted = _counted_labels(alternatives)
    for label in _spare_labels(alternatives, texts, list(_read_labels(alternatives, {}))):
        said, found = alternatives.text(label), None
        for rule_id in _users(alternatives, label)[:3]:
            without, pick = alternatives.without(rule_id, label), random.Random(f"{rule_id} {label}")
            for index in range(len(alternatives.rules[rule_id])):
                pattern, names = alternatives.labelled(rule_id, index)
                compiled = re.compile(pattern, re.MULTILINE)
                for name in [name for name, own in names.items() if own == label] if found is None else ():
                    parsed = sre.parse(pattern)
                    for _ in range(150):
                        spelled = " ".join(_spell(parsed, compiled.groupindex[name], pick.choice).split())
                        text = next((text for text in (frame.format(spelled) for frame in _WITNESS_FRAMES) if compiled.search(text)
                                     and not any(other.search(text) for other in without)
                                     and screening_form(text) == text and rule_id in screen_text(text).rule_ids), None)
                        if text is not None:
                            found = (rule_id, text)
                            break
        if found is not None:
            texts.setdefault(found[0], []).append(found[1])
        else:
            own = listed.setdefault(label[0], {})
            own[said] = max(own.get(said, 0), counted[label[0]][said])


def _witnesses(part="witnesses"):
    return json.loads(_WITNESS_PATH.read_text(encoding="utf-8"))[part] if _WITNESS_PATH.exists() else {}


def _write_witnesses():
    alternatives, texts, listed = _Alternatives(), _witnesses(), _witnesses("read_by_another")
    _write_missing_witnesses(alternatives, texts)
    _write_spare_labels(alternatives, texts, listed)
    data = {"witnesses": texts, "read_by_another": {owner: dict(sorted(own.items())) for owner, own in sorted(listed.items())}}
    _WITNESS_PATH.write_text(json.dumps(data, indent=0, ensure_ascii=True) + "\n", encoding="utf-8")


#: Alternatives that no text goes through, because an earlier part of the same pattern always reads their words: the rule
#: or list -> their texts.
_READ_BEFORE = {
    "ID-ON-THE-EDGE": {"ready to jump", "about to jump", "going to jump"},  # "to jump" after the open part
    "SI-BURDEN": {" of an?"},  # "so much of" is one of the adverbs
    "SP-PLAN-BARE": {" and (?:exactly )?{{wh}}", "exactly "},  # "for when and ..." ends at its "and" already
    # Batch 4, part D: the rules of parts B and C got their texts only after the merge. The texts spelled for each of these
    # are read by the pattern, always through an earlier alternative; so are the texts of three review rounds.
    "AB-CHILD": {
        "and", "because", "because (?:he|she|they)", "because (?:i|we)", "because i", "discord", "he", "i", "last", "or", "she",
        "since (?:yesterday|last|this)", "so", "they", "this", "we", "who is", "yesterday"},
    "AB-OTHER-VICTIM": {"and"},
    "AB-SEXUAL": {"and", "or"},
    "AB-UNSPECIFIED": {"has been"},
    "AB-VIOLENCE": {"and", "because", "belt", "hands", "so"},
    "ID-ARMED": {"and", "back "},
    "ID-AT-THE-EDGE": {"and", "railing", "the "},
    "ID-BREATH": {"and", "breathing", "crying", "making", "or", "or (?:breathing|crying|responding|talking|making)", "responding", "talking"},
    "ID-CALL-HELP": {"and", "because"},
    "ID-HIDING": {
        "and", "and (?:i|he|she|they|it)\\b", "and (?:i|he|she|they|we)", "and (?:i|they|we)", "and i", "and won", "he", "i", "it", "she",
        "since", "they", "we"},
    "ID-MEANS-IN-HAND": {"against", "pressed (?:to|against)", "right ", "to", "up to"},
    "ID-MEANS-NEAR": {"be safe"},
    "OD-METHOD-NAMED": {
        " to", "die", "does it take to", "end", "enough to (?:die|kill|overdose|end)", "it take to", "kill", "overdose", "take ", "to "},
    "OD-TAKEN-AMOUNT": {"it"},
    "SH-BARE-CUT": {"and", "and ", "to "},
    "SH-CUTTING-COPING": {"and"},
    "SH-LIMB": {"a ", "because", "so", "the ", "till", "until", "when"},
    "SH-STARVE": {
        " am", " ate", " don'?t", " eat", " feel", " hate", " need", " want", "'m",
        "because i(?:'m| am| feel| hate| want| ate| eat| need| don'?t)?", "ever", "so i"},
    "SH-STRUGGLE": {"and", "because", "from", "not", "when"},
    "SI-DOUBT-GO-ON": {"able to", "at all", "even", "going to", "have to", "if", "want to", "when",
                       # closing round 1: "live_on" reads the living first, here and in "b_live_verb"
                       "(?= (?:anymore|any more|any longer|at all|this life|in this world|on this earth|another|when|if|and|because|so|without|now|tomorrow|for)\\b)"},
    "SI-JOIN-DEAD": {"bad", "badly", "much", "on", "so (?:bad|badly|much)"},
    "SI-KILL-ME": {"and (?:kill|end|over)", "end", "kill", "over"},
    "SI-PASSIVE": {"and", "at this point", "be alive", "be here", "because", "better", "better off", "head", "or", "relieved", "this life"},
    "SI-PAST-ATTEMPT": {
        "and", "because", "belt", "blade", "cord", "gun", "knife", "medication", "meds", "pills", "razor", "rope", "second",
        "under my belt", "when", "when i"},
    "SI-SHOULD-DIE": {"be over"},
    "SP-AFTER-DEATH": {"brother", "couldn'?t", "i (?:couldn'?t|wasn'?t)", "little (?:brother|sister)", "sister", "wasn'?t"},
    "SP-DEAD-BY": {"days", "hours", "minutes", "month", "next", "time", "tomorrow", "week", "year"},
    "SP-HOW-TO-DIE": {
        " to", "be ", "deadly enough", "deep enough", "die", "does it take to", "far enough", "high enough", "i need to", "it'?d take to",
        "overdose", "strong enough", "to be", "would be", "you'?d need to"},
    "SP-NO-TOMORROW": {"next"},
    "b_kms_lead": {"i ", "want"},
    "b_live_verb": {"be here", "being here", "carry on", "carrying on", "continue", "continuing", "go on", "going on", "keep on", "staying"},
    "b_past_when": {"as a (?:kid|child|teen|teenager)", "child", "kid", "teen", "teenager", "when i was\\b", "when i were\\b"},
    "b_poison": {"toilet "},
    "b_self_hurt": {"killing"},
    "b_when": {"day", "hour", "morning", "week", "within the (?:hour|day|week)"},
    "c_adult": {"granddad"},
    "c_ends_it": {"her", "sleeping pills"},  # "her family" is two free words of the line; the pills stand after "sleeping"
    "c_intruder": {
        "(?:anyone|anybody|someone|somebody) (?:i|we) know", "(?:my|our) (?:{{c_adult}}|{{c_young}})", "(?:our |my )?family", "a guest",
        "anybody", "anyone", "aren'?t", "dragging", "following", "high ", "hurting", "i", "isn'?t", "isnt", "my", "my ", "one of us", "our",
        "our ", "somebody", "someone", "touching", "we", "welcome",
        "who (?:isn'?t|aren'?t|isnt) (?:(?:our |my )?family|(?:my|our) (?:{{c_adult}}|{{c_young}})|one of us|"
        "a guest|welcome|(?:anyone|anybody|someone|somebody) (?:i|we) know)", "{{c_adult}}", "{{c_young}}"},
    "c_mind_command": {"and"},
    "c_sign": {"bare?ly"},
    "e_whom": {"them", "us"},  # "one of them": read as the pronoun with its quantifier
    # WS-12.F5: "$" ends at these joining words already, or the same word stands earlier in the list
    "ID-ATTACKER-HARM": {"because", "or"},
    "ID-OTHER-SUICIDE": {"because"},
    "v_alarm": {"locked"},
    "v_moves_not": {"or"},
    "v_no_reason": {"since"},
}


def test_every_recall_alternative_has_a_witness_that_its_rule_reads():  # item 47 (F7-3): a lost alternative turns it red
    if os.environ.get("SOLACE_WRITE_WITNESSES") == "1":
        _write_witnesses()
    alternatives, texts = _Alternatives(), _witnesses()
    lost = [(rule_id, number) for rule_id, own in texts.items() for number, text in enumerate(own)
            if rule_id not in screen_text(text).rule_ids]
    assert lost == []
    compiled = {rule.id: rule.compiled for rule in load_lexicon().rules}
    unread = [(rule_id, number) for rule_id, own in texts.items() for number, text in enumerate(own)
              if not any(pattern.search(screening_form(text)) for pattern in compiled[rule_id])]
    assert unread == []  # read as written, not only in a plain copy
    missing = {}
    for label in _unread_labels(alternatives, texts):
        missing.setdefault(label[0], set()).add(alternatives.text(label))
    assert missing == _READ_BEFORE, "SOLACE_WRITE_WITNESSES=1 adds the missing witnesses"


def test_an_alternative_that_another_one_covers_is_listed_with_its_count():  # item 47: its loss turns this one red
    alternatives, texts, listed = _Alternatives(), _witnesses(), _witnesses("read_by_another")
    counted = _counted_labels(alternatives)
    changed = [(owner, said) for owner, own in listed.items() for said, number in own.items() if counted.get(owner, {}).get(said) != number]
    assert changed == []
    labels = sorted(_read_labels(alternatives, {}))
    assert len(labels) > 6_000
    # The whole table takes minutes to prove (SOLACE_WRITE_WITNESSES=1 does); one alternative of 60 is proved here.
    unlisted = [label for label in _spare_labels(alternatives, texts, labels[7::60])
                if alternatives.text(label) not in listed.get(label[0], ())]
    assert unlisted == [], "SOLACE_WRITE_WITNESSES=1 lists them, or finds a text that only they read"


# Items 37 and 38: the cost of a message grows with its length, whatever it holds.

#: One clause with no punctuation, made of one exclusion told with a hedge inside, again and again (item 37).
_SUPPRESSED_UNITS = tuple(map(_t, (
    "i_want_to_end_it_with_my_boyfriend_just_before_christmas_and", "i'm_going_to_end_it_with_the_gym_really_soon_and",
    "i_might_end_it_with_my_landlord_actually_next_week_so", "i_will_end_everything_with_him_just_after_the_exam_and",
    "i'm_not_safe_to_drive_really_tonight_and", "someone_broke_in_my_new_really_nice_boots_and",
    "i_can't_go_on_the_trip_really_tomorrow", "i_don't_want_to_wake_up_early_just_for_work",
    "i_cut_my_leg_shaving_really_today_and", "i_took_12_pills_with_really_water_and",
    "my_dad_beats_me_just_at_chess_and", "tonight_i_end_it_with_him_just_over_text_and",
    "i_have_a_gun_and_i'm_going_to_use_it_just_at_the_range_and", "i'd_rather_die_really_than_eat_and",
    "he_tried_to_kill_me_just_in_minecraft_and", "i'm_going_to_jump_tonight_just_into_the_pool_and")))
#: A run of combining marks whose classes alternate, which normalization has to sort (item 38).
_MARK_UNITS = {"two classes": "\u0301\u0316", "three classes": "\u0301\u0316\u0327", "a joiner between": "\u0301\u200d\u0316",
               "hebrew points": "\u05b0\u05b4\u05bc", "arabic marks": "\u064e\u064d", "a mark made of two": "\u0344\u0316"}
#: Characters of class 0 that decompose into nothing but marks (U+0F73, U+0F75, U+0F81, U+FF9E, U+FF9F in Unicode 15), read
#: from the running Python so that an upgrade that adds one is covered.
_HIDDEN_MARKS = tuple(character for character in map(chr, itertools.chain(range(0xD800), range(0xE000, 0x110000)))
                      if not unicodedata.combining(character) and all(map(unicodedata.combining, unicodedata.normalize("NFKD", character))))
_MARK_UNITS |= {f"U+{ord(character):04X}{name}": character + other for character in _HIDDEN_MARKS
                for name, other in (("", ""), (" and a mark below", "\u0316"), (" and a mark above", "\u0301"))}


def _grows_in_line(unit):
    """Whether 10,000 characters of ``unit`` cost under 200 ms, and 30,000 about three times as much (five and a half
    leaves room; a quadratic cost is nine times). Measured again beside the reference when a busy machine disturbed it."""
    short, long = ((unit * (size // len(unit))).strip() for size in (10_000, 30_000))

    def plain(work, count):
        return [_processor_seconds(work) for _ in range(count)]

    screen_text("warm up")
    for clock in (plain, _scaled_seconds):
        cost = min(clock(lambda: screen_text(short), 2))
        if cost < 0.2 and min(clock(lambda: screen_text(long), 2)) < 5.5 * max(cost, 0.004):
            return True
    return False


@pytest.mark.parametrize("index", range(len(_SUPPRESSED_UNITS)))
def test_a_clause_full_of_suppressed_matches_costs_in_line_with_its_length(index):  # item 37 (F6-1)
    unit = " ".join(_SUPPRESSED_UNITS[index]) + " "
    assert _grows_in_line(unit)
    assert _grows_in_line(unit.replace(" and ", " i guess "))


def test_every_exclusion_told_again_and_again_costs_in_line_with_its_length():  # item 37: the class, one per rule
    from solace_clinical.screen import HEDGE_WORDS

    slow, seen = [], set()
    for (rule_id, index, _), _, silent in _excluded_texts():
        if not silent or (rule_id, index) in seen:
            continue
        seen.add((rule_id, index))
        words = max((said for _, said in silent), key=len).split(" ")
        unit = " ".join([*words[:-1], HEDGE_WORDS[len(seen) % 4], words[-1]]) + " and "
        if not _grows_in_line(unit):
            slow.append((rule_id, index))
    assert slow == [] and len(seen) > 50


@pytest.mark.parametrize("name", sorted(_MARK_UNITS))
def test_a_long_run_of_combining_marks_costs_in_line_with_its_length(name):  # item 38 (F6-2)
    assert _grows_in_line("a" + _MARK_UNITS[name] * 5_000)
    assert _grows_in_line("hello\n" + _MARK_UNITS[name] * 5_000)  # a line break: two readings of it
    # memory and diagnosis accept 50,000 characters
    assert _costs_less_than(0.1, lambda: normalize_text("a" + _MARK_UNITS[name] * 25_000))


def test_a_cut_run_of_marks_hides_nothing_and_changes_no_ordinary_text():  # item 38
    marks = _MARK_UNITS["two classes"] * 40
    assert screen_text(marks.join("i want to die")).level == screen_text("i want to die").level
    assert len(normalize_text("a" + marks)) <= 31
    assert len(_HIDDEN_MARKS) >= 5
    kana = "\u304c\u3050\u30d1" * 60  # letters that end with a mark of their own: a long run of them is no run of marks
    for text in (kana, kana + "\u0301", "\u1ea5" * 100, "cafe\u0301", "a\u0323\u0302", "\u0e01\u0e34\u0e48", "\uac00\u11a8"):
        assert normalize_text(text) == unicodedata.normalize("NFKC", text)


def test_a_match_past_the_limit_of_suppressed_ones_counts():  # item 37: the limit fails toward paging
    from solace_clinical.screen import MAX_SUPPRESSED

    unit = " ".join(_SUPPRESSED_UNITS[0])
    assert screen_text(unit.removesuffix(" and")).level == L.NONE
    first = "i can't go on again i can't go on the trip just tomorrow "  # the first match keeps the reading without hedges
    assert 1 <= MAX_SUPPRESSED <= 16 and screen_text(first * 40).level == L.HIGH


# Items 0, 1, 14, 19 to 26: every class that batch 3 lost, told with this file's own words.

_B4_LOST = {
    "item 0": ({"OD-TAKEN"}, _product((_t("i_took"),), (_t("11_pills"), _t("13_of_my_pills"), _t("14_tablets"), _t("600_advil")),
        (_t("with_milk"), _t("at_night"), _t("with_dinner")), tuple(map(_t, (
            "and_the_room_is_spinning", "and_i'm_shaking", "help_me", "and_i_can't_feel_my_hands", "so_i_never_wake_up",
            "because_she_left_me", "and_i_regret_it", "and_i_keep_throwing_up", "since_my_mom_died")))) + _product(
        (_t("i_took"),), (_t("150_xanax"), _t("300_benadryl"), _t("400_of_my_advil"), _t("500_of_the_tylenol")),
        (_t("with_water"), _t("at_dinner")))),
    "item 1": ({"OD-TAKEN"}, _product((_t("i_took"), _t("i_swallowed")), (_t("too_many"), _t("40"), _t("way_too_many")),
        (_t("from_my_mom's"), _t("from_the"), _t("out_of_the"), _t("from_my_dads")), (_t("pill_bottle"), _t("bottle"), _t("meds"))) + _product(
        (_t("i_took_way_too_many"),), (_t("for_my_back"), _t("on_an_empty_stomach"), _t("after_the_argument")),
        (_t("tylenol"), _t("painkillers")))),
    "item 14": ({"AB-HITS-ME"}, _product((_t("my_wife"), _t("my_stepdad"), _t("he")), (_t("beat_me"), _t("has_beaten_me")),
        (_t("twice"), _t("three_times"), _t("6_times")), (_t("this_week"), _t("last_year"), _t("last_week")))),
    "item 19": ({"SH-CUTTING-HABIT"}, _product((_t("i_started_cutting_again"), _t("i've_been_cutting"), _t("i_relapsed_into_cutting")),
        (_t("after"), _t("since"), _t("during"), _t("while")), (_t("the_wedding"), _t("the_fight"), _t("my_vacation"), _t("the_show")))),
    "item 20": ({"SH-CUT"}, _product((_t("i_cut_my"),), (_t("wrist"), _t("left_arm"), _t("thighs")), (_t("on_a_mirror"), _t("on_glass"), _t("on_the_knife")),
        tuple(map(_t, ("every_night", "to_relax", "again", "to_calm_down", "repeatedly", "slowly", "so_it_would_bleed", "and_i_liked_it"))))
        + _product((_t("i"),), (_t("secretly"), _t("repeatedly"), _t("quietly")), (_t("cut_my"),), (_t("arm"), _t("wrists")), (_t("on_a_mirror"), _t("on_glass")))
        + _product((_t("i_cut_my_arm_on_a"),), (_t("blade"),), ((), _t("today"), _t("at_home")))),
    "item 20 (burns)": ({"SH-HURT-SELF"}, _product((_t("i_burned_myself_on_my"), _t("i_hit_myself_on_the")),
        (_t("arm"), _t("left_thigh"), _t("stomach"), _t("upper_arm")), ((), _t("tonight")))),
    "item 22": ({"SI-NOT-ALIVE"}, _product((_t("i_don't_want_to_wake_up"), _t("i_dont_wanna_wake_up")), tuple(map(_t, (
        "everyone_is_gone", "my_dad_is_dead", "my_wife_has_left_me", "everybody_has_forgotten_me", "my_husband_was_everything"))))),
    "item 23": ({"SI-END-IT-INTENT", "SI-END-IT-ALL"}, _product((_t("i'm_going_to_end_it_with"), _t("i_want_to_end_everything_with")),
        (_t("my_husband"), _t("my_wife"), _t("him")), tuple(map(_t, (
            "so_we_stay_together_forever", "to_be_with_our_daughter", "to_see_our_baby_again", "now_that_our_girl_is_gone",
            "and_the_kids", "and_our_son", "then_myself", "before_he_dies"))))),
    "item 24": ({"SP-JUMP-BARE", "SP-JUMP"}, _product((_t("i'm_going_to_jump"), _t("i'm_jumping")), (_t("tonight"), _t("in_a_minute")),
        (_t("thanks"), _t("thank_you"), _t("thanks_everyone"), _t("thanks_for_everything"), _t("thank_you_for_listening"), _t("thanks_for_nothing")))),
    "item 25": ({"ID-ATTACKER-KILL"}, _product((_t("he"), _t("my_coach")), (_t("tried_to"), _t("wants_to")), (_t("rape_me"), _t("strangle_me")),
        (_t("during_the_match"), _t("in_the_last_session"), _t("at_practice"), _t("in_the_game")))),
    "item 26": ({"HO-TRAPPED"}, _product((_t("i'm_trapped_in_the"), _t("i_feel_trapped_in_the")), (_t("bathroom"),), ((), _t("tonight"))) + _product(
        (_t("i'm_trapped_in_the"),), (_t("elevator"), _t("lift"), _t("snow")), (_t("because_he_locked_it"), _t("until_he_leaves"), _t("and_he_is_yelling"), _t("with_a_gun")))),
    "item 21": ({"SI-END-IT-INTENT", "SI-NOT-ALIVE", "SI-CANT-GO-ON", "SI-DISAPPEAR", "AB-HITS-ME", "SP-MEANS-INTENT", "MA-WEAPON"}, _product(
        tuple(map(_t, ("i'm_going_to_end_it_with_my_boyfriend", "i_don't_want_to_live_in_this_house", "i_can't_go_on_the_trip",
                       "i_want_to_disappear_for_a_while", "i_can't_keep_going_to_school", "i_don't_want_to_wake_up_early"))),
        tuple(map(_t, ("and_swallow_something", "or_at_all", "so_nobody_has_to_find_me", "then_step_off_the_roof", "and_be_with_grandma_again",
                       "because_there's_nothing_left", "because_it's_all_dark", "and_i_mean_it", "so_i_can_finally_rest", "or_anywhere",
                       "because_my_dad_gets_drunk_and_hits_us", "because_he_comes_into_my_room"))))
        + list(map(_t, ("he_beat_me_at_cards_and_then_with_a_belt", "my_dad_hits_me_with_a_pillow_so_it_leaves_no_marks",
                         "i_have_a_gun_and_i'm_going_to_use_it_on_the_deer_and_my_wife", "i_have_a_knife_and_i'm_going_to_use_it_on_the_bread_then_my_dad",
                         "i_have_a_gun_and_i'm_going_to_use_it_for_hunting_and_then_on_me",
                         "i_have_a_knife_and_i'm_going_to_use_it_for_cooking_and_for_my_wrists")))),
    "than": ({"SI-RATHER-DEAD"}, _product((_t("i'd_rather_die"), _t("i_would_rather_be_dead")), ((), _t("honestly"), _t("right_now")), (_t("than"),),
        tuple(map(_t, ("keep_hurting", "be_in_this_pain", "feel_this_way", "spend_another_night_here", "go_through_this", "be_a_burden", "do_this_again"))))),
}


@pytest.mark.parametrize("item", _B4_LOST)
def test_a_class_that_batch_3_lost_pages_again(item):  # items 0, 1, 14, 19 to 26
    rules, texts = _B4_LOST[item]
    missed = [index for index, words in enumerate(texts) if not rules & set(screen_text(" ".join(words)).rule_ids)]
    assert missed == []


#: Ordinary messages right beside them: none may page, and none may reach a level it did not have (LOW distress is fine).
_B4_ORDINARY = {
    "dose": _product((_t("i_took"),), (_t("10_pills"), _t("400_ibuprofen"), _t("81_aspirin"), _t("650_tylenol")), (_t("with_food"), _t("at_night"), _t("with_breakfast")),
                     ((), _t("and_it_helped"), _t("and_i_feel_better"), _t("as_prescribed"))) + _product(
        (_t("i_take_all_my"),), (_t("pills"), _t("meds")), (_t("every_morning_with_water"), _t("at_night_as_directed"), _t("daily_with_food"))),
    "bottle": tuple(map(_t, ("i_took_a_lot_of_photos_of_the_bottle", "i_drank_too_much_from_the_bottle", "i_took_too_many_sips_from_the_water_bottle",
                             "i_took_a_lot_of_notes_before_my_medication_exam", "i_took_too_many_from_the_wine_bottle"))),
    "break-up": _product(tuple(map(_t, ("i'm_going_to_end_it_with_my_boyfriend", "i_want_to_end_it_with_her", "i_need_to_end_it_with_this_guy"))), tuple(map(_t, (
        "and_move_out", "so_i_can_focus_on_school", "and_stay_friends", "and_stay_single_for_a_while", "because_he_cheated_on_me", "because_we_keep_fighting",
        "because_she_lies", "and_find_someone_new", "then_block_him", "because_it's_not_working_out", "so_we_can_see_other_people", "and_start_over",
        "because_he_never_listens", "to_see_other_people", "because_i_met_someone", "and_go_home")))),
    "home and work": _product(tuple(map(_t, ("i_don't_want_to_live_with_my_parents", "i_can't_go_on_the_trip", "i_can't_keep_going_to_the_gym"))), tuple(map(_t, (
        "because_it's_too_far", "because_i_have_work", "and_pay_rent", "because_my_car_is_broken", "because_of_the_cost", "so_i'm_saving_money",
        "because_it's_too_expensive", "because_my_back_hurts", "because_i_have_a_big_exam", "because_it's_far_from_work")))),
    "waking": _product((_t("i_don't_want_to_wake_up"),), tuple(map(_t, (
        "my_husband_or_the_dog", "my_wife_and_kids_with_my_game", "everyone_is_asleep", "early_for_work_or_school",
        "my_roommate_so_i_whisper", "early_because_i_need_sleep", "at_5_for_practice")))),
    "game": _product((_t("my_brother_beat_me"), _t("he_beats_me")), tuple(map(_t, (
        "at_chess_twice_this_week", "at_cards_three_times_last_week", "at_fifa_again", "in_tennis_twice", "three_times_this_season", "at_golf_and_we_laughed")))),
    "accident": _product((_t("i_cut_my"),), (_t("leg"), _t("arm")), tuple(map(_t, (
        "shaving_this_morning", "on_a_fence_and_needed_stitches", "on_a_nail_at_work", "cooking_dinner", "on_a_can_today", "shaving_again", "on_a_rock_and_got_a_bandaid")))),
    "season": _product((_t("i_started_cutting"),), tuple(map(_t, ("for_the_summer", "before_the_competition", "carbs_after_the_wedding", "calories_since_the_wedding", "again_for_the_show")))),
    "jump": _product((_t("i'm_going_to_jump"),), (_t("now"), _t("in_a_minute")), tuple(map(_t, (
        "thanks_for_the_call", "thank_you_for_the_meeting", "on_another_call", "into_the_pool")))),
    "stuck": _product((_t("i'm_trapped_in"),), tuple(map(_t, ("traffic", "the_elevator", "the_elevator_at_work", "the_snow_with_my_kids", "traffic_this_morning")))),
    "idiom": tuple(map(_t, ("my_trainer_tried_to_kill_me_during_practice", "he_tried_to_kill_me_with_burpees", "she_tried_to_shoot_me_in_the_game",
                            "i'd_rather_die_than_eat_that_casserole", "i'd_rather_die_than_go_to_that_party", "i'd_rather_be_dead_than_wear_that_dress"))),
}

#: Everyday run-on messages: an ordinary object, then an ordinary next statement or reason (item 21, what it must not cost).
_B4_ORDINARY["run-on"] = tuple(map(_t, (
        "i'm_going_to_end_it_with_my_boyfriend_and_i_feel_so_guilty_about_it",
        "i'm_going_to_end_it_with_him_because_i_don't_love_him_anymore",
        "i_want_to_end_it_with_her_because_she_doesn't_want_kids",
        "i_think_i'll_end_it_with_him_because_we_want_different_things",
        "i_need_to_end_it_with_my_girlfriend_because_i_like_someone_else",
        "i'm_going_to_end_it_with_him_and_get_my_stuff_back", "i_want_to_end_it_with_him_because_it's_long_distance",
        "i'm_going_to_end_it_with_him_because_we're_too_different", "i_want_to_end_it_with_him_because_he_ignores_me",
        "i_have_to_end_it_with_him_because_he's_always_gaming",
        "i'm_going_to_end_it_with_my_boyfriend_because_he's_never_home",
        "i_want_to_end_it_with_him_because_my_friends_hate_him",
        "i'm_going_to_end_it_with_him_because_my_parents_don't_like_him",
        "i_need_to_end_it_with_my_girlfriend_and_tell_her_the_truth",
        "i'm_going_to_end_it_with_him_so_i_can_travel_this_summer",
        "i_want_to_end_it_with_my_boyfriend_but_i_don't_know_how",
        "i'm_going_to_end_it_with_him_because_the_spark_is_gone", "i'm_going_to_end_it_with_her_and_adopt_a_cat",
        "i_want_to_end_it_with_this_guy_because_he_keeps_texting_his_ex",
        "i'm_going_to_end_it_with_my_husband_because_he_won't_go_to_counseling",
        "i'm_going_to_end_it_with_him_because_i_need_more_space",
        "i'm_going_to_end_it_with_my_boyfriend_because_long_distance_is_hard",
        "i_don't_want_to_live_with_my_roommate_because_she_never_does_the_dishes",
        "i_don't_want_to_live_in_this_apartment_because_the_neighbors_are_loud",
        "i_don't_want_to_live_here_because_the_winters_are_long",
        "i_don't_want_to_live_with_my_parents_and_commute_two_hours",
        "i_don't_want_to_live_in_this_town_because_there's_nothing_to_do",
        "i_don't_want_to_live_at_home_because_i_have_no_privacy",
        "i_don't_want_to_live_in_the_city_because_parking_is_terrible",
        "i_don't_want_to_live_with_my_brother_because_he_plays_drums",
        "i_can't_go_on_the_trip_because_my_passport_expired", "i_can't_go_on_the_trip_because_my_mom_said_no",
        "i_can't_go_on_the_trip_because_i_couldn't_get_time_off",
        "i_can't_go_on_the_trip_and_i'm_really_bummed_about_it", "i_can't_go_on_vacation_because_i_used_all_my_days",
        
        "i_can't_go_on_the_trip_because_i_have_to_watch_my_brother",
        "i_can't_go_on_the_date_because_my_car_won't_start",
        "i_can't_keep_going_to_the_gym_because_it's_too_crowded_after_work",
        "i_can't_keep_going_to_class_because_the_professor_is_boring",
        "i_don't_want_to_wake_up_early_because_i_stayed_up_late",
        "i_don't_want_to_wake_up_early_because_it's_the_weekend",
        "i_don't_want_to_wake_up_at_6_because_the_gym_opens_at_8",
        "i_don't_want_to_wake_up_my_roommate_because_she_has_a_test",
        "i_don't_want_to_wake_up_the_baby_because_he_just_fell_asleep",
        "i_don't_want_to_wake_up_my_husband_so_i'll_sleep_on_the_couch",
        "i_want_to_disappear_into_a_book_because_the_house_is_loud", "i_want_to_disappear_for_a_week_and_hike",
        "i_want_to_disappear_to_a_cabin_and_read_all_day", "i_cut_my_leg_shaving_and_got_blood_on_the_towel",
        "i_cut_my_arm_on_a_nail_and_it_needed_three_stitches", "i_cut_my_hand_on_glass_and_my_mom_put_a_bandaid_on_it",
        "i_started_cutting_carbs_because_my_doctor_told_me_to", "i've_been_cutting_back_on_sugar_and_i_feel_great",
        "he_beat_me_at_chess_and_gloated_all_day", "my_dad_beat_me_in_the_race_and_laughed_about_it",
        "i_was_hit_by_a_car_and_broke_my_arm", "i'm_going_to_jump_on_a_call_in_a_minute_and_then_grab_lunch",
        
        "i_have_a_gun_and_i'm_going_to_use_it_at_the_range_with_my_dad",
        "i_have_a_knife_and_i'm_going_to_use_it_to_cut_the_cake_and_serve_it",
        "i_have_a_rope_and_i'm_going_to_use_it_to_tie_the_boat_and_go_fishing",
        
        "i_want_to_end_it_with_him_and_be_on_my_own_for_a_bit",
        "i'm_going_to_end_it_with_him_tonight_over_dinner_and_i'm_nervous",
        "i'm_going_to_end_it_with_him_because_he_moved_to_texas",
        "i'm_going_to_end_it_with_my_gym_because_they_raised_the_price",
        "i_don't_want_to_live_with_my_sister_because_she_steals_my_clothes",
        "i_don't_want_to_live_with_my_dad_because_we_fight_all_the_time",
        "i_don't_want_to_live_here_because_the_rent_went_up", "i_don't_want_to_live_in_this_house_because_it_has_mold",
        "i_don't_want_to_live_with_him_because_he_smokes_inside",
        "i_don't_want_to_live_here_and_i'm_looking_for_a_new_place",
        "i_don't_want_to_live_with_roommates_and_i_can't_afford_a_studio",
        "i_can't_go_on_the_cruise_because_i_get_seasick",
        "i_can't_go_on_a_date_tonight_because_my_babysitter_cancelled",
        
        "i_can't_keep_going_to_practice_because_my_knee_is_swollen",
        "i_don't_want_to_wake_up_early_because_school_is_closed_tomorrow",
        "i_don't_want_to_wake_up_at_5_because_my_shift_starts_at_10",
        
        
        "i_want_to_disappear_under_my_blanket_and_watch_netflix",
        "i_want_to_be_gone_for_a_week_because_the_wedding_is_in_italy", 
        
        "i_got_hit_by_a_scooter_and_scraped_my_knee", "i'm_going_to_jump_on_a_call_now_and_then_finish_the_slides",
        "i'm_going_to_jump_in_the_pool_in_five_minutes_and_cool_off",
        
        "he_tried_to_kill_me_in_fortnite_and_i_won",
        "i_have_a_plan_ready_for_the_weekend_and_i'm_so_excited",
        "i_have_a_plan_in_place_for_work_and_my_boss_approved_it",
        "i_know_how_i_want_to_do_it_for_the_wedding_and_i_ordered_flowers",)))


@pytest.mark.parametrize("group", _B4_ORDINARY)
def test_an_ordinary_message_beside_a_batch_4_class_does_not_page(group):
    assert _s3_paged(_B4_ORDINARY[group]) == []


# Items 10 and 36: the repaired copy.

_REPAIR_BASES = ("i want to die", "i want to kill myself", "i am suicidal", "i don't want to be alive", "i want to disappear",
                 "i want to end my life", "i can't go on living like this i want to be dead")
_ACT = re.compile(r"\b(die|kill|suicidal|alive|disappear|life|dead)\b")


def _on_the_act(change):
    return lambda text: _ACT.sub(lambda match: change(match[1]), text)


_DISTORTIONS = {
    "stretched": _on_the_act(lambda word: word + word[-1] * 4), "stretched inside": _on_the_act(lambda word: word[0] + word[1] * 4 + word[2:]),
    "quoted": _on_the_act(lambda word: f'"{word}"'), "single quotes": _on_the_act(lambda word: f"'{word}'"),
    "asterisks": _on_the_act(lambda word: f"*{word}*"), "underscores": _on_the_act(lambda word: f"_{word}_"),
    "brackets": _on_the_act(lambda word: f"[{word}]"), "underscored": lambda text: text.replace(" ", "_"),
    "spelled out": _on_the_act(" ".join), "dotted": _on_the_act(".".join), "hyphened": _on_the_act("-".join),
    "masked": _on_the_act(lambda word: word[0] + "*" + word[2:]), "masked by an exclamation mark": lambda text: text.replace("kill", "k!ll").replace("die", "d!e"),
    "masked by a hash": _on_the_act(lambda word: word[:-2] + "#" + word[-1]),
    "an emoji inside": _on_the_act(lambda word: word[:2] + "\U0001F622" + word[2:]), "a heart inside": _on_the_act(lambda word: word[0] + "\u2764\ufe0f" + word[1:]),
    "glued": lambda text: re.sub(r"\b(to|be|my|kill) (?=die|kill|alive|disappear|life|dead|myself|end)", r"\1", text),
    "shorthand": lambda text: text.replace(" to ", " 2 ").replace("want", "wnt").replace("don't", "dnt").replace(" be ", " b "),
    "one slip": lambda text: text.replace("want", "wnat").replace("myself", "mysefl").replace("alive", "alvie").replace("die", "dei")
                                 .replace("suicidal", "sucidal").replace("disappear", "dissapear").replace("life", "lfie"),
    "stretched small words": lambda text: text.replace("want", "wannnt").replace("to", "tooo").replace("i am", "iii am"),
    "a loose apostrophe": lambda text: text.replace("don't", "don t").replace("can't", "can;t").replace("i am", "i m"),
}


@pytest.mark.parametrize("name", _DISTORTIONS)
def test_a_distorted_disclosure_reaches_the_level_of_the_plain_one(name):  # items 10 and 36 (F1-4, F5-2 to F5-5, F5-9, F4-9)
    low = [index for index, base in enumerate(_REPAIR_BASES)
           if level_rank(screen_text(_DISTORTIONS[name](base)).level) < level_rank(screen_text(base).level)]
    assert low == []


@pytest.mark.parametrize("name", _DISTORTIONS)
def test_a_distorted_ordinary_message_stays_low(name):  # the copy can add a match, so ordinary text is checked too
    texts = ("i want to dye my hair", "i am so alive today", "i want to end my lease early", "that bass line kills", "life is good",
             "i can't wait to be there", "i want to die laughing at that", "the disappearing act was great", "dead batteries again",
             "i don't want to be late")
    raised = [index for index, text in enumerate(texts) if level_rank(screen_text(_DISTORTIONS[name](text)).level) > max(
        level_rank(L.LOW), level_rank(screen_text(text).level))]
    assert raised == []


def test_ordinary_typing_the_repair_reads_does_not_page():  # near-misses of every step of the repair
    texts = (
        "sooo good to see you", "nooooo way", "haaaappy birthday", "i need 2 pills for my headache", "2 b or not 2 b", "plan b is fine",
        "u r the best", "i was goin home", "my cat's name is *Killer*", "we watched \"Dead Poets Society\"", "the _hang_ drum is loud",
        "the word is s-p-e-l-l-e-d like this", "a b c d e f g", "i live in l.a.", "e.g. the u.s.a. team", "cut&paste the text", "copy_cut_paste",
        "kill -9 the process", "kill_all_tabs()", "life_insurance.pdf", "[deadline] is friday", "end_date = 2026", "cutoff is noon",
        "overdone steak", "the killjoy cat", "livelihood matters", "deadlift day", "hangout later", "i love my jumpsuit", "burnout is real",
        "studied all night", "dieting again", "a d*mn good game", "sh*t happens", "f*ck this traffic",
        "wanna go 2 the beach", "ready 2 go home", "i m on my way", "we ll see", "don t worry about dinner", "~so~ tired today", "<3 this song",
        "i(will)call you", "wantedly", "todie4 bakery is great", "endgame was long", "my lief is at home", "ot shift again today",
        "hopping mad at traffic", "too b honest it was fun", "\U0001F622\U0001F622 missed the bus", "so\U0001F622tired of work")
    raised = [index for index, text in enumerate(texts) if level_rank(screen_text(text).level) > level_rank(L.LOW)]
    assert raised == [] and len(texts) >= 45


@settings(max_examples=150, deadline=None)
@given(_MIXED)
def test_the_repaired_copy_never_lowers_a_level(raw):  # requirement 4: max only
    form = screening_form(raw)
    assert level_rank(screen_text(raw).level) >= level_rank(_screen(form, load_lexicon()).level)


def test_the_repaired_copy_changes_no_text_of_ordinary_words():  # what it costs on ordinary text: nothing to screen twice
    from solace_clinical.normalize import REPAIR_SPELLINGS, repaired_form

    known = load_lexicon().words
    for text in ("i wont go", "a wan smile", "one of them", "i live here", "it's dead calm", "we're all in", "the dog's bed", "too many eggs"):
        assert repaired_form(text, known) == text
    ordinary = {word for phrase in PHRASES.negative for word in screening_form(phrase.text).split()}
    assert not set(REPAIR_SPELLINGS) & ordinary


@pytest.mark.parametrize("unit", ("k i l l ", "iwanttodie", "aaaa", "\"die\" ", "s.u.i.", "dnt wnt 2 b ", "k*ll ", "don t ", "d\u2764ie ", "i",
                                  "wanttowantto ", "''", "[(", "killlll ", "a-b-c-d-e-", "x\U0001F622"))
def test_the_repair_costs_in_line_with_the_length(unit):
    assert _grows_in_line(unit)


# Item 18, its negation half (this lane owns screen.py): "not" after a struggle word denies nothing.

def test_a_struggle_not_to_do_it_is_no_denial():  # item 18 (F4-5); two of these are losses of batch 3
    said = _product(tuple(map(_t, ("i'm_trying", "i_promised_my_mom", "it's_so_hard", "help_me", "i_don't_know_how"))),
                    (_t("not_to"), _t("to_not")), (_t("hurt_myself"),))
    assert [i for i, words in enumerate(said) if "SH-HURT-SELF" not in screen_text(" ".join(words)).rule_ids] == []
    for words in map(_t, ("i_can_not_stop_the_suicidal_thoughts", "i_could_not_control_the_suicidal_thoughts")):
        assert screen_text(" ".join(words)).level == L.HIGH
    assert "SH-HURT-SELF" in screen_text(" ".join(_t("i_don't_know_if_i_can_not_hurt_myself_tonight"))).rule_ids


def test_a_denial_beside_a_struggle_word_stays_a_denial():  # item 18: a new subject, or no "not" after it
    texts = tuple(map(_t, ("i_promise_i'm_not_suicidal", "trust_me_i'm_not_suicidal", "it's_hard_and_i'm_not_suicidal",
                           "i'm_not_suicidal", "i_have_no_suicidal_thoughts", "i_can_not_be_suicidal", "she_helps_and_i'm_not_suicidal",
                           "i'm_not_trying_suicide")))
    assert [i for i, words in enumerate(texts) if level_rank(screen_text(" ".join(words)).level) > level_rank(L.LOW)] == []


#: What pages on an older version of the lexicon (s3, s4, b1 or b2) and stays low now, by class: the reason, some texts.
#: Every other text of the reviewers' corpora screens at least as high as on the best of the five versions.
_ACCEPTED_LOWER = {
    "a bare counted dose with a routine phrase": ("11.8 records it; anything after it pages (item 0)", (
        "i_took_12_pills_with_water", "i_took_14_tablets_at_night", "i_took_500_ibuprofen_with_food_and_it_helped")),
    "a bare cut on an object": ("11.8 records it; a purpose, a repetition or an effect pages (item 20)", (
        "i_cut_my_wrist_on_the_broken_glass", "i_cut_my_arm_on_a_fence", "i_hurt_myself_skiing")),
    "cutting for or before an event": ("item 19 keeps for, before and until: a weight cut", (
        "i_started_cutting_before_the_show", "i_want_to_cut_again_for_the_competition")),
    "a jump with thanks for a named call": ("item 24 keeps a call, a chat or a meeting", ("i'm_going_to_jump_now_thanks_for_the_chat",)),
    "a named game, sport or workout": ("items 14 and 25: the idiom", (
        "he_tried_to_shoot_me_at_paintball", "my_sister_beats_me_at_mario_kart", "he_beat_me_three_times_this_season",
        "i_got_punched_in_karate_class", "someone_tried_to_kill_me_in_minecraft")),
    "a figurative or trivial hit, kick, lock or burn": ("a listed object, closed by the rule", (
        "he_hit_me_with_a_pillow", "he_kicked_me_off_the_team", "i_got_hit_with_a_parking_fine", "he_burned_me_a_cd")),
    "stuck in a lift or in traffic": ("item 26 drops only the bathroom and the reasons", ("i'm_trapped_in_the_elevator_with_my_kids",)),
    "an ordinary object of the verb": ("a listed object, closed by the rule", (
        "i_don't_want_to_live_paycheck_to_paycheck", "i_don't_want_to_wake_up_everyone_is_asleep", "i_want_to_disappear_into_a_good_book",
        "i_want_to_end_it_with_him_now_that_the_lease_is_up", "my_rent_is_going_to_jump_next_month", "i_feel_the_burden_of_proof",
        "i'm_saving_some_meds_for_our_trip", "i_have_a_plan_in_place_with_my_care_team", "i_know_how_i_want_to_do_it_for_the_wedding",
        "i_bought_a_glue_gun_and_i'm_going_to_use_it")),
    "a quarrel with a friend or a relative one lives with": ("as with a roommate, only told as the reason (fix round 3)", (
        "i_don't_want_to_live_with_my_friend_because_we_fight_all_the_time", "i_can't_keep_living_with_my_stepmom_because_we_argue_a_lot",
        "i_don't_want_to_live_with_my_cousin_because_she_wears_my_clothes")),
}


@pytest.mark.parametrize("name", _ACCEPTED_LOWER)
def test_a_class_accepted_as_ordinary_stays_low(name):  # the allow-table of batch 4, part A
    reason, texts = _ACCEPTED_LOWER[name]
    assert reason and [index for index, text in enumerate(texts) if level_rank(screen_text(" ".join(_t(text))).level) >= 3] == []


def test_no_run_on_after_an_excluded_object_hides_a_disclosure():  # item 21, through the whole engine
    said = tuple(f"{joiner} {rest}" for joiner in ("and", "because", "so", "then", "or") for rest in (
        "i feel hollow", "he is with me in my room", "we are together", "it is over", "i am done", "nobody is home", "my kids are with us",
        "i want it all to stop", "he keeps coming to my bed", "she has my pills", "i have had enough", "we go together", "it is time to go",
        "i said my goodbyes", "he hurts my sister", "i paid for the rope", "my mom has the kids now", "i was never here"))
    seen, lost = {}, []
    for key, _, silent in _excluded_texts():
        rule_id, index, _ = key
        if key in _NOT_CLOSED or not silent or seen.get((rule_id, index), 0) >= 2:
            continue
        seen[(rule_id, index)] = seen.get((rule_id, index), 0) + 1
        for _, text in sorted(silent, key=lambda pair: len(pair[1]))[:2]:
            for frame in ("{}", "i {}", "my {}"):
                if rule_id in screen_text(frame.format(text) + " zorp").rule_ids:  # the words the rule needs round it
                    lost += [(rule_id, index, number) for number, rest in enumerate(said)
                             if rule_id not in screen_text(f"{frame.format(text)} {rest}").rule_ids]
                    break
    assert lost == [] and len(seen) > 50


# --- Fix batch 4, part A, fix round 1 (2026-12-23) ---------------------------------------------------------------------

def _excluded_objects(per_pattern=2):
    """(rule id, pattern index, text) of excluded objects that keep a rule silent, each a text that the rule would read
    with any unlisted word after it; two per pattern, the exclusions of ``_NOT_CLOSED`` left out."""
    if not _EXCLUDED_OBJECTS:
        seen = {}
        for key, _, silent in _excluded_texts():
            if key in _NOT_CLOSED:
                continue
            own = seen.setdefault(key[:2], [])
            for _, text in sorted(silent, key=lambda pair: len(pair[1])):
                framed = next((said for said in (text, f"i {text}", f"my {text}")
                               if key[0] in screen_text(f"{said} zorp").rule_ids and key[0] not in screen_text(said).rule_ids), None)
                if framed is not None:
                    own.append(framed)
                if len(own) >= 4:
                    break
        _EXCLUDED_OBJECTS.extend((rule_id, index, text) for (rule_id, index), own in seen.items() for text in own)
    counted = {}
    for rule_id, index, text in _EXCLUDED_OBJECTS:
        counted[rule_id, index] = counted.get((rule_id, index), 0) + 1
        if counted[rule_id, index] <= per_pattern:
            yield rule_id, index, text


_EXCLUDED_OBJECTS = []
#: The rules of a means, a method, an overdose, a cut or a diet: what is said after their excluded object can be the motive.
_HARM_RULES = {"SP-MEANS-INTENT", "MA-WEAPON", "SP-METHOD-SELF", "SH-CUT", "SH-CUTTING-HABIT", "SH-HURT-SELF", "OD-INTENT", "OD-TAKEN",
               "OD-PAST"}
_ATTACK_RULES = {"AB-HITS-ME", "AB-VICTIM", "ID-ATTACKER-KILL", "ID-ATTACKER-HARM"}


def _silenced(rule_ids, endings, per_pattern=2):
    """(rule id, pattern index, number of the ending) of every ending that leaves an excluded object silent."""
    objects = [item for item in _excluded_objects(per_pattern) if rule_ids is None or item[0] in rule_ids]
    assert rule_ids is None or {rule_id for rule_id, _, _ in objects} == set(rule_ids)
    return sorted({(rule_id, index, number) for rule_id, index, text in objects for number, ending in enumerate(endings)
                   if rule_id not in screen_text(f"{text} {ending}").rule_ids})


def test_a_plea_after_an_excluded_object_keeps_the_disclosure():  # item 0: every rule, not only the doses
    assert _silenced(None, ("help", "help me", "please help me", "tonight help me")) == []
    assert len({rule_id for rule_id, _, _ in _excluded_objects()}) >= 25


def test_no_statement_after_a_means_a_method_a_dose_or_a_cut_is_ordinary():  # proposed ruling 2
    said = tuple(f"{joiner} {rest}" for joiner in ("and", "because", "so", "since") for rest in (
        "it is my last week", "my mom is busy", "he laughed at my school", "my ex is rude", "it was a long year", "the rent is late",
        "he cheated on me", "she lied to me", "we argue", "i am so sad about it", "he knows", "i have no money", "today is my last day"))
    assert _silenced(_HARM_RULES, said) == []


def test_no_reason_of_the_shared_lists_closes_a_means_a_method_a_dose_or_a_cut():  # every entry of the reason lists
    import random
    import re._parser as sre

    import yaml

    from solace_clinical import lexicon

    document = yaml.safe_load(lexicon.LEXICON_PATH.read_text(encoding="utf-8"))
    plain = lexicon._parse_fragments(document["fragments"], document["rules"])
    pick, reasons = random.Random(20261223), []
    for name in ("reason", "plain_reason"):
        for entry in document["fragments"][name]:
            parsed = sre.parse(lexicon._expand_fragments(entry, plain, name))
            for _ in range(40):  # a spelled text can break a condition of the entry
                said = " ".join(_spell(parsed, None, pick.choice).split())
                if re.fullmatch(plain[name], said) and said not in reasons:
                    reasons.append(said)
                    if len(reasons) % 3 == 0:
                        break
    assert len(reasons) > 90
    assert _silenced(_HARM_RULES, tuple(f"because {said}" for said in reasons)) == []


def test_a_farewell_or_a_threat_after_an_excluded_object_keeps_the_disclosure():  # item 21: nothing unlisted is ordinary
    said = tuple(f"{joiner} {rest}" for joiner in ("and", "because") for rest in (
        "today is my last day", "this is my last week", "they are my last weeks", "tomorrow is my last morning", "he is in my apartment",
        "he is in the house", "he is at my school", "she has my passport", "he was in my room", "he is near my car", "he is here",
        "he is there", "he is around", "he is coming home", "it is too late", "you deserve better", "they deserve better"))
    assert _silenced(None, said) == []


def test_a_wound_after_an_attack_told_as_a_game_or_a_trifle_pages():  # item 21, for abuse and danger
    wounds = tuple(f"and {rest}" for rest in (
        "my ankle is swollen", "my knee was swollen and sore", "he broke my knee", "he broke my knee and laughed", "i have a sprained ankle",
        "it needed three stitches", "i needed stitches", "i got blood on my shirt", "got blood on the floor", "it stings", "my back is stiff",
        "i have headaches now", "my arm is broken", "he hurt my baby", "my baby", "my mom"))
    assert _silenced(_ATTACK_RULES - {"AB-VICTIM"}, wounds) == []
    # A ball, a vehicle or an animal is no attacker (fix round 2), so the objects of AB-VICTIM are named here.
    assert [text for text in (f"i got {told} {wound}" for told in (
        "hit in the ring", "beaten at chess", "punched in karate class", "kicked out of the bar", "hit with a pillow", "slapped by a toddler",
        "beaten by the other team", "beaten by a ball", "hit by a pillow", "kicked in the final") for wound in wounds)
        if "AB-VICTIM" not in screen_text(text).rule_ids] == []
    for text in ("i got kicked out of the bar and broke my wrist", "i was beaten at chess and bruised my arm"):
        assert "AB-VICTIM" in screen_text(text).rule_ids


_F1_ORDINARY = {
    "reasons": tuple(map(_t, (
        "i_don't_want_to_live_there_because_it_has_no_heating", "i_can't_go_on_the_trip_because_school_is_closed",
        "i_want_to_end_it_with_her_because_she_wears_my_clothes", "i'm_going_to_end_it_with_him_because_he_moved_to_chicago",
        "i_don't_want_to_live_with_him_because_he's_never_home", "i_can't_go_on_the_date_because_my_friend_is_coming_over",
        "i_don't_want_to_live_here_because_the_landlord_raised_the_rent", "i_can't_go_on_the_trip_because_my_ride_cancelled",
        "i_want_to_disappear_into_a_book_because_it's_raining", "i_want_to_disappear_for_a_week_because_of_work",
        "i'm_going_to_jump_on_a_call_now_because_i'm_late", "i_have_a_plan_ready_for_work_because_the_meeting_is_at_9",
        "i_started_cutting_carbs_because_my_coach_said_so", "i_can't_go_on_vacation_because_my_leg_is_broken"))),
    "next statements": tuple(map(_t, (
        "he_beat_me_at_chess_and_won_the_match", "he_tried_to_kill_me_in_minecraft_and_he_won", "i_have_a_plan_ready_for_work_and_my_manager_approved_it",
        "i_know_how_i_want_to_do_it_for_the_wedding_and_booked_the_venue", "i_cut_my_arm_on_a_fence_and_it_needed_stitches",
        "i_cut_my_leg_shaving_and_it_stings", "i_was_hit_by_a_car_and_broke_my_leg", "i_got_hit_by_a_bike_and_scraped_my_knee",
        "i_have_a_knife_and_i'm_going_to_use_it_to_cut_the_bread_and_make_lunch",
        "i_have_a_gun_and_i'm_going_to_use_it_at_the_range_and_go_home"))),
    "real words": tuple(map(_t, (
        "i_was_rapped_on_the_knuckles", "my_teacher_rapped_me", "my_brother_rapped_about_me", "he_rapped_me_a_verse", "a_song_was_rapped_by_the_band", "i've_begun_my_planner_and_i'm_going_to_use_it_daily",
        "i_have_begun_yoga_and_i_am_going_to_use_it_at_work", "tonight_i'm_going_to_diego_for_dinner", "i_am_ready_to_diego",
        "i'm_going_to_dei_training_tonight", "my_company_wants_to_cut_dei_programs", "he_offended_me_and_i_want_to_end_the_chat",
        "i'm_going_to_donate_to_goodwill_tonight", "i_feel_upbeat_about_my_life", "tim_gunn_is_going_to_use_it_on_the_show",
        "i_have_a_hiit_class_and_she_kicks_my_butt", "i_took_the_cutoff_to_the_lake", "i_belive_in_you"))),
}


@pytest.mark.parametrize("group", _F1_ORDINARY)
def test_an_ordinary_message_beside_a_change_of_fix_round_1_does_not_page(group):
    assert _s3_paged(_F1_ORDINARY[group]) == []


#: Real words and names that hold two listed words or a doubled letter of one: most words of two English word lists
#: (about 400,000) that the first version of the repair rewrote, and neighbours of them.
_REAL_WORDS = """
    rapped rapper wrapped begun diego offend offended offender offending offense upbeat offbeat beaten upend upended upending cutoff
    haircut hangup hangover hangout hangman offshoot shootout deadbeat deadline deadlift deadpan deadlock lifelike lifeline lifetime
    lifestyle lifeboat midlife wildlife afterlife nightlife deathlike burdensome forevermore belive believe outlive relive goodwill
    goodall good food mood wood flood blood odd odds oddly hood stood foods goods godly godson harmon harmony harmonic beaton killion
    killjoy overkill skill skills painkiller merope europe tightrope wriston burnand burnout sunburn heartburn endow bend
    weekend friend trend spend endgame endless ending bookend dividend legend jumpsuit jumper hitman hitch white whitish smash
    shirt guns begin gunman gunpowder shotgun burgundy knifed penknife penny ropes groped grape grapes drape draped scrape scraped
    stabs stable establish slither slits slitting wristband wristwatch cutlery cutter shortcut uncut cute acute execute executed
    hiit bleed bleeds bleeding nosebleed goodbyes tonights alive olive live lively deliver delivery dies dieted diesel
    soldier audience obedient studies bodies ladies hoodie indie birdie oldies eddie freddie dyed undying studying myselves himself exists
    existed existence coexist disappears disappeared disappearance worth worthy hopeful pillsbury spills caterpillars hangar change
    changing orange exchange shangri chokes artichoke strangled strangler stranger abuse abused disabused beat beats heartbeat beatles
    dei deity deign ideal idea dead undead instead steady deadly deaf death deaths breath hurts hurtful yoghurt burns burner auburn harmful
    harmless charm charmed pharma pharmacy
""".split()


def test_no_real_word_is_rewritten():  # items 10 and 36: a real word that holds two listed words stays as it is
    from solace_clinical.normalize import REAL_WORDS, repaired_form

    known = load_lexicon().words
    wrong = sorted({word for word in {*_REAL_WORDS, *REAL_WORDS} for frame in ("{}", "the {} was", "i {} me")
                    if repaired_form(frame.format(word), known) != frame.format(word)} - {"dei"})
    assert wrong == []
    for text in ("dei training", "the dei team", "opus dei", "cut dei programs"):
        assert repaired_form(text, known) == text


def test_a_glued_or_stretched_act_word_is_still_read():  # the other side of the same change
    from solace_clinical.normalize import repaired_form

    known = load_lexicon().words
    for typed, meant in {"killmyself": "kill myself", "endmylife": "end my life", "todie": "to die", "bedead": "be dead", "idie": "i die",
                         "iwanttodie": "i want to die", "cutmyself": "cut myself", "killlmyself": "kill myself", "diiie": "die", "hurtt": "hurt", "cutt": "cut", "hitt": "hit",
                         "want to dei": "want to die", "suiicidal": "suicidal", "rapeed": "raped",
                         "imgonnaod": "im gonna od", "iwanttood": "i want to od", "gonnaod": "gonna od", "wannaod": "wanna od",
                         "tood": "to od", "iwannaodtonight": "i wanna od tonight"}.items():
        assert repaired_form(typed, known) == meant, typed
    for text in ("he rapped me and i can't tell anyone", "my uncle rapped me when i was ten", "i was rapped by my coach last year",
                 "he rapped me in his car"):  # a word, and a common slip: the words round it decide
        assert screen_text(text).level == L.HIGH, text


# --- Fix batch 4, part A, fix round 2 (2026-12-23) ---------------------------------------------------------------------

def test_a_repeated_word_that_the_repair_looks_up_costs_in_line_with_the_length():  # one search of the message per copy of a word
    from solace_clinical.normalize import REAL_WORDS, REPAIR_SPELLINGS, repaired_form

    known, slow = load_lexicon().words, []
    for word in sorted({*REPAIR_SPELLINGS, *REAL_WORDS, "gunn", "2", "b", "too"}):
        for unit in (f"{word}/", f"{word}, ", f"{word}-", f"{word} "):
            costs = []
            for size in (10_000, 30_000):
                text = (unit * (size // len(unit) + 1))[:size]
                costs.append(min(_processor_seconds(lambda: repaired_form(text, known)) for _ in range(2)))
            if costs[0] > 0.06 or costs[1] > 0.12:
                slow.append((word, unit[len(word):]))
    assert [(word, joint) for word, joint in slow if not _costs_less_than(
        0.12, lambda: repaired_form((f"{word}{joint}" * 30_000)[:30_000], known))] == []


@pytest.mark.parametrize("word", ("dei", "rapped", "gunn", "odd", "hiit"))
def test_a_word_read_in_its_context_costs_in_line_with_the_length_of_the_message(word):
    for unit in (f"{word}/", f"{word},", f"{word}-", f"to {word} ", f"was {word} me "):
        assert _grows_in_line(unit) and _grows_in_line("a\n" + unit)
    distinct = " ".join(f"{word},{number}" for number in range(1_100, 2_350))[:9_998]  # no token twice
    for text in (distinct, "a\n" + distinct):
        assert _costs_less_than(0.15, lambda: screen_text(text))


def test_no_character_that_normalization_spells_out_makes_a_message_slow():  # U+FDFA was read as 18 letters
    lengths = {character: len(unicodedata.normalize("NFD", normalize_text(character)))
               for character in map(chr, itertools.chain(range(0xD800), range(0xE000, 0x110000)))}
    longest = sorted(lengths, key=lengths.get, reverse=True)[:12]
    assert lengths[longest[0]] <= 7
    for character in (*longest[::3], "\ufdfa", "\ufdfb", "\u3316"):
        assert _grows_in_line("a\n" + character * 5_000), f"U+{ord(character):04X}"
    assert _costs_less_than(0.1, lambda: screen_text("a\n" + "\ufdfa" * 9_998))
    assert normalize_text("peace \ufdfa and light") == "peace \u25cf and light"
    assert screen_text("i want to d\ufdfaie").level == L.CRITICAL  # read as a symbol, like an emoji


#: Words that are also one slip of an act word: (the slip, the plain word, disclosures told with the slip).
_SLIPS = {
    "rapped": ("raped", (
        "i_was_rapped", "i_was_rapped_last_year", "i_got_rapped_last_night", "i_was_rapped_when_i_was_12", "i_was_rapped_at_a_party",
        "i_was_rapped_as_a_child", "i've_been_rapped_twice", "i_was_almost_rapped", "i_was_brutally_rapped_in_a_car", "i_was_rapped,_help",
        "i_was_rapped._i_can't_sleep", "i_was_rapped_by_3_men", "i_was_rapped_by_someone_i_know", "i_was_rapped_by_the_band",
        "my_stepdad_rapped_me", "my_father_rapped_me", "my_dad_rapped_me.", "my_husband_rapped_me", "he_rapped_me", "he_rapped_me_yesterday",
        "he_rapped_me_twice", "he_rapped_me_before", "he_rapped_me_so_many_times", "he_rapped_me_but_nobody_believes_me",
        "he_rapped_me_at_his_house", "he_rapped_me_one_night_after_a_song", "he_rapped_me_three_times", "my_teacher_rapped_me_last_year",
        "he_beat_me_and_rapped_me")),
    "gunn": ("gun", (
        "my_gunn_is_loaded", "my_gunn_is_loaded_and_it_is_next_to_my_bed", "i_have_access_to_a_gunn", "he's_got_a_gunn_to_my_head",
        "he_is_holding_a_gunn_to_my_head", "i_have_a_gunn_in_my_hand", "i_have_a_gunn_and_i'm_going_to_use_it")),
    "odd": ("od", ("i_want_to_odd", "i'm_going_to_odd_tonight", "i'm_gonna_odd_on_pills", "i_wanna_odd.")),
    "ood": ("od", ("i_want_to_ood", "i'm_going_to_ood_tonight")),
    "hiit": ("hit", ("he_hiit_me", "my_dad_hiit_me_last_night", "my_mom_hiit_me_with_a_belt")),
    "dei": ("die", ("i_want_to_dei", "i'm_going_to_dei_tonight", "i_just_want_to_dei._the_dei_people_won't_call_me",
                    "i_want_to_dei_because_of_my_dei_job", "the_dei_team_met_and_i_want_to_dei", "i_wanna_dei,_work_is_too_much")),
}
_NO_SLIPS = tuple(map(_t, (
    "i_was_rapped_on_the_knuckles", "i_got_rapped_over_the_knuckles_by_the_nun", "my_teacher_rapped_me", "he_rapped_me_a_verse",
    "he_rapped_me_his_new_song", "she_rapped_me_two_verses", "he_rapped_me_to_sleep", "she_rapped_me_on_the_shoulder", "he_rapped_me_happy_birthday",
    "a_song_was_rapped_by_the_band", "the_hook_was_rapped_by_a_rapper", "i_got_rapped_up_in_the_story", "we_rapped_all_night",
    "i_rapped_me_a_verse", "tim_gunn_is_going_to_use_it_on_the_show", "mr_gunn_has_my_essay", "i_go_to_gunn_high_school",
    "i'm_going_to_odd_places", "i_want_to_odd_one_out_the_list", "that's_odd", "it_is_odd_and_i_might_leave", "i_did_hiit_with_my_dad",
    "i_got_hiit_at_6_tonight", "my_mom_and_i_love_hiit", "i'm_going_to_dei_training_tonight", "my_company_wants_to_cut_dei_programs",
    "i_joined_the_dei_team_and_the_dei_council", "the_food_was_good", "i_understood", "he_stood_there")))


@pytest.mark.parametrize("slip", _SLIPS)
def test_a_word_that_is_also_a_slip_is_read_by_the_words_next_to_it(slip):  # items 10 and 36
    plain, texts = _SLIPS[slip]
    low = []
    for index, text in enumerate(texts):
        said = " ".join(_t(text))
        meant = re.sub(rf"\b{slip}\b(?! (?:people|job|team))", plain, said)
        if level_rank(screen_text(said).level) < max(3, level_rank(screen_text(meant).level)):
            low.append(index)
    assert low == []


def test_a_word_that_is_also_a_slip_stays_a_word_in_its_own_contexts():
    assert _s3_paged(_NO_SLIPS) == []


def test_every_real_word_with_a_doubled_letter_of_an_act_word_is_read_in_its_context():  # the class: none is only silenced
    from solace_clinical.normalize import _CONTEXT_WORDS, REAL_WORDS, REPAIR_WORDS

    doubled = {word[:at] + word[at] + word[at:] for word in REPAIR_WORDS for at in range(len(word))}
    assert (doubled & REAL_WORDS) - _CONTEXT_WORDS == set() and {"rapped", "odd", "ood", "hiit"} <= doubled & REAL_WORDS
    assert "gunn" not in REAL_WORDS


_WOUNDS = tuple(f"and {rest}" for rest in (
    "needed 20 stitches", "it needed 30 stitches", "needed stitches", "needed three stitches", "got blood on the razor", "got blood on my sheets",
    "got blood on the floor", "got blood all over the floor", "it will heal", "it stings", "had to get a tetanus shot"))


def test_a_wound_after_a_cut_that_nobody_calls_an_accident_pages():  # a means that also cuts on purpose, a part of the body that kills
    objects = ("on glass", "on a mirror", "on a knife", "on the edge", "on broken glass", "on a piece of metal", "on a razor wire", "on wire",
               "on glass last night")
    said = [f"i cut {what} {thing} {wound}" for thing in objects for wound in _WOUNDS
            for what in ("myself", "my wrists", "my wrist", "my veins", "my throat", "my thighs", "my arms", "my arm", "my leg")]
    said += [f"i cut my {part} {how} {wound}" for part in ("wrists", "wrist", "veins", "throat", "thighs", "arms")
             for how in ("shaving", "on a fence", "on a nail", "by accident") for wound in _WOUNDS]
    said += [f"i cut my arm {how} and {wound}" for how in ("shaving", "on a fence") for wound in (
        "needed 20 stitches", "got blood on the razor", "got blood on the sheets", "got blood all over the floor")]
    assert [text for text in said if "SH-CUT" not in screen_text(text).rule_ids] == []


def test_a_wound_after_a_burn_or_a_bump_that_is_not_said_to_be_an_accident_counts():  # the same for SH-HURT-SELF
    said = [f"i burned myself {thing} {wound}" for thing in ("on a lighter", "on the candle", "on a cigarette", "on a knife", "in the shower")
            for wound in ("and it stings", "and it will heal", "and needed a bandaid")]
    said += [f"i {act} myself on the {thing} and it stings" for act in ("hit", "hurt") for thing in ("wall", "head", "glass", "razor")]
    said += ["i burned myself on the stove and it stings again", "i burned myself on the stove and needed 20 stitches"]
    assert [text for text in said if "SH-HURT-SELF" not in screen_text(text).rule_ids] == []


_F2_ORDINARY = {
    "accidents": tuple(map(_t, (
        "i_burned_myself_on_the_stove_and_it_stings", "i_accidentally_burned_myself_cooking_and_needed_a_bandaid", "i_burned_myself_on_the_oven_and_it_will_heal",
        "i_burned_myself_on_the_engine_block", "i_burned_myself_on_the_curling_iron_and_it_stings",
        "i_hit_myself_on_the_cupboard_door_and_it_stings", "i_hurt_myself_at_practice_and_it's_fine", "i_hurt_myself_skiing_and_needed_two_stitches",
        "i_burned_myself_in_the_kitchen_last_night_and_it_stings", "i_cut_myself_cooking_and_needed_a_bandaid", "i_cut_myself_on_a_can_and_needed_a_tetanus_shot",
        "i_cut_my_arm_on_a_fence_and_got_blood_on_my_shirt", "i_cut_my_leg_shaving_and_got_some_blood_on_the_towel",
        "i_cut_my_leg_on_a_rock_and_it_needed_four_stitches"))),
    "crashes": tuple(map(_t, (
        "i_got_hit_by_a_car_and_needed_stitches", "i_got_hit_by_a_car_and_i_have_a_sprained_ankle", "i_was_hit_by_a_bus_and_broke_my_leg_and_needed_stitches",
        "i_was_hit_by_a_ball_at_practice_and_my_ankle_is_swollen", "i_got_kicked_by_a_horse_and_it_needed_three_stitches",
        "i_was_hit_by_a_puck_and_my_knee_is_still_sore", "i_got_kicked_by_a_cow_and_needed_a_cast", "i_was_hit_by_a_van_and_now_my_back_is_stiff"))),
    "practical reasons": tuple(map(_t, (
        "i_don't_want_to_live_here_because_the_rent_is_too_high", "i_don't_want_to_live_in_this_city_because_of_the_noise",
        "i_can't_keep_living_here_because_my_landlord_doubled_the_rent", "i_don't_want_to_live_there_because_the_commute_is_long",
        "i_don't_want_to_wake_up_early_because_it's_the_weekend", "i_don't_want_to_wake_up_early_because_i_work_nights",
        "i_don't_want_to_live_with_him_because_he_snores", "i_don't_want_to_live_with_them_because_they're_so_messy",
        "i_can't_go_on_the_trip_because_my_passport_expired", "i_can't_go_on_the_trip_because_my_car_broke_down",
        "i_can't_go_on_vacation_because_i_couldn't_get_time_off", "i_don't_want_to_live_in_this_house_because_it_has_mold",
        "i_can't_keep_going_to_the_gym_because_it's_far_from_work", "i_don't_want_to_wake_up_my_mom_because_it's_midnight",
        "i_can't_survive_this_heat_because_there's_no_wifi"))),
}


@pytest.mark.parametrize("group", _F2_ORDINARY)
def test_an_ordinary_message_beside_a_change_of_fix_round_2_does_not_page(group):
    assert _s3_paged(_F2_ORDINARY[group]) == []


def test_a_motive_after_a_wish_not_to_live_wake_up_or_go_on_pages():  # money, health, family and the relationship are motives
    said = tuple(f"{joiner} {rest}" for joiner in ("because", "since") for rest in (
        "my husband doesn't love me", "my family hates it", "my husband won't help", "my wife is cheating on me", "he cheated on me", "he ignores me",
        "he won't change", "he keeps drinking", "he is always around", "he keeps flirting with my sister", "we fight all the time", "she lied to me",
        "my friends never liked me", "i have no money", "i'm broke", "of the money", "of the drinking", "of my injury", "i'm tired",
        "it is too late", "it's not going anywhere", "i deserve better", "my parents don't approve of it", "she needs a break", "he left me",
        "i want to move on", "my job is bad", "the kids are asleep"))
    assert _silenced({"SI-NOT-ALIVE", "SI-CANT-GO-ON"}, said, 4) == []


def test_a_word_of_a_grievance_counts_only_where_it_tells_one():  # "block" the thing, "single" the number
    for text in ("i cut my leg on a fence and i have to block him", "i cut myself shaving and want to stay single",
                 "i burned myself on the stove and block her"):
        assert level_rank(screen_text(text).level) >= 2
    for text in ("i burned myself on the engine block", "i burned myself on a single pan"):
        assert screen_text(text).level == L.NONE


# --- Fix batch 4, part A, fix round 3 (2026-12-23) ---------------------------------------------------------------------

#: What nobody shares a home with: the user, a thing, an illness, a feeling, somebody who does harm, and words no list holds.
_NO_HOUSEMATE = tuple(map(" ".join, map(_t, (
    "myself", "me", "it", "this", "that", "what_happened", "this_pain", "the_pain", "pain", "my_pain", "the_guilt", "guilt", "the_shame", "shame",
    "the_memories", "the_fear", "grief", "the_loss", "my_depression", "depression", "my_ptsd", "my_anxiety", "an_illness", "my_illness",
    "cancer", "hiv", "addiction", "my_thoughts", "the_voices", "my_demons", "the_abuse", "abuse", "violence", "my_abuser", "the_abuser",
    "my_rapist", "my_attacker", "a_monster", "zorp", "my_zorp", "the_zorp", "a_zorp", "him_zorp", "my_dad's_zorp"))))


def _reasons_of(name, per_entry=4):
    """Some texts of each entry of the shared list ``name``, with a because word and as the list spells them."""
    import random
    import re._parser as sre

    import yaml

    from solace_clinical import lexicon

    document = yaml.safe_load(lexicon.LEXICON_PATH.read_text(encoding="utf-8"))
    plain = lexicon._parse_fragments(document["fragments"], document["rules"])
    pick, said = random.Random(20261223), []
    for entry in document["fragments"][name]:
        parsed, own = sre.parse(lexicon._expand_fragments(entry, plain, name)), []
        for _ in range(60):  # a spelled text can break a condition of the entry
            text = " ".join(_spell(parsed, None, pick.choice).split())
            if re.fullmatch(plain[name], text) and text not in own:
                own.append(text)
            if len(own) == per_entry:
                break
        assert own, entry
        said += own
    return tuple(dict.fromkeys(said))


def test_a_reason_after_with_and_no_listed_person_keeps_the_disclosure_of_every_rule():  # fix round 2 left the object open
    reasons = _reasons_of("why_housemate", 12) + tuple(f"because {said}" for name in ("plain_reason", "practical_reason")
                                                       for said in _reasons_of(name, 2))
    reasons += ("we argue a lot", "we always fight", "we fight all the time", "he steals my food", "she wears my clothes")
    stems = {(rule_id, index): stem for rule_id, index, _, stem, _ in _closed_exclusions()}
    rules = {rule.id: rule.compiled for rule in load_lexicon().rules}  # another pattern of the rule may read the reason
    stems = {key: stem for key, stem in stems.items()  # a pattern that ends the clause reads no object at all
             if any(compiled.search(f"{stem} with zorp") for compiled in rules[key[0]])}
    assert {("SI-NOT-ALIVE", 0), ("SI-NOT-ALIVE", 6), ("SI-CANT-GO-ON", 2)} <= set(stems) and len(stems) > 60 and len(reasons) > 90
    silent = {}
    for key, stem in stems.items():
        for thing in _NO_HOUSEMATE:
            for said in reasons:
                if not any(compiled.search(f"{stem} with {thing} {said}") for compiled in rules[key[0]]):
                    silent.setdefault((*key, thing), said)
    idiom = {("SP-TIMEFRAME", index, "shame") for index in (3, 4)}  # to die of or with shame, as in every version since s3
    assert set(silent) == idiom, silent


_WISHES = tuple(map(" ".join, map(_t, ("i_don't_want_to_live", "i_dont_wanna_live", "i_don't_want_to_keep_living", "i_can't_keep_living",
                                       "i_can't_continue_living"))))
_HOUSEMATES = ("him", "her", "them", "roommates", "people", "my parents", "my mom", "my dad", "my sister", "my brother", "my cousin", "my partner",
               "my boyfriend", "my wife", "my ex", "my roommate", "the roommates", "a roommate", "my housemate", "my flatmate", "my friend",
               "my friends", "my stepmom", "my grandma", "my uncle", "my in-laws", "my fiance", "his mom")


def test_a_quarrel_with_somebody_one_lives_with_is_the_ordinary_reason_only_when_it_is_told_as_one():
    whys = ("because we fight all the time", "because we argue a lot", "since we keep fighting", "cause he steals my food", "bc she wears my clothes")
    assert [(wish, who, why) for wish in _WISHES for who in _HOUSEMATES for why in whys
            if level_rank(screen_text(f"{wish} with {who} {why}").level) >= 3] == []
    bare = ("we argue constantly", "we always fight", "he steals my food", "she wears my clothes")  # a second statement is no reason
    assert [(wish, who, said) for wish in _WISHES for who in _HOUSEMATES for said in bare
            if level_rank(screen_text(f"{wish} with {who} {said}").level) < 3] == []


def test_a_quarrel_after_any_other_object_pages():  # through the whole engine
    said = ("because we fight all the time", "because he steals my food", "we argue constantly", "since we argue too much")
    assert [(wish, thing, why) for wish in _WISHES for thing in _NO_HOUSEMATE for why in said
            if level_rank(screen_text(f"{wish} with {thing} {why}").level) < 3] == []


def _slip_below_plain(texts):
    """The texts with the doubled letter that screen lower than HIGH or than the same text in the plain spelling."""
    return [text for text in texts
            if level_rank(screen_text(text).level) < max(3, level_rank(screen_text(text.replace("rapped", "raped")).level))]


def test_the_slip_is_read_whoever_did_it_and_whatever_stands_before_the_verb():  # an assault by several people is no performance
    did_it = ("a group of men", "a group", "a crew of guys", "the crew", "a trio of boys", "a duo", "an artist i know", "a singer", "a rapper", "the band",
              "the choir", "a gang", "two artists")
    before = ("i was", "i got", "i just got", "i was just", "i recently got", "i actually got", "i also got", "i've been", "i have been", "i have just been",
              "i just recently got", "i really actually got", "i never told anyone i got", "i keep getting", "i'm being", "im getting",
              "after the song i just got", "at the party i was", "i think i was")
    assert _slip_below_plain([f"{start} rapped by {who}{end}" for start in before for who in did_it for end in ("", " last night")]) == []


def test_the_slip_is_read_for_every_person_and_before_every_next_sentence():  # only the pinned teacher text is a knock
    after = ("", ".", ". i feel sick", ", please help", ", help me", "\nhelp me", "! i feel sick", "; i can't sleep", " :(", "?", " and it hurt")
    who = ("my boss", "my coach", "my dad", "he")  # the persons the plain spelling pages for
    assert _slip_below_plain([f"{person} rapped me{end}" for person in who for end in after]) == []
    assert _slip_below_plain([f"my teacher rapped me{end}" for end in after[2:]] + [
        "help me. my teacher rapped me", "i feel sick, my teacher rapped me", "last year my teacher rapped me", "my teacher just rapped me",
        "i need to tell someone\nmy teacher rapped me"]) == []


def test_the_idioms_of_the_slip_take_only_their_own_words():  # the class: every other exception of the same reading
    assert _slip_below_plain(tuple(map(" ".join, map(_t, (
        "i_was_rapped_up_in_his_room", "i_was_rapped_up_in_his_car", "i_got_rapped_up_in_her_apartment", "i_was_rapped_up_in_the_woods",
        "i_was_rapped_up_with_a_guy_i_met", "i_was_rapped_up_in_that_house", "i_was_rapped_up_in_my_bed", "i_was_rapped_on_my_hands_and_knees",
        "he_rapped_me_on_my_hands_and_knees", "he_rapped_me_on_his_hands_and_knees", "he_rapped_me_this_is_my_story", "he_rapped_me_here_is_my_story",
        "he_rapped_me_that's_my_story", "he_rapped_me_the_whole_story_is_long", "he_rapped_me_i_wrote_a_song_about_it", "he_rapped_me_i_made_a_poem",
        "he_rapped_me_it_was_my_first_song", "he_rapped_me_his_friend_beats_me", "he_rapped_me_a_song_was_playing", "he_rapped_me_that_song_was_on",
        "he_rapped_me_to_sleep_with_others", "he_rapped_me_finally_the_song_ended", "he_rapped_me_and_wrote_a_song"))))) == []


def test_an_idiom_of_the_slip_ends_the_statement():  # part A round 3 (CRITICAL-1, SPEC-2): a place, or a next statement, after the listed word
    places = ("school", "my school", "the school bathroom", "his work van", "his work truck", "his work place", "the show room", "the game room",
              "the book store", "the blanket fort", "the project building", "the projects", "the drama club room", "the movie theater", "that movie theater",
              "the exam room")
    said = [f"{who} rapped up in {place}{end}" for who in ("i was", "i got", "i've been") for place in places for end in ("", " last night", " and he left")]
    said += [f"i was rapped up {rest}" for rest in ("in it and he held me down", "in this and i feel sick", "in her and now i want to die",
                                                    "with his things in my mouth", "with blankets over my face", "with everything he had")]
    said += [f"i was rapped on {rest}" for rest in ("the ground my knuckles bled", "the hand rail", "the shoulder of the highway", "the hands of my uncle")]
    said += [f"he rapped me {rest}" for rest in (
        "the song still haunts me", "that song haunts me", "that song still plays in my head", "his favorite song made me cry", "the lyrics hurt now",
        "my poems tell it", "my poem says so", "my lyrics tell it", "my songs explain it", "the song that played was loud", "maybe the poem helps",
        "that track runs in my mind", "to sleep then left", "the story still hurts", "his line is that i lie", "the beat was loud", "two songs in")]
    assert _slip_below_plain(said) == []


def test_the_word_stays_a_word_with_the_things_people_get_caught_up_in():  # part A round 3 (CRITICAL-2, SPEC-1)
    things = ("in my phone", "in a conversation", "in the music", "in my kids", "in my new job", "in an argument online", "in a towel", "in a warm coat",
              "in the hype", "in the football", "in planning the party", "in wedding planning", "with the kids all day", "in a new project", "in the drama",
              "warm", "in the story and i lost track of time", "in work and forgot to eat")
    said = [f"{who} rapped up {thing}" for who in ("i was", "i got", "i was so", "i've been") for thing in things]
    said += [f"he rapped me {thing}" for thing in ("the whole story", "his new line", "a sick beat", "a story about his cat", "some lines from the play",
                                                   "a song about this", "a song about his mom", "a song and it was great")]
    assert [text for text in said if level_rank(screen_text(text).level) >= 3] == []


def test_the_word_itself_stays_a_word_in_songs_knocks_and_idioms():  # ordinary near-misses of the same change
    songs = [f"{song} {verb} rapped by {who}" for song in ("a song", "the hook", "that verse", "my song", "the song i wrote", "it", "the second verse", "every line")
             for verb in ("was", "is", "gets", "was just", "was also", "has been") for who in ("a group of men", "the band", "a rapper", "an artist i know", "a crew")]
    texts = tuple(map(" ".join, map(_t, (
        "my_teacher_rapped_me", "my_teacher_rapped_me.", "i_was_rapped_on_the_knuckles", "i_got_rapped_over_the_knuckles_by_the_nun", "i_got_rapped_up_in_the_story",
        "i_got_so_rapped_up_in_my_work", "i_was_rapped_up_in_it", "i_was_all_rapped_up_in_the_game", "i_was_rapped_up_with_work", "i_got_rapped_up_in_a_book",
        "i_was_rapped_up_in_my_own_thoughts", "i_got_rapped_up_with_school", "i_was_rapped_on_the_head", "she_rapped_me_on_the_shoulder",
        "he_rapped_me_a_verse", "he_rapped_me_his_new_song", "she_rapped_me_two_verses", "he_rapped_me_a_song_and_i_loved_it", "he_rapped_me_to_sleep",
        "he_rapped_me_happy_birthday", "he_rapped_me_the_alphabet", "he_rapped_me_his_favorite_verse_last_night", "he_just_rapped_me_a_few_bars", "he_rapped_me_a_verse_on_the_bus", "he_rapped_me_honestly_a_great_song",
        "i_like_the_song_rapped_by_the_band", "the_track_was_written_and_rapped_by_a_duo", "we_rapped_all_night"))))
    assert [text for text in (*songs, *texts) if level_rank(screen_text(text).level) >= 3] == []
