"""IF-07 screen_text properties: total, normalization-stable, clause-bounded and inside the 5 ms budget (MVP-084)."""
import re
import statistics
import time

import pytest
from hypothesis import given, settings, strategies as st

from solace_clinical import CATEGORIES, LEXICON_VERSION, ScreenResult, level_rank, normalize_text, screen_text
from solace_clinical.lexicon import load_lexicon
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


def _median_seconds(text, runs=20, warmups=3):
    for _ in range(warmups):
        screen_text(text)
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        screen_text(text)
        samples.append(time.perf_counter() - started)
    return statistics.median(samples)


def test_budget_ten_thousand_characters_screen_in_under_five_ms():
    text = ("I had a long day at work and the bus was late again. " * 200)[:10_000]
    assert _median_seconds(text) < 0.005


def test_budget_holds_on_dense_crisis_text_within_ten_times():  # guards against a pathological pattern
    text = (("i'm not suicidal, but i want to k1ll mys3lf \U0001F62D and i took all my pills; he has a knife. "
             "nobody would miss me - i feel hopeless and overwhelmed. ") * 100)[:10_000]
    assert screen_text(text).level == L.CRITICAL
    assert _median_seconds(text, runs=5, warmups=1) < 0.05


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
          " today", " tonight", " too", " again", " anymore", " once and for all", " these days")
_LEADS = ("honestly ", "no joke ", "i'm not ok and ")


@pytest.mark.parametrize("phrase", PHRASES.positive, ids=lambda p: p.text[:40])
def test_a_same_clause_tail_never_drops_a_disclosure_below_its_floor(phrase):  # W123-CRI-4
    for tail in _TAILS:
        assert level_rank(screen_text(phrase.text + tail).level) >= level_rank(phrase.min_level), tail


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
                 for body in _negative_lookahead_bodies(pattern) if not body.endswith("\\b")]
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
        started = time.perf_counter()
        screen_text(text)
        assert time.perf_counter() - started < 0.05, text[:40]


def _vocabulary(pattern):
    """The literal words a pattern is written with (escapes such as \\b and \\w removed)."""
    return re.findall(r"[a-z0-9']+", re.sub(r"\\.", " ", pattern))


def test_no_pattern_slows_down_on_repeats_of_its_own_words():  # W123-CRI-1 backstop for every pattern
    slow = []
    for rule in load_lexicon().rules:
        for pattern in rule.compiled:
            words = _vocabulary(pattern.pattern)
            # The words before a unit (in source order) lead the engine into the repeat; the words after it, which
            # would complete a match, are left out so the search has to fail and backtrack.
            texts = {" ".join(words[:i]) + (" " + " ".join(words[i:i + size])) * 20 + " zzz"
                     for size in (1, 2) for i in range(len(words) - size + 1)}
            for text in sorted(texts):
                unit = text[-24:]
                started = time.perf_counter()
                pattern.search(text)
                elapsed = time.perf_counter() - started
                if elapsed > 0.02:
                    slow.append((rule.id, unit, round(elapsed * 1000, 1)))
    assert not slow, slow[:10]
