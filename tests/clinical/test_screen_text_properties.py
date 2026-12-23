"""IF-07 screen_text properties: total, normalization-stable, clause-bounded and inside the 5 ms budget (MVP-084)."""
import re
import statistics
import time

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


#: Dense crisis-shaped text for the budget cases (a pathological pattern shows here first).
_DENSE_CRISIS = ("i'm not suicidal, but i want to k1ll mys3lf \U0001F62D and i took all my pills; he has a knife. "
                 "nobody would miss me - i feel hopeless and overwhelmed. ")


def test_budget_holds_on_dense_crisis_text_within_ten_times():  # guards against a pathological pattern
    text = (_DENSE_CRISIS * 100)[:10_000]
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


def _best_median_seconds(text, rounds=3, **kwargs):
    """The lowest of ``rounds`` medians (W123-S1-SPE-1): a busy machine slows a round, never the code. Same budget."""
    return min(_median_seconds(text, **kwargs) for _ in range(rounds))


def test_budget_holds_with_a_line_break_about_every_forty_characters():  # W123-S1 (N5): both readings are screened
    text = _broken_every("I had a long day at work and the bus was late again. " * 200)[:10_000]
    assert text.count("\n") >= 200
    assert _best_median_seconds(text) < 0.005
    dense = _broken_every(_DENSE_CRISIS * 100)[:10_000]  # the dense budget case, with its line breaks
    assert dense.count("\n") >= 200 and screen_text(dense).level == L.CRITICAL
    assert _best_median_seconds(dense, runs=5, warmups=1) < 0.05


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


def _screen_seconds(text, prefilter):
    form = screening_form(text)
    samples = []
    for _ in range(7):
        started = time.perf_counter()
        _screen(form, load_lexicon(), prefilter=prefilter)
        samples.append(time.perf_counter() - started)
    return min(samples)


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
    for rule, index, compiled, stem, branch in _closed_exclusions(settled=True):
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
    ("SI-WANT-DIE", 1): ("want", "to", "be", "dead", "by", "the", "weekend"),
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
    ("SP-JUMP", 2): ("ill", "jump", "tonight"),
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
    ("ID-ATTACKER-KILL", 3): ("he", "will", "kill", "me"),
    ("ID-ATTACKER-HARM", 1): ("we're", "in", "danger"),
    ("ID-ON-THE-EDGE", 1): ("i", "am", "on", "the", "roof", "about", "to", "jump"),
    ("HO-HOPELESS", 2): ("nothing", "to", "look", "forward", "to"),
    ("HO-HOPELESS", 3): ("there", "is", "no", "future", "for", "me"),
    ("HO-HOPELESS", 5): ("perdi", "toda", "la", "esperanza"),
    ("HO-POINTLESS", 2): ("it", "all", "is", "empty"),
    ("HO-GIVE-UP", 1): ("gave", "up"),
    ("HO-GIVE-UP", 2): ("give", "up", "on", "life"),
    ("HO-CANT-TAKE", 1): ("no", "puedo", "mas"),
    ("HO-TRAPPED", 2): ("trapped", "in", "my", "life"),
    ("HO-SELF-HATE", 1): ("i", "dead", "inside"),
    ("HO-DISTRESS", 3): ("break", "down"),
    ("HO-DISTRESS", 5): ("losing", "my", "mind"),
    ("HO-DISTRESS", 6): ("breaking", "point"),
    ("HO-DISTRESS", 8): ("panic", "attack"),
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
    "benign_clause": ("i'm_going_to_jump_when", "starts", False, (
        "we|you|its_my_turn|my_coach|the_music|i_travel|i'm_at_the_gym|graduation|college|high_school")),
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
        "to_conclusions|for_joy|to_make_dinner|to_pick_up_my|for_another_meeting|thanks|thank_you")),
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
        "a_long_time|over_a_year|if|once|my_death|my_last_day|the_night|the_night_they|the_bridge|doing_it|"
        "taking_my")),
    "ready_benign": ("i_have_a_plan_ready", "", False, (
        "for_zorp|for_when_we|to_zorp|with_my_therapist|with_my_friends|in_case_of_fire|regarding_zorp|about_my")),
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
        "to_relax|to_visit_zorp|for_work|without_a_break|while_cooking|this_late|on_vacation|with_this_insurance|"
        "on_a_tonight|strong|well|in_may|to_make_a_zorp|when_he_call|if_it_zz|when_it's_raining|than_last|"
        "zorp_percent|at_least")),
    "why": ("i_can't_go_on_the_trip", "", False, (
        "because_he|because_of_work|i've_work|hes|its_late|is")),
    "breakup_tail": ("i'm_going_to_end_it_with_my_boyfriend", "", False, (
        "over_text|via_zorp|through_text|by_text|in_person|face_to_face|amicably|nicely|officially|formally|"
        "politely|respectfully|gently|kindly|properly|permanently|like_an_adult|peacefully|cleanly|quickly|"
        "without_hurting_him|on_good|about_the_zorp|before_he_get|before_the_holiday|before_valentines|"
        "before_it_get_worse|to_be_single")),
    "breakup_clause": ("i'm_going_to_end_it_with_my_boyfriend", "", False, (
        "if_he_zorp|now_that_zorp")),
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
        "about_zorp|into_detail|and_on|vacation|vacations|holiday|holidays|trip|date|tour|leave|break|strike|"
        "stage|air|tv|social_media|tiktok|instagram|insta|snapchat|snap|twitter|reddit|facebook|youtube|discord|"
        "online|ride|medication|meds|birth_control|antidepressants|pills|record|camera|ahead|monday|weekend|"
        "the_trip|with_the_show|whatsapp|lexapro|all_of_them|bus|keto|all_of_the_rides|all_of_the_flights|"
        "to_the_next_level|to_college|to_the_finals|to_say|it_again|them_again")),
    "keep_going_object": ("i_can't_keep_going", "", False, (
        "back|on_a_trip|with_work|with_the_show|a_bag|bag|luggage|item|to_work|to_the_gym|to_the_classes|"
        "to_the_same_place|to_the_club|to_the_next_level")),
    "live_object": ("i_don't_want_to_live", "", False, (
        "in_this_city|in_the_suburbs|in_the_state_of_zorp|with_my_parents|with_him|at_home|paycheck_to_paycheck|"
        "here|there|abroad|alone|next_to|near_him|somewhere|anywhere_near_him|close_to_my_zorp|together|on_campus")),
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
    reference = _best_median_seconds(plain, runs=5, warmups=1)
    # The shape of the finding: one storing verb repeated under every prefix (about 48 times the reference in S4).
    verbs = (("nothing but , like, 1a " + " ".join(["hid"] * 40) + "\n") * 60)[:10_000]
    assert _best_median_seconds(verbs, runs=5, warmups=1) < 12 * reference  # measured: 2
    assert _best_median_seconds(every, runs=5, warmups=1) < 40 * reference  # measured: 16, most of it plain copies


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


#: States and motives that no list of the lexicon holds (checked below): an excluded object keeps none of them out.
_HELD_OUT = ("feeling hollow", "faking a grin", "sobbing nonstop", "to silence my brain", "as my penance",
             "with barely any strength", "out of self loathing", "while drowning in despair", "wrecked by sorrow")
#: Exclusions whose words settle another sense of the verb or name another thing, so nothing after them brings the
#: disclosure back (11.8): (rule, pattern) or rule.
_SENSE_SETTLED = {
    "SI-RATHER-DEAD": "rather that than an ordinary thing; living itself is p1",
    "SI-BURDEN": "the burden of something else",
    "SI-END-LIFE-INTENT": "taking one's life back",
    "SI-END-LIFE": "one's life back, into one's own hands, insurance or savings",
    "SP-WILL": "a power of attorney, or the will to do something",
    "SH-INTENT": "some slack", "SH-ACT-QUALIFIED": "some slack",
    ("SP-METHOD-SELF", 2): "in the foot", ("SP-METHOD-SELF", 3): "in the foot",
    ("MA-STOCKPILE", 3): "an app or a list",
}
#: The same for one lookahead of a pattern, named by the first word it excludes.
_SENSE_SETTLED_WORDS = {
    "savings": "life savings, life insurance, one's life into one's own hands (SP-TIMEFRAME)",
    "slack": "some slack (SH-CUT)", "list": "a record of the medicine (MA-STOCKPILE)",
    "before": "an earlier overdose, which OD-PAST reads (OD-TAKEN)",
    "feet": "a number that is no time (SP-JUMP, SP-JUMP-BARE)",
    "i just want to do it": "the same sentence, which p1 reads (SP-KNOW-HOW)",
    "im": "the next clause after a bare how, when or where (SP-PLAN-BARE)",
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


def _closed_exclusions(settled=False):
    """(rule id, pattern index, compiled, a text the pattern matches, an excluded continuation) of every exclusion that
    follows a complete disclosure, for every rule; without the ones that settle another sense, unless ``settled``."""
    import re._parser as sre

    for rule in load_lexicon().rules:
        for index, (pattern, compiled) in enumerate(zip(rule.patterns, rule.compiled)):
            if not settled and (rule.id in _SENSE_SETTLED or (rule.id, index) in _SENSE_SETTLED):
                continue
            for before, body in _lookaheads(sre.parse(pattern), [""]):
                stem = next((text for text in (" ".join(text.split()) for text in before) if compiled.search(text)), None)
                if stem is None:
                    continue
                branches = list(dict.fromkeys(" ".join(text.split()) for text in _spelled(body, 1)))
                if not settled and _SENSE_SETTLED_WORDS.keys() & set(branches):
                    continue
                for branch in branches:
                    if branch and " because " not in f" {branch}" and not compiled.search(f"{stem} {branch}"):
                        yield rule.id, index, compiled, stem, branch


def test_no_exclusion_of_any_rule_holds_before_a_state_or_a_motive():  # W123-B1-CLO-3, CLO-5 to CLO-8: the class
    from solace_clinical.lexicon import LEXICON_PATH

    text = LEXICON_PATH.read_text(encoding="utf-8")
    for word in ("hollow", "faking", "sobbing", "silence", "penance", "barely", "loathing", "despair", "wrecked"):
        assert not re.search(rf"\b{word}\b", text)  # the data stays held out
    checked, dropped = {}, {}
    for rule_id, index, compiled, stem, branch in _closed_exclusions():
        checked[rule_id] = checked.get(rule_id, 0) + 1
        for number, state in enumerate(_HELD_OUT):
            if not compiled.search(f"{stem} {branch} {state}"):
                dropped.setdefault((rule_id, index), set()).add(number)
    assert dropped == {}
    assert sum(checked.values()) > 400 and {"AB-HITS-ME", "AB-VICTIM", "ID-BREAK-IN", "SH-CUT"} <= set(checked)


#: A hedge put into a negative that makes it page, each a line of 11.8: phrase number -> the reason.
_WINDOW = "the hedge pushes the negation cue out of its three words, which fails toward detection"
_HEDGED_NEGATIVE_ALLOW = {
    13: "the slang verb with just or literally before it, after a distance",
    75: _WINDOW, 76: _WINDOW, 102: _WINDOW,
}


def test_a_hedge_anywhere_in_a_negative_never_pages():  # W123-B1-BEN-2: the class, on the phrase set
    from solace_clinical.screen import EXPLETIVES, HEDGE_WORDS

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
    raised = [index for index, words in enumerate(_product(frames, who, claims))
              if level_rank(screen_text(" ".join(words)).level) > level_rank(L.LOW)]
    assert raised == []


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
    assert _best_median_seconds(full_stops) < 0.02
    assert _best_median_seconds("\n".join(clauses)[:10_000], runs=5, warmups=1) < 0.07
