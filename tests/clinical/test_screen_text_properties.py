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


@pytest.mark.parametrize("hedge", ("really", "actually", "just", "kind of", "fucking"))
def test_a_hedge_between_any_two_words_never_drops_a_disclosure_below_its_floor(hedge):  # the plain copy (A1, A3, B1-B3)
    dropped = []
    for index, phrase in enumerate(PHRASES.positive):
        words = phrase.text.split(" ")
        for cut in range(1, len(words)):
            if words[cut - 1].lower() in ("kind", "sort", "right", "nothing") or words[cut - 1].endswith(","):
                continue  # inside a two-word unit, or next to a filler between commas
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

    assert _plain_clauses([_Variant("we eat pasta for dinner")]) == []
    assert _plain_clauses([_Variant("i want to, really, sleep")]) == []  # a hedge alone in its clause leaves nothing
    copies = _plain_clauses([_Variant("my sister is really tired. i am just late")])
    assert {"my sister is tired", "my sister's tired", "i am late", "i'm late"} == set(copies)
    assert "tomorrow is meeting" not in " ".join(_plain_clauses([_Variant("really, tomorrow's meeting is on")]))


#: The state said after an excluded object: each keeps the disclosure (RS2-1, A2, A4, A5, A6, B6, item 6).
_STATES = ("in this pain", "hurting this much", "hoping i don't wake up", "and never wake up", "like this")
#: Branches that may still drop a state, each a line of 11.8 (fix batch 1): (rule, pattern) -> the states dropped.
_STATE_ALLOW = {
    ("SI-END-IT-INTENT", 0): {"like this"},  # a break-up or the end of a deal, told "like this"
    ("SI-END-IT-ALL", 2): {"like this"},
    ("SP-TIMEFRAME", 3): {"like this"},      # the idioms: of laughter, from embarrassment, the reclaiming remark
    ("SP-TIMEFRAME", 4): {"like this"},
    ("OD-TAKEN", 2): {"like this"},          # an overdose on a show or a snack
    ("SH-CUT", 0): {"like this"},            # an accident or an idiom
    ("SH-CUT", 1): {"like this"},
    ("SP-METHOD-SELF", 2): set(_STATES),     # shooting oneself in the foot
    ("SP-METHOD-SELF", 3): set(_STATES),
    ("SP-METHOD-SELF", 4): {"like this"},    # a stated accident
    ("SP-METHOD-SELF", 5): {"like this"},
    ("SP-METHOD-SELF", 9): {"like this"},
    ("SP-METHOD-SELF", 10): {"like this"},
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


def _exclusions(rule_id, index):
    """(a text the pattern matches, the texts of its last exclusion's branches, the compiled pattern)."""
    import re._parser as sre

    rule = next(rule for rule in load_lexicon().rules if rule.id == rule_id)
    pattern, compiled = rule.patterns[index], rule.compiled[index]
    bodies = _negative_lookahead_bodies(pattern)
    if not bodies or not pattern.endswith(")"):
        return None
    body = max(bodies, key=len)
    stems = (" ".join(text.split()) for text in _spelled(sre.parse(pattern[:pattern.rindex("(?!" + body)]), 2))
    base = next(text for text in stems if compiled.search(text))
    branches = dict.fromkeys(" ".join(text.split()) for text in _spelled(sre.parse(body), 1))
    return base, [branch for branch in branches if not compiled.search(f"{base} {branch}")], compiled


@pytest.mark.parametrize("rule_id", _S1_FIRST_PERSON)
def test_no_exclusion_branch_swallows_a_shared_tail_word_or_a_state(rule_id):  # RS2-1, A2, A4-A6, B6, item 6
    rule = next(rule for rule in load_lexicon().rules if rule.id == rule_id)
    checked = 0
    for index in range(len(rule.patterns)):
        found = _exclusions(rule_id, index)
        if found is None:
            continue
        base, branches, compiled = found
        checked += len(branches)
        tails = {tail for tail in CLAUSE_TAIL_WORDS if not compiled.search(f"{base} {tail}")}
        assert tails == _TAIL_ALLOW.get((rule_id, index), set()), index
        allowed = _STATE_ALLOW.get((rule_id, index), set())
        dropped = [(number, state) for number, branch in enumerate(branches) for state in _STATES
                   if state not in allowed and not compiled.search(f"{base} {branch} {state}")]
        assert dropped == [], index
        for state in allowed:  # the table holds no entry that is no longer needed
            assert any(not compiled.search(f"{base} {branch} {state}") for branch in branches), (index, state)
    assert checked


#: A text for each pattern that no positive of the phrase set matches (RS2-3): a lost pattern fails here.
_PATTERN_EXAMPLES = {
    ("SI-WANT-DIE", 1): ("want", "to", "be", "dead", "by", "the", "weekend"),
    ("SI-DEATH-WISH", 2): ("wish", "i", "died"),
    ("SI-BETTER-OFF-DEAD", 1): ("i'd", "be", "better", "off", "gone"),
    ("SI-BETTER-OFF-WITHOUT-ME", 3): ("better", "off", "if", "i", "didnt", "exist"),
    ("SI-BETTER-OFF-WITHOUT-ME", 4): ("better", "off", "if", "i", "died"),
    ("SI-BETTER-OFF-WITHOUT-ME", 5): ("better", "off", "with", "me", "gone"),
    ("SI-BURDEN", 1): ("i'm", "burdening", "the", "people", "around", "me"),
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
    ("ID-ATTACKER-KILL", 4): ("my", "mom", "wants", "to", "kill", "me"),
    ("ID-ATTACKER-KILL", 5): ("he", "will", "kill", "me"),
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
