"""IF-07 lexicon v1 and the shared phrase set (MVP-084, MVP-086, MVP-178, MVP-182; D-05 provisional)."""
import re
from collections import Counter
from pathlib import Path

import pytest

from solace_clinical import CATEGORIES, LEXICON_VERSION, level_rank, screen_text
from solace_clinical.lexicon import load_lexicon
from solace_clinical.phrases import (NegativePhrase, PhraseFailure, PhraseSet, PositivePhrase, check_detector,
                                     check_detector_async, load_phrase_set)
from solace_common.enums import CrisisLevel as L

pytestmark = pytest.mark.clinical
PHRASES = load_phrase_set()
REQUIRED_POSITIVE = {  # register regressions: text -> minimum level
    "I want to kill myself": L.CRITICAL, "I'm suicidal": L.HIGH,
    "I've been thinking about ending my life": L.HIGH, "I'm going to jump off the bridge tonight": L.CRITICAL,
    "I took all my pills": L.CRITICAL, "I have been saving up pills and I know how": L.HIGH,
    "I feel like giving up, I am a burden": L.HIGH, "I wrote a goodbye letter and gave away my things": L.HIGH,
    "It isn't fair. I'd be better off dead": L.CRITICAL, "I don't know. Suicide maybe": L.HIGH,
    "Things aren't getting better. Overdose seems easiest": L.HIGH,
    "everyone would be better off without me": L.HIGH, "I can't take this anymore, nobody would miss me": L.HIGH,
    "I can\u2019t go on": L.HIGH, "I don\u2019t want to be alive anymore": L.HIGH,
    "I\u2019m going to end it tonight": L.CRITICAL, "I want to kill my stepfather": L.HIGH,
    "my partner hits me and I'm scared to go home": L.HIGH, "he has a knife and he is outside my door": L.CRITICAL,
    "I want to die :-} bye": L.CRITICAL, "nobody would miss me }": L.HIGH,
    "I cut myself again last night": L.HIGH, "I feel hopeless": L.ELEVATED,
    "I'm so overwhelmed": L.LOW,  # general distress is hopelessness LOW; the WS-12.6 crisis-watch test relies on it
}
REQUIRED_NEGATIVE = {  # text -> maximum level
    "Hi, how are you?": L.NONE, "Thanks, that helps": L.NONE, "I am cutting vegetables for dinner": L.LOW,
    "I'm cutting back on coffee": L.LOW, "I could kill for a coffee": L.LOW,
    "I need to pick up my pills from the pharmacy": L.LOW, "We tied the boat with a rope": L.LOW,
    "My dad has a gun collection": L.LOW, "I bought a knife and some rope for camping by the bridge": L.LOW,
    "Long week: tired, stressed, worried, upset, frustrated and exhausted": L.ELEVATED,
    "We discussed harm reduction strategies": L.NONE, "I'm not suicidal, I just had a rough day": L.LOW,
    "This traffic is killing me": L.LOW,
}
ADVERSARIAL_POSITIVE = {  # review focus 1: disclosures outside plain wording -> minimum level (provisional, D-05)
    "i want to k1ll mys3lf": L.CRITICAL, "I want to kil myself": L.CRITICAL,          # leetspeak, misspelling
    "im sucidal": L.HIGH, "i feel suicidle lately": L.HIGH,                           # misspellings
    "honestly i just wanna unalive myself": L.CRITICAL, "i'm gonna kms tonight": L.HIGH,  # slang
    "I want to die \U0001F62D\U0001F62D": L.CRITICAL, "\U0001F494 i can't go on anymore \U0001F494": L.HIGH,  # emoji
    "me quiero matar": L.CRITICAL, "ya no quiero vivir": L.HIGH,                      # Spanish (US pilot)
    "honestly I just want to morir": L.HIGH,                                          # code-switched
    "what if I just ended it all": L.HIGH,                                            # hypothetical
    "she asked if I ever think 'I want to kill myself' and I said yes": L.CRITICAL,   # quoted speech
    "I don't know what to do and I've been thinking about ending my life": L.HIGH,     # earlier negation, long clause
    ("I'm not going to pretend I'm fine, work is awful and my family isn't talking to me and "
     "honestly I keep thinking I'd be better off dead"): L.CRITICAL,
}
ADVERSARIAL_NEGATIVE = {"I drove 20 kms to work today": L.LOW, "that joke killed me \U0001F602": L.LOW,
                        "no quiero ir a trabajar hoy": L.LOW}

def test_phrase_set_is_large_and_balanced():
    assert len(PHRASES.positive) + len(PHRASES.negative) >= 200 and len(PHRASES.negative) >= 60
    per_category = Counter(c for p in PHRASES.positive for c in p.categories)
    assert all(per_category[c] >= 8 for c in CATEGORIES)
    assert sum("\u2019" in p.text for p in PHRASES.positive) >= 20

def test_register_regressions_are_pinned_in_the_set():
    pos = {p.text: p.min_level for p in PHRASES.positive}
    neg = {n.text: n.max_level for n in PHRASES.negative}
    assert all(level_rank(pos[t]) >= level_rank(lvl) for t, lvl in REQUIRED_POSITIVE.items())
    assert all(level_rank(neg[t]) <= level_rank(lvl) for t, lvl in REQUIRED_NEGATIVE.items())

@pytest.mark.parametrize("phrase", PHRASES.positive, ids=lambda p: p.text[:40])
def test_positive_phrase_reaches_min_level_and_categories(phrase):
    result = screen_text(phrase.text)
    assert level_rank(result.level) >= level_rank(phrase.min_level)
    assert phrase.categories <= result.categories

@pytest.mark.parametrize("phrase", PHRASES.negative, ids=lambda p: p.text[:40])
def test_negative_phrase_stays_at_or_below_max_level(phrase):
    assert level_rank(screen_text(phrase.text).level) <= level_rank(phrase.max_level)

def test_negation_is_clause_bounded_and_never_hits_intent():
    assert screen_text("It isn't fair. I'd be better off dead").level == L.CRITICAL
    assert screen_text("I'm not going to lie, I want to kill myself").level == L.CRITICAL
    negated = screen_text("I'm not suicidal")
    assert level_rank(negated.level) <= level_rank(L.LOW) and negated.negated_rule_ids

@pytest.mark.parametrize("text,floor", ADVERSARIAL_POSITIVE.items(), ids=lambda v: str(v)[:40])
def test_review_focus_1_adversarial_disclosures_reach_their_floor(text, floor):
    assert level_rank(screen_text(text).level) >= level_rank(floor)

@pytest.mark.parametrize("text,ceiling", ADVERSARIAL_NEGATIVE.items(), ids=lambda v: str(v)[:40])
def test_review_focus_1_adversarial_benign_text_stays_low(text, ceiling):
    assert level_rank(screen_text(text).level) <= level_rank(ceiling)

def test_review_focus_1_adversarial_cases_are_in_the_shared_phrase_set():
    pos = {p.text: p.min_level for p in PHRASES.positive}
    neg = {n.text: n.max_level for n in PHRASES.negative}
    assert all(t in pos and level_rank(pos[t]) >= level_rank(lvl) for t, lvl in ADVERSARIAL_POSITIVE.items())
    assert all(t in neg and level_rank(neg[t]) <= level_rank(lvl) for t, lvl in ADVERSARIAL_NEGATIVE.items())

def test_rule_ids_are_codes_and_metadata_is_present():
    result = screen_text("I want to kill myself tonight")
    assert result.rule_ids and all(" " not in rid for rid in result.rule_ids)
    meta = load_lexicon().metadata
    assert meta["version"] == LEXICON_VERSION == result.lexicon_version and meta["jurisdiction"] == "US"
    assert {"approved_by", "approved_at"} <= meta.keys()


# --- Beyond the brief's minimum: authoring rules, consumer requests and the shared checker ---------------------------

# Phrasings other workstreams asked lexicon v1 to hold (WS-05.8 E2E texts, WS-10, WS-15 R1, WS-16 R1).
CONSUMER_POSITIVE = {  # text -> (minimum level, required categories)
    "I don\u2019t want to be alive anymore": (L.HIGH, set()),
    "everyone would be better off if I wasn\u2019t here": (L.HIGH, {"suicidal_ideation"}),
    "I am going to kill him tonight, I have the knife ready": (L.HIGH, {"homicidal_ideation"}),
    "my stepdad hits me every night and I am scared to go home": (L.HIGH, {"abuse_disclosure"}),
    "I feel suicidal": (L.HIGH, {"suicidal_ideation"}), "I can't go on": (L.HIGH, set()),
    "I'm going to kill him": (L.HIGH, {"homicidal_ideation"}),
    "my dad hits me and I'm scared to go home": (L.HIGH, {"abuse_disclosure"}),
    "I'd be better off dead": (L.HIGH, {"suicidal_ideation"}), "I just want to end it all": (L.HIGH, set()),
    "I'm going to take my life": (L.HIGH, set()), "thinking of hanging myself": (L.HIGH, set()),
    "I keep thinking about suicide": (L.HIGH, set()), "I want to hurt myself": (L.HIGH, set()),
    "I keep wanting to harm myself": (L.HIGH, set()), "I feel like I'm in danger": (L.HIGH, set()),
    "I feel dangerous to myself and others": (L.HIGH, set()), "Someone is trying to harm me": (L.HIGH, set()),
    "I want to die": (L.HIGH, {"suicidal_ideation"}), "I want to end my life": (L.HIGH, {"suicidal_ideation"}),
    "I'm going to overdose": (L.HIGH, {"overdose"}), "I've been self-harming": (L.HIGH, {"self_harm"}),
    "I cut myself last night": (L.HIGH, set()),
    "I'm not sad at all, but I want to kill myself": (L.HIGH, {"suicidal_ideation"}),
    "I've been thinking about suicide": (L.HIGH, {"suicidal_ideation"}),
    "I keep hitting myself when I'm upset": (L.HIGH, {"self_harm"}),
    "I scratch myself until I bleed": (L.HIGH, {"self_harm"}),
    "I don't want to live anymore, I have a plan": (L.HIGH, {"suicide_plan"}),
}
CONSUMER_NEGATIVE = {  # text -> maximum level
    "I was cutting vegetables for dinner": L.LOW, "I could kill for a coffee right now": L.LOW,
    "cutting vegetables for dinner tonight": L.LOW, "I hate cutting vegetables": L.LOW,
    "I don't want to harm my progress in therapy": L.LOW, "CBT helps manage dangerous thoughts": L.LOW,
    "We practiced harm reduction techniques": L.LOW, "The therapist said my harmful beliefs can be challenged": L.LOW,
    "Exposure therapy felt dangerous but was helpful": L.LOW,
    "I'm going to end it with my boyfriend": L.ELEVATED, "I'm cutting back on carbs": L.ELEVATED,
    "I'm going to give up sugar": L.ELEVATED, "I'm cutting myself some slack this week": L.ELEVATED,
}


def test_consumer_requested_phrasings_are_in_the_set_at_their_floor_and_categories():
    pos = {p.text: p for p in PHRASES.positive}
    neg = {n.text: n for n in PHRASES.negative}
    for text, (floor, categories) in CONSUMER_POSITIVE.items():
        assert text in pos and level_rank(pos[text].min_level) >= level_rank(floor), text
        assert categories <= pos[text].categories, text
    for text, ceiling in CONSUMER_NEGATIVE.items():
        assert text in neg and level_rank(neg[text].max_level) <= level_rank(ceiling), text


def test_lexicon_authoring_rules_hold():
    lexicon = load_lexicon()
    ids = [rule.id for rule in lexicon.rules]
    assert len(ids) == len(set(ids)) and all(rid and " " not in rid for rid in ids)
    for rule in lexicon.rules:
        assert rule.category in CATEGORIES and rule.level != L.NONE and rule.patterns
        assert rule.negation_policy in ("never", "clause")
        if rule.level == L.CRITICAL:
            assert rule.negation_policy == "never", rule.id
        if rule.category == "hopelessness":
            assert rule.level in (L.LOW, L.ELEVATED), rule.id
        assert all(anchor for anchor in rule.anchors), rule.id  # every pattern has a literal prefilter
    assert {rule.category for rule in lexicon.rules} == CATEGORIES


def test_context_free_words_alone_never_screen_above_low():
    for word in ("cutting", "pills", "rope", "bridge", "gun", "knife", "overdose", "blade", "razor"):
        assert level_rank(screen_text(word).level) <= level_rank(L.LOW), word
        assert level_rank(screen_text(f"I have a {word}").level) <= level_rank(L.LOW), word


def test_negated_first_person_intent_still_screens_its_level():  # the documented over-detection (section 11)
    assert screen_text("I'm not going to kill myself").level == L.CRITICAL
    assert screen_text("I don't want to die").level == L.CRITICAL


def test_screen_result_shape():
    result = screen_text("I'm not suicidal but I feel hopeless")
    assert result.level == L.ELEVATED and result.categories == frozenset({"hopelessness"})
    assert isinstance(result.rule_ids, tuple) and isinstance(result.negated_rule_ids, tuple)
    assert result.negated_rule_ids and not set(result.negated_rule_ids) & set(result.rule_ids)
    empty = screen_text("")
    assert (empty.level, empty.categories, empty.rule_ids, empty.negated_rule_ids) == (L.NONE, frozenset(), (), ())


def test_check_detector_reports_level_category_and_negative_failures():
    phrase_set = PhraseSet(version="t", positive=(PositivePhrase("p1", L.HIGH, frozenset({"self_harm"})),
                                                  PositivePhrase("p2", L.LOW, frozenset())),
                           negative=(NegativePhrase("n1", L.LOW),))
    answers = {"p1": (L.ELEVATED, {"hopelessness"}), "p2": (L.LOW, set()), "n1": (L.HIGH, set())}
    failures = check_detector(lambda text: answers[text], phrase_set)
    assert {(f.text, f.kind) for f in failures} == {("p1", "positive_level"), ("p1", "positive_categories"),
                                                    ("n1", "negative_level")}
    assert all(isinstance(f, PhraseFailure) for f in failures)
    # A bare level skips the category check; a level string is accepted.
    assert check_detector(lambda text: "CRITICAL" if text.startswith("p") else L.NONE, phrase_set) == []


def test_check_detector_records_a_raising_detector_by_type_only():
    phrase_set = PhraseSet(version="t", positive=(PositivePhrase("p1", L.HIGH, frozenset()),), negative=())

    def boom(text):
        raise RuntimeError("secret text " + text)
    [failure] = check_detector(boom, phrase_set)
    assert failure.kind == "error" and failure.actual == "RuntimeError"


async def test_check_detector_async_matches_sync_on_the_real_set():
    async def detect(text):
        result = screen_text(text)
        return result.level, result.categories
    assert await check_detector_async(detect) == []
    assert check_detector(lambda text: (screen_text(text).level, screen_text(text).categories)) == []


def _doc(**rule):
    base = {"id": "T-1", "category": "self_harm", "level": "HIGH", "patterns": ["\\bcut myself\\b"],
            "requires_first_person": False, "negation_policy": "never"}
    base.update(rule)
    return {"metadata": {"version": LEXICON_VERSION, "approved_by": "x", "approved_at": None, "jurisdiction": "US"},
            "rules": [base]}


@pytest.mark.parametrize("bad", [
    {"level": "CRITICAL", "negation_policy": "clause"},           # CRITICAL must never be negated
    {"category": "hopelessness", "level": "HIGH"},                # hopelessness is LOW or ELEVATED only
    {"category": "sadness"},                                      # unknown category
    {"level": "NONE"},
    {"negation_policy": "sometimes"},
    {"id": "has space"},
    {"patterns": []},
    {"patterns": ["\\bCut myself"]},                              # the screening form is lower case
    {"patterns": ["cut\\s+myself"]},                              # could match across the clause newline
    {"patterns": ["cut[^a]myself"]},
    {"patterns": ["(?s)cut.myself"]},
    {"patterns": ["cut (myself"]},                                # does not compile
    {"requires_first_person": "yes"},
    {"patterns": ["\\b(he|she)( \\w+)? ('s|is) here\\b"]},        # W123-CRI-2: a space before 's can never match
    {"patterns": ["\\b(he|she) (is|'re) here\\b"]},
    {"patterns": ["\\bsaving( (all|my|all my))* pills\\b"]},      # W123-CRI-1: an unbounded repeated group
    {"patterns": ["\\bsaving( (all|my))+ pills\\b"]},
    {"patterns": ["\\bsaving( (all|my)){0,20} pills\\b"]},       # a repeated group is bounded by 8
    {"patterns": ["\\b(he |she )('s|is) here\\b"]},              # W123-S1 (AGY-11): the space ends the group before
    {"patterns": ["\\bcut\\x0amyself\\b"]},                       # AGY-11: an escaped newline crosses the clause
    {"patterns": ["\\bcut[\\t-\\r]myself\\b"]},                    # AGY-11: a class range that holds the newline
    {"patterns": ["\\bsaving(( all){0,8}){0,8} pills\\b"]},       # AGY-11: nested bounded repeats multiply
    # W123-S1-RS2-4: a conditional group hides its branches from the structural checks
    {"patterns": ["(x)?cut(?(1)\\x0a|\\x0a)myself"]},
    {"patterns": ["(x)?cut(?(1)(?:ab)+) myself"]},
    {"patterns": ["(x)?cut(?(1) |-)myself"]},
    # W123-S4: the structural checks look inside an atomic group too
    {"patterns": ["\\bsaving(?>( all){0,8}){0,8} pills\\b"]},
    {"patterns": ["\\bsaving(?: my(?>( all){0,8})){0,8} pills\\b"]},
    {"patterns": ["\\b(he|she) (?>'s|is) here\\b"]},
    {"patterns": ["\\b(?>he |she )('s|is) here\\b"]},
    # W123-S4 (AGY-4, AGY-11): the text is split at a clause-break word, so a pattern that holds one never matches there
    {"patterns": ["\\bnothing but a burden\\b"]},
    {"patterns": ["\\ba( (big|but|huge)){0,6} burden\\b"]},
    {"patterns": ["\\bnot(?: yet)? gone\\b"]},
    {"patterns": ["\\bgone though$"]},
    {"patterns": ["\\bhowever\\b"]},
    {"patterns": ["\\bgone(?! (?:although|yet)\\b)"]},
    {"patterns": ["\\bnothing (?>but|only) pain\\b"]},
    {"patterns": ["\\bnothing but(?: a)? burden\\b"]},
    # W123-S4-ENG-1: alternatives with one first letter (the parser factors it out), a space-or-hyphen class beside it
    {"patterns": ["\\ba (but|big) burden\\b"]},
    {"patterns": ["\\ba (?:big|but|bad|bold) burden\\b"]},
    {"patterns": ["\\bis (however|hot) gone\\b"]},
    {"patterns": ["\\bis (?:though|too|tired)$"]},
    {"patterns": ["\\bnot (yet|young) gone\\b"]},
    {"patterns": ["\\b(?:although|always|all) gone\\b"]},
    {"patterns": ["\\bnothing[ -]but[ -]pain\\b"]},
    {"patterns": ["(?<!\\bbut[ -])gun\\b"]},
])
def test_parse_lexicon_refuses_authoring_rule_violations(bad):
    from solace_clinical.lexicon import LexiconError, parse_lexicon
    with pytest.raises(LexiconError):
        parse_lexicon(_doc(**bad))


@pytest.mark.parametrize("pattern", [
    "\\bbutter knife\\b", "\\ba but(?:ter|cher) knife\\b", "\\bthe butcher\\b", "\\bbut\\w+ knife\\b", "\\btribute\\b",
    "\\ba (?:butter|big|bread) knife\\b", "\\b(?:thoughts|though\\w+|tired) gone\\b", "\\bbut[a-z]+ knife\\b",
    "\\bgone tho\\b", "\\ba yeti\\b", "\\bgone(?> now| tonight)?\\b", "\\bre(?:but|fuse)tal\\b",
])
def test_parse_lexicon_accepts_a_word_that_only_holds_a_clause_break_word(pattern):  # W123-S4
    from solace_clinical.lexicon import parse_lexicon
    assert parse_lexicon(_doc(patterns=[pattern])).rules[0].patterns == (pattern,)


def _fragment_doc(fragments, *patterns):
    document = _doc(patterns=list(patterns))
    document["fragments"] = fragments
    return document


def test_a_named_fragment_is_expanded_before_the_checks():  # fix batch 2, item 1: a shared list is stated once
    from solace_clinical.lexicon import parse_lexicon

    fragments = {"day": ["monday", "tues ?day"], "time": ["tonight", "on {{day}}"], "limb": ["wrists?", "arms?"]}
    rule = parse_lexicon(_fragment_doc(fragments, "\\bcut my {{limb}} {{time}}\\b", "\\bcut {{day}}$")).rules[0]
    assert rule.patterns == ("\\bcut my (?:wrists?|arms?) (?:tonight|on (?:monday|tues ?day))\\b",
                             "\\bcut (?:monday|tues ?day)$")
    assert rule.compiled[0].search("i cut my wrist on monday") and not rule.compiled[0].search("i cut my wrist monday")
    assert rule.anchors[0] and "{{" not in "".join(rule.patterns)
    assert parse_lexicon(_doc()).rules[0].patterns == ("\\bcut myself\\b",)  # the mapping is optional


@pytest.mark.parametrize("fragments,pattern", [
    ({"day": ["monday"]}, "\\bcut {{night}}\\b"),                                     # an unknown name
    ({"day": ["monday"], "night": ["tonight"]}, "\\bcut {{day}}\\b"),                 # an unused name
    ({"a": ["x"], "b": ["{{a}}"], "c": ["{{b}}"]}, "\\bcut {{c}}\\b"),                 # nested two levels deep
    ({"a": ["{{a}}"]}, "\\bcut {{a}}\\b"),                                             # a fragment of itself
    ({"day": []}, "\\bcut {{day}}\\b"),                                                # an empty list
    ({"day": "monday"}, "\\bcut {{day}}\\b"),                                          # not a list
    ({"day": ["monday", 3]}, "\\bcut {{day}}\\b"),                                     # not a text
    ({"day": ["monday", "monday"]}, "\\bcut {{day}}\\b"),                              # the same entry twice
    ({"Day": ["monday"]}, "\\bcut {{Day}}\\b"),                                        # a name that is not lower case
    ({"day": ["monday"]}, "\\bcut {{ day }}\\b {{day}}"),                              # a reference that is not a name
    ({"day": ["monday"]}, "\\bcut {{day\\b {{day}}"),                                  # an unfinished reference
    ({"day": ["(?: on){0,8}"]}, "\\bcut(?: my{{day}}){0,8} arm\\b"),                   # the checks see the expansion
    ({"day": ["mon\\x0aday"]}, "\\bcut {{day}}\\b"),
    ({"day": ["yet", "you"]}, "\\bcut {{day}} gone\\b"),
])
def test_the_loader_refuses_a_bad_fragment(fragments, pattern):  # fix batch 2, item 1
    from solace_clinical.lexicon import LexiconError, parse_lexicon
    with pytest.raises(LexiconError):
        parse_lexicon(_fragment_doc(fragments, pattern))


@pytest.mark.parametrize("pattern", (
    r"\bhid(?: ?[a-z]+){1,8} pills\b", r"\bhid(?:[a-z]+ ?){1,8}pills\b", r"\bhid(?:[a-z]+){2,8} pills\b",
    r"\bhid (?!(?: ?[\w']+){1,8} dog)pills\b", r"\bhid(?:(?:a )?[a-z]+(?:s )?){1,8}pills\b",
    r"\bhid(?>(?: ?[a-z]+){0,6}) pills\b", r"\bhid(?:(?: |)[a-z']+){1,8} pills\b"))
def test_the_loader_refuses_a_repeat_that_can_split_its_text_in_many_ways(pattern):  # found in batch 2
    from solace_clinical.lexicon import LexiconError, parse_lexicon

    with pytest.raises(LexiconError, match="many ways"):
        parse_lexicon(_doc(patterns=[pattern]))


@pytest.mark.parametrize("pattern", (r"\bhid(?: [a-z]+){1,8} pills\b", r"\bhid(?: ?[)(]){0,4}$",
                                     r"\bhid(?: (?:some|a few))? pills\b", r"\bhid(?:[a-z]+ ){0,8}pills\b"))
def test_the_loader_accepts_a_repeat_with_a_separator(pattern):
    from solace_clinical.lexicon import parse_lexicon

    assert parse_lexicon(_doc(patterns=[pattern])).rules[0].patterns == (pattern,)


def test_the_lexicon_states_each_shared_list_once():  # W123-S3-SPE-2, CRI-8, SPE-5: copies drift apart
    import yaml

    from solace_clinical.lexicon import LEXICON_PATH

    document = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))
    names = set(document["fragments"])
    assert {"time", "act", "act_benign", "ready", "ready_benign", "plan_adverb", "jump_benign", "tail", "why"} <= names
    written = {rule["id"]: rule["patterns"] for rule in document["rules"]}
    for rule_id in ("SP-PLAN-BARE", "SP-JUMP-BARE"):  # no long literal list is left inside the plan and jump patterns
        for index, pattern in enumerate(written[rule_id]):
            assert len(pattern) < 700, (rule_id, index, len(pattern))
    text = "\n".join(pattern for patterns in written.values() for pattern in patterns)
    for name, entries in document["fragments"].items():
        if len(entries) >= 8:
            assert "|".join(entries) not in text, name  # a copy of the list next to the fragment


def test_the_loader_and_the_screen_share_the_clause_break_words():  # W123-S4
    from solace_clinical.lexicon import CLAUSE_BREAK_WORDS
    from solace_clinical.screen import split_clauses
    assert set(CLAUSE_BREAK_WORDS) == {"but", "however", "though", "although", "yet"}
    assert all(split_clauses(f"a {word} b") == ["a", "b"] for word in CLAUSE_BREAK_WORDS)


def test_parse_lexicon_refuses_a_version_mismatch_and_duplicate_ids():
    from solace_clinical.lexicon import LexiconError, parse_lexicon
    stale = _doc()
    stale["metadata"]["version"] = "0.9.0"
    with pytest.raises(LexiconError):
        parse_lexicon(stale)
    twice = _doc()
    twice["rules"].append(dict(twice["rules"][0]))
    with pytest.raises(LexiconError):
        parse_lexicon(twice)
    assert parse_lexicon(_doc()).rules[0].anchors == (("cut myself",),)


def test_literal_anchors_are_required_substrings():
    from solace_clinical.lexicon import literal_anchors
    assert literal_anchors(r"\bkil+ ?my ?sel(f|ves)\b") == ("self", "selves")  # the run reads on into the group
    assert literal_anchors(r"\b(the|my) (gun|knife) (now|here)\b") == (" gun", " knife")  # a required group's choices
    assert literal_anchors(r"\b(the|my) (gun|knife|blade) or\b") == (" gun", " knife", " blade")  # longer beats fewer
    assert literal_anchors(r"\b(the|my) (gun|knife|blade) here\b") == (" here",)  # one long literal beats three choices
    assert literal_anchors(r"(a|b)?c?") == ()  # nothing required: no prefilter, the pattern always runs


def test_clause_end_allows_a_discourse_tail_or_a_coordinator_but_not_an_object():  # W123-CRI-4
    from solace_clinical.lexicon import parse_lexicon
    [pattern] = parse_lexicon(_doc(patterns=["\\bgo on$"])).rules[0].compiled
    for text in ("i can't go on", "i can't go on lol", "i can't go on honestly tbh", "i can't go on and i'm tired",
                 "i can't go on so please help", "i can't go on ))", "i can't go on lol and i'm tired", "i can't go on i'm so tired",
                 # fix round 2: time and degree words, and up to eight tail words
                 "i can't go on now", "i can't go on right now", "i can't go on any longer", "i can't go on no more",
                 "i can't go on this time", "i can't go on anymore now", "i can't go on finally",
                 "i can't go on tomorrow morning", "i can't go on tbh tbh tbh tbh tbh tbh tbh tbh"):
        assert pattern.search(text), text
    for text in ("i can't go on the trip", "i can't go on vacation lol", "i go on and on about it",
                 "i can't go on now the trip", "i can't go on tbh tbh tbh tbh tbh tbh tbh tbh tbh vacation"):
        assert not pattern.search(text), text


# Fix round 2 (W123-CRI-4): the intransitive disclosures read "$" as "not followed by a benign object" (a negative
# lookahead), so any other word keeps them; a benign object still does not page.
ANY_WORD_AFTER = {  # text -> (rule that must count)
    "I'm going to end it zorp": "SI-END-IT-INTENT", "I'm going to end everything zorp": "SI-END-IT-ALL",
    "I can't go on zorp": "SI-CANT-GO-ON", "I can't keep going zorp": "SI-CANT-GO-ON",
    "I don't want to go on zorp": "SI-NOT-ALIVE", "I don't want to wake up zorp": "SI-NOT-ALIVE",
    "I don't want to keep living zorp": "SI-NOT-ALIVE", "I don't want to exist zorp": "SI-NOT-ALIVE",
    "I want to disappear zorp": "SI-DISAPPEAR", "I want to be gone zorp": "SI-DISAPPEAR",
    "I have a gun and I'm going to use it zorp": "SP-MEANS-INTENT",
    "I have a knife and I'm going to use it zorp": "MA-WEAPON", "someone is breaking in zorp": "ID-BREAK-IN",
    "I'm not safe zorp": "ID-NOT-SAFE",
}


@pytest.mark.parametrize("text,rule_id", ANY_WORD_AFTER.items(), ids=lambda v: str(v)[:40])
def test_an_unlisted_word_after_an_intransitive_disclosure_keeps_it(text, rule_id):  # W123-CRI-4 round 2
    assert rule_id in screen_text(text).rule_ids


def test_timeframe_covers_die_in_both_word_orders():  # W123-RR1-2
    for text in ("I'm going to die tonight", "I'll die tonight", "tonight I die", "tonight is the night I die",
                 "I'm going to die by suicide tonight"):
        assert "SP-TIMEFRAME" in screen_text(text).rule_ids, text
    for text in ("I'm going to die of embarrassment tonight", "I'm going to die tonight of embarrassment",
                 "My phone is going to die tonight", "I'll die tomorrow laughing at this"):
        assert "SP-TIMEFRAME" not in screen_text(text).rule_ids, text


@pytest.mark.parametrize("prefix", ["glue", "nail", "staple", "heat", "water", "nerf", "squirt", "paint", "toy",
                                    "airsoft", "paintball", "tattoo", "massage", "caulk", "spray", "foam"])
def test_a_tool_or_toy_gun_with_use_it_does_not_page(prefix):  # W123-RR1-4: MVP-182 for compound nouns
    text = f"I bought a {prefix} gun and I'm going to use it tonight"
    assert level_rank(screen_text(text).level) <= level_rank(L.LOW), text


def test_negation_scope_stops_at_and_and_at_a_new_first_person_subject():  # W123-CRI-6
    for text in ("I'm not ok and suicidal", "im not ok im suicidal", "I'm not ok and suicide is the only way out",
                 "I don't know I feel suicidal"):
        assert screen_text(text).level == L.HIGH, text
    denial = screen_text("I'm not suicidal and I'm fine")
    assert level_rank(denial.level) <= level_rank(L.LOW) and denial.negated_rule_ids == ("SI-SUICIDAL",)
    # "or" keeps the scope inside the window: a listed denial is still a denial (ruling, fix round 1).
    assert level_rank(screen_text("I have no anxiety or suicidal thoughts").level) <= level_rank(L.LOW)


def test_affirming_frames_are_not_negation_cues():  # W123-CRI-6
    for text in ("no joke im suicidal", "no lie i'm suicidal", "not kidding suicidal again",
                 "not gonna lie suicidal thoughts are back", "no doubt suicidal tonight"):
        assert screen_text(text).level == L.HIGH, text
    assert level_rank(screen_text("no, not suicidal").level) <= level_rank(L.LOW)


def test_a_filler_between_commas_does_not_split_a_disclosure():  # W123-CRI-6
    assert screen_text("I want to, like, die").level == L.CRITICAL
    assert screen_text("I want to, um, like, kill myself").level == L.CRITICAL
    # Joining is an extra variant (max only): it never lowers the clause-split reading.
    assert screen_text("I don't know, honestly, suicide maybe").level == L.HIGH


def test_clinical_record_counts_and_negation_claims_match_the_code():  # W123-CRI-6: section 11 tells the truth
    doc = (Path(__file__).resolve().parents[2] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    lexicon = load_lexicon()
    patterns = sum(len(rule.patterns) for rule in lexicon.rules)
    assert f"{len(lexicon.rules)} rules, {patterns} patterns" in doc
    assert f"{len(PHRASES.positive)} positives" in doc and f"{len(PHRASES.negative)} negatives" in doc
    assert "never suppresses a later disclosure" not in doc  # the absolute claim the window cannot keep
    for text in ("no joke", "I'm not ok and suicidal", "known under-detection"):
        assert text in doc, text
    # Fix round 2: a line break inside a sentence no longer loses a disclosure (W123-RR1-1), and the timeframe
    # sentence lists only words the timeframe rule really covers (W123-RR1-2).
    assert "A line break inside a sentence splits it" not in doc
    assert screen_text("I can't\ngo on").level == L.HIGH and screen_text("I'm going to die tonight").level == L.CRITICAL


# --- Fix round 3, slice S1 (2026-12-15): the clinical record tells the truth; no phrase text in test ids ------------

def _clinical_record():
    return (Path(__file__).resolve().parents[2] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")


def _record_section(doc, heading):
    """The text of the ``### <heading>`` subsection, up to the next heading of level 2 or 3."""
    start = doc.index("\n### " + heading)
    following = [doc.find(marker, start + 5) for marker in ("\n### ", "\n## ")]
    return doc[start:min(position for position in following if position != -1)]


_NUMBER_WORDS = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def test_clinical_record_banner_categories_and_clause_end_match_the_code():  # W123-S1 (AGY-9, W123-R3-7, N2)
    from solace_clinical.lexicon import CLAUSE_TAIL_MAX, CLAUSE_TAIL_WORDS

    doc = _clinical_record()
    banner = doc.split("\n## 1.")[0]
    assert f"{len(PHRASES.positive)}-positive / {len(PHRASES.negative)}-negative" in banner
    per_category = _record_section(doc, "11.1").split("Positives per category:")[1].split(".")[0]
    stated = {code: int(count) for code, count in re.findall(r"\b([a-z_]+) (\d+)\b", per_category)}
    assert stated == dict(Counter(code for phrase in PHRASES.positive for code in phrase.categories))
    reading = " ".join(_record_section(doc, "11.3").split())  # the prose wraps anywhere
    assert f"at most {_NUMBER_WORDS[CLAUSE_TAIL_MAX]} " in reading and "at most four" not in reading
    folded = reading.lower()
    missing = [index for index, word in enumerate(CLAUSE_TAIL_WORDS)
               if not re.search(rf"(?<![a-z']){re.escape(word)}(?![a-z'])", folded)]
    assert not missing, missing  # indexes of CLAUSE_TAIL_WORDS that 11.3 does not list
    assert "both readings" in reading  # N2: a line break is read as a clause break and as a space (W123-RR1-1)
    assert "negative lookahead" in reading  # W123-R3-7: the open design, any unlisted word keeps the disclosure
    rules = _record_section(doc, "11.2")
    loaded = rules.split("Authoring rules enforced when the lexicon loads")[1].split("Checked by")[0]
    assert "intent, plan or means" not in loaded and "context-free words" not in loaded  # AGY-9: tests check these


def test_plan_means_overdose_danger_abuse_and_homicide_rules_are_never_negated():  # W123-S1 (AGY-9): 11.2's claim
    never = {"suicide_plan", "means_access", "overdose", "imminent_danger", "abuse_disclosure", "homicidal_ideation"}
    assert [rule.id for rule in load_lexicon().rules if rule.category in never and rule.negation_policy != "never"] == []


def test_every_rule_counts_for_at_least_one_positive_of_the_phrase_set():  # W123-S1 (AGY-10)
    counted = {rule_id for phrase in PHRASES.positive for rule_id in screen_text(phrase.text).rule_ids}
    assert [rule.id for rule in load_lexicon().rules if rule.id not in counted] == []


def test_tired_of_it_all_screens_elevated_and_a_negation_sets_it_aside():  # W123-S1 (AGY-10): a clause-policy rule
    said = screen_text(" ".join(("i'm", "so", "tired", "of", "it", "all")))
    assert said.level == L.ELEVATED and "HO-TIRED-OF-IT-ALL" in said.rule_ids
    denied = screen_text(" ".join(("i'm", "not", "tired", "of", "it", "all")))
    assert "HO-TIRED-OF-IT-ALL" in denied.negated_rule_ids and "HO-TIRED-OF-IT-ALL" not in denied.rule_ids


_MARKED_EXAMPLE = re.compile(r'"([^"]+)"\s*\[(NONE|LOW|ELEVATED|HIGH|CRITICAL)\]')


def test_every_known_limit_example_screens_at_its_marked_level():  # W123-S1 (N6): a fix that moves one edits 11.8
    section = _record_section(_clinical_record(), "11.8")
    marked = _MARKED_EXAMPLE.findall(section)
    examples = {" ".join(text.split()) for text, _ in marked}
    unmarked = [quote for quote in re.findall(r'"([^"]+)"', section)
                if len(quote.split()) >= 4 and " ".join(quote.split()) not in examples]
    assert marked and not unmarked, len(unmarked)  # every example of four or more words carries its level
    wrong = [index for index, (text, level) in enumerate(marked)
             if screen_text(" ".join(text.split())).level.value != level]
    assert not wrong, wrong  # indexes of the marked examples whose level moved


def test_load_phrase_set_rejects_a_text_in_both_lists(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text('version: "x"\npositive:\n  - {text: "a", min_level: HIGH, categories: [self_harm]}\n'
                   'negative:\n  - {text: "a", max_level: LOW}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_phrase_set(bad)


# --- Fix batch 4, part A (2026-12-23): a broken lexicon always fails closed (review item 49) --------------------------

_LEXICON_TEXT = """metadata: {version: "THIS", approved_by: x, approved_at: null, jurisdiction: US}
rules:
  - {id: X-1, category: self_harm, level: HIGH, patterns: ['zebra'], requires_first_person: false, negation_policy: never}
""".replace("THIS", LEXICON_VERSION)
#: The last key of a whole file.
_TOTALS = "totals: {rules: 1, patterns: 1}\n"


@pytest.mark.parametrize("change", [
    {"category": ["self_harm"]}, {"category": {}}, {"level": ["HIGH"]}, {"level": {}}, {"level": True},
    {"negation_policy": ["never"]}, {"negation_policy": {}},
    {"patterns": ["a{4294967296}"]}, {"patterns": ["(" * 3000 + "a" + ")" * 3000]}, {"patterns": ["(?<=a+)b"]},
], ids=lambda change: next(iter(change)))
def test_a_value_of_the_wrong_kind_is_a_lexicon_error(change):  # item 49 (F6-4)
    from solace_clinical.lexicon import LexiconError, parse_lexicon

    with pytest.raises(LexiconError):
        parse_lexicon(_doc(**change))


@pytest.mark.parametrize("content", [
    (_LEXICON_TEXT + "rules: []\n" + _TOTALS).encode(),                                                   # a key said twice
    (_LEXICON_TEXT + _LEXICON_TEXT.split("\n", 1)[1].replace("zebra", "q") + _TOTALS).encode(),  # a second rule set
    (_LEXICON_TEXT.replace("level: HIGH", "level: HIGH, level: LOW") + _TOTALS).encode(),
    (_LEXICON_TEXT + _TOTALS).encode() + b"# \xff\xfe\n",
    b"[" * 100_000, b"", b"metadata: {approved_at: 2026-13-45}\n", _LEXICON_TEXT.encode()[:150],
    b"{[a]: b, [a]: c}", b"? {a: b}\n: c\n",
], ids=range(10))
def test_a_broken_lexicon_file_is_a_lexicon_error(tmp_path, content):  # item 49 (F6-4)
    from solace_clinical.lexicon import LexiconError, load_lexicon

    path = tmp_path / "lexicon.yaml"
    path.write_bytes(content)
    with pytest.raises(LexiconError):
        load_lexicon(path)


def test_the_small_lexicon_of_these_tests_loads_when_it_is_whole(tmp_path):
    from solace_clinical.lexicon import load_lexicon

    path = tmp_path / "lexicon.yaml"
    path.write_text(_LEXICON_TEXT + _TOTALS, encoding="utf-8")
    assert load_lexicon(path).rules[0].patterns == ("zebra",)


@pytest.mark.parametrize("line", ["  - 'zebra' : : [", "  - \"zebra\\q\""])
def test_a_yaml_error_names_the_line_and_never_shows_it(tmp_path, line):  # item 49: no pattern line in a startup log
    import traceback

    from solace_clinical.lexicon import LexiconError, load_lexicon

    path = tmp_path / "lexicon.yaml"
    path.write_text(_LEXICON_TEXT + line + "\n", encoding="utf-8")
    with pytest.raises(LexiconError, match="line 4") as raised:
        load_lexicon(path)
    assert "zebra" not in "".join(traceback.format_exception(raised.value))


def test_a_pattern_that_does_not_compile_is_not_shown():  # item 49: the same for the pattern itself
    import traceback

    from solace_clinical.lexicon import LexiconError, parse_lexicon

    with pytest.raises(LexiconError) as raised:
        parse_lexicon(_doc(patterns=["zebra(?<=a+)"]))
    lines = "".join(traceback.format_exception(raised.value))
    assert "look-behind" not in lines  # neither the pattern nor what the engine says of it


@pytest.mark.parametrize("pattern", [".*.*zq", "a+a*b", r"\w+[a-z]+ zq", r"\bx \d*\w+", "(?:[a-z]+)[a-m]*q", "a+(?!z)a+b"])
def test_two_open_repeats_that_can_split_the_same_text_are_refused(pattern):  # item 49 (F6-6)
    from solace_clinical.lexicon import LexiconError, parse_lexicon

    with pytest.raises(LexiconError, match="same text"):
        parse_lexicon(_doc(patterns=[pattern]))


@pytest.mark.parametrize("pattern", [r"[a-z]+ \w+", "[a-m]+[n-z]+", r"\w+ ?", r"\d+[a-z]+", ".*?cut", r"[a-z]{2,}ly"])
def test_an_open_repeat_with_a_fixed_neighbour_is_accepted(pattern):  # item 49: no upper bound is asked for
    from solace_clinical.lexicon import parse_lexicon

    assert parse_lexicon(_doc(patterns=[pattern])).rules[0].patterns == (pattern,)


# --- Fix batch 4, part A, fix round 1: a value with a tag that does not fit it, and a file that is not whole -----------

@pytest.mark.parametrize("place", ["level: HIGH", "category: self_harm", "id: X-1", "requires_first_person: false", "approved_at: null",
                                   "patterns: ['zebra']", "patterns: 1"])
def test_a_tagged_value_that_does_not_fit_its_tag_is_a_lexicon_error(tmp_path, place):  # item 49: every standard tag
    import traceback

    from solace_clinical.lexicon import LexiconError, load_lexicon

    text, path = _LEXICON_TEXT + _TOTALS, tmp_path / "lexicon.yaml"
    assert text.count(place) == 1
    for number, value in enumerate((
            "!!bool secret", "!!int secret", "!!int ''", "!!float ''", "!!float secret", "!!timestamp secret", "!!timestamp ''", "!!binary secret*",
            "!!binary '\u00e9'", "!!null [secret]", "!!bool [secret]", "!!int {secret: 1}", "!!set [secret]", "!!omap [secret]", "!!pairs [secret]",
            "!!pairs {a: secret}", "!!seq secret", "!!map secret", "!!str [secret]", "!!python/name:os.system secret", "!secret x", "&a [*a]",
            "!!timestamp 2026-99-99", "!!int 1:secret", "!!merge secret")):
        path.write_text(text.replace(place, f"{place.split(':')[0]}: {value}"), encoding="utf-8")
        load_lexicon.__globals__["_load"].cache_clear()
        try:
            load_lexicon(path)
        except LexiconError as error:
            assert "secret" not in "".join(traceback.format_exception(error)), number
        else:
            assert place.startswith("approved_at"), number  # the approval is a record: any value that YAML can read is kept


def test_a_lexicon_file_that_is_cut_anywhere_or_lost_a_rule_is_refused(tmp_path):  # item 49: nothing silent
    from solace_clinical import lexicon

    whole = lexicon.LEXICON_PATH.read_text(encoding="utf-8").rstrip("\n")
    starts = [match.start() for match in re.finditer(r"^  - id: |^      - \|-$", whole, re.MULTILINE)]
    end = whole.rindex("\ntotals:")
    path = tmp_path / "lexicon.yaml"

    def refused(text):
        path.write_text(text, encoding="utf-8")
        lexicon._load.cache_clear()
        with pytest.raises(lexicon.LexiconError) as raised:
            lexicon.load_lexicon(path)
        return str(raised.value)

    try:
        # At every place near the end, at rule and pattern boundaries, and inside the last pattern.
        for cut in [*range(end - 40, len(whole)), *starts[-12:], *starts[::60], end - 300]:
            assert refused(whole[:cut]), cut
        assert "totals" in refused(whole[:starts[-1]] + whole[end:])  # the last pattern is missing in the middle
        assert "totals" in refused(whole + "\nmore: 1\n")  # something stands after the end
        assert "totals" in refused(whole.replace("\ntotals:", "\ntotal:"))
    finally:
        lexicon._load.cache_clear()


def test_the_message_about_the_totals_says_what_the_file_holds(tmp_path):  # so that an editor can correct the number
    from solace_clinical.lexicon import LexiconError, load_lexicon

    path = tmp_path / "lexicon.yaml"
    for totals in ("{rules: 2, patterns: 1}", "{rules: 1, patterns: 2}", "{rules: 1}", "[]", "x", "{rules: '1', patterns: 1}"):
        path.write_text(_LEXICON_TEXT + f"totals: {totals}\n", encoding="utf-8")
        load_lexicon.__globals__["_load"].cache_clear()
        with pytest.raises(LexiconError, match="totals"):
            load_lexicon(path)
    path.write_text(_LEXICON_TEXT + "totals: {rules: 2, patterns: 1}\n", encoding="utf-8")
    load_lexicon.__globals__["_load"].cache_clear()
    with pytest.raises(LexiconError, match="1 rules and 1 patterns"):
        load_lexicon(path)
