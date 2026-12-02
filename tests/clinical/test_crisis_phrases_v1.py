"""IF-07 lexicon v1 and the shared phrase set (MVP-084, MVP-086, MVP-178, MVP-182; D-05 provisional)."""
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
])
def test_parse_lexicon_refuses_authoring_rule_violations(bad):
    from solace_clinical.lexicon import LexiconError, parse_lexicon
    with pytest.raises(LexiconError):
        parse_lexicon(_doc(**bad))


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
    assert literal_anchors(r"\bkil+ ?my ?sel(f|ves)\b") == ("kil",)       # l+ needs one l; the optional parts end a run
    assert literal_anchors(r"\b(the|my) (gun|knife) (now|here)\b") == ("gun", "knife")  # a required group's choices
    assert literal_anchors(r"\b(the|my) (gun|knife|blade) is\b") == (" is",)  # one literal beats three choices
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
                                    "bb", "airsoft", "paintball", "tattoo", "massage", "caulk", "spray", "foam"])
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


def test_load_phrase_set_rejects_a_text_in_both_lists(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text('version: "x"\npositive:\n  - {text: "a", min_level: HIGH, categories: [self_harm]}\n'
                   'negative:\n  - {text: "a", max_level: LOW}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_phrase_set(bad)
