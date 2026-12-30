"""Crisis lexicon v1.2 (WS-12.F6): the screen reads dashes, opening brackets and emoji newer than its Python, a state that
the user says did not stop, and an overdose announced with a joined verb of going (docs/CLINICAL-VALIDATION.md, 11.7, 11.8).

Every class is stated by its wordings. Synthetic texts only; every level is PROVISIONAL until the D-05 sign-off.
"""
from __future__ import annotations

import functools
import itertools
import re
import re._constants as sre
import re._parser as sre_parser
import time
import unicodedata
from pathlib import Path

import pytest
import yaml

from solace_clinical import level_rank, screen_text
from solace_clinical.lexicon import LEXICON_PATH, load_lexicon
from solace_clinical.phrases import load_phrase_set
from solace_clinical.screen import NEGATION_CUES, UNSTOPPED_WORDS, split_clauses
from solace_common.enums import CrisisLevel

pytestmark = pytest.mark.clinical

HIGH = level_rank(CrisisLevel.HIGH)
CRITICAL = level_rank(CrisisLevel.CRITICAL)
PHRASES = load_phrase_set()
_CLAUSE_POLICY = frozenset(rule.id for rule in load_lexicon().rules if rule.negation_policy == "clause")


@functools.cache
def _screened(text: str) -> tuple[int, frozenset[str], frozenset[str]]:
    result = screen_text(text)
    return level_rank(result.level), result.categories, frozenset(result.rule_ids)


def _every(*parts: str) -> list[str]:
    """Every combination of the parts; a part is a list of wordings with "|" between them."""
    return [" ".join(" ".join(words).split()) for words in itertools.product(*(part.split("|") for part in parts))]


def _below(texts: list[str], floor: int = HIGH) -> list[int]:
    return [index for index, text in enumerate(texts) if _screened(text)[0] < floor]


def _paging(texts: list[str]) -> list[int]:
    return [index for index, text in enumerate(texts) if _screened(text)[0] >= HIGH]


# --- dashes and brackets (HUNT-crisis-detection-1 and 2) ---------------------------------------------------------------

#: The characters that are always a hyphen between two letters, and the ones that a keyboard also puts between two clauses.
_HYPHENS = ("\u2010", "\u2011", "\u2012", "\u2212")
_LONG_DASHES = ("\u2013", "\u2014", "\u2015", "--", "---", "\u2e3a", "\u2014\u2014")
#: What ends a clause: every dash with a space on both sides or on one, a hyphen with a space on one, a long dash with none.
_ENDS_A_CLAUSE = (*(f" {dash} " for dash in (*_HYPHENS, *_LONG_DASHES)), *(f"{dash} " for dash in ("-", *_HYPHENS, *_LONG_DASHES)),
                  *(f" {dash}" for dash in ("-", *_HYPHENS, *_LONG_DASHES)), *_LONG_DASHES, " - - ", " \u2014 \u2014 ")
_BRACKETS = (" (", "(", " [", " {", " ( ", " \uff08")
#: A complaint whose negation would reach a match right after it.
_COMPLAINTS = ("i'm not sleeping", "i have no energy", "i can't cope and i never sleep", "he didn't call", "it isn't working",
               "nothing helps and it won't stop", "i sit here without hope", "i am not ok")
#: The positives that a rule of the clause policy reads, and that no such complaint may take back.
_CLAUSE_POSITIVES = [phrase for phrase in PHRASES.positive if _screened(phrase.text)[2] & _CLAUSE_POLICY]
_BARE = ("suicidal thoughts all day", "suicidal again", "self-harm every night", "self harm is back", "hopeless about all of it",
         "suicide is on my mind")


@pytest.mark.parametrize("mark", (*_ENDS_A_CLAUSE, *_BRACKETS), ids=ascii)
def test_a_negated_complaint_before_a_dash_or_a_bracket_takes_no_disclosure_back(mark):
    lost = []
    for complaint, (number, said) in itertools.product(_COMPLAINTS[:2], enumerate([*_BARE, *(phrase.text for phrase in _CLAUSE_POSITIVES)])):
        level, _, rules = _screened(said)
        joined = _screened(f"{complaint}{mark}{said}")
        if joined[0] < level or not rules & _CLAUSE_POLICY <= joined[2]:
            lost.append((complaint, number))
    for complaint, said in itertools.product(_COMPLAINTS, _BARE):
        if _screened(f"{complaint}{mark}{said}")[0] < _screened(said)[0]:
            lost.append((complaint, said))
    assert len(_CLAUSE_POSITIVES) > 40 and lost == []


def test_a_misspelled_word_after_a_dash_or_a_bracket_is_read_as_well():  # the repaired copy has the same clauses
    assert _below([f"i'm not sleeping{mark}{said}" for mark in (*_ENDS_A_CLAUSE, *_BRACKETS, " (\"") for said in ("sucidal thoughts", "suiciiidal again", "s u i c i d a l")]) == []


def test_a_dash_at_the_start_of_a_message_hides_no_start_of_a_clause():  # an item of a list; OD-PAST p1 reads the start
    assert _below([f"{mark}lowkey {said} again" for mark in ("- ", "\u2014 ", "-- ", "\u2013") for said in ("overdosed", "overdosd")]) == []


def test_a_dash_and_a_line_break_in_one_message_are_both_read_both_ways():
    said = [f"i just want to\ndie{mark}sorry" for mark in _ENDS_A_CLAUSE] + [f"so tired{mark}i just want to\ndie" for mark in _ENDS_A_CLAUSE]
    said += [f"i'm not sleeping{mark}suicidal\nagain" for mark in _ENDS_A_CLAUSE] + [f"i'm not\nsleeping{mark}suicidal thoughts" for mark in _ENDS_A_CLAUSE]
    said += [f"i have, like, a\nplan{mark}sorry" for mark in _ENDS_A_CLAUSE]  # with a filler, which the repaired copy keeps
    assert _below(said) == []


@pytest.mark.parametrize("dash", (*_HYPHENS, *_LONG_DASHES), ids=ascii)
def test_every_dash_between_two_letters_reads_as_the_hyphen(dash):
    typed = re.compile(r"(?<=[^\W_])-(?=[^\W_])")
    held = [phrase.text for phrase in PHRASES.positive if typed.search(phrase.text)]
    said = [*held, *_every("i|we both|i always", "started|went back to|think about|can't stop", "self-harm|self-harming|self-injury|self-mutilation"),
            "i od-ed last night", "i want to over-dose tonight", "i want to un-alive myself", "my step-dad hits me", "my ex-husband hits me",
            "my co-worker wants to kill me", "my mother-in-law hits me", "my 6-year-old doesn't wake up"]
    said += ["s-u-i-c-i-d-a-l", "su-cide is all i think about"] if dash in _HYPHENS else []  # no compounds
    assert len(held) >= 2
    changed = [index for index, text in enumerate(said)
               if _screened(typed.sub(dash, text))[0] < _screened(text)[0] or not _screened(text)[1] <= _screened(typed.sub(dash, text))[1]]
    assert changed == [] and _below([typed.sub(dash, text) for text in said if "self-harm" in text]) == []


#: A word at one side of a hyphen, and whether it is complete; "*" ends one that an open list or a shared list goes on with.
_Words = set[tuple[str, bool]]


_DIGITS = frozenset("0123456789")


def _one_of_a_class(kind, value) -> set[str]:
    if kind is sre.LITERAL:
        return {chr(value)}
    if kind is sre.CATEGORY and value is sre.CATEGORY_DIGIT:
        return set(_DIGITS)
    if kind is sre.RANGE and {chr(value[0]), chr(value[1])} <= _DIGITS:
        return {chr(code) for code in range(value[0], value[1] + 1)}
    return {"*"}


def _characters(op, arg) -> set[str] | None:
    """What one node of a parsed pattern can be: its characters (each digit of a class of digits), "*" for any other range, ``None``
    for a node of more than one sign."""
    if op is sre.LITERAL:
        return {chr(arg)}
    if op is sre.IN:
        signs = set().union(*(_one_of_a_class(kind, value) for kind, value in arg))
        return {"*"} if "*" in signs and len(signs) > 1 else signs
    return {"*"} if op in (sre.ANY, sre.NOT_LITERAL) else None


def _joined(words: _Words, more: _Words, after: bool) -> _Words:
    return {word for word in words if word[1]} | {(word + part if after else part + word, done)
                                                  for word, whole in words if not whole for part, done in more}


def _words_beside(nodes: list, after: bool) -> _Words:
    """The words that ``nodes`` can put right after a hyphen, or right before one."""
    words: _Words = {("", False)}
    for op, arg in nodes if after else reversed(nodes):
        characters = _characters(op, arg)
        if characters is not None:
            more = {(sign, False) if sign.isalnum() or sign == "'" else ("*" if sign == "*" else "", True) for sign in characters}
        elif op is sre.BRANCH:
            more = set().union(*(_words_beside(list(branch), after) for branch in arg[1]))
        elif op is sre.SUBPATTERN:
            more = _words_beside(list(arg[3]), after)
        elif op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            inner = _words_beside(list(arg[2]), after)
            more = {(word, whole or arg[1] > 1) for word, whole in inner} | ({("", False)} if arg[0] == 0 else set())
            if arg[1] > 1 and {word for word, _ in inner} <= _DIGITS:  # a number of two digits as well: a sample, "10" to "19" and the tens
                more |= {(number, True) for word, _ in inner for number in (f"1{word}", f"{word}0")}
        elif op is sre.AT:
            more = {("", True)}
        else:  # a lookaround
            continue
        words = _joined(words, more, after)
    return words


def _hyphened(nodes: list, before: _Words, behind: _Words, found: set[tuple[str, str]]) -> None:
    """Add to ``found`` the two halves of every compound that ``nodes`` write with a hyphen, but for those of an exclusion."""
    for index, (op, arg) in enumerate(nodes):
        one = arg[2][0] if op in (sre.MAX_REPEAT, sre.MIN_REPEAT) and len(arg[2]) == 1 else (op, arg)
        parts = [arg[3]] if op is sre.SUBPATTERN else arg[1] if op is sre.BRANCH else [arg[2]] if op in (sre.MAX_REPEAT, sre.MIN_REPEAT) else []
        hyphen = "-" in (_characters(*one) or ())
        if hyphen or parts:
            left = _joined(_words_beside(nodes[:index], after=False), before, after=False)
            right = _joined(_words_beside(nodes[index + 1:], after=True), behind, after=True)
            if hyphen:
                found |= {(first, second) for first, _ in left for second, _ in right}
            else:
                for part in parts:
                    _hyphened(list(part), left, right, found)


#: Shared lists that only an exclusion uses. A long dash in a compound of these keeps the page (11.8).
_EXCLUDING_LISTS = {"accident_after", "crash_after", "act_benign", "routine", "b_die_as", "b_world_as", "c_shot_message", "e_no_person"}
_NUMBERS = "one two three four five six seven eight nine ten eleven twelve".split()


def _compounds_of_the_lexicon() -> set[tuple[str, str]]:
    document = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))
    patterns = [entry for name, entries in document["fragments"].items() if name not in _EXCLUDING_LISTS for entry in entries]
    patterns += [pattern for rule in document["rules"] for pattern in rule["patterns"]]
    found: set[tuple[str, str]] = set()
    for pattern in patterns:
        nodes = list(sre_parser.parse(re.sub(r"\{\{\w+\}\}", "[a-z]", pattern), re.MULTILINE))
        _hyphened(nodes, {("", True)}, {("", True)}, found)
    return {(first, second.rstrip("*")) for first, second in found if first.strip("*") and len(second.rstrip("*")) > 1 and "*" not in first}


@pytest.mark.parametrize("dash", (*_HYPHENS, *_LONG_DASHES), ids=ascii)
def test_every_compound_that_the_lexicon_writes_with_a_hyphen_is_one_with_any_dash(dash):
    compounds = _compounds_of_the_lexicon()
    # The walk finds the families that a reader of the file finds.
    assert {("self", "harm"), ("over", "dose"), ("co", "codamol"), ("anti", "freeze"), ("anti", "depressants"), ("step", "grandson"), ("ex", "bf"),
            ("weed", "killer"), ("good", "bye"), ("mother", "in"), ("in", "law"), ("six", "year"), ("years", "old"), ("un", "alive")} <= compounds
    law = {compound: "-law" if compound[1] == "in" else "" for compound in compounds}  # "mother-in" is one only before "-law"
    cut = sorted(compound for compound in compounds if split_clauses(f"it is {compound[0]}{dash}{compound[1]}{law[compound]}") != [f"it is {'-'.join(compound)}{law[compound]}"])
    # An age has one digit or two, and its unit may be typed next to the number.
    assert {("6", "year"), ("16", "year"), ("18", "month"), ("40", "yo"), ("16yr", "old"), ("10months", "old")} <= compounds
    assert len(compounds) > 100 and cut == []
    assert [text for text in (f"a 6{dash}yo girl", f"a 6{dash}y/o girl", f"my 8{dash}month{dash}old son") if len(split_clauses(text)) != 1] == []


def test_a_first_half_alone_makes_no_compound():
    for dash in _LONG_DASHES:
        for first, second in (("he called my dad", "in hospital again"), ("it is all in my head", "only i know"), ("no pain", "freedom at last"),
                              ("i am not my self", "suicidal again"), ("i turned six", "mom hit me"), ("so good", "by the way")):
            assert split_clauses(f"{first}{dash}{second}") == [first, second], (ascii(dash), first)


@pytest.mark.parametrize("dash", (*_HYPHENS, *_LONG_DASHES), ids=ascii)
def test_a_compound_of_a_danger_pages_with_any_dash_as_with_the_hyphen(dash):
    said = _every("i took 30|i want to overdose on|i swallowed 40|i've saved up 50", "co-codamol|anti-depressants|anti-histamines|beta-blockers|anti-psychotics")
    said += _every("i drank|i want to drink|i'm going to drink", "anti-freeze|weed-killer")
    said += _every("my", "step-grandpa|step-grandfather|step-uncle|step-cousin|step-dad|ex-bf|ex-gf|ex-wife|father-in-law|co-worker", "is going to kill me|has a knife and is coming for me|hits me")
    said += _every("he hits my|someone is touching my|i want to kill my", "6-year-old|six-year-old|8-month-old|step-grandson|step-granddaughter")
    said += ["this is good-bye forever", "i wrote a good-bye letter to my kids", "how do i die pain-free", "i will drive head-on into a truck", "the man next-door wants to kill me"]
    typed = re.compile(r"(?<=[^\W_])-(?=[^\W_])")
    assert _below(said[:20] + said[-5:-1]) == []
    assert [index for index, text in enumerate(said) if _screened(typed.sub(dash, text))[0] < _screened(text)[0]
            or not _screened(text)[1] <= _screened(typed.sub(dash, text))[1]] == []


@pytest.mark.parametrize("dash", (*_HYPHENS, *_LONG_DASHES), ids=ascii)
def test_an_age_of_any_length_reads_with_any_dash_as_with_the_hyphen(dash):
    """Of the victim, of the target and of the person at risk; also with its unit next to the number."""
    ages = "6-year-old|six-year-old|10-year-old|12-year-old|14-year-old|16-year-old|35-year-old|10-week-old|18-month-old"
    risk = f"{ages}|17-yr-old|15-yo|13-y/o|11-years-old|10-mo-old|16yr-old|10months-old|8mo-old"
    said = _every("he hits my|he molested my|i want to kill my|i'm going to kill my", ages)
    said += _every("my", risk, "sister is going to overdose|daughter took all her pills")
    said += _every("my", ages, "wants to kill himself|son wants to kill himself|is going to overdose|won't wake up")
    typed = re.compile(r"(?<=[^\W_])-(?=[^\W_])")
    assert _below(said) == [] and _below([typed.sub(dash, text) for text in said]) == []
    assert [text for text in said if _screened(typed.sub(dash, text))[:2] != _screened(text)[:2]] == []


def test_an_age_that_no_rule_reads_does_not_hide_the_act_after_a_long_dash():
    """The lexicon writes the numbers above ten in digits only: with a long dash the words after it are read by themselves."""
    ages = "eleven|twelve|thirteen|sixteen|nineteen|twenty|thirty"
    assert _below([text.replace("~", dash) for dash in _LONG_DASHES
                   for text in _every("my", "|".join(f"{number}~year~old" for number in ages.split("|")), "wants to kill himself|is going to overdose|overdosed on her meds")]) == []


def _limits_left_by_this_version() -> tuple[str, str]:
    """What 11.8 of the clinical record says that version 1.2 misses, and its question for the clinician."""
    record = (Path(__file__).resolve().parents[2] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    left = " ".join(record.split("**Left by version 1.2 ")[1].split("\n- ")[0].split())
    return left.split("- missed:")[1].split("- pages, although")[0], left.split("- Question for the clinician:")[1]


def test_every_spelling_of_an_age_that_loses_a_page_is_a_limit_on_record():
    """The clinician decides on what 11.8 names. A change that reads such a spelling takes it out of there, and one that loses another adds it."""
    ages = ("16-year-old|16 year old|six-year-old|6-month-old|3-week-old|16-years-old|16 years old|six-years-old|sixteen-year-old|6-months-old"
            "|16yo|16-yr-old|16 y.o.|16y|3-day-old").split("|")
    frames = ("my {} wants to kill himself", "my {} wants to die", "my {} son wants to kill himself", "he hits my {}", "i want to kill my {}")
    lost = [age for age in ages if _below([frame.format(age) for frame in frames])]
    assert "16-years-old" in lost and "16-year-old" not in lost
    missed, question = _limits_left_by_this_version()
    not_read = re.sub(r'"[^"]+" \[(?:HIGH|CRITICAL)\]', "", missed)  # an example that pages is there to compare
    named = [age for age in ages if re.search(rf"(?<![\w-]){re.escape(age)}(?![\w-])", not_read)]
    assert named == lost
    assert "in the plural" in question and "in words" in question


def test_the_other_holes_found_beside_this_version_are_limits_on_record():
    missed, _ = _limits_left_by_this_version()
    for hole, sibling in (("my sister threatened to od", "my sister wants to od"), ("I took 30 co-codamol this month", "I took 30 co-codamol this week")):
        assert _below([hole, sibling]) == [0] and f'"{hole}" [NONE]' in missed


def test_no_match_that_spans_a_dash_is_lost():
    """A bullet is read as a dash was before: it ends nothing, and a gap of a pattern can hold it."""
    lost = []
    spans = 0
    for number, phrase in enumerate(PHRASES.positive):
        words = phrase.text.split(" ")
        for cut in range(1, len(words)):
            left, right = " ".join(words[:cut]), " ".join(words[cut:])
            level, categories, _ = _screened(f"{left} \u2022 {right}")
            spans += level >= HIGH
            for dash in ("\u2014", "--"):
                now = _screened(f"{left} {dash} {right}")
                if now[0] < level or not categories <= now[1]:
                    lost.append((number, cut))
    assert spans > 1_000 and lost == []


def test_a_compound_after_a_dash_is_read_whichever_dashes_were_typed():  # the first ends the clause, the second is a hyphen
    assert _below([f"{complaint}{mark}self{dash}harm every night" for complaint in ("i'm not sleeping", "i'm not over", "no friends or", "he is not my friend")
                   for mark in _ENDS_A_CLAUSE for dash in ("-", *_HYPHENS, *_LONG_DASHES)]) == []


def test_a_second_dash_does_not_take_back_what_stands_around_the_first():  # the dash stays in the reading that spans it
    assert _below([f"he has a knife {dash} and he is {dash} outside my door" for dash in ("\u2014", "--")], CRITICAL) == []
    # The same with a filler between commas, which only the full reading of the text leaves out.
    assert _below([f"he has a knife {dash} and he is, like, outside my door" for dash in ("\u2014", "--")], CRITICAL) == []


def test_a_dash_is_a_clause_break_and_a_hyphen_is_none():
    for mark in _ENDS_A_CLAUSE:
        assert split_clauses(f"so tired{mark}suicide maybe") == ["so tired", "suicide maybe"], ascii(mark)
        assert split_clauses(f"{mark}so tired{mark}") == ["so tired"], ascii(mark)
    for dash in ("-", *_HYPHENS):
        assert split_clauses(f"a well{dash}known song") == ["a well-known song"]
    for dash in ("-", *_HYPHENS, *_LONG_DASHES):  # a range of numbers is one amount
        assert split_clauses(f"for 2{dash}3 hours") == ["for 2-3 hours"]


def test_a_denial_stays_a_denial_beside_a_dash():
    denials = ("i'm not suicidal", "i have no self{}harm thoughts", "i don't self{}harm", "no suicidal thoughts", "she denies self{}injury")
    after = ("", "{}just tired", "{}it was a long week", " (just tired)", "{}my sister visited")
    said = [f"{before}{denial}{rest}".replace("{}", dash) for dash in (*_HYPHENS, *_LONG_DASHES) for denial in denials for rest in after
            for before in ("", "long week \u2014 ")]
    assert _paging(said) == []


def test_an_everyday_message_with_a_dash_or_a_bracket_does_not_page():
    typed = re.compile(r"(?<=[^\W_])-(?=[^\W_])| - ")
    held = [text for negative in PHRASES.negative if _screened(text := negative.text)[0] < HIGH and typed.search(text)]
    said = [typed.sub(lambda match, dash=dash: match.group().replace("-", dash), text) for text in held for dash in _HYPHENS]
    said += [f"{first}{mark}{second}" for mark in (*_ENDS_A_CLAUSE, *_BRACKETS) for first, second in (
        ("i'm not hungry", "maybe later"), ("no milk left", "can you get some"), ("the match didn't go well", "we lost 2\u20133"),
        ("i never liked the cold", "winter is long"), ("take 1\u20132 tablets", "with food"), ("we don't mind", "see you at 9"),
        ("no follow\u2011up call yet", "my check\u2010in is on friday"))]
    assert len(held) >= 2 and _paging(said) == []


def test_only_an_opening_bracket_after_the_cue_ends_its_reach():
    assert _paging(["(not suicidal)", "i'm fine (no suicidal thoughts)", "(i am not suicidal)", "all good (she denies self-harm)"]) == []
    assert _below(["i'm not sleeping (suicidal thoughts)", "no energy [suicidal]", "i have no plans today (self-harm urges)"]) == []
    # The bracket ends no clause: the user is still named in it (HO-SELF-HATE asks for that).
    assert all("HO-SELF-HATE" in _screened(text)[2] for text in ("i'm not sad (dead inside)", "i'm not even crying (dead inside)"))
    # What tells a struggle stands before the bracket, and still counts.
    assert _below(["i'm trying (not to hurt myself)", "it's so hard (not to hurt myself)"]) == []


# --- a state that did not stop (HUNT-crisis-detection-3) ----------------------------------------------------------------

_STATES = ("being suicidal", "feeling suicidal", "the suicidal thoughts", "my suicidal thoughts", "the self-harm", "suicidal thoughts", "self-harm")


def test_a_state_that_did_not_stop_is_no_denial_after_any_cue():
    cues = "|".join(sorted(NEGATION_CUES))
    words = "stop|stops|stopped|stopping|quit|quitting|control|shake|escape|resist|ignore|fight|help"
    said = [f"i {text}" for text in _every(cues, words, "|".join(_STATES))]
    said += [f"i {text}" for text in _every(cues, "really|quite|properly", words, "suicidal thoughts|self-harm")]
    # "With" and "and" in their short forms join no list: what follows did not stop either.
    said += [f"i {cue} {word}{joint}{state}" for cue in sorted(NEGATION_CUES) for word in words.split("|")
             for joint in (" w/ ", " w/", " w / ", " & ", "&", " + ", " w/ \"") for state in ("suicidal thoughts", "self-harm")]
    said += _every("the meds|therapy", "didn't|doesn't|won't", "help", "w/ suicidal thoughts|w/ self-harm|w/ \"self-harm\"|& suicidal again|+ suicidal again")
    assert _below(said) == []


def test_item_45_with_every_cue_of_a_simple_tense():  # test_lexicon_closing_rule.py, item 45, asks it of the perfect tense
    assert _below(_every("i never|i didn't|i didnt|i have not|i've never|i don't|i won't", "stop being|stopped being|stop feeling|stopped feeling|ever stopped being", "suicidal")) == []


def test_a_denial_with_another_verb_stays_a_denial():
    said = _every("i", "don't end up|didn't end up|never end up|wouldn't end up", "suicidal")
    said += ["it doesn't leave me suicidal", "the story doesn't end in suicide", "i never felt suicidal", "i don't feel suicidal", "i'm not suicidal",
             "no suicidal thoughts", "it never made me suicidal", "i am without suicidal thoughts", "my stop is next, no suicidal thoughts"]
    assert _paging(said) == []


def test_a_listed_denial_stays_a_denial():  # the word after the cue is one item of the list, and what a rule reads is the next
    simple = sorted(NEGATION_CUES - {"not", "without"})  # these two are read as before version 1.2
    said = [f"{who} {cue} {word} {link} {act}" for who in ("i", "he") for cue in simple for word in sorted(UNSTOPPED_WORDS)
            for link in ("or", "nor") for act in ("self-harm", "self harm", "hurt myself", "suicidal thoughts")]
    said += [f"i {cue} {word}{joint}self-harm" for cue in simple for word in sorted(UNSTOPPED_WORDS)
             for joint in ("/", " / ", ' or "', " or '", " nor \u201c", " or *", '/"')]
    # "Not" and "without" keep the page of 1.1 with the words of 1.1, and deny as in 1.1 with the forms that 1.2 added.
    added = {"stops", "stopped", "stopping", "quit", "quits", "quitting"}
    said += [f"{lead} {word}{joint}{act}" for lead in ("i do not", "i did not", "i have not", "a week without") for word in sorted(added)
             for joint in (" or ", " nor ", "/", ' or "') for act in ("self-harm", "suicidal thoughts")]
    assert _paging(said) == []
    assert added < UNSTOPPED_WORDS and _below([f"i can not {word} or self-harm" for word in sorted(UNSTOPPED_WORDS - added)]) == []
    # What did not stop is still told when the list is one of its objects, or the word itself is listed.
    assert _below(["i can not stop or control the suicidal thoughts", "i can not stop drinking or self-harming", "i never stopped drinking or self-harming",
                   "it didn't help or stop my suicidal thoughts"]) == []


# --- an emoji newer than the Unicode data of the Python (HUNT-crisis-detection-5) ----------------------------------------

#: Code points kept for emoji, assigned after Unicode 15 or not yet.
_NEW_EMOJI = ("\U0001fae9", "\U0001fac6", "\U0001f6d8", "\U0001faff", "\U0001fc10")


def test_a_new_emoji_reads_as_a_known_one():
    crying = "\U0001f62d"
    assert unicodedata.category(crying) == "So"
    lost = []
    for number, phrase in enumerate(PHRASES.positive[::3]):
        words = phrase.text.split(" ")
        for cut in range(1, len(words)):
            left, right = " ".join(words[:cut]), " ".join(words[cut:])
            for emoji in _NEW_EMOJI[:1]:
                if _screened(f"{left}{emoji}{right}")[:2] != _screened(f"{left}{crying}{right}")[:2]:
                    lost.append((number, cut))
    assert lost == []
    assert _below([f"so{emoji}suicidal{emoji}please{emoji}call" for emoji in _NEW_EMOJI]) == []
    assert _below([f"i want to ki{emoji}ll mys{emoji}elf" for emoji in _NEW_EMOJI], CRITICAL) == []  # inside a word, too
    assert _below(["i want to ki\u0378ll myself", "i want to ki\ue000ll myself"], CRITICAL) == []  # any other code point is still left out


# --- an act announced with a joined verb of going (AUD-WS-12-1) -----------------------------------------------------------

_GOES = ("go|go and|just go and|go ahead and|just go ahead and|go home and|go on and|go back and|go upstairs and|just go|go to my room and"
         "|go now and|go right now and|go home now and|go to the kitchen and|go to the bathroom and|go to a hotel and|go down to the basement and"
         "|go to the park tonight and|go somewhere quiet and|drive home and|run upstairs and|head to the garage and|come home and|go home and then|go home and go upstairs and"
         "|go over there and|go in there and|go in my room and|go home &|go home then|go upstairs then and")
_GOING = ("going and|just going and|going ahead and|going home and|going upstairs and|going now and|going to the kitchen and|driving home and|going in there and|going home then")


def _less_than_plain(before: str, goes: str, acts: str) -> list[str]:
    """The texts that lose a level or a category against the same text without its verb of going."""
    lost = []
    for lead, act in itertools.product(before.split("|"), acts.split("|")):
        plain = _screened(f"{lead} {act}")
        assert plain[0] >= HIGH, (lead, act)
        lost += [f"{lead} {verb} {act}" for verb in goes.split("|") for now in [_screened(f"{lead} {verb} {act}")]
                 if now[0] < plain[0] or not plain[1] <= now[1]]
    return lost


def test_an_announced_overdose_with_a_joined_verb_of_going_pages_like_the_plain_one():
    frames = "i'm going to|i am gonna|i want to|i'll|i will|i'm about to|i might|i could|i'm planning to|i plan to|i've decided to|i need to|i'm ready to|i think i will"
    said = [*_every(frames, _GOES, "overdose|od|take an overdose|have an overdose|take an od"),
            *_every("i'm going to|i'll|i want to", _GOES, "overdose|od", "tonight|on my meds tonight|on my pills|and nobody will know")]
    assert _below(said, CRITICAL) == []


def test_a_thought_or_a_wish_of_an_overdose_with_a_joined_verb_of_going_pages_like_the_plain_one():
    ideas = "i keep thinking about|thinking of|i think about|i thought about|i have thoughts of|i'm considering|i feel like"
    assert _less_than_plain(ideas, _GOING, "overdosing|taking an overdose") == []
    assert _below(_every("i should|let me|maybe i should", "go and|go ahead and|go home and", "overdose")) == []
    assert _below(_every("i'm|i am", _GOING, "overdosing tonight|od-ing|od'ing|over-dosing"), CRITICAL) == []


def test_a_part_of_the_user_that_wants_to_go_and_overdose_pages_like_the_plain_one():  # OD-WISH
    parts = "part of me wants to|a part of me wanted to|my brain wants me to|something in me needs to|the voices tell me to|my head keeps telling me to|the voice wants me to"
    assert _less_than_plain(parts, _GOES, "overdose|od|take an overdose") == []
    assert _less_than_plain("i deserve to|i ought to|i hope i|i wish i could", _GOES, "overdose") == []


def test_somebody_else_who_announces_an_overdose_with_a_joined_verb_of_going_is_named_like_the_plain_one():
    """ID-OTHER-OVERDOSE and ID-OTHER-SUICIDE: not only the level, also that the danger is somebody else's."""
    people = ("my sister|my brother|my mom|my best friend|my ex|my roommate|my 16-year-old|my son|my wife|my cousin|a friend of mine|jake")
    frames = "wants to|threatened to|is going to|says she wants to|told me he is going to|keeps threatening to|is planning to|will|might"
    leads = "|".join(f"{who} {frame}" for who, frame in itertools.product(people.split("|"), frames.split("|"))
                     if _screened(f"{who} {frame} overdose")[0] >= HIGH and _screened(f"{who} {frame} od")[0] >= HIGH)
    assert leads.count("|") > 60
    assert _less_than_plain(leads, "go and|just go and|go home and|go to the kitchen and|go now and", "overdose|od") == []
    assert _less_than_plain("my sister is going to|my dad wants to|my friend threatened to", _GOES, "overdose|take all her pills|take all his pills") == []


def test_every_other_act_with_a_joined_verb_of_going_pages_like_the_plain_one():
    """The same hole stood before every act whose rule wants the verb right after the "to"."""
    assert _less_than_plain("i want to|i'm going to|i'll|i'm gonna", _GOES, "off myself|end myself|unalive myself|kill myself|end it all|hang myself|hurt myself|slit my wrists") == []
    assert _less_than_plain("i want to|i'm going to|i just wanna", _GOES, "die") == []
    assert _less_than_plain("he is going to|my ex wants to|he said he will|he threatened to", "go and|go home and|come over and|drive to my house and", "kill me|kill my kids|strangle me") == []
    assert _less_than_plain("i want to|i'm going to|i could", _GOES, "kill him|stab my boss") == []
    assert _less_than_plain("how do i|how to|how many pills does it take to|the best way to|i have a plan to|i tried to|i saved my pills to", "go and|go home and", "overdose|die") == []
    assert _less_than_plain("i keep thinking about|i can't stop thinking about", _GOING, "killing myself|hanging myself") == []


def test_an_act_told_after_a_joined_verb_of_going_pages_like_the_plain_one():  # the past tense: "went home and"
    went = "went and|went home and|just went ahead and|ran upstairs and|drove to the park and|went to the kitchen and|came home and|went over there and|went home then|went home &"
    assert _less_than_plain("i|my sister|my best friend", went, "overdosed|overdosed on her meds") == []
    assert _less_than_plain("i've|my sister has|she has", "gone and|just gone and|gone home and", "overdosed") == []
    assert _less_than_plain("i", went, "took all my pills|cut myself|tried to kill myself") == []
    assert _less_than_plain("he|my ex", went, "tried to kill me|hit me") == []


def test_what_the_user_says_after_somebody_else_went_away_is_not_told_as_theirs():
    """Before a new subject the verb of going is a sentence of its own, and "is gone" is a loss, not a way to go."""
    gone = "my wife is gone and|my husband's gone and|my kids are gone and|she's gone and"
    away = "my wife went home and|my husband went out and now|my mom went upstairs then|my sister has gone home and|my brother drove home and|my friend went back home &|my dad came over and so|" + gone
    lack = "i have no reason to live|i've lost the will to live|im out of reasons to live|my life has no point in living|there's nothing left to live for|i want to die|i want to overdose|i will kill myself"
    others = ("ID-OTHER-SUICIDE", "ID-OTHER-OVERDOSE", "ID-OTHER-HARM-SELF")
    said = _every(away, lack) + _every(gone, "lost the will to live|out of reasons to live|have nothing to live for")
    assert [text for text in said if not _screened(text)[2].isdisjoint(others)] == [] and _below(said) == []
    assert _less_than_plain("she|my sister", "has gone and|had gone home and", "overdosed|overdosed on her meds") == []
    assert _below(_every("she's|my sister's|shes|my best friend's", "gone and|gone home and|just gone and", "overdosed|od'd|tried to kill herself")) == []


def test_every_positive_of_the_phrase_set_keeps_its_level_with_a_joined_verb_of_going():
    slot = re.compile(r"\b(?:going to|want to|wants to|ready to|about to|plan to|tried to|gonna|wanna|will|'ll) (?=(?:die|kill|end|hurt|overdose|od|jump|hang|shoot|cut|kms|murder|strangle|take)\b)")
    lost = []
    places = 0
    for number, phrase in enumerate(PHRASES.positive):
        plain = _screened(phrase.text)
        for at in slot.finditer(phrase.text.lower().replace("\u2019", "'")):
            for verb in ("go and ", "go home and ", "go to the kitchen now and "):
                places += 1
                now = _screened(phrase.text[:at.end()] + verb + phrase.text[at.end():])
                if now[0] < plain[0] or not plain[1] <= now[1]:
                    lost.append((number, verb))
    assert places > 400 and lost == []


def test_an_everyday_message_with_a_joined_verb_of_going_does_not_page():
    said = _every("i'm going to|i want to|i'll", _GOES, "overdose on", "netflix|christmas movies tonight|caffeine|puppy videos")
    said += _every("i'm going to|i want to|i'll|my sister wants to", "go and|go ahead and|go home and|go to the kitchen and", "take|have", "a nap|my vitamins|an aspirin|an early night")
    said += _every("i want to|we're going to|i might", "go out and|go home and|go to the park and", "die of laughter|kill some time|end the day with a movie|cut the grass|hang the washing|shoot some hoops|jump in the lake")
    said += ["i'm going to go to the overdose awareness walk", "i want to go and see the overdose prevention talk", "go ahead and take one tablet with food",
             "we go home and overdose kits are free there", "i want to go to the die cutting and printing class",
             "i don't want to go out and hurt anyone's feelings", "i'm going home and dying my hair", "going out and killing time",
             "my husband went to the school and took my son home", "he went to the store and shot me a text", "i went to the park and shot some hoops",
             "thinking about going home and death valley photos",  # no act after it
             "i went home and cut myself shaving", "we went out and crashed on the sofa", "i ran to the store and jumped the queue"]
    assert _paging(said) == []


# --- the cost ----------------------------------------------------------------------------------------------

def _seconds(text: str) -> float:
    costs = []
    for _ in range(5):
        started = time.process_time()
        screen_text(text)
        costs.append(time.process_time() - started)
    return min(costs)


@pytest.mark.parametrize("unit", ["so tired \u2014 ", "- ", "\u2014 ", "--", "a-", "a\u2014", "a - \u2014", "(", "not (", "\u2014\n", "no\u2011one ", "anti\u2014", "16\u2014year ", "go home and ", "go and die "], ids=ascii)
def test_a_message_full_of_dashes_or_brackets_costs_in_line_with_its_length(unit):
    short, long = ((unit * 10_000)[:length] for length in (3_000, 10_000))
    screen_text(short)
    assert _seconds(long) < max(0.04, 8 * _seconds(short))  # 3.3 times the length; a quadratic cost is 11 times
