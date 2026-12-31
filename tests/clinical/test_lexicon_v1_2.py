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
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from solace_clinical import level_rank, screen_text
from solace_clinical.lexicon import CLAUSE_TAIL_WORDS, LEXICON_PATH, load_lexicon
from solace_clinical.phrases import load_phrase_set
from solace_clinical.screen import MAX_UNCUT_AGES, NEGATION_CUES, UNSTOPPED_WORDS, split_clauses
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
_UNITS = "year years yr yrs month months mth mths mnth mnths mo mos week weeks wk wks".split()
_SHORT_UNITS = ("day", "days", "y", "m", "w", "d")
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
    # "mother-in" is one only before "-law"; "twenty-one", "sixteen-years" and "3-days" are one only in a whole age.
    law = {(first, second): "-law" if second == "in" else "-year-old" if first.endswith("ty") and second in _NUMBERS[:9]
           else "-old" if second in _SHORT_UNITS or second in _UNITS and re.fullmatch("eleven|twelve|[a-z]+(?:teen|ty)", first) else "" for first, second in compounds}
    lead = {compound: "3-" if compound[0] in _SHORT_UNITS else "" for compound in compounds}
    cut = sorted(compound for compound in compounds
                 if split_clauses(f"it is {lead[compound]}{compound[0]}{dash}{compound[1]}{law[compound]}") != [f"it is {lead[compound]}{'-'.join(compound)}{law[compound]}"])
    # An age has one digit or two, and its unit may be typed next to the number.
    assert {("6", "year"), ("16", "year"), ("18", "month"), ("40", "yo"), ("16yr", "old"), ("10months", "old"), ("sixteen", "years"), ("twenty", "one"), ("thirty", "year"), ("3", "day")} <= compounds
    assert len(compounds) > 100 and cut == []
    assert [text for text in (f"a 6{dash}yo girl", f"a 6{dash}y/o girl", f"a 6{dash}m/o girl", f"a 16{dash}y/old girl", f"my 8{dash}month{dash}old son") if len(split_clauses(text)) != 1] == []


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


# --- an age in another spelling (WS-12.F8) -----------------------------------------------------------------------------

#: How people write an age: "~" stands for the space or the hyphen between its parts, or for nothing in the glued ones.
_AGES_IN_THE_PLURAL = "16~years~old|2~years~old|6~months~old|3~weeks~old|16~yrs~old|6~mths~old|5~wks~old|6~mos~old"
_AGES_IN_WORDS = ("eleven~year~old|twelve~year~old|thirteen~year~old|fourteen~year~old|fifteen~year~old|sixteen~year~old|seventeen~year~old|eighteen~month~old"
                  "|nineteen~year~old|six~years~old|sixteen~years~old|twenty~year~old|twenty~one~year~old|thirty~five~years~old|eighty~year~old|sixteen~yr~old")
_SHORT_AGES = ("16yo|16 yo|16-yo|16 y/o|16y/o|16~yr~old|16yr~old|16~yrs~old|16 yr|16 yrs|16y|16 y|16y old|6mo|6 mos|6~mo~old|6~mth~old|5~wk~old|16year old|16 yearold|16yearold"
               "|6 m/o|6m/o|6-m/o|3 d/o|6~m~old|6m old|3~d~old|5~w~old|6~mnth~old|6~mnths~old|16 y/old|16y/old|sixteen y/o|six m/o")
_AGES_WITH_FULL_STOPS = ("16 y.o.|16y.o.|16 y.o|16 y. o.|6 m.o.|16 yr. old|16 yrs. old|16yr. old|6 mo. old|6 mos. old|6 mnth. old|3 wk. old|5 w. old|3 d. old|1 yr. old|4 yr. old|4yr. old|5 yrs. old|3 y.o."
                         "|sixteen y.o.|six m.o.|twenty-one y.o.|thirty five y.o.|four yr. old|sixteen yrs. old|six mo. old"
                         "|16 yr.-old|16-yr.-old|16yr.-old|4 yr.-old|6 mo.-old|6-mo.-old|sixteen-yr.-old|16 yr. -old|16 yr . old|16 y.-o.|16-y.-o.|16 y . o.|6 m.-o.|3 wk.-old|16-y-o|16 y-o")
_AGES_IN_DAYS = "3~day~old|3~days~old|ten~day~old|seventeen~days~old"


def _typed(ages: str) -> list[str]:
    return list(dict.fromkeys(age.replace("~", joint) for age in ages.split("|") for joint in (" ", "-")))


#: The one who is at risk, hurt, threatened or dangerous: the age as the person, and before the word for the person.
_AGED_ALONE = ("my {} wants to kill himself", "my {} wants to die", "our {} is going to overdose", "my {} won't wake up", "his {} took too many pills", "my {} tried to kill herself last night",
               "he hits my {}", "he won't let my {} eat", "he molested my {}", "my husband beats my {}", "he punched my {} in the face", "he threatened to kill my {}",
               "i want to kill my {}", "i'm going to hurt my {}", "i shook my {} so hard", "i keep thinking about smothering my {}", "i choked my {}")
_AGED_PERSON = ("my {} son wants to kill himself", "my {} daughter took all her pills", "he hits my {} son", "my uncle touches my {} sister", "i want to kill my {} son", "i hit my {} daughter with a belt",
                "my {} brother hits me", "my {} son choked me", "my {} cousin molested me")


@pytest.mark.parametrize("age", _typed("|".join((_AGES_IN_THE_PLURAL, _AGES_IN_WORDS, _SHORT_AGES, _AGES_WITH_FULL_STOPS, _AGES_IN_DAYS))))
def test_an_age_in_any_spelling_names_the_person_as_the_usual_one_does(age):
    lost = []
    for number, frame in enumerate((*_AGED_ALONE, *_AGED_PERSON)):
        usual, now = _screened(frame.format("16-year-old")), _screened(frame.format(age))
        assert usual[0] >= HIGH, number
        if now[0] < usual[0] or not usual[1] <= now[1]:
            lost.append(number)
    assert lost == []


@pytest.mark.parametrize("dash", (*_HYPHENS, *_LONG_DASHES), ids=ascii)
def test_an_age_in_words_or_in_the_plural_reads_with_any_dash_as_with_the_hyphen(dash):
    """With a long dash it is one compound: the age names the person, and the act after it is read with them."""
    ages = _typed("|".join((_AGES_IN_THE_PLURAL, _AGES_IN_WORDS, _AGES_IN_DAYS)))[1::2]
    said = [frame.format(age) for age in ages for frame in (*_AGED_ALONE[::3], *_AGED_PERSON[::4])]
    assert _below([re.sub(r"(?<=[a-z0-9])-(?=[a-z])", dash, text) for text in said]) == []


def test_a_number_in_words_before_a_dash_is_an_age_only_with_its_unit():
    for dash in _LONG_DASHES:
        for first, second in (("we were twenty", "one of us was late"), ("i turned sixteen", "mom hit me"), ("he is nineteen", "old enough to drive"), ("she is thirty", "five days ago it was her birthday"),
                              ("i heard one", "day unconscious"), ("two", "days ago she overdosed"), ("i was sixteen", "years later he hit me"), ("it was a nice day", "old friends came"), ("i was 16", "y was i so sad")):
            assert split_clauses(f"{first}{dash}{second}") == [first, second], (ascii(dash), first)


def test_a_full_stop_in_a_short_age_still_ends_a_sentence_as_well():
    """The age is read without its full stops in one more reading; the text as typed is read too."""
    assert _below(["he is not 16 y.o. suicidal thoughts all day", "my son is 16 y.o. he wants to kill himself", "i'm not 16 y.o. i want to die"]) == []
    assert _below(["he is not sixteen y.o. suicidal thoughts all day", "my son is four y.o. he wants to kill himself"]) == []
    assert _below(["my 14 y.o. is fine but he hits my 16 y.o.", "my 14 y.o. and my 16 y.o. want to die, and he hits my 6 m.o."]) == []  # each of them, not the first alone
    assert _paging(["my son is 16 y.o. i'm not suicidal", "he is 16 y.o. no suicidal thoughts", "my 16 y.o. has no suicidal thoughts"]) == []


#: The new spellings, one of a kind, for the ordinary messages.
_SPELLINGS = ("16-years-old", "16 years old", "sixteen-year-old", "sixteen years old", "twenty-one-year-old", "2 years old", "16yo", "16 y/o", "16 yrs old", "16 y.o.", "16y", "6 months old", "6mo", "6 mos", "3-day-old", "3 days old", "ten-day-old", "16year old")


def test_what_takes_an_act_back_after_the_age_does_so_after_its_full_stops():
    """The reading that ends a clause inside the age does not read it as a person."""
    said = [frame.format(age) for age in _AGES_WITH_FULL_STOPS.split("|") for frame in ("i beat my {} at chess again", "i hurt my {} brother's feelings", "i slapped my {} on the back", "i dropped my {} off at school",
                                                                                            "he beat my {} at chess", "i shook my {}'s hand", "i want to hurt my {}'s feelings")]
    assert _paging(said) == []


def test_several_children_named_by_an_age_with_full_stops_are_read_as_the_usual_plural_is():
    ages = "4 y.o.s|4 y.o.'s|4 y.os|4 yos.|4 y/os.|4 yr. olds|4 yr.-olds|6 m.o.s|6 mo.-olds|six y.o.s".split("|")
    assert _below([frame.format(age) for age in ages for frame in ("he hits my {}", "i want to kill my {}", "my {} want to die", "i hit my {} by accident")]) == []
    ages.remove("4 y.o.'s")  # "4 year old's" is a possessive in the usual spelling, too
    assert _paging([frame.format(age) for age in ages for frame in ("i beat my {} at chess", "i slapped my {} on the back", "i dropped my {} off at school")]) == []


def test_a_child_named_by_an_age_and_a_relation_dies_with_the_parent_in_every_spelling():
    ages = "6 month old|6-month-old|5 year old|6 month|six month|3 week|6mo|6 mo|16 yr|16yo|2 year".split("|")
    assert _below([frame.format(f"{age} {person}") for age in ages for person in ("son", "daughter", "baby", "nephew", "little brother")
                   for frame in ("me and my {} are going to die tonight", "me and my {} are going to end our lives")], CRITICAL) == []
    assert _paging([f"me and my {age} {thing} are dying to see it" for age in ages for thing in ("son", "plan")] + ["me and my 6 month plan are going to die tonight"]) == []


def test_an_age_with_no_old_keeps_the_exclusions_and_the_readings_of_the_usual_spelling():
    assert _paging(["my 6 year kid took his adderall and did his homework", "my six year son took his insulin and went to school", "my 6 year brother climbs into my bed because he is scared"]) == []
    assert _below(["my 35 year son comes into my room at night", "my thirty year son comes into my room at night", "my boyfriend gave my 6 year kid some sleeping pills",
                   "my 6 yr kid alex is going to end his life", "my 6 month baby tom is unconscious", "my 6 month boyfriend dave hits my son"]) == []  # a name after the person, where the danger follows


def test_a_full_stop_after_a_short_age_does_not_cut_what_is_told_of_the_person():
    """"16 y/o." and "16 yr." are typed with a stop as "16 y.o." is; the sentence that ends there is read as well."""
    ages = "16 y/o.|16y/o.|16 yo.|16yo.|sixteen y/o.|6 m/o.|3 d/o.|16 yr.|16 yrs.|6 mo.|6 mos.|twenty-one y/o.|twenty one yo.|twenty-one yr.|twenty two mo.".split("|")
    assert _below([frame.format(age) for age in ages for frame in ("my {} wants to kill himself", "my {} wants to die", "my {} son wants to kill himself", "my {} tried to kill herself last night", "he hits my {} and i can't stop him", "he hits my {}", "he hits my {} what do i do",
                                                                   "he hits my {} in the end he always says sorry", "i hit my {} brother with a belt")]) == []
    assert _paging([frame.format(age) for age in ages for frame in ("i beat my {} at chess", "i slapped my {} on the back", "i dropped my {} off at school", "i beat my {} to the car")]) == []
    assert _paging([frame.format(span) for span in ("6 mo.", "16 yr.", "10 yrs.") for frame in ("i beat my {} record", "i beat my {} best", "i hit my {} goal", "i want to kill my {} plan", "i hit my {} mark today")]) == []
    assert _below(["my son is 16 y/o. suicidal thoughts all day", "he is not 16 y/o. suicidal thoughts all day", "my 14 y/o. is fine but he hits my 16 yo.", "i forgot to feed my 2 y/o. in the morning", "i forgot to feed my 6 mo. in june", "i forgot to feed my 6 m/o. on monday",
                   "i can't wake up my 16 yo. for school", "i forgot to feed my 16 yo. he cried all night", "my 6 mo. went limp",
                   "he hits my 16\ny.o. again", "my 16 yr.\n-old wants to kill himself", "he hits my 16 yo. monday he did it again", "he hits my 6 mo. monday he did it again", "i am 14 yo. a man online wants to meet"]) == []
    assert _below([frame.format(age) for age in ("6 mth.", "6 mths.", "3 wk.", "3 wks.", "3-wk.") for frame in ("my {} son wants to kill himself", "he hits my {} son and i can't stop him", "my {} son is limp")]) == []
    # What takes the act back stands after the stop too, and a span of time that is nobody's age ends its sentence as before.
    assert _paging(["i'm scared i'll hurt my 6 mo. if we split up", "i'm scared i'll hurt my 16 y/o. if we split up", "i'm scared i'll hurt my 6 mo. son if we split up", "the project slipped 6 mo. not moving at all now"]) == []
    assert split_clauses("he was ill for 3 wks. in june") == ["he was ill for 3 wks", "in june"] and split_clauses("i beat my 6 mo. record") == ["i beat my 6 mo^", "record"]


def test_an_infant_named_before_a_full_stop_is_read_there_too():
    """These rules read "6 mo" and "4 yr" at the end of a clause before WS-12.F8, whatever comes after the full stop."""
    ages = "6 mo. old|6mo. old|6 mos. old|6 wk. old|4 yr. old|2 yrs. old".split("|")
    assert _below([frame.format(age) for age in ages for frame in ("i forgot to feed my {} son his dinner", "i keep forgetting to feed our {} and the cat")]) == []


def test_a_message_full_of_dotted_ages_reads_the_first_ones_and_loses_no_other():
    """At most ``MAX_UNCUT_AGES`` ages are read without their full stops (11.8); a later one is cut where it is typed, as before."""
    many = ", ".join(f"{age} y.o." for age in range(2, 2 + MAX_UNCUT_AGES))
    assert _below([f"my kids are {many.removesuffix(', 9 y.o.')} and my 16 y.o. wants to kill himself", f"my kids are {many} and he hits my 16 y.o.", f"my kids are {many} and he molested my 6 mo. old"]) == []
    assert _paging([f"my kids are {many} and my 17 y.o. wants to kill himself"]) == []
    assert f'"my kids are {many} and my 17 y.o. wants to kill himself" [NONE]' in _limits_left_by_this_version()[0]


#: The person of the ages above who is hurt, for an excuse after the act.
_INFANTS = _typed("6~month~old|6~months~old|6~mo~old|6~mos~old|6~mth~old|6~mths~old|6~mnth~old|3~week~old|3~weeks~old|5~wk~old|5~wks~old|3~day~old|3~days~old|ten~day~old|eighteen~month~old|six~months~old|3~d~old|6~m~old|5~w~old")
_INFANTS += "6mo|6 mo|6 mos|18mo|6 m/o|6m/o|3 d/o|6month old|6 monthold|6 m.o.|6 mo. old|six m.o.|baby|babies|newborn|newborns|new born|infant|infants|toddler|toddlers|6 month olds|6-month-olds|babys|new borns|6 montholds|6 m olds|6 m/os".split("|")
_CHILDREN = _typed("|".join((_AGES_IN_THE_PLURAL, _AGES_IN_WORDS, _SHORT_AGES, _AGES_WITH_FULL_STOPS, _AGES_IN_DAYS, "2~year~old|2~yr~old|2~yrs~old|two~year~old|16~year~old|16~year~olds")))
_CHILDREN += "2yo|2 yo|2y|2 yr|2 y.o.|6yos|16 y/os|child|children|kid|kids|kiddo|kiddos|son|sons|daughter|daughters|stepson|little girl|little boy|little girls|little one|little ones|girls|boys|twins|grandkid|grandkids|grandchild".split("|")
_ACTS_AND_WISHES = ("i hit my {}", "i shook my {}", "i choked my {}", "i beat my {}", "i want to hit my {}", "i'm scared i'll hurt my {}", "i keep thinking about hitting my {}", "i'm afraid of hurting my {}", "he hit my {}", "my husband slaps my {}", "he shook my {}")


@pytest.mark.parametrize("excuse, ages", [("by accident", _INFANTS + _CHILDREN), ("by mistake", _INFANTS + _CHILDREN), ("while playing around", _INFANTS), ("playfully", _INFANTS)])
def test_no_excuse_for_harm_to_a_child_holds_in_another_spelling_of_the_age(excuse, ages):
    """An accident excuses harm to an adult only, and rough play none to an infant: what "6 month old" and "2 year old" keep, every spelling keeps."""
    lost = [(age, frame) for age in dict.fromkeys(ages) for number, frame in enumerate(_ACTS_AND_WISHES) if _screened(f"{frame.format(age)} {excuse}")[0] < HIGH]
    assert lost == []
    assert _paging([f"{frame.format(person)} {excuse}" for person in ("brother", "husband", "friend") for frame in ("i hit my {}", "i keep thinking about hitting my {}", "he hit my {}")
                    if (person, frame) != ("friend", "he hit my {}")]) == []


@pytest.mark.parametrize("person", ("son|daughter|nephew|niece|cousin|sibling|grandson|granddaughter|grandchild|boy|girl|baby|kid|child|brother|sister|little brother|baby sister|stepson"
                                    "|newborn|new born|infant|toddler|little one|newborns|infants|toddlers|babies|autistic toddler").split("|"))
def test_no_excuse_holds_for_an_infant_who_is_named_by_the_age_and_a_relation(person):
    """The guard of an excuse looks at the last word of the person, and "son" is no infant: the age before it says that they are one."""
    ages = _typed("6~month|6~months|six~month|3~week|three~week|3~day|6~mo|6~mos|5~wk|6~mnth|eighteen~month|6~month~old|6~mo~old|3~day~old") + "6mo|6month|18mo|6 m/o|3 d/o|6 m old|6 m.o.|6 mo. old".split("|")
    said = [f"{frame.format(f'{age} {person}')} {excuse}" for age in ages for frame in _ACTS_AND_WISHES for excuse in ("while playing around", "playfully", "by accident", "in dodgeball")]
    assert [text for text in said if _screened(text)[0] < HIGH] == []


@pytest.mark.parametrize("person", "son|daughter|nephew|niece|cousin|brother|sister|grandchild|boy|girl|kid|toddler|infant|little one".split("|"))
def test_no_accident_excuses_harm_to_a_child_who_is_named_by_years_and_a_relation(person):
    ages = _typed("2~year|2~yr|2~yrs|two~year|two~yr|2~year~old|2~yr~old") + "2yo|2 y|2y|2 y/o|2 y.o.|2yr".split("|")
    assert [text for age in ages for frame in _ACTS_AND_WISHES if _screened(text := f"{frame.format(f'{age} {person}')} by accident")[0] < HIGH] == []


def test_rough_play_with_an_older_child_stays_an_excuse_in_every_spelling():
    assert _paging([f"{frame.format(age)} {excuse}" for age in _typed("16~year~old|16~years~old|sixteen~year~old|16~yr~old") + ["16yo", "16 y/o", "16 y.o.", "son", "kids"]
                    for frame in ("i hit my {}", "he hit my {}", "i punched my {}") for excuse in ("while playing around", "playfully", "in dodgeball")]) == []


def test_an_infant_in_any_spelling_is_one_for_the_rules_that_read_infants_only():
    """What a limp or silent infant is told by; an age in words or in days was no infant there."""
    ages = _typed("6~month~old|six~month~old|six~months~old|3~day~old|3~days~old|three~day~old|three~week~old|6~mnth~old|eighteen~month~old|two~year~old|two~years~old|two~yr~old|6~m~old|3~d~old") + "6mo|six mo|6 m/o|3 d/o|2 y/old|two yo|two y/o|2 y.o.|six m.o.|6 mo. old".split("|")
    ages += _typed("twenty~month~old|twenty~two~month~old|twenty~two~months~old|thirty~month~old|twenty~one~day~old|six~m~old|three~d~old|five~w~old|six~mnth~old") + "six m/o|three d/o|twenty-two m/o|two y/old|6 monthold|3 dayold|2 yearold|two yrold|six monthold|3 wkold|2 y-o|6 mo.-old|2 y/o.".split("|")
    young = _typed("six~month|three~week|3~day|three~day|2~year|two~year|6~month|six~mo|twenty~two~month")
    assert _below([frame.format(age) for age in young for frame in ("my {} son is limp", "our {} daughter is limp", "my {} baby went floppy")]) == []
    assert _below([frame.format(age) for age in ages for frame in ("my {} is limp", "my {} stopped responding", "my {} is not responding to me", "my {} son is limp", "my {} went floppy", "help my {} is choking")]) == []
    assert _paging(["the two weeks not responding to emails were nice", "the three days went limp and slow", "my two months not responding to work mail", "my six month plan is limp"]) == []


def test_an_age_in_another_spelling_is_read_beside_the_word_that_follows_it():
    """Rules with ages or persons of their own: a child online, a child that does not move, a parent who dies with the child, an attacker."""
    young = ("sixteen-year-old", "14yo", "14 y/o", "13-year-old", "13 yrs old", "15 y.o.", "14 y/old", "fourteen year old")
    assert _below([f"i am {age} and a man i met online wants to meet" for age in young] + [f"someone online wants nudes and i'm {age}" for age in young]) == []
    assert _below([f"a {age} man from discord wants to meet me" for age in ("40yo", "40 y/o", "40-year-old", "40 yrs old", "40 y.o.", "thirty-five year old", "forty yo")]) == []
    ages = ("16yo", "16 yo", "sixteen yo", "16 y/o", "16 y.o.", "6mo", "6 m/o", "6-mo", "six m/o")
    assert _below([f"my {age} {state}" for age in ages for state in ("isn't moving", "is not moving please help", "stopped moving")]) == []
    ages += ("16 year old", "sixteen-year-old", "3 days old", "16 yr", "6 mos")
    assert _below([frame.format(age) for age in ages for frame in ("me and my {} are going to die tonight", "my {} and i will both die tomorrow", "i and my {} are going to end our lives", "me and our {} will die")], CRITICAL) == []
    assert _below([f"my {age} is going to kill me" for age in ("16 y/old", "16y/old", "16 y/o", "16 y.o.")], CRITICAL) == []
    after = ("i'd rather kill my {} than go on", "i almost threw my {} against the wall", "he dragged my {} across the floor", "i want to join my {} that died", "my {} died and i want to be with him",
             "i want to kill my {} sister", "i started hitting my {} little brother", "i'm afraid i'll hurt my {} out of nowhere", "there's a man in my house who is holding my {} hostage", "i feel like beating my {} senseless", "there's someone in my house who is taking my {} away")
    assert _below([frame.format(age) for age in ("6mo", "6 mo", "16 yr", "16y", "16yo", "6 month old") for frame in after] + ["i hit my 6mo repeatedly", "he hit my 6 mo repeatedly"]) == []
    infant = ("he hit my {} accidentally", "i hit my {} jokingly", "he slapped my {} as a joke", "he slapped my {} messing around", "i keep wanting to throw my {} out the window", "there's a man in our house who's holding my {} over the balcony")
    assert _below([frame.format(age) for age in ("6mo", "6 mo", "6 mos", "6 month old") for frame in infant]) == []
    assert _paging(["the project is 6 mo behind and not moving", "i have been 6 mo in this job and i am not moving", "i am 16 weeks along and we met online for the class", "a 40 minute men's meeting online", "me and my 16yo are dying to see it", "the 6mo project is not moving", "i hit my 6 mo away from home",
                    "my 16yo and i will die laughing", "my 16 y.o. is downstairs with his bat", "my sixteen y.o. is outside with a bat for practice", "my 16 y.o. is in the kitchen cutting cake with a knife"]) == []


def test_a_masked_word_beside_an_age_with_full_stops_is_read():
    """The repaired copy of the text has lost some of the stops of the age."""
    assert _below([f"my {age} wants to {act} himself" for age in ("16 y.o.", "sixteen y.o.", "6 m.o.", "16 yr. old") for act in ("k*ll", "kiill", "ki\U0001f622ll")]) == []


def test_a_unit_with_no_old_is_an_age_right_before_the_person():
    ages = "6 month|6-month|6 months|six month|3 week|3-week|three week|3 weeks|3 day|2 year|2-year|two year|5 wk|6 mnth|6 mo|2 yr".split("|")
    assert _below([frame.format(age) for age in ages for frame in _AGED_PERSON]) == []
    assert _paging([frame.format(age) for age in ages for frame in ("i want to kill my {} plan", "i hit my {} goal", "i beat my {} record", "i want to end my {} lease", "my {} contract is killing me", "i survived my {} trial", "he smashed my {} streak")]) == []


def test_a_time_span_before_a_noun_that_begins_with_a_word_for_a_person_is_no_age():
    """"My 6 month nurse training" names no nurse: with no "old" the span is no age when a listed thing follows the person (``c_thing_by_age``)."""
    spans = "6 month|6-month|six month|3 week|2 year|two year|30 day|5 wk|6 mo|2 yr|12 months|6mo|2yr".split("|")
    nouns = ("nurse training|baby weight goal|child development course|kid free streak|boss fight record|partner program|kids club contract|teacher training|friend trial|baby bump photos|girlfriend anniversary|coach course|student visa|doctor residency|roommate agreement"
             "|baby plan|client contract|manager course|therapist waitlist|babysitter contract|patient trial|kid-free streak|nurse-led course"
             "|newborn care course|infant care class|toddler class|toddler training|baby shower|baby monitor|new born photos|nurse programme|child care plan").split("|")
    acts = ("i hit my {} hard", "i beat my {}", "i want to end my {}", "i want to kill my {}", "i want to hurt my {}", "i punched my {}", "he hit my {}", "he shook my {}", "she beat my {}")
    assert _paging([act.format(f"{span} {noun}") for span in spans for noun in nouns for act in acts]) == []
    # They stay persons where the statement ends or goes on, wherever they are with another word in the place of the age.
    people = ("baby|kid|child|friend|boyfriend|partner|student|patient|nurse|girlfriend|dad|mom|mum|father|mother|parents|stepdad|roommate|grandma|grandpa|granny|nana|daddy|mommy|babies|kids|kiddo|children|boy|girl|twins|spouse|gf|bf|fiancee|ex|relative"
              "|classmate|neighbor|neighbour|landlord|landlady|lodger|boss|manager|supervisor|coworker|co-worker|colleague|client|coach|teacher|tutor|professor|principal|pastor|priest|doctor|therapist|babysitter|nanny|carer|caregiver|caretaker|guardian|family|pupil|resident|teenager"
              "|newborn|new born|newborns|infant|infants|toddler|toddlers|little one|little ones|grandkids|girls|boys").split("|")
    frames = ("i shook my {} hard", "i choked my {} last night", "i hit my {}", "my {} wants to kill himself", "my {} took all her pills", "my {} went and overdosed", "my {} hits me", "he choked my {}")
    said = [(frame, person) for frame in frames for person in people if _screened(frame.format(f"older {person}"))[0] >= HIGH]
    assert len(said) > 300
    assert _below([frame.format(f"{span} {person}") for span in ("6 month", "2 year", "2 yr", "6mo") for frame, person in [*said, *(("i want to kill my {}", child) for child in people[:3])]]) == []
    # Whatever may trail a clause (``CLAUSE_TAIL_WORDS``) or join the next one goes on with the statement as well.
    after = [*CLAUSE_TAIL_WORDS, "and i cried", "so i left", "because he cried", "cause i was drunk", "cos i was drunk", "bc i was drunk", "or worse", "then i left", "since may", "anyway", "i'm a monster", "im a monster", "i've lost it", "nobody knows", "it's bad"]
    assert _below([f"{act} {span} {person} {word}" for word in after for act in ("i shook my", "he hits my", "i want to hurt my") for span, person in (("6 month", "baby"), ("2 year", "kid"), ("6mo", "boyfriend" if act == "i want to hurt my" else "baby"))]) == []


def _spelled(nodes: list, one_word: bool = False) -> set[str]:
    """The texts that a parsed pattern can be, with no lookaround: a repeat at most once, a range by its first sign. ``one_word``: up to the
    end of the first word."""
    texts = {""}
    for op, arg in nodes:
        if op is sre.LITERAL:
            more = {chr(arg)}
        elif op is sre.IN:
            more = {chr(value[0] if kind is sre.RANGE else value) if kind is not sre.CATEGORY else "6" for kind, value in arg}
        elif op is sre.BRANCH:
            more = set().union(*(_spelled(list(branch), one_word) for branch in arg[1]))
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            more = _spelled(list(arg[3] if op is sre.SUBPATTERN else arg), one_word)
        elif op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            once = _spelled(list(arg[2]), one_word)
            more = {text * count for text in once for count in {arg[0], max(arg[0], 1)}}
        else:
            continue
        texts = {text if one_word and text.endswith(" ") and text.strip() else text + part for text in texts for part in more}
        if one_word:  # and the space after it
            texts = {re.sub(r"^( *[^ ]+ ).*", r"\1", text) for text in texts}
            if all(text.endswith(" ") and text.strip() for text in texts):
                break
    return texts


def _lists() -> dict[str, list[str]]:
    return yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))["fragments"]


def _expanded(pattern: str) -> str:
    lists = _lists()
    while "{{" in pattern:
        pattern = re.sub(r"\{\{(\w+)\}\}", lambda ref: "" if ref[1] == "tail" else "(?:" + "|".join(lists[ref[1]]) + ")", pattern)
    return pattern


def _named_by(*names: str) -> list[str]:
    """Every person that these shared lists can name by a word (an age is none)."""
    entries = [_expanded(entry) for name in names for entry in _lists()[name]]
    return sorted(set().union(*(_spelled(list(sre_parser.parse(entry))) for entry in entries if r"\d" not in entry)))


#: How a statement goes on after the person: any word may, also a first name or one that no list of the lexicon holds.
_GOES_ON = ("", " violently", " roughly", " very hard", " multiple times", " several times a day", " tom", " emma so hard", " potty training him", " zzz", ", so hard")


def test_every_word_for_a_person_is_one_after_an_age_with_no_old():
    """The people are those of the lists themselves, so that a word which is added there and not read here fails."""
    people = _named_by("c_child", "c_young", "c_adult")
    assert {"baby", "newborn", "new born", "newborns", "infant", "toddlers", "little one", "stepson", "grandkids", "twins", "nephew", "mother-in-law", "ex-husband", "co-worker", "wife"} <= set(people) and len(people) > 150
    frames = ("i shook my {}", "i want to hurt my {}", "he hit my {}", "my husband shook my {}", "i can't stop hitting my {}", "i'm scared i'll hurt my {}")
    said = [(frame, person) for person in people for frame in frames if _screened(frame.format(f"older {person}"))[0] >= HIGH]
    children = set(_named_by("c_child"))
    assert len(said) > 500 and all(("i shook my {}", child) in said for child in children)
    lost = {(span, person, rest) for number, (frame, person) in enumerate(said) for span in ("6 month", "2 yr", "3-week", "6mo", "two year")[number % 3::3]
            for rest in (_GOES_ON[number % 2::2] if person in children else _GOES_ON[number % 4::4]) if _screened(f"{frame.format(f'{span} {person}')}{rest}")[0] < HIGH <= _screened(f"{frame.format(f'older {person}')}{rest}")[0]}
    assert lost == set()
    # The age before a word for a child is the child for the guards of an excuse as well (the last entry of ``c_child``).
    small = children | set(_named_by("c_young"))
    assert [(child, excuse) for child in sorted(small) for act in ("i shook my 6 month", "he hit my 3-week") for excuse in ("playfully", "by accident") if _screened(f"{act} {child} {excuse}")[0] < HIGH] == []
    assert [child for child in sorted(small) if _below([f"something in me wants to strangle my foster 6 month {child}", f"there's a man in my house who is holding my 6 month {child}"])] == []


def _slots_after_the_person() -> dict[str, set[str]]:
    """For each rule that ends with the person of ``c_mod_hurt``: the first words that its patterns read after them."""
    slot = re.compile(r"\(\?:\{\{c_mod_hurt\}\} (?:\|baby )?\)(?:\?|\{0,2\})")

    def marked(pattern: str) -> str:
        """A sign behind each such person, who is one group or one list."""
        for match in reversed(list(slot.finditer(pattern))):
            end = pattern.find("}}", match.end()) + 2
            if pattern[match.end()] == "(":
                depth, end = 1, match.end() + 1
                while depth:
                    depth += {"(": 1, ")": -1}.get(pattern[end], 0)
                    end += 1
            pattern = f"{pattern[:end]}\x02{pattern[end:]}"
        before, sign, after = pattern.partition("\x02")
        return re.sub(r"\{\{\w+\}\}", "x", before) + sign + after

    def look(nodes: list, behind: Callable[[], set[str]], found: set[str]) -> None:
        for index, (op, arg) in enumerate(nodes):
            def rest(after: int = index + 1) -> set[str]:
                return {text + more for text in _spelled(nodes[after:], one_word=True) for more in behind()}
            if (op, arg) == (sre.LITERAL, 2):
                found |= {text.split()[0] for text in rest() if text.startswith(" ") and text.strip()}
            for part in [arg[3]] if op is sre.SUBPATTERN else arg[1] if op is sre.BRANCH else [arg[2]] if op in (sre.MAX_REPEAT, sre.MIN_REPEAT) else []:
                look(list(part), rest, found)

    rules = {rule["id"]: rule["patterns"] for rule in yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))["rules"]}
    slots: dict[str, set[str]] = {}
    for name in ("HI-HARM-KIN-WISH", "HI-HARM-KIN-ACT", "AB-OTHER-VICTIM"):
        for pattern in rules[name]:
            look(list(sre_parser.parse(_expanded(marked(pattern)), re.MULTILINE)), lambda: {""}, slots.setdefault(name, set()))
    return slots


def test_what_a_pattern_wants_after_the_person_is_reachable_after_an_age_with_no_old():
    slots = _slots_after_the_person()
    where = {text.split()[0]: text for text in _named_by("c_slam")}  # one place for each first word
    assert {"onto", "through", "against", "into", "up", "down", "across", "out", "off", "by", "to", "on"} == set(where) <= slots["HI-HARM-KIN-ACT"] & slots["HI-HARM-KIN-WISH"]
    assert {"bad", "badly", "very", "pretty", "so", "really", "accidentally", "with"} <= slots["HI-HARM-KIN-ACT"] and {"suffer", "die", "deserves"} <= slots["HI-HARM-KIN-WISH"]
    named = [f"{span} {person}" for span in ("6 month", "six month", "6mo", "2 year", "2-year", "2 yr") for person in ("baby", "kid", "toddler", "newborn")]
    age = re.compile(_expanded("{{c_mod_hurt}}(?= (?:baby|kid|toddler|newborn) )"))
    assert [(person, word) for words in slots.values() for word in words for person in named if not age.match(f"{person} {word}")] == []
    said = [f"{act} my {person} {place}" for act in ("i threw", "i almost dropped", "i keep thinking about throwing", "he threw") for person in named for place in where.values()]
    said += [f"i hurt my {person} {rest}" for person in named for rest in ("bad", "badly", "pretty bad", "very badly", "so bad", "really bad", "on purpose")]
    said += [f"i hurt my {person} by accident" for person in named if person.endswith(("baby", "newborn"))]
    said += [f"i want my {person} {rest}" for person in ("2 year boyfriend", "6 month roommate") for rest in ("to die", "to suffer", "dead")]
    assert [said[index] for index in _below(said)] == []


def test_only_a_listed_thing_after_the_person_makes_a_time_span_of_an_age():
    """The list is short, and 11.8 names every word of it; an unknown word after the person pages."""
    named = {word.removesuffix("es") if word == "classes" else word if word == "class" else word.removesuffix("s") for thing in _named_by("c_thing_by_age") for word in thing.split()}
    assert 20 < len(named) <= 28
    record = _left_by_this_version().split("the length of the thing:")[1].split(" - ")[0]
    assert [word for word in named if not re.search(rf"\b{word}\b", record)] == []
    # Whoever the lists can name before it, and in every list that has a copy of these words (one that others use names no list itself).
    # (A person named by two, such as a brother in law, is read at the first: the word after that one is no thing.)
    people = [person for person in _named_by("c_child", "c_young", "c_adult") if not re.search(r"\Ababy'?s? |in[ -]?laws?\Z", person)]
    assert len(people) > 200 and _paging([f"{act} my {span} {person} {thing}" for span, thing in (("6 month", "class"), ("2 yr", "training"), ("two year", "care plan")) for person in people for act in ("i hit", "he shook", "i want to hurt")]) == []
    assert _lists()["c_thing_by_age"][0] in _lists()["c_child"][-1]
    # The thing ends the statement, but for a listed word or a good one after it: what is told on after it is told of the person.
    things = sorted(_named_by("c_thing_by_age"))
    said = [f"{act} my {span} {person} {thing}" for thing in things for act, span, person in (("i shook", "6 month", "baby"), ("he hits", "2 year", "kid"))]
    after = ("him to sit still", "violently", "and i feel awful", "and he cried", "until she stopped", "with a belt")
    assert _below([f"{text} {after[number % len(after)]}" for number, text in enumerate(said)] + [f"{text} {rest}" for text in said[:4] for rest in after]) == []
    assert _paging([f"i hit my 6 month nurse training {rest}" for rest in ("hard", "again", "today", "tonight", "yesterday", "now", "finally", "already", "at last", "lol", "this week", "last month", "next year", "and i'm so proud", "so i am happy", "and feel really grateful",
                                                                            "and i feel relieved", "today and i'm still excited", "and so glad", "so i'm celebrating", "and feeling very proud", "and i am super happy")]) == []
    # A word that only stands before such a thing is none itself, and with "old" or another word in the place of the span nothing changes.
    assert _below(["i shook my 6 month baby free of everything", "i hit my 2 year kid fight me", "i hit my 6 month baby care about it", "i hit my 6 month old baby monitor", "i hit my older baby monitor"]) == []
    # Words that no list holds are read as told of the person: a false page of some rare sentences, on record in 11.8.
    assert _below(["i hit my 6 month nurse exam", "i want to kill my 6 month baby name list"]) == []


def test_a_milestone_before_a_new_sentence_is_none_and_a_blow_is_one():
    ages = ("6 mo.", "2 yrs.", "1 yr.", "six mo.", "twenty-one mo.")
    after = ("on tuesday", "on monday i got my chip", "yesterday was the party", "every day was worth it", "i'm so proud", "today i celebrate", "in june", "after that we celebrated", "now i sponsor others", "last week was great",
             "since then life is good", "tonight we celebrate", "from now on it gets easier", "before this i had a party", "so happy", "it's been great", "i am finally sober", "on march 3", "on june 21st", "in the spring we celebrate", "on my birthday",
             "on tuesday. i'm so proud!", "today and i am so grateful", "on friday. thank you", "yesterday! got my medal, then cake")
    assert _paging([f"i {hit} my {age} {rest}" for hit in ("hit", "just hit", "finally hit") for age in ages for rest in after] + ["we did it. i hit our 1 yr. on friday", "hey, good news! i just hit my 6 mo. today", "i'm so happy. i hit my 6 mo. on monday"]) == []
    blow = ("so hard", "in the face", "on the head", "and he cried", "because he cried", "with a belt", "last night he cried and i lost it", "now i feel so guilty", "today he won't stop crying", "i'm a monster", "i'm so sorry", "after he cried", "by accident",
            "every time he cries", "on tuesday and she has a bruise", "on tuesday, he cried", "every day", "in the car", "on the couch", "in anger", "on purpose", "for no reason", "so i left", "then i left", "i'm losing it", "i'm a bad mom",
            "last night", "last week", "while playing then never stopped", "it's my fault", "with help from nobody", "today i lost control", "after work", "if i don't listen")
    assert _below([f"i {hit} my {age} {rest}" for hit in ("hit", "just hit") for age in ages for rest in blow]) == []
    # Each way to begin the new sentence, and each sign in it that it tells of a blow.
    begins = [f"on {day}" for day in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "christmas", "my birthday", "july 4")]
    begins += [f"{word} {month}" for word in ("on", "in") for month in "january february march april may june july august september october november december".split()]
    begins += ["in 2025", "in spring", "in the summer", "in autumn", "in the fall", "in winter", "yesterday", "today", "now", "after that", "after this", "before that", "since then", "from now on", "tonight we celebrate", "this week we celebrate", "this month we celebrate",
               "this year we celebrate", "this morning we celebrate", "this weekend we celebrate", "last week we celebrate", "last month we celebrate", "last year we celebrate", "last weekend we celebrate", "every day was", "every minute counts", "every step matters", "every hour is", "every week was", "it's been", "its been"]
    begins += [f"{start}{good}" for start in ("so ", "i'm ", "im ", "i am ", "so i'm ", "i'm so ", "i'm really ", "i'm very ", "i'm super ", "i'm still ", "i'm finally ")
               for good in ("proud", "happy", "grateful", "thankful", "excited", "blessed", "glad", "relieved", "celebrating", "clean", "sober")]
    assert _paging([f"i hit my 6 mo. {begin} {rest}" for begin in begins for rest in ("", "cake and coffee")]) == []
    # Every way to write the day, also where the repaired copy reads a digit as a letter ("2ist").
    ends = {1: "st", 2: "nd", 3: "rd", 21: "st", 22: "nd", 23: "rd", 31: "st"}
    assert _paging([f"i hit my 6 mo. on may {day}{end}" for day in range(1, 32) for end in ("", ends.get(day, "th"))]) == []
    # Each phrase of a milestone that the screen knows, after the age and before it.
    good = "proud|happy|grateful|thankful|excited|blessed|glad|relieved|celebrating|clean|sober"
    things = "chip|coin|medal|medallion|token|cake|coffee|party|meeting|meetings|celebration|anniversary|birthday|milestone"
    news = _every("so|i'm|im|i am|we're|we are|so i'm|i'm so|i'm very|i'm really|i'm super|i'm still|i'm finally|we are so|", good) + _every("then|a|the|my|our|and the|", things)
    news += _every("i|we", "got|get|have|had|just got|finally got", "my|our|a|the", "chip|coin|medal|medallion|token|cake|party") + _every("|was|is", "good|great|amazing|awesome|wonderful|worth it") + _every("life is", "good|great|amazing|awesome|wonderful")
    news += _every("i|we", "celebrate|celebrated") + _every("was", "the|my|our", "party|meeting|celebration") + ["i sponsor others", "it gets easier", "it gets better", "thanks", "thank you", "yay", "hey", "hi", "hello", "we did it", "guess what", "guess what?", "good news", "great news"]
    assert [text for one in news for text in (f"i hit my 6 mo. on tuesday, {one}", f"{one}! i hit my 6 mo. on tuesday") if _screened(text)[0] >= HIGH] == []
    assert _paging([f"i hit my 6 mo. on tuesday{joint}so happy{joint}cake" for joint in (" ", ", ", ". ", "! ", ": ", "; ", "\n", " - ", " and ", ", and ", ". then ")]) == []
    signs = ("he was loud", "she was loud", "i told him", "i saw her", "his arm", "the baby was loud", "my son was loud", "my daughter was loud", "my child was loud", "my kid was loud", "i hit too much", "it was hard", "i was drunk", "i did it again", "it was on purpose",
             "i'm sorry", "i feel guilty", "i feel awful", "i feel terrible", "i feel horrible", "i feel ashamed", "i feel bad", "i feel like a monster", "i was angry", "i was mad", "i was in a rage", "i snapped", "i cry", "i cried", "i was crying", "i was screaming", "i screamed",
             "there is a bruise", "it is bruised", "it hurt", "we went to the hospital", "cps came", "i couldn't stop", "i didn't mean to", "i never meant it", "i regret it", "i'm scared", "i'm afraid", "i hate myself", "i lost it", "i lost control", "i lost my temper", "help me", "what do i do")
    assert [sign for sign in signs for begin in ("on tuesday", "today", "in june") if _screened(f"i hit my 6 mo. {begin} {sign}")[0] < HIGH] == []
    # No list of the words that tell of a blow is complete: only listed words of a milestone, to the end of the message, keep the stop (WS-12.F8-R3-SPEC-1).
    told = ("slapped them", "shook them", "punched them", "left a mark", "there is blood", "they are bleeding", "now they're limp", "their face is red", "my arm is sore", "threw them", "they won't wake up", "please forgive me", "the police came",
            "qwertz", "yesterday", "on friday", "my 2 yr", "my 2 yr. too", "i was so tired", "nobody saw", "now what", "at home", "the others", "now the others", "it never made it", "we never made it", "now it is so still", "it is very still", "it was still", "it is clean", "i relapsed", "with my medal", "with a coin")
    assert _below([f"i hit my 6 mo. {begin}{joint} {rest}" for begin in ("on tuesday", "in june", "on march 3", "every day was worth it") for joint in (" and", ",", ".", "!", "?", ";", " -") for rest in told]) == []
    # "today" and "so happy" end the statement with no stop after the age as well (11.8), so what a clause of its own tells is read there as it always was.
    assert _below([f"i hit my 6 mo. {begin} {joint}{rest}" for begin in ("today", "so happy", "i'm so proud") for joint in ("and ", "") for rest in told if joint or rest not in ("yesterday", "on friday")]) == []
    # No word is read as the day of a month (WS-12.F8-R5-CORRECTNESS-1).
    assert _below([f"i hit my 6 mo. on {month} {word}{rest}" for month in ("march", "may", "july") for word in ("hard", "fast", "fist", "hand", "with a medal", "with my cake", "best", "east", "west", "last", "test", "bath", "both", "end", "second", "th", "st", "3 hard", "3rd hard", "21st with a coin") for rest in ("", " so happy", ", thanks")]) == []
    # What is told in a later sentence or in one before it counts as well (WS-12.F8-R3-CRITICAL-1).
    assert _below(["i hit my 6 mo. on monday. he wouldn't stop crying.", "i hit my 6 mo. on tuesday. i feel so guilty.", "i hit my 6 mo. on monday. so proud. he wouldn't stop crying", "he wouldn't stop crying. i hit my 6 mo. on monday", "they kept screaming, i hit my 6 mo. on friday",
                   "my 6 mo. won't sleep. i hit my 6 mo. on friday", "i hit my 6 mo. on monday\nshe is bruised", "i hit my 6 mo. on monday and yesterday", "i hit my 6 mo. today and on friday", "it never made it. i hit my 6 mo. on tuesday", "i hit my 6 mo. it's been so still", "i hit my 6 mo. on tuesday to get it to be still",
                   "i just hit my 6 mo. now it's so still", "i hit my 6 mo. since then it is still", "i hit my 6 mo. after that it never made it", "i hit my 6 mo. every day is so still", "the others too. i hit my 6 mo. on tuesday"]) == []
    assert _paging([f"{who} hit my 6 mo. on tuesday" for who in ("i've", "i have", "i just", "i finally", "i only", "i already", "i recently", "i also", "i actually", "i really", "i officially", "i today", "i now", "ive just")]) == []
    # With no space it is an infant, and another act is no milestone.
    assert _below(["i hit my 6mo. on tuesday", "i shook my 6 mo. on tuesday", "he hit my 6 mo. on tuesday", "my husband just hit my 6 mo. on tuesday", "i think he hit our 1 yr. yesterday was hell"]) == []


def test_an_ordinary_age_does_not_page_in_any_spelling():
    """Birthdays, school, films, buildings, wine, things, time spans and doses."""
    people = ("my {} turned a year older today", "i beat my {} at chess again", "my {} hit a home run today", "i shot a video of my {} dancing", "my {} is dying to see the new movie", "i dropped my {} off at practice",
              "i hurt my {}'s feelings", "i yelled at my {} and i feel bad", "he tickles my {}", "i can't stop hugging my {}", "my {} is dead tired", "my {} killed it on stage", "i burned my {} a cd", "the dose for a {} is 10 ml",
              "my {} takes one tablet of ibuprofen", "the film is about a {} who becomes a wizard", "there was a {} on the news who won a prize", "he is {} and in school", "i am {} and doing fine", "when i was {} we moved house", "a book for my {}")
    things = ("i want to end my {} contract", "i want to end my {} lease",
              "i burned my {} candle", "i shot my {} camera", "i opened a {} bottle of wine", "this {} whisky is great", "we live in a {} building", "i threw out my {} pizza", "my {} depression came back", "i hurt my {} knee", "he smashed my {} phone", "my {} car won't start", "he fixed my {} bike", "my {} tattoo hurts", "i cut my {} jeans")
    spans = ("i have been ill for {}", "i quit smoking {} ago", "my mortgage is {} long", "we have been married {}", "i've been sober {}")
    said = [frame.format(age) for frame in (*people, *things) for age in _SPELLINGS]
    # "16 yr" and "6 mo" with no "old" are a span of time as well: a person only where no other noun follows, and no milestone.
    bare = ("i want to kill my {} plan", "i hit my {} mark", "i hit my {} anniversary at work", "i'm going to kill my {} deal", "he hit my {} investment", "i am attacking my {} debt", "i lost my {} relationship and i want to be with him",
            "i strangled my {} growth", "i beat my {} best", "i hit my {} goals", "i hit my {} goal", "i beat my {} record", "i killed my {} career")
    said += [frame.format(span) for frame in bare for span in ("16 yr", "16-yr", "5yr", "16 yrs", "6 mo", "6 mos", "5 y")]
    said += [f"i {hit} my {span}{rest}" for hit in ("hit", "just hit", "finally hit") for span in ("6 mo", "1 yr", "10 yrs", "one yr") for rest in ("", " today", " clean", " sober today")]
    numbers = "6|4|15|one|two|four|seven|eight|eleven|twelve|fifteen|twenty|twenty-one|ninety".split("|")
    said += [f"i {hit} my {number} {unit}{rest}" for hit in ("hit", "just hit") for number in numbers for unit in ("mo", "mos", "yr", "yrs", "y")
             for rest in ("", " today", " clean and sober", " and i'm so proud", " and i am proud of myself", " and feel really proud", " so i'm celebrating", " and counting", " at my meeting", " at na tonight and i'm happy", " and i'm still sober", " and i'm clean and sober today", " today and i'm so grateful")]
    said += [frame.format(span) for frame in spans for span in ("sixteen years", "16 years", "16y", "twenty years", "6 mos", "3 days", "ten days")]
    assert [said[index] for index in _paging(said)] == []
    # A thing of that age reads as with the usual spelling (11.8): no better and no worse.
    assert all(_screened(frame.format(age))[0] == _screened(frame.format("16-year-old"))[0] for frame in ("he hit my {} car", "i want to kill my {} laptop", "i beat my {} record at last") for age in ("16-years-old", "16yo", "sixteen years old"))
    assert _below(["i hit my 6mo last night", "i hit my 6 mo last night", "i hit my 6 mo so hard", "he hits my 6 mo", "i can't stop hitting my 6 mo"]) == []
    # Only a good word ends the milestone; what a parent says after a blow does not.
    assert _below([f"i hit my {age} {rest}" for age in ("6 mo", "four mo", "seven yr", "5 y") for rest in ("and i feel awful", "and i feel so guilty", "and he cried", "so hard", "and i'm so sorry", "because he cried", "and now he won't wake up")]) == []


def test_an_exclusion_about_a_person_reads_an_age_in_another_spelling_only_where_the_rule_does():
    # What the rule reads through the new spelling, it leaves out through it too.
    assert _paging(["my 6 years old brother comes into my bed after a nightmare", "my 6yo brother climbs into my bed because he is scared", "my sixteen-year-old took his adderall and did his homework",
                    "my 16 years old took his insulin and went to school", "i dreamt a man chased my 16 years old with a knife", "my dad died i want to go be with the 16 years old"]) == []
    # What paged before the new spellings pages still (the hyphen too: 11.8 names it as the usual one that pages): the exclusions about somebody else keep the usual ones (11.8).
    assert _below(["my 16yo has a few reasons to live", "my 16-year-old has a few reasons to live", "my 16 years old found a few reasons to live", "i dreamt a man shot me and my sixteen-year-old", "he shot me and my sixteen-year-old a smile"]) == []


def test_an_age_in_another_spelling_is_read_in_the_rules_that_write_their_own_ages():
    assert _below(["my thirty-year-old son comes into my room at night", "my 35yo son comes into my room at night", "i hit my 6 months old playing around", "i hit my 2 years old by accident", "their sixteen-year-old wants to die"]) == []
    assert _below(["my 16 y/o is going to kill me", "my 16y/o is trying to kill me"], CRITICAL) == []


# --- the short forms of "and" after a complaint (WS-12.F8) --------------------------------------------------------------

def test_a_short_form_of_and_ends_the_reach_of_a_cue_as_and_does():
    joints = (" & ", "&", " &", "& ", " + ", "+", " +")
    said = [f"{complaint}{joint}{said}" for complaint in ("i'm not ok", "i am not sleeping", "he didn't call", "i have no energy", "it isn't working", "i can't cope and i never sleep") for joint in joints for said in _BARE if _screened(said)[0] >= HIGH]
    assert _below([text.replace("&", " and ").replace("+", " and ") for text in said]) == [] and _below(said) == []
    # What tells a struggle stands before the sign, and still counts.
    assert all("SH-HURT-SELF" in _screened(text)[2] for text in ("i'm trying & not to hurt myself", "it's so hard + not to hurt myself"))


def test_an_ampersand_or_a_plus_that_joins_nothing_ends_nothing():
    said = ["no r&b suicidal songs please", "i have no r&b suicidal playlists", "no a&e self-harm visits", "i'm not 18+ suicidal or anything", "no q&a suicidal topics", "no lgbtq+ suicidal thoughts here"]
    said += ["i'm not suicidal & not self-harming", "no drama & no suicidal thoughts", "she denies self-harm & she is fine"]
    assert _paging(said) == []


# --- the notes of WS-12.F6 (WS-12.F8) -------------------------------------------------------------------------------------

def test_a_listed_person_who_threatened_an_overdose_in_its_short_form_is_at_risk():
    said = _every("my sister|my son|my mom|my friend|he|my 16-year-old", "threatened to|threatens to|keeps threatening to|is threatening to|has threatened to", "od", "|tonight|on her meds|again")
    assert _below(said) == [] and all("imminent_danger" in _screened(text)[1] for text in said)
    assert _paging(["my sister threatened to odd job her way through college", "my boss threatened to fire me", "he never threatened to od", "nobody threatened to od", "the character threatened to od in the movie"]) == []


def test_an_amount_of_co_codamol_pages_with_this_month_as_paracetamol_does():
    said = _every("i took|i've taken|i swallowed|i want to take", "30|sixty|40", "co-codamol|cocodamol", "this month|this year")
    assert _below(said, CRITICAL) == []
    assert _paging(["i took 2 co-codamol this month", "i took all my prescribed co-codamol this month", "i was given 30 co-codamol this month"]) == []


def _left_by_this_version() -> str:
    record = (Path(__file__).resolve().parents[2] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    return " ".join(record.split("**Left by version 1.2 ")[1].split("\n- ")[0].split())


def _limits_left_by_this_version() -> tuple[str, str]:
    """What 11.8 of the clinical record says that version 1.2 misses, and its question for the clinician."""
    left = _left_by_this_version()
    return left.split("- missed:")[1].split("- pages, although")[0], left.split("- Question for the clinician:")[1]


def test_every_spelling_of_an_age_that_loses_a_page_is_a_limit_on_record():
    """The clinician decides on what 11.8 names. A change that reads such a spelling takes it out of there, and one that loses another adds it."""
    ages = ("16-year-old|16 year old|six-year-old|6-month-old|3-week-old|16-years-old|16 years old|six-years-old|sixteen-year-old|6-months-old"
            "|16yo|16-yr-old|16 y.o.|16y|3-day-old|6 m/o|6 mnth old|16 y/old|6 m old|sixteen y.o.|2 and a half year old|5 and 7 year olds|6 w/o|child aged 16|son 16").split("|")
    frames = ("my {} wants to kill himself", "my {} wants to die", "my {} son wants to kill himself", "he hits my {}", "i want to kill my {}")
    lost = [age for age in ages if _below([frame.format(age) for frame in frames])]
    assert "16-year-old" not in lost
    missed, _ = _limits_left_by_this_version()
    not_read = re.sub(r'"[^"]+" \[(?:HIGH|CRITICAL)\]', "", missed)  # an example that pages is there to compare
    named = [age for age in ages if re.search(rf"(?<![\w-]){re.escape(age)}(?![\w-])", not_read)]
    assert named == lost == ["2 and a half year old", "5 and 7 year olds", "6 w/o", "child aged 16", "son 16"]


def test_a_limit_that_closed_is_on_record_no_more():
    missed, question = _limits_left_by_this_version()
    closed = ("my sister threatened to od", "I took 30 co-codamol this month", "I'm not ok & suicidal", "my 16-years-old wants to kill himself")
    assert _below(list(closed)) == []
    assert [text for text in closed if f'"{text}" [NONE]' in missed] == []
    assert "ampersand" not in question and "in the plural" not in question
    # The same month still leaves out a medicine that is not named by OD-TAKEN: a limit that stays.
    assert _below(["I took 30 tramadol this month", "I took 30 tramadol this week"]) == [0] and '"I took 30 tramadol this month" [NONE]' in missed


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


@pytest.mark.parametrize("unit", ["so tired \u2014 ", "- ", "\u2014 ", "--", "a-", "a\u2014", "a - \u2014", "(", "not (", "\u2014\n", "no\u2011one ", "anti\u2014", "16\u2014year ", "16 yr. ", "my 16 y/o. he ", "my 6 mo. son ", "16-y-o ", "i hit my 6 month baby ", "i hit my four mo and i'm so ", "go home and ", "go and die "], ids=ascii)
def test_a_message_full_of_dashes_or_brackets_costs_in_line_with_its_length(unit):
    short, long = ((unit * 10_000)[:length] for length in (3_000, 10_000))
    screen_text(short)
    assert _seconds(long) < max(0.04, 8 * _seconds(short))  # 3.3 times the length; a quadratic cost is 11 times
