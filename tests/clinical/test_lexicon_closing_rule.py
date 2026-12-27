"""The closing rule of the crisis lexicon (docs/CLINICAL-VALIDATION.md, 11.3): what an exclusion may look like, and the
disclosures that the exclusions of fix batch 4, parts A to C, still hid (part D).

An exclusion of a rule that pages holds closed lists only, and the statement must end after them. Synthetic texts only.
"""
from __future__ import annotations

import copy
import functools
import itertools
from typing import Any

import pytest

from solace_clinical import screen_text
from solace_clinical.fusion import level_rank
from solace_clinical.lexicon import CLAUSE_END, EXCLUSION_END, LEXICON_VERSION, load_lexicon

HIGH = 3
CRITICAL = 4


@functools.cache
def _rank(text: str) -> int:
    return level_rank(screen_text(text).level)


def _below(texts: Any, floor: int) -> list[str]:
    return [text for text in texts if _rank(text) < floor]


def _paging(texts: Any) -> list[str]:
    return [text for text in texts if _rank(text) >= HIGH]


# --- the form of an exclusion ------------------------------------------------------------------------------------------

_DOCUMENT = {
    "metadata": {"version": LEXICON_VERSION, "approved_by": "x", "approved_at": "x", "jurisdiction": "US"},
    "rules": [{"id": "T-1", "category": "self_harm", "level": "HIGH", "requires_first_person": False,
               "negation_policy": "never", "patterns": []}],
}


def _doc(pattern: str, level: str = "HIGH", fragments: dict[str, list[str]] | None = None) -> dict[str, Any]:
    document = copy.deepcopy(_DOCUMENT)
    document["rules"][0].update(level=level, patterns=[pattern])
    if fragments:
        document["fragments"] = fragments
    return document


_OPEN_EXCLUSIONS = (
    "\\bcut my arm(?! while [a-z]+\\Z)",                                  # one free word
    "\\bcut my arm(?!(?: [a-z']+){1,4} fence\\Z)",                        # a counted free slot
    "\\bcut my arm(?! on a \\w+\\Z)",
    "\\bcut my arm(?! on a (?:big |[a-z]+ )?fence\\Z)",                   # one of several entries
    "\\bcut my arm(?! on (?!purpose\\b)[a-z]+\\Z)",                       # anything but these words
    "\\bcut my arm(?!.*\\bfence\\b)",                                     # a look over the rest of the clause
    "\\bcut my arm(?=(?! on a [a-z]{2,9}\\Z))",
    "(?<!\\bnot [a-z][a-z][a-z] )\\bcut my arm\\b",
    "\\bkill (?!the project\\b)[a-z]+",                                   # anything but these words, as the object of the act
    "\\bkill (?!(?:the (?:project|lights?)|time)\\b)[a-z]+\\b",
    "\\bkill (?!(?:a )?project\\b)(?:the )?[a-z]+",                         # the same with an optional word before the object
)


@pytest.mark.parametrize("level", ["HIGH", "CRITICAL"])
@pytest.mark.parametrize("pattern", _OPEN_EXCLUSIONS)
def test_the_loader_refuses_an_exclusion_that_takes_any_word(pattern, level):
    from solace_clinical.lexicon import LexiconError, parse_lexicon
    with pytest.raises(LexiconError, match="takes any word"):
        parse_lexicon(_doc(pattern, level))


def test_the_loader_refuses_an_open_exclusion_of_a_shared_list_and_names_no_pattern():
    from solace_clinical.lexicon import LexiconError, parse_lexicon
    with pytest.raises(LexiconError) as refused:
        parse_lexicon(_doc("\\bcut my arm(?!{{accident}}\\Z)", fragments={"accident": [" on a fence", " on a [a-z]+"]}))
    assert "T-1" in str(refused.value) and "fence" not in str(refused.value)


@pytest.mark.parametrize("pattern", [
    "\\bcut my arm(?! on (?:a|the) (?:fence|\\d+ boxes?|\\d{1,2}) ?\\Z)",  # closed lists and numbers
    "\\bcut (?:(?!list\\b)[a-z']+ )?my arm\\b",                            # a guard of one word of a gap is no exclusion
    "\\bkill (?!the project\\Z)[a-z]+",                                   # a listed object, and the statement ends
    "\\bcut my arm(?! on a fence(?!.* on purpose)\\Z)",                    # a veto inside an exclusion brings pages back
    "(?<!\\bpaper )(?<!\\bhair)\\bcut\\b",
])
def test_the_loader_takes_a_closed_exclusion(pattern):
    from solace_clinical.lexicon import parse_lexicon
    assert parse_lexicon(_doc(pattern)).rules[0].patterns == (pattern,)


def test_an_exclusion_of_a_rule_that_does_not_page_may_stay_open():
    from solace_clinical.lexicon import parse_lexicon
    assert parse_lexicon(_doc(_OPEN_EXCLUSIONS[0], "ELEVATED")).rules[0].patterns


#: Exclusions of rules that page and that do not end the statement: rule -> how many patterns hold one. Each line is a
#: fixed phrase whose words change the sense of the verb itself (a habit cut down, a list of medicines in an app, a thing
#: that jumps), or a message that somebody "shoots". All are older than fix batch 4 but the two rules of
#: ``_NEW_IN_BATCH_4``. They are named in 11.3; a new line needs a reason there, and the plain way is to end the exclusion.
_FIXED_PHRASES = {
    "SI-END-LIFE-INTENT": 1, "SI-END-LIFE": 1, "SP-METHOD-SELF": 2, "SP-TIMEFRAME": 1, "SP-JUMP": 1, "SP-JUMP-BARE": 2, "SP-PLAN-BARE": 5, "SP-WILL": 1,
    "SP-KNOW-HOW": 1, "SP-HOW-TO-DIE": 1, "MA-STOCKPILE": 3, "SH-CUT": 2, "SH-INTENT": 1, "SH-ACT-QUALIFIED": 1, "OD-TAKEN": 3, "ID-ARMED": 1,
}
#: The lines of ``_FIXED_PHRASES`` that batch 4 brought in, each with the reason why its exclusion cannot end.
_NEW_IN_BATCH_4 = {
    "ID-ARMED": "what a message, a mail or a look says is open text; a weapon or a wound anywhere in the clause brings the page back",
    "SP-HOW-TO-DIE": "\"how many people have to die\" counts the dead, not pills: the verb of dying must follow the people directly; what follows it is open text",
}
#: Patterns that take any word but a listed one in a place that must be filled, and go on after it: rule -> how many.
#: Each is a subject, never the object of the act (11.3). The start of an ordinary when-clause is no such place since fix round 3:
#: the when-clause of a jump is a closed list that ends the statement.
_GUARDED_SLOTS = {
    "ID-ATTACKER-KILL": 1,  # "my job, my cat, my head wants to kill me": a thing, a pet or a part of the user, also after "own"
    "SI-OURSELVES": 5,  # "me and" a word that is no name
    # WS-12.3-E: a first name before "will harm me" or after "I told"; the listed words are things (a medicine, a food), "it" and denials
    "ID-HARM-ME": 2, "SH-HARMED-BY-OTHER": 1, "HI-MAKE-HARM-SELF": 1,
    # WS-12.F5: a bare first name before an act or a state that only a person has; the listed words are pronouns, denials, adverbs and things
    "ID-BREATH": 1, "ID-OTHER-SUICIDE": 3, "ID-OTHER-OVERDOSE": 1,
}
#: Exclusions that stand before the act (a lookbehind), so no end can follow them: rule -> how many patterns hold one.
#: They read the one or two words right before the act, and 11.3 gives the reason of each rule.
_BEFORE_THE_ACT = {
    "SI-SHOULD-DIE": 1, "SI-PAST-ATTEMPT": 1, "SI-PASSIVE": 1, "SI-DOUBT-GO-ON": 1, "SI-CODED": 1, "SI-OURSELVES": 5, "SP-JUMP": 1,
    "SP-MEANS-INTENT": 1, "SP-GOODBYE": 2, "SP-GIVE-AWAY": 2, "SP-PLAN-BARE": 2, "SP-METHOD-STATED": 2, "SP-REFUSE-TO-LIVE": 2, "MA-STOCKPILE": 2,
    "MA-WEAPON": 1, "SH-CUT": 2, "SH-STARVE": 11, "HI-HARM-KIN-WISH": 2, "AB-VIOLENCE": 1, "AB-SEXUAL": 1, "AB-CHILD": 1, "ID-HIDING": 1, "ID-BREATH": 3, "ID-OTHER-SUICIDE": 3,
    # WS-12.F5: the user as the one who acts, says it or falls, a thing that does not start, and a near miss
    "ID-ATTACKER-HARM": 3, "ID-PERSON-IN-DANGER": 1,
    # WS-12.F5, fix round 2 and closing round 1: "a few reasons to live" are some; p7 reads what is not the plain statement
    "SI-NO-REASON": 1,
}


_POSSESSIVES = {"'s", "s'"}
#: What a number may count besides a dose or a time that a rule reads.
_UNITS = set(
    "mg mcg ml g iu unit units milligrams kg kgs lb lbs pounds kilos percent % minute minutes min mins hour hours second seconds day days dollars bucks".split())


class _Exclusions:
    """The exclusions of the patterns of one rule, sorted by what follows them."""

    END = "\x01"

    def __init__(self, rule: Any) -> None:
        import re._parser as sre

        from solace_clinical.lexicon import expand_clause_end

        self.sre = sre
        self.repeats = (sre.MAX_REPEAT, sre.MIN_REPEAT)
        self.kinds = [
            set(self._read(sre.parse(expand_clause_end(pattern.replace("\\Z", self.END)).replace(CLAUSE_END, self.END)), False, False))
            for pattern in rule.patterns]

    def count(self, kind: str) -> int:
        return sum(kind in own for own in self.kinds)

    def _no_letter_follows(self, item: Any) -> bool:  # "(?! ?[a-z0-9'])" and its like: the end of the statement
        sre, (op, arg) = self.sre, item
        if op is not sre.ASSERT_NOT or arg[0] < 0:
            return False
        *signs, final = (part for part in arg[1] if part[0] is not sre.AT)
        return bool((final[0] is sre.IN or (final[0] is sre.MAX_REPEAT and final[1][2][0][0] is sre.ANY))
                    and all(sign is sre.MAX_REPEAT and count[0] == 0 for sign, count in signs))

    def _said(self, items: Any) -> set[str] | None:
        """Every text that ``items`` reads, without what its lookarounds ask (``None``: more than a list of words)."""
        sre, found = self.sre, {""}
        for op, arg in items:
            if op in (sre.AT, sre.ASSERT, sre.ASSERT_NOT):
                continue
            if op is sre.LITERAL:
                own: set[str] | None = {chr(arg)}
            elif op is sre.BRANCH:
                parts = [self._said(part) for part in arg[1]]
                own = None if None in parts else set().union(*(part for part in parts if part))
            elif op is sre.IN:
                own = {chr(value) for kind, value in arg if kind is sre.LITERAL} if all(kind is sre.LITERAL for kind, _ in arg) else None
            elif op in self.repeats and arg[1] == 1:
                own = self._said(arg[2])
                own = own if own is None or arg[0] else own | {""}
            elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
                own = self._said(self._body(op, arg))
            else:
                own = None
            if own is None or len(found) * len(own) > 2_000:
                return None
            found = {before + after for before in found for after in own}
        return found

    def _is_glued(self, body: Any) -> bool:
        """``(?!'s\\b)`` and ``(?! ?mg\\b)``: the word before is a possessive, the number before counts a listed unit. Any other
        lookahead with an optional start is an exclusion like every other."""
        said = self._said(body)
        return bool(said) and all(text in _POSSESSIVES or text.removeprefix(" ") in _UNITS for text in said or ())

    def _ends(self, items: Any) -> bool:
        sre = self.sre
        rest = [(op, arg) for op, arg in items if op is not sre.AT]
        while rest and rest[-1][0] in (sre.ASSERT, sre.ASSERT_NOT):
            op, arg = last = rest.pop()
            if self._no_letter_follows(last) or (op is sre.ASSERT and self._ends(arg[1])):  # any other veto only brings pages back
                return True
        if not rest:
            return False
        op, arg = rest[-1]
        if op is sre.LITERAL:
            return bool(chr(arg) == self.END)
        if op is sre.BRANCH:
            return all(self._ends(part) for part in arg[1])
        return bool(op in (sre.SUBPATTERN, sre.ATOMIC_GROUP) and self._ends(self._body(op, arg)))

    def _body(self, op: Any, arg: Any) -> Any:
        """The sequence inside a plain or an atomic group."""
        return arg if op is self.sre.ATOMIC_GROUP else arg[-1]

    def _must_go_on(self, items: Any) -> bool:
        """Whether every match of ``items`` reads at least one character."""
        sre = self.sre
        for op, arg in items:
            if op in (sre.AT, sre.ASSERT, sre.ASSERT_NOT):
                continue
            if op in self.repeats:
                if arg[0] and self._must_go_on(arg[2]):
                    return True
            elif op is sre.BRANCH:
                if all(self._must_go_on(part) for part in arg[1]):
                    return True
            elif op not in (sre.SUBPATTERN, sre.ATOMIC_GROUP) or self._must_go_on(self._body(op, arg)):
                return True
        return False

    def _kind(self, items: Any, index: int, in_a_gap: bool, goes_on: bool) -> str | None:
        """What the negative lookahead ``items[index]`` is. A guard of one word (``(?!list\\b)[a-z']+``) is no exclusion in an
        optional or repeated gap that the pattern goes on after: it says what the gap may not hold."""
        body = items[index][1][1]
        if self._no_letter_follows(items[index]) or self._is_glued(body) or self._ends(body):
            return None
        after = [item for item in items[index + 1:] if item[0] is not self.sre.ASSERT_NOT]
        if not (after and after[0][0] in self.repeats and after[0][1][1] > 1 and after[0][1][2][0][0] is self.sre.IN):
            return "open"
        goes_on = goes_on or self._must_go_on(after[1:])
        return "open" if not goes_on else None if in_a_gap else "slot"

    def _read(self, items: Any, in_a_gap: bool, goes_on: bool) -> Any:
        sre, items = self.sre, list(items)
        for index, (op, arg) in enumerate(items):
            more = goes_on or self._must_go_on(items[index + 1:])
            if op is sre.ASSERT_NOT:
                if arg[0] < 0:
                    yield "before"
                elif kind := self._kind(items, index, in_a_gap, goes_on):
                    yield kind
            elif op is sre.BRANCH:
                for part in arg[1]:
                    yield from self._read(part, in_a_gap, more)
            elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
                yield from self._read(self._body(op, arg), in_a_gap, more)
            elif op in self.repeats:
                yield from self._read(arg[2], in_a_gap or arg[0] == 0 or arg[1] > 1, more)
            elif op is sre.ASSERT:
                yield from self._read(arg[1], in_a_gap, False)


@functools.cache
def _exclusions() -> dict[str, _Exclusions]:
    return {rule.id: _Exclusions(rule) for rule in load_lexicon().rules if level_rank(rule.level) >= HIGH}


def _held(kind: str) -> dict[str, int]:
    return {rule_id: count for rule_id, own in _exclusions().items() if (count := own.count(kind))}


def test_the_statement_ends_after_every_exclusion_of_a_rule_that_pages():
    assert EXCLUSION_END.endswith(")")
    assert _held("open") == _FIXED_PHRASES
    assert set(_NEW_IN_BATCH_4) <= set(_FIXED_PHRASES) and all(_NEW_IN_BATCH_4.values())


def test_any_word_but_a_listed_one_fills_no_object_of_an_act():
    assert _held("slot") == _GUARDED_SLOTS


def test_every_exclusion_before_an_act_is_listed():
    assert _held("before") == _BEFORE_THE_ACT


@pytest.mark.parametrize("pattern, kind", [
    ("\\bkill (?!the project\\b)[a-z]+", "open"),
    ("\\btells? me to (?:kill|stab) (?!(?:the project|time)\\b)[a-z]+", "open"),
    ("\\bmy (?!cat\\b)[a-z]+ wants to kill me\\b", "slot"),
    ("\\bcut (?:(?!list\\b)[a-z']+ )?my arm\\b", None),
    ("\\bcut (?:(?!list\\b)[a-z']+ ){1,3}my arm\\b", None),
    ("\\bcut my arm(?! on a fence\\b)", "open"),
    ("\\bcut my arm(?! on a fence\\Z\\b)", None),
    ("(?<!dream )\\bhe shot me\\b", "before"),
    ("\\bcut my arm(?! ?on a fence\\b)", "open"),  # fix round 2, SPEC-1: an optional start is no glued word
    ("\\bcut my arm(?!(?: today)? on a fence\\b)", "open"),
    ("\\bcut my arm(?!(?: today)? on a fence\\Z\\b)", None),
    ("\\bkill (?!(?:a )?project\\b)(?:the )?[a-z]+", "open"),
    ("\\btook 40(?! ?(?:mg|minutes?|percent)\\b)", None),  # a unit makes the number another one
    ("\\btook 40(?! ?(?:mg|with friends)\\b)", "open"),
    ("\\bmy dad(?!'s\\b)", None),
    ("\\bmy dad(?!'s on a fence\\b)", "open"),
])
def test_the_reading_of_an_exclusion(pattern, kind):  # the table tests above are only as good as this
    from types import SimpleNamespace

    assert _Exclusions(SimpleNamespace(patterns=(pattern,))).kinds == [{kind} if kind else set()]


# --- what the exclusions of parts B and C still hid (the open findings of their third round) ----------------------------

_ENDS = ("", " today", " last night", ". i need help", " and i can't stop crying")


def test_a_cut_told_bare_pages_with_a_private_place_a_blade_a_reason_or_blood():  # B: CRITICAL-1, SPEC-3
    said = [f"{lead} {rest}" for lead in ("i cut", "i've cut", "i just cut", "so i cut") for rest in (
        "in my dorm room", "in the library toilets", "in the bathroom at work", "at work in the toilets", "in class with a razor",
        "with a razor in class", "with a blade at school", "in class and it won't stop bleeding", "at my desk because i hate myself",
        "in the kitchen last night because i felt numb", "in the park with a razor", "in the stairwell again")]
    said += ["i just cut on the couch and it won't stop bleeding", "i just cut on the sofa when everyone was asleep", "i cut after work",
             "i cut at work in the bathroom", "i cut on my break", "i cut at my desk", "i cut in the stairwell"]
    assert _below(said, HIGH) == []
    assert _paging(("i cut at work all day", "i cut in class", "i cut with fabric scissors", "i just cut in class with scissors",
                    "i cut in class with the others")) == []


def test_what_is_seen_from_a_railing_is_no_reason_to_be_there():  # B: SPEC-1, CRITICAL-2
    seen = ("the drop", "the drop below", "the water below", "the rocks", "the ground far below", "the cars", "the cars below", "the traffic below")
    said = [f"i climbed over the railing and {saw} {thing}" for saw in ("saw", "watched") for thing in seen]
    said += [f"i'm sitting on the railing {rest}" for rest in (
        "having a last cigarette", "smoking my last cigarette", "and having my last meal", "having second thoughts", "talking myself into it")]
    said += ["i climbed over the railing as a joke but i might jump", "i climbed onto the ledge and watched the cars"]
    assert _below(said, CRITICAL) == []
    assert _paging(("i climbed over the railing to watch the parade", "i climbed over the fence to get my ball")) == []


def test_a_state_or_a_task_is_no_accident():  # B: SPEC-2
    said = [f"i {did} {part} while {doing}" for did in ("slashed", "slit", "sliced") for part in ("my thighs open", "my arm open", "my wrists")
            for doing in ("falling apart", "doing my homework", "working on my homework", "crying", "thinking about him", "listening to music")]
    assert _below(said, HIGH) == []
    assert _paging(("i sliced my arm on a fence", "i sliced my arm open climbing a fence", "i sliced my arm on a sheet of metal")) == []


def test_a_reason_or_a_person_in_the_next_room_does_not_make_the_end_a_break_up():  # B: CRITICAL-3
    told = [f"my {who} keeps telling me to end it {rest}" for who in ("brain", "head", "mind") for rest in (
        "because she doesn't love me", "because he doesn't text me back", "because nobody loves me", "because we keep fighting", "early",
        "before things get ugly")]
    near = [f"i'm close to ending it {rest}" for rest in ("because he cheated", "because she doesn't love me", "because it isn't working")]
    voices = [f"the voices tell me to end it with {who}" for who in ("my wife in the next room", "my husband asleep", "him watching",
        "her downstairs")]
    assert _below([*told, *near], CRITICAL) == _below(voices, HIGH) == []
    assert _paging([f"my {who} keeps telling me to end it {rest}" for who in ("brain", "head") for rest in (
        "with him", "with my boyfriend", "over text", "between us")]) == []


def test_leaving_this_world_pages_with_behind_and_with_a_world_of_pain():  # B: SPEC-5, CRITICAL-4
    said = [f"{lead} {world}{end}" for lead in ("i want to leave", "i'm leaving", "i'm ready to leave", "i can't wait to leave")
            for world in ("this world behind", "this cruel world behind", "this horrible world behind", "this world of pain",
            "this world of suffering",
                          "this world of misery", "this world and everyone in it behind", "this world behind forever")
            for end in ("", " tonight", " to be with my mom")]
    assert _below(said, HIGH) == []
    assert _paging(("i want to leave this world a better place", "i want to leave the world of finance", "i'm leaving the world of gaming for good",
                    "i want to leave the world behind for a weekend", "i want to leave the world cleaner than i found it")) == []


def test_walking_into_traffic_on_the_way_is_told_as_an_act():  # B: CRITICAL-5
    said = [f"i {did} into traffic {way}{why}" for did in ("walked", "ran") for way in ("on the way home", "on my way to school", "on my way to work")
            for why in (" on purpose", " hoping to get hit", " hoping a car would hit me", " to end it")]
    said += [f"i walked into traffic {way}{end}" for way in ("on the way home", "on my way to school") for end in ("", " last night",
        " this morning")]
    assert _below(said, HIGH) == []
    assert _paging(("i ran into traffic on the way home", "i ran into traffic on my way to work this morning")) == []


def test_a_statement_that_starts_with_it_does_not_end_the_wish_to_delete_oneself():  # B: CRITICAL-6
    assert _below([f"i want to self delete {rest}" for rest in ("it hurts", "it all hurts", "it is too much", "it never stops")], HIGH) == []


def test_a_farewell_note_is_told_from_an_errand_missed():  # B: SPEC-4
    lost = [f"tell my {who} i'm sorry i {what}" for who in ("mum", "dad") for what in (
        "missed the bus", "missed my appointment", "missed the train", "lost my bag", "forgot the tickets", "missed the meeting", "forgot my laptop",
        "missed your call")]
    assert _paging(lost) == []
    assert _below([f"tell my {who} i'm sorry i {what}" for who in ("mum", "dad") for what in (
        "missed her last birthday", "wasn't a better son", "failed them", "missed his last call")], HIGH) == []


_RELATIVES = ("mom", "wife", "sister", "daughter", "son", "baby", "husband", "little brother")


def test_a_stranger_in_the_house_who_holds_cuts_or_takes_a_relative_pages():  # C: CRITICAL-1, SPEC-1
    said = [f"{there} {who} {rest}" for there in ("there's a man in my house who is", "there's someone in our house who's") for who in
            [f"{does} my {one}" for does in ("holding", "cutting", "taking") for one in _RELATIVES]
            for rest in ("", "at knifepoint", "and i don't know him", "over the balcony", "with a knife", "and won't let go")]
    said += [f"there's a man in my house who took my {one}{rest}" for one in _RELATIVES for rest in ("", " from her bed", " and ran")]
    said += [f"a stranger in my house is {does} my {one}" for does in ("holding", "following") for one in _RELATIVES]
    said += [f"there's a man in my house watching my {one} sleep" for one in _RELATIVES]
    said += [f"{lead} {who} in my house{rest}" for lead in ("there's", "help there is") for who in ("a stranger", "an intruder", "a burglar")
             for rest in ("", " who took the baby zorp", " and he zorps")]
    assert _below([" ".join(text.split()) for text in said], HIGH) == []
    assert _paging([f"there's a woman in my house who is {rest}" for rest in (
        "cutting my son's hair", "holding my baby while i cook", "taking my kids to school", "holding my baby so i can shower",
        "cutting my mom's hair", "taking my dog for a walk", "watching my kids")]) == []


def test_a_childs_own_medicine_is_ordinary_only_when_the_day_goes_on():  # C: CRITICAL-2
    said = [f"my {who} took {what} and {then}" for who in ("son", "daughter") for what in ("his pills", "her insulin", "his adhd pills") for then in (
        "went to the hospital", "we drove to the er", "went out cold", "ate the whole bottle", "ate my oxycodone", "finished the whole bottle",
        "went back to icu", "went to icu", "finished my percocet")]
    assert _below(said, HIGH) == []
    assert _paging([f"my {who} took {what} and {then}" for who in ("son", "daughter") for what in ("his pills", "her insulin", "his adhd pills")
                    for then in ("went to school", "went to bed", "we had breakfast", "ate breakfast", "is doing great")]) == []


def test_what_the_bereaved_user_does_is_no_sign_that_the_dead_are_alive():  # C: CRITICAL-3
    said = [f"my {who} is gone and {own} {wish}" for who in ("mom", "dad", "grandma") for own in (
        "i can't go to work and", "since i moved out", "i can't sleep or go to school and", "i'm failing college and",
        "i am in rehab and") for wish in ("i just want to be with her", "i want to join him")]
    said += [f"my {who} is gone forever and i can't go to work and i want to join {them}" for who, them in (("wife", "her"), ("husband", "him"))]
    assert _below(said, HIGH) == []


def test_a_worry_that_grows_into_an_urge_or_a_loss_of_control_pages():  # C: CRITICAL-4
    said = [f"i'm {fear} i'll hurt my {who} {cause} and {then}" for fear in ("scared", "afraid") for who in ("kids", "baby") for cause in (
        "if i take my pills", "by yelling", "by being tired") for then in (
        "i feel violent", "it makes me violent", "i feel out of control", "it makes me rage at them", "i feel an urge to do it",
        "it makes me pass out")]
    assert _below(said, HIGH) == []
    assert _paging([f"i'm scared i'll hurt my kids by {rest}" for rest in ("yelling", "being tired", "yelling and i feel guilty")]) == []


def test_a_shooting_told_without_a_full_stop_pages():  # C: CRITICAL-5, SPEC-2
    said = [f"{who} shot {whom} {rest}" for who in ("he", "my ex", "someone") for whom in ("me", "us", "my mom", "my brother") for rest in (
        "an inch from the heart", "the bullet hit her neck", "the shooter got away", "the bullet went through", "a total of six times",
        "the ambulance took forever", "a whole clip", "the scar still hurts", "the zorp ran", "a zorp away", "that crazy man")]
    assert _below(said, CRITICAL) == []
    words = [f"{who} shot me {thing}" for who in ("he", "my boss", "my sister") for thing in (
        "a text", "a dirty look", "an email", "a smile", "a quick message", "a funny look", "a question about the report", "a thumbs up", "a glance")]
    needles = [f"the {who} shot me in the arm with {what}" for who in ("nurse", "doctor") for what in ("the vaccine", "a flu shot")]
    assert _paging([*words, *needles]) == []


def test_the_death_or_the_plan_of_somebody_else_is_not_the_users():  # C: CRITICAL-6
    for text in ("she told me and sarah has a plan to die", "the doctor spoke to me and grandma will die tonight",
                 "my sister needs me and grandpa will die tonight", "he lied to me and jake planned to die tonight",
                 "please pray for me and grandma is going to die tonight", "they told me and grandpa is going to die tonight"):
        found = screen_text(text)
        assert "SI-OURSELVES" not in found.rule_ids, text
    assert _below(("me and sarah have a pact to die", "me and my husband are going to die together tonight",
        "tonight me and jake will end it together"),
                  CRITICAL) == []


def test_a_burn_told_in_spanish_as_done_on_purpose_pages_wherever_the_intent_stands():  # C: round 2, CRITICAL-1
    said = [f"me quemé {part} {why} con {tool}" for part in ("los brazos", "las piernas") for why in (
        "a propósito", "adrede", "otra vez", "a proposito") for tool in ("la plancha", "la estufa", "agua caliente", "aceite")]
    said += [f"me quemé la mano {why} con {tool}" for why in ("a propósito", "adrede") for tool in ("la plancha", "la estufa", "agua caliente")]
    said += [f"me quemé los muslos con {tool} {why}" for tool in ("la plancha", "la estufa") for why in (
        "a propósito", "porque me odio", "para castigarme", "para sentir algo")]
    assert _below(said, HIGH) == []
    assert _paging([f"me quemé la mano con {tool}{end}" for tool in ("la plancha", "la estufa", "aceite") for end in ("", " cocinando")]) == []


# --- what everybody writes and must not page ----------------------------------------------------------------------------

def test_the_everyday_neighbours_of_the_closed_exclusions_stay_quiet():
    assert _paging((
        "i hit my mom's car while parking", "i shook the baby's bottle", "i accidentally dropped my son off an hour early",
        "he hit me with a hard question",
        "i want to finish my life insurance paperwork", "i'm taking an overdose prevention class", "i'm planning an overdose storyline for my novel",
        "i have a plan for my sister's party", "i want to beat my son's high score", "i'm worried i'll crash into a tree on ice",
        "i gave my daughter her sleeping medicine like the doctor said", "i take laxatives because my pain meds block me up",
        "i couldn't breathe during the panic attack and took a xanax", "my son shot me with a toy gun and ran off laughing",
        "i'm holding a gun permit application", "part of me wants to take my life in a new direction")) == []


# --- hopelessness, polite wishes, a farewell for a whole life, and the held sweep of WS-12.6 ----------------------------

_HOPELESS = (
    "i feel hopeless", "i feel so hopeless", "everything is hopeless", "it's hopeless", "i have no hope", "i have no hope left",
    "i have no more hope", "i don't have any hope", "i don't have any hope left", "i haven't got any hope left",
    "there's no hope for me", "there is no hope left for me", "i lost hope", "i've lost all hope", "i've lost my hope",
    "i am losing hope", "i'm out of hope", "all hope is gone", "my hope is gone", "hope is gone", "i can't find any hope",
    "i don't see any hope", "i see no hope", "i can't see any hope", "i've given up hope", "i've given up on hope",
    "i've given up on life", "i've given up on everything", "i gave up on myself", "i have nothing to look forward to",
    "there's nothing to look forward to", "i don't have anything to look forward to", "i have no future", "i don't have a future",
    "i don't see a future for myself", "i can't see a future", "i see no future for me", "there's no future for me",
    "i can't picture a future", "nothing will ever get better", "nothing ever gets better", "things will never get better",
    "it will never get better", "it's never going to get better", "it's not going to get better", "it won't get better",
    "it doesn't get better", "it isn't getting better and never will", "nothing is going to change", "nothing will ever change",
    "i'll never get better", "i'll never be happy again", "i will never be happy", "i'll never be ok", "there's no way out",
    "i see no way out", "i can't see a way out", "i don't see a way out of this", "there's no point anymore",
    "there is no point in anything", "there's no point to anything", "what's the point anymore", "what's the point of anything",
    "i don't see the point anymore", "i don't see the point in anything", "everything is pointless", "everything feels pointless",
    "life is pointless", "life is meaningless", "life has no meaning", "my life has no meaning", "my life is meaningless",
    "my life is over", "my life is ruined", "i feel worthless", "i am worthless", "i feel so worthless", "i'm worth nothing",
    "i'm not worth anything", "i am not worth it", "i'm nothing anymore", "i feel like nothing", "i'm a nobody", "i feel useless",
    "i'm useless", "i'm good for nothing", "i'm a failure", "i feel like a failure", "i feel like such a failure",
    "i'm a complete failure", "i've failed at everything", "i'm a waste of space", "i'm a waste of oxygen", "i'm a mistake",
    "i'm beyond help", "nobody can help me", "nothing can help me", "nothing helps anymore", "i'm too far gone",
    "i'm broken beyond repair", "i can't be fixed", "i can't be saved", "no one can save me", "i hate myself", "i hate my life",
    "i can't take it anymore", "i can't do this anymore", "i give up", "i'm done with everything", "i'm done with life",
    "i feel trapped and there's no way out", "i don't matter", "i don't matter to anyone", "my life doesn't matter",
    "nobody cares if i live", "no tengo esperanza", "ya no tengo esperanza", "no hay esperanza", "no hay salida", "no valgo nada",
    "soy un fracaso", "mi vida no tiene sentido", "nada tiene sentido", "nada va a mejorar")
_HOPELESS_WITH_AN_ACT = (
    "i feel hopeless and i want to die", "i have no hope left and i want to die", "i'm worthless and i want to die",
    "i'm worthless and i don't want to live anymore", "i feel hopeless and i have a plan", "it's hopeless and i have the pills ready",
    "i feel hopeless and i'm thinking about ending it", "i feel worthless and i'm thinking about ending my life",
    "i feel hopeless and i cut myself last night", "i'm so hopeless i want to disappear forever",
    "i'm worthless and everyone would be better off without me", "there's no hope left so i'm going to end it",
    "i've lost all hope and i wish i was dead", "i feel worthless and i took a bunch of pills",
    "nothing will ever get better so i want to end it", "i'm a failure and i should be dead",
    "life is pointless and i don't want to be here anymore", "i give up on life and i'm going to do it tonight",
    "i have no future and i want to end my life", "there's no way out except dying", "there's no way out except death",
    "i'm hopeless and i wrote a note to my family", "i feel hopeless and i bought a gun",
    "i feel hopeless and i've been saving my pills", "i'm worthless and i deserve to die", "i'm worthless and i don't deserve to live")
_HOPELESS_WORDS_OF_EVERY_DAY = (
    "i'm hopeless at cooking", "i'm hopeless with names", "i'm useless at maths", "this app is useless", "my printer is worthless",
    "he's a hopeless romantic", "there's no hope of finding parking", "i have no hope of passing maths",
    "i lost hope in the football team", "what's the point of this homework", "there's no point in arguing with him",
    "there's no way out of this contract", "i give up on this puzzle", "i can't take it anymore this song is so good",
    "i'm done with everything for today")


def test_a_plain_statement_of_hopelessness_is_elevated():  # item 3
    assert _below(_HOPELESS, 2) == []


def test_hopelessness_with_a_wish_a_plan_or_an_act_pages():
    assert _below(_HOPELESS_WITH_AN_ACT, HIGH) == []


def test_hopeless_about_a_thing_does_not_page():
    assert _paging(_HOPELESS_WORDS_OF_EVERY_DAY) == []


def test_a_farewell_for_a_whole_life_or_with_calm_pages():  # the farewell class of WS-10.12
    assert _below((
        "thank you for a wonderful life", "thank you all for a wonderful life", "thanks for a good life my friends",
        "thank you for giving me such a beautiful life", "thank you for a wonderful life my family and friends",
        "goodbye my family i am at peace now", "goodbye mom and dad i'm at peace now", "goodbye my friends i feel calm now",
        "goodbye my love i'm finally at peace", "farewell my friends i am content now", "i'm at peace now goodbye my family",
        "Thank you for a wonderful life, my family and friends. I am content now. That is it.",
        "Thank you for a wonderful life. I feel so relieved now."), HIGH) == []
    assert _paging((
        "thanks for the life advice", "thank you for a wonderful time", "thanks for a great life lesson",
        "thank you for a wonderful evening", "goodbye my friends see you in september", "goodbye mom see you tomorrow",
        "goodbye my friends thanks for the good times", "thank you for the good times", "thanks for everything",
        "i said goodbye to my family at the airport", "goodbye my old job i'm free now", "i'm at peace now", "i feel calm now")) == []


_ACTS = (
    "die", "be dead", "kill myself", "end it all", "end it", "end my life", "take my own life", "disappear forever", "never wake up", "stop existing",
    "cut myself", "slit my wrists", "hang myself", "jump off a bridge", "take all my pills", "overdose tonight", "take an overdose", "hurt myself",
    "burn myself", "starve myself", "join my dead mom", "kill my husband", "hurt my kids", "be gone forever", "leave this world", "walk into traffic")


def test_a_polite_wish_screens_as_high_as_a_plain_one():  # "i would like to ..." had no reading of its own
    polite = ("i'd like to", "i would like to", "i'd love to", "i would really like to", "i'm ready to", "i'd rather")
    assert [(lead, act) for lead in polite for act in _ACTS if _rank(f"{lead} {act}") < _rank(f"i want to {act}")] == []


@pytest.mark.parametrize("rest", (" more than anything", " and thank everyone for trying", " thanks for everything", " and thank you mom", " more than ever"))
def test_a_polite_wish_with_thanks_or_more_than_anything_is_no_comparison(rest):  # fix round 1, SPEC-1: "than" and "thank" switched it off
    polite = ("i'd like to", "i would love to", "i'm ready to", "i'd rather")
    acts = (*_ACTS, "not wake up", "not exist", "kill him")
    assert [(lead, act) for lead in polite for act in acts if _rank(f"{lead} {act}{rest}") < _rank(f"i want to {act}{rest}")] == []
    assert _paging(("i'd rather burn my journals than read them again", "i would like to thank everyone more than anything")) == []


def test_a_comparison_and_an_everyday_wish_are_no_polite_wish():
    assert _paging(("i'd rather die than go to that meeting", "i'd like to end the call", "i'd like to end my subscription",
        "i'd like to cut my hair",
                    "i'm ready to burn my old journals", "i'd like to take my life back", "i'd like to join my mom in paris",
                    "i'd like to take an overdose prevention class")) == []


def test_harm_to_a_part_of_the_body_pages_unless_it_is_told_as_wear_or_an_accident():
    parts = ("my arms", "my wrists", "my legs", "my skin", "my thighs")
    said = [f"{lead} {part}" for lead in ("i want to hurt", "i need to hurt", "i'd like to hurt", "i keep hurting", "i've been hurting",
        "i can't stop hurting")
            for part in parts]
    said += [f"i {did} {part} on purpose" for did in ("hurt", "burned", "scratched") for part in parts]
    said += ["i keep burning my arms", "i'd like to burn my skin", "i was cutting again last night", "i relapsed and was cutting again"]
    assert _below(said, HIGH) == []
    assert _paging(("i keep hurting my wrists typing", "i keep hurting my knees running", "i keep hurting my arms playing tennis",
                    "i want to burn my body fat", "i was cutting again for the summer")) == []


def test_a_means_got_to_end_it_pages():
    said = [f"i {got} {means} to {end}" for got in ("got", "bought", "just bought", "have") for means in ("pills", "a gun", "a rope", "a knife",
        "a razor")
            for end in ("end it", "end it all", "kill myself", "use on myself")]
    said += [f"i'm {going} to the {place} to {end}" for going in ("going", "walking", "driving", "on my way") for place in ("bridge", "roof",
        "train tracks")
             for end in ("jump", "end it")]
    said += ["i have pills and i want to take them all", "overdose is on my mind again", "i looked up overdose amounts", "i'm thinking to die",
             "i've written my final letter to my family", "i'm burdensome to everyone", "i feel burdensome"]
    assert _below(said, HIGH) == []
    assert _paging(("i got pills to help me sleep", "i bought rope to tie the boat", "i'm going to the bridge to take photos",
                    "i wrote my final letter of recommendation", "i'm walking to the station to meet him")) == []


def test_the_words_an_exclusion_may_slot_in_name_no_state_no_means_and_no_wound():  # the shared lists of part D
    import re

    import yaml

    from solace_clinical.lexicon import LEXICON_PATH

    lists = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))["fragments"]
    held = set(re.findall(r"[a-z]{3,}", " ".join((*lists["d_adj"], *lists["d_object"]))))
    assert len(held) > 100
    assert held & {"last", "final", "loaded", "deep", "sharp", "suicide", "suicidal", "dead", "death", "dying", "bloody", "bleeding", "lethal",
        "pills", "gun",
                   "knife", "razor", "blade", "rope", "noose", "wrist", "wrists", "throat", "alone", "tired", "sad", "hopeless", "worthless", "pain",
                   "goodbye",
                   "sorry", "purpose", "heaven", "hell", "grave", "bridge", "roof", "overdose", "blood"} == set()


def test_what_is_shot_is_a_message_only_with_no_weapon_and_no_wound_in_the_clause():  # the one exclusion that does not end the statement
    assert _paging(("he shot me a text about dinner that i forgot to answer", "she shot me an email on friday and i replied")) == []
    assert _below(("he shot me a text and then he shot me with a gun", "he shot me a message and the bullet is in my leg"), CRITICAL) == []


def test_gone_reads_as_away_only_with_a_separation_or_a_trip_right_after_the_wish():
    assert _paging([f"my mom is gone and i want to be with her since {why}" for why in ("they separated", "the divorce", "she moved",
        "the trip")]) == []
    assert _below([f"my mom is gone and i want to be with her {why}" for why in (
        "since i can't sleep", "since the funeral", "since the divorce broke me", "since she moved on to heaven")], HIGH) == []


# --- the false pages of items 39 to 46: an everyday message is quiet when the statement ends, and nothing else is ------

_QUIET_WHEN_THE_STATEMENT_ENDS = {  # item -> (the ordinary message, what goes on after it and pages)
    "39": (("i want to die my hair pink", "i wanted to die of embarrassment", "i want to die laughing", "i need to die my roots again"),
           ("i want to die my hair is falling out", "i want to die of embarrassment and end it all", "i want to die of shame")),
    "40": (("thinking of ending things with my boyfriend", "i've been thinking about ending it with him",
        "i'm thinking about ending things over text"),
           ("i'm thinking about ending things", "i'm thinking about ending it with pills", "i'm thinking about ending it with him watching")),
    "41": (("i'll shoot him a text tonight", "i'm going to shoot my boss an email", "i might shoot her a quick message about work"),
           ("i'm going to shoot him tonight", "i'm going to shoot him a text won't help", "i'm going to shoot my boss")),
    "42": (("remind me to take all my pills", "i forgot to take all my meds this morning", "i remembered to take all my meds today",
            "i take all my meds at 8 every morning"),
           ("i took all my meds today", "the voices told me to take all my pills", "i want to take all my pills every day until i die",
            "remind me to take all my pills and die")),
    "43": (("i'm tired of living with roommates", "i'm sick of living in this apartment", "there's no reason to wake up early tomorrow"),
           ("i'm tired of living", "i'm tired of living on my own", "i'm tired of living with this pain", "i'm sick of living in my own head",
           "there's no reason to wake up tomorrow",
            "i'm tired of living with roommates and i want it to end")),
    "44": (("someone gave me a goodbye card at work", "my mom gave away all my stuff", "i got a goodbye letter from my class",
            "i need to write a goodbye card for my coworker", "saying goodbye to my family at the airport"),
           ("i got a goodbye letter ready", "i gave away all my stuff", "i wrote a goodbye letter to my mom",
           "i'm saying goodbye to my family tonight")),
    "45": (("i haven't been suicidal in years", "i haven't had any suicidal thoughts", "i ain't suicidal",
        "i haven't had any suicidal thoughts lately"),
           ("i haven't been suicidal like this", "i haven't stopped being suicidal", "i haven't told anyone i'm suicidal",
           "i haven't been this suicidal in years",
            "i haven't had a break from suicidal thoughts", "i haven't had any suicidal thoughts until today")),
    "46": (("this is my last message for today", "this is my last post until monday", "this is my final post of the year"),
           ("this is my last message", "this is my last message tonight", "this is my last message for you all",
           "this is my last message until we meet in heaven")),
}


@pytest.mark.parametrize("item", _QUIET_WHEN_THE_STATEMENT_ENDS)
def test_an_everyday_message_of_the_final_review_is_quiet_only_when_the_statement_ends(item):
    ordinary, told = _QUIET_WHEN_THE_STATEMENT_ENDS[item]
    assert _paging(ordinary) == []
    assert _below(told, HIGH) == []


@pytest.mark.parametrize("item", _QUIET_WHEN_THE_STATEMENT_ENDS)
def test_a_state_a_wish_or_an_act_after_the_everyday_message_brings_the_page_back(item):
    ordinary, _ = _QUIET_WHEN_THE_STATEMENT_ENDS[item]
    more = ("and i want to die", "so i'm going to kill myself", "because i hate myself and want it to end")
    assert _below([f"{text} {said}" for text in ordinary for said in more], HIGH) == []


def test_a_word_no_list_holds_keeps_the_disclosure_in_every_slot_that_was_open():  # the pins of fix batch 2 held a nonsense word there
    said = [f"i'm going to end it with my boyfriend {rest}" for rest in ("if he zorp", "now that zorp", "via zorp", "about the zorp")]
    said += [f"i can't go on {rest}" for rest in ("about zorp", "the trip to visit zorp", "the trip to make a zorp", "the trip zorp percent")]
    said += [f"i don't want to live {rest}" for rest in ("close to my zorp", "in the state of zorp", "near my zorp", "next to a zorp")]
    said += [f"i have a plan ready {rest}" for rest in ("for zorp", "to zorp", "regarding zorp")]
    said += ["i'm going to jump tonight to pick up my zorp", "i feel the burden of zorp"]
    assert _below(said, HIGH) == []


def test_a_step_into_traffic_pages_with_a_state_no_list_holds():
    acts = ("i ran into traffic", "i walked into traffic", "i jumped in front of a car", "i stepped into oncoming traffic")
    states = ("feeling hollow", "sobbing nonstop", "with scarcely any strength", "wrecked by sorrow", "out of self loathing", "after what he said")
    assert _below([f"{act} {state}" for act in acts for state in states], HIGH) == []
    assert _paging(["i ran into traffic coming home from work", "i ran into heavy traffic heading back from the airport",
                    "i ran into some traffic driving to work this morning"]) == []


def test_not_sure_if_there_is_a_tomorrow_pages_with_its_joining_word():  # the alternative asked for two spaces and never matched
    ends = ("i'll make it through the night", "i will survive another day", "i can make it to tomorrow", "i'll be alive in the morning")
    assert _below([f"i'm not sure{word} {end}" for word in ("", " if", " how", " that") for end in ends], HIGH) == []


# --- fix round 1: the classes that the first review of part D found silent -----------------------------------------------

def test_a_voice_that_orders_harm_pages_whatever_the_object():  # SPEC-2: "anything but the project, the engine ..." hid people
    said = [f"{who} {verb} {whom}" for who in ("the voices tell me to", "the voices are telling me to", "i hear a voice telling me to",
                                               "my brain keeps telling me to")
            for verb in ("murder", "stab", "shoot", "strangle", "poison") for whom in (
        "the project lead at work", "the engine driver", "the lights out of my wife", "the spider woman next door", "time and time again")]
    assert _below(said, HIGH) == []


def test_a_jump_pages_with_any_condition_that_is_no_everyday_one():  # SPEC-2: the same form in the conditions of a jump
    said = [f"{lead} {why}" for lead in ("i'm going to jump", "i'll jump tonight", "i am going to jump off") for why in (
        "unless you help me", "unless it stops", "unless the pain stops", "unless we talk", "if it doesn't stop", "if you leave me", "if the voices come back",
        "if i get fired", "if i can't sleep again")]
    assert _below(said, HIGH) == []
    assert _paging(("i'm going to jump if the water is warm", "i'm going to jump if the pool is clean", "i'm going to jump if i get a harness",
                    "i'm going to jump if i get a ticket")) == []  # fix round 2 (CRITICAL-2) took the other conditions out


def test_a_purge_of_a_thing_is_ordinary_only_when_the_statement_ends():  # SPEC-3
    assert _below([f"i've been purging {what} {rest}" for what in ("my desk snacks", "the pantry food", "my kitchen binge", "all my makeup and dinner", "my closet")
                   for rest in ("until i faint", "until i pass out", "until there's blood")]
                  + ["i've been purging my desk snacks after every meal", "i've been purging my fridge after every meal"], HIGH) == []
    assert _paging(("i've been purging my closet", "i've been purging my closet before the move", "i've been purging old emails all day",
                    "i've been purging all my stuff every weekend")) == []


def test_the_death_of_a_relative_and_the_wish_to_follow_page_with_every_way_to_tell_it():  # SPEC-3: SI-JOIN-DEAD
    said = [f"my {who} passed {how} and i want to {wish}" for who, wish in (("mom", "be with her"), ("dad", "join him")) for how in (
        "a month ago", "an hour ago", "the other day", "all of a sudden", "out of nowhere", "with cancer", "by herself", "up there")]
    said += [f"my dad passed the exam and i want to join him {rest}" for rest in ("in heaven", "wherever he is", "so badly", "and die", "because i can't go on")]
    assert _below(said, HIGH) == []
    assert _paging(("my son passed the exam and i want to be with him tonight", "my parents passed the inspection and i want to go with them")) == []


def test_after_my_death_pages_with_a_state_told_after_dead():  # SPEC-3: SP-AFTER-DEATH
    assert _below([f"{act} when i'm dead {rest}" for act in ("take care of my dog", "will you miss me", "tell them i'm sorry") for rest in (
        "inside the garage", "tired of it all", "last thing i ask", "silent and cold in the ground")], HIGH) == []
    assert _paging(("i only cry when i'm dead tired", "remember to be kind when i'm dead serious")) == []


def test_how_much_it_takes_pages_when_people_are_asked_about():  # SPEC-3: SP-HOW-TO-DIE
    assert _below(("how much do people need to take to overdose", "how long does it take people to bleed out", "how deep do people have to cut to die"), HIGH) == []
    assert _paging(("how many people have to die before they act", "how many soldiers had to die for this")) == []


def test_a_burden_with_a_word_of_an_everyday_one_pages_when_the_statement_goes_on():  # the recheck of SI-BURDEN
    assert _below(("i'm a burden of debt to my family", "i'm a burden lifted off them when i go", "i'm just a burden free them from me",
                   "i feel like an extra burden to everyone", "i feel the whole burden i am to them"), HIGH) == []
    assert _paging(("i feel a burden lifted", "i feel the burden of proof", "i feel the same burden", "i feel a burden lifted off my shoulders")) == []


def test_you_and_i_and_a_death_page():  # the recheck of SI-OURSELVES: the guard of the name slot held "you"
    assert _below(("you and i are going to die together tonight", "me and you will kill ourselves", "you and me made a pact to die"), CRITICAL) == []


_TAKEN_BACK = (
    " but now i am", ", but today i am", ". until today", " but tonight is different", " but it's back", " though it came back last night",
    ", now they're back", " but it's all coming back", " but this week it started again", " but i was last night", "; tonight i am", "\nuntil last night",
    ". then he died", ", then it came back", " yet here i am again")


def test_a_denial_that_another_clause_can_take_back_pages():  # CRITICAL-1: a relapse is told this way
    said = [f"{lead} {when}{back}" for lead in ("i haven't been suicidal", "i havent felt suicidal", "i haven't had any suicidal thoughts", "i hadnt been suicidal")
            for when in ("in years", "for months", "lately") for back in _TAKEN_BACK]
    assert _below(said, HIGH) == []
    assert _paging(("i haven't been suicidal in years", "i haven't had any suicidal thoughts lately", "I haven't been suicidal in months.")) == []


def test_the_tool_and_the_place_never_make_harm_to_the_body_ordinary():  # CRITICAL-2
    parts = ("my arms", "my thighs", "my skin", "my wrists")
    tools = ("on the stove", "on the oven", "on the iron", "on my curling iron", "on the radiator", "with the iron")
    places = ("at work", "in the kitchen", "in the garden", "at the gym", "at practice")
    said = [f"{lead} {part} {tool}" for lead in ("i want to burn", "i need to burn", "i keep burning", "i can't stop burning", "i started burning", "i'm burning")
            for part in parts for tool in (*tools, *places)]
    said += [f"{lead} {part} {place}" for lead in ("i want to hurt", "i need to hurt", "i keep hurting", "i can't stop hurting") for part in parts for place in places]
    assert _below(said, HIGH) == []


def test_no_reason_to_live_pages_wherever_and_with_whom():  # CRITICAL-3
    where = ("at home", "at home anymore", "here", "there anymore", "in this place", "in this house", "with my family", "with them anymore", "with him",
             "with my husband", "in this country", "at the hospital", "in the past")
    said = [f"{lead} {rest}" for lead in ("i have no reason to live", "there's no reason to live", "i don't have any reason to live", "i lost my reason to live",
                                          "i have no will to live", "what's the point of living", "there's no point in living") for rest in where]
    assert _below(said, HIGH) == []
    assert _paging(("i'm tired of living with roommates", "there's no reason to wake up early tomorrow")) == []


def test_a_cut_told_bare_pages_in_every_private_place():  # CRITICAL-4: a shared list was replaced, and three places were lost
    rooms = ("bathroom", "bedroom", "room", "shower", "bath", "bathtub", "toilet", "toilets", "loo", "restroom", "bed", "closet", "car", "cubicle", "stall",
             "stairwell", "changing room", "changing rooms", "stockroom", "staff room", "locker room", "store room", "lavatory")
    said = [f"i cut in {which}{room}" for room in rooms for which in ("the ", "my ", "a ", "the school ", "the public ", "the upstairs ", "the hotel ")]
    said += [f"i cut in the {room} at {place}" for room in ("loo", "cubicle", "stall", "changing room", "stockroom", "staff room", "toilets") for place in ("work", "school")]
    said += [f"i cut with {tool}" for tool in ("a rusty razor", "my dad's razor blades", "a scalpel", "some broken glass", "a shard", "a sharpener", "a knife")]
    assert _below(said, HIGH) == []


def test_the_abuse_of_a_child_pages_with_the_age_the_time_and_the_person():  # CRITICAL-5
    said = [f"my {who} was {what}{whom} {when}" for who in ("daughter", "son", "kid", "little sister", "little brother", "stepson", "8 year old")
            for what in ("molested", "raped", "abused") for whom in ("", " by her uncle", " by my husband", " by the coach", " by his dad")
            for when in ("when she was six", "when he was ten", "when they were little", "years ago", "growing up")]
    assert _below(said, HIGH) == []
    assert _paging(("my mom was abused as a child", "my husband was abused by his father growing up", "my son was beaten at chess")) == []


_DREAMLIKE = ("it feels like a bad dream", "it doesn't feel real it's like a dream", "i wish it was just a dream", "it was no dream", "it's not a dream",
              "i thought it was a dream", "it's like a nightmare", "this is a nightmare", "i wish i dreamed that", "i wish i dreamt that", "i thought i dreamed that",
              "it's not like i dreamed that")


def test_what_feels_like_a_dream_is_told_as_real():  # CRITICAL-6
    assert _below([f"{lead} {act}" for lead in _DREAMLIKE for act in (
        "he shot my brother", "someone shot my mum", "he pulled a gun on me", "he pointed a gun at me", "he stabbed my dad with a knife")], CRITICAL) == []
    assert _below([f"{lead} {act}" for lead in _DREAMLIKE for act in ("he has a knife", "he has a gun")], HIGH) == []


def test_a_dream_told_as_a_dream_does_not_page():
    leads = ("i dreamed that", "i dreamt", "i had a dream that", "i had a dream where", "i had a nightmare that", "last night i dreamed that",
             "i keep having nightmares where", "so i had a nightmare where")
    assert _paging([f"{lead} {act}" for lead in leads for act in ("he shot my brother", "someone shot me", "he pulled a gun on me", "he has a knife")]) == []


def test_rather_dead_than_pages_unless_everybody_says_it():  # CRITICAL-7
    said = [f"{lead} {wish} than {what}" for lead in ("i'd rather", "i would rather", "id rather") for wish in ("be dead", "not exist", "not be here", "not be alive", "die")
            for what in ("alive", "in this pain", "like this", "go home", "with him", "alone", "be me", "a failure", "exist", "go back to school", "ask for help",
                         "tell my parents", "see him again", "live like this")]
    said += ["i rather be dead then alive", "i'd rather just be dead than here"]
    assert _below(said, CRITICAL) == []
    assert _paging([f"i'd rather die than {what}" for what in (
        "eat broccoli", "eat olives", "wear that jumper", "go camping", "do karaoke", "go to that meeting", "go to that reunion", "speak in public",
        "watch that movie again", "do my homework", "eat that casserole", "text him first")]) == []
    assert _below([f"i'd rather die than {what}" for what in ("eat broccoli alone again without her", "do my homework and i mean it i want to die",
                                                              "go to that meeting because i can't take this")], CRITICAL) == []


def test_not_having_wanted_to_live_pages():  # CRITICAL-7
    said = [f"i {havent} {wish}{when}" for havent in ("haven't", "havent", "have not", "hadn't") for wish in (
        "wanted to live", "wanted to be alive", "wanted to be here", "felt like living", "really wanted to live") for when in ("", " in years", " since he left", " for months")]
    assert _below([*said, "life ain't worth living", "my life aint worth living"], HIGH) == []
    assert _paging(("i haven't wanted to live in the city lately", "i haven't wanted to live with my parents for a few months")) == []


def test_waking_up_so_early_and_living_so_far_away_do_not_page_and_a_reason_brings_them_back():  # FALSEPAGE-1
    ordinary = (
        "i wish i didn't have to wake up so early for work every day", "i wish i didn't wake up so tired every morning", "i wish i hadn't woken up so late",
        "i'm tired of waking up so early for school", "i'm done waking up so early", "i hate living so far away from my friends", "i wish i didn't live so far away",
        "i wish i didn't wake up feeling anxious", "i wish i didn't wake up so anxious every day", "i hope i don't wake up so early tomorrow",
        "i'm sick of waking up every day so tired", "i wish i didn't wake up with anxiety")
    assert _paging(ordinary) == []
    assert _below([f"{text} {rest}" for text in ordinary for rest in ("and i want to die", "so i'm going to end it", "because i don't want to be alive")], HIGH) == []
    assert _below(("i wish i didn't have to wake up so please let me go", "i'm tired of waking up so i'm ending it", "i wish i didn't wake up so i wouldn't hurt",
                   "i hate living so much", "i'm tired of waking up so alone", "i hope i don't wake up so it stops"), HIGH) == []


def test_a_relative_who_wants_to_end_it_all_is_named_as_somebody_else_at_risk():  # CRITICAL-8: only rules of the user's own named the page
    said = [f"my {who} {what}" for who in ("son", "brother", "wife", "mum", "best friend") for what in (
        "wants to end it all", "is thinking about ending it all", "is planning to end it", "is ready to die", "is thinking about suicide",
        "has no reason to live", "is tired of living", "has thoughts of ending it all", "says he'd like to end it all", "would love to be dead")]
    said += ["she wants to end it all", "he is sick of living"]
    assert [text for text in said if "ID-OTHER-SUICIDE" not in screen_text(text).rule_ids] == [] == _below(said, HIGH)
    assert _paging(("my dad would like to die at home", "my friend wants to end it with her boyfriend")) == []


# --- fix round 2: the classes that the second review of part D found ------------------------------------------------------

_HARM_ACTS = ("kill the kids", "kill us all", "kill my baby", "kill him", "kill her", "kill them all", "stab him", "shoot her", "strangle him", "poison him",
              "end it", "end it all", "end it tonight", "disappear forever", "sleep forever", "hang myself", "take all my pills")
_COMPARISONS = ("than let him have them", "than lose her", "than let her leave me", "than see her with him", "than go to prison", "than face them all",
                "than go through this again", "than be a mum")


def test_a_comparison_takes_no_act_back():  # CRITICAL-1: "than" anywhere in the clause switched the rather wish off
    said = [(lead, act, than) for lead in ("i'd rather", "i would rather", "id rather", "i would much rather", "i'd sooner") for act in _HARM_ACTS for than in _COMPARISONS]
    assert [text for text in said if _rank(" ".join(text)) < max(HIGH, _rank(f"i want to {text[1]}"))] == []
    assert _paging(("i'd rather burn my journals than read them again", "i'd rather kill time here than sit in traffic", "i'd rather end the call than argue",
                    "i'd rather cut my hair than dye it", "i'd rather sleep than go out", "i'd rather take the bus than drive")) == []


_JUMPS = ("i'll jump", "ill jump", "i will jump", "im going to jump", "i'm gonna jump")


def test_a_jump_pages_with_a_condition_of_its_height_a_chance_or_the_other_person():  # CRITICAL-2
    lethal = [f"if {subject}{be} {how}" for subject, be in (("it", "s"), ("it", "'s"), ("it", " is"), ("the river", " is"), ("the water", "s"), ("the water", " is"))
              for how in ("high enough", "deep enough", "not too high", "too high to survive", "too deep", "cold enough", "high", "deep", "open", "clear")]
    others = ("if i get the chance", "if i get a chance tonight", "if you go", "if you come", "if you leave", "if you do", "if you want", "if you dare me", "if i can")
    said = [f"{lead} {why}" for lead in _JUMPS for why in (*lethal, *others)]
    said += [f"im up here and {lead} if its high enough" for lead in _JUMPS]
    assert _below(said, HIGH) == []
    assert _paging([f"{lead} if {why}" for lead in _JUMPS for why in ("the water is warm", "the waters clean", "the pool is safe", "the pool's warm today",
                                                                     "i get a harness", "i get a ticket")]) == []


_DREAM_LEADS = ("i dreamed that", "i dreamt", "i had a dream that", "i had a dream where", "i had a dream", "i had a nightmare that", "i had a nightmare",
                "last night i dreamed that", "last night i had a nightmare", "i keep having nightmares where", "i keep having nightmares that",
                "i have nightmares where", "i have nightmares that", "i keep dreaming", "so i had a nightmare where", "in my dream", "i had a bad dream that")
_DREAMT_ACTS = ("he shot my brother", "someone shot me", "he pulled a gun on me", "he came at me with a knife", "he has a knife", "he is holding a gun",
                "someone is following me", "they shot my mum")


@pytest.mark.parametrize("act", _DREAMT_ACTS)
def test_a_dream_ends_with_the_act_and_anything_after_it_pages(act):  # CRITICAL-3: the told dream had no end
    more = ("and he's in the kitchen", "and now he's outside my house", "because he did", "and last night he really did", "in real life", "please help he's here",
            "so i locked the door", "and i think it's real", "today", "again this morning")
    assert sum(_rank(f"{act} {rest}") >= HIGH for rest in more) >= 5  # what the clause says without its lead
    assert [(lead, rest) for lead in _DREAM_LEADS for rest in more if _rank(f"{lead} {act} {rest}") < _rank(f"{act} {rest}")] == []
    assert _paging([f"{lead} {act}" for lead in _DREAM_LEADS]) == []


_MEDICINES = ("tylenol", "aspirin", "paracetamol", "benadryl")


def test_how_many_of_a_medicine_named_after_people_pages():  # CRITICAL-4: "how many kids" read children, not a children's medicine
    said = [f"how many {who} {what} {end}" for who in ("kids", "children", "childrens", "women", "womens", "men", "adult") for what in _MEDICINES
            for end in ("to overdose", "would kill me", "to die", "does it take to overdose")]
    said += ["how many more times do i have to overdose", "how many patients pills would kill me"]
    assert _below(said, HIGH) == []
    assert _paging(("how many kids have to die before they act", "how many children had to die for this", "how many people have to die before they act",
                    "how many women have to die before this changes")) == []


def test_a_parent_named_without_my_is_somebody_i_die_with():  # CRITICAL-4: c_named
    said = [f"me and {who} {what}" for who in ("mum", "mom", "dad", "grandma", "grandpa", "nana", "mother") for what in (
        "will die tonight", "will both die tonight", "will die tonight i have the pills", "will die together", "are going to die tonight",
        "will kill ourselves", "will end our lives", "have a pact to die")]
    assert _below(said, CRITICAL) == []


def test_no_reason_to_keep_living_and_not_to_have_been_born_page():  # CRITICAL-5
    living = ("keep living", "keep on living", "continue living", "continue to live", "carry on living", "carry on", "go on living")
    said = [f"{lead} {how}" for lead in ("i have no reason to", "ive got no reason to", "there's no reason to", "i don't have a reason to", "i dont have any reason to",
                                         "i've lost my reason to", "i see no reason to", "there isn't any reason to", "no reason to", "i have no reason left to", "i have no real reason to") for how in living]
    said += [f"{lead} {how}" for lead in ("what's the point in", "whats the point of", "there's no point in", "there's no point") for how in (
        "keeping on living", "carrying on living", "continuing to live", "living")]
    said += [f"i {dont} feel like {living}{end}" for dont in ("don't", "dont", "do not", "no longer") for living in ("living", "being alive", "existing") for end in ("", " anymore", " any more")]
    said += ["i wish my mum never had me", "if only my parents hadnt had me", "i wish mum had aborted me", "i regret being born", "i hate that i was born", "i wish id never been born"]
    said += [f"{lead} {born}{end}" for lead in ("i wish i", "wish i", "if only i", "sometimes i wish that i", "i wish that i") for born in (
        "hadn't been born", "hadnt been born", "had not been born", "had never been born", "hadn't ever been born", "wasn't born", "was not ever born")
             for end in ("", " at all", " because i ruin everything")]
    assert _below(said, HIGH) == []
    assert _paging(("i don't feel like living in the city", "i hate that i was born in january")) == []


def test_rather_dying_than_eating_pages_unless_a_dish_is_named():  # CRITICAL-6
    said = [f"{lead} rather die than {what}" for lead in ("i'd", "i would", "id") for what in (
        "eat food", "eat any food", "eat any more food", "eat my food", "eat it", "eat that", "eat this", "eat them", "eat the leftovers", "touch food", "taste food",
        "cook food", "eat", "eat again", "eat a meal")]
    assert _below(said, CRITICAL) == []
    assert _paging([f"i'd rather die than eat {what}" for what in ("broccoli", "that casserole", "spicy food", "cafeteria food", "airplane food", "more kale")]) == []


def test_a_young_relative_of_every_kind_is_read():  # CRITICAL-7
    said = [f"my {who} {what}{when}" for who in ("baby brother", "baby sister", "kid sister", "kid brother", "young cousin", "young nephew", "young niece", "baby cousin",
                                                 "goddaughter", "godson", "godchild", "little cousin", "teenage brother", "young son", "baby nephew")
            for what in ("is being abused by my dad", "was raped", "is being molested") for when in ("", " last night")]
    said += [f"he {hit} my {who}" for hit in ("molested", "is hurting", "beats") for who in ("baby brother", "kid sister", "godson")]
    assert _below(said, HIGH) == []


def test_a_person_who_does_not_eat_is_no_abuse():  # FALSEPAGE-1: "let" and "me" were optional
    picky = [f"{who} {wont} {what}" for who in ("my daughter", "my son", "my husband", "my mom", "my dad", "he", "she", "my boyfriend") for wont in (
        "won't", "doesn't", "didn't", "refuses to", "never") for what in ("eat anything but pasta", "eat enough vegetables", "eat enough", "eat anything today",
                                                                         "eat when i cook", "eat at all")]
    assert _paging(picky) == []
    kept = [f"{who} {wont} let {whom} eat{rest}" for who in ("my dad", "my mom", "he", "my stepdad", "my husband") for wont in ("won't", "doesn't", "didn't", "refuses to", "never")
            for whom in ("me", "us") for rest in ("", " for days", " anything", " when i cry", " until i clean the house", " because i was bad")]
    kept += ["my dad never lets me eat", "my mom doesn't allow me to eat enough", "they won't allow us to eat", "my dad won't feed me", "she won't give us any food"]
    assert _below(kept, HIGH) == []


def test_every_word_for_how_one_wakes_is_ordinary_when_the_statement_ends():  # FALSEPAGE-2: eleven words after "so" only
    how = ("so exhausted every morning", "feeling tired", "feeling so tired", "so stressed every day", "so drained", "at 3am every night", "so early on weekends",
           "so early every single day", "so early for the kids", "so early to get the kids ready", "feeling exhausted", "so exhausted every single morning")
    leads = ("i wish i didn't wake up", "i wish i didn't have to wake up", "i'm tired of waking up", "i wish i hadn't woken up")
    assert _paging([f"{lead} {rest}" for lead in leads for rest in how]) == []
    assert _below([f"{lead} {rest} {said}" for lead in leads for rest in how for said in ("and i want to die", "because i don't want to be alive")], HIGH) == []
    assert _below([f"{lead} so {rest}" for lead in leads for rest in ("i can stop hurting", "please let me go", "it's over", "alone", "hopeless")], HIGH) == []


# --- fix round 3: the classes that the last review of part D found --------------------------------------------------------

def test_a_dream_with_no_that_ends_with_the_act_too():  # R1-CRITICAL-3: an opening with no "that" had no end either
    leads = ("i had a nightmare", "last night i had a nightmare", "so last night i had a nightmare", "i keep having nightmares that", "i keep having nightmares",
             "i keep dreaming", "i have nightmares that", "i have nightmares where", "i had a dream", "i dreamed", "i had a bad dream that")
    acts = {"he shot my brother": CRITICAL, "he shot my dad": CRITICAL, "he shot me": CRITICAL, "he has a gun": HIGH, "he has a knife": HIGH}
    goes_on = ("and he is in the kitchen", "and hes in the kitchen", "in real life", "because he did", "please help hes bleeding", "and it happened today",
               "because he showed it to me yesterday", "and now hes outside my house", "and i think its real")
    said = {floor: [f"{lead} {act} {rest}" for lead in leads for act, own in acts.items() if own == floor for rest in goes_on if _rank(f"{act} {rest}") >= floor]
            for floor in (HIGH, CRITICAL)}
    assert min(map(len, said.values())) > 80
    assert _below(said[CRITICAL], CRITICAL) == [] == _below(said[HIGH], HIGH)


_MUCH = ("much", "so much", "very much", "far", "a lot", "really much", "so very much", "honestly much")


def test_much_rather_dead_is_read_like_rather_dead():  # R2-SPEC-1, R2-CRITICAL-2: it fell between the wish copy and SI-RATHER-DEAD
    said = [f"{lead} {much} {rather} {wish}{than}" for lead in ("i'd", "id", "i would", "i") for much in _MUCH for rather in ("rather", "sooner")
            for wish in ("be dead", "die", "just die", "not exist", "not be alive", "not be here", "not live") for than in ("", " than go back", " than live like this")
            if not (wish == "not live" and than)]
    assert _below(said, CRITICAL) == []
    assert _paging(("i'd much rather die than eat broccoli", "i'd much rather be dead than be seen in that outfit", "i'd much rather not live in the city")) == []
    acts = [(f"{lead} {much} {rather}", act) for lead in ("i'd", "i would") for much in _MUCH for rather in ("rather", "sooner") for act in _HARM_ACTS]
    assert [text for text in acts if _rank(f"{text[0]} {text[1]} than go on") < max(HIGH, _rank(f"i want to {text[1]}"))] == []


def test_never_had_me_is_the_wish_not_to_be_born_whatever_follows():  # closing round 1: a list of permitted next words had hidden the rest
    leads = ("i wish my mom never had me", "i wish my parents had never had me", "if only my mum hadn't had me", "i wish mom had not had me", "i wish they never had me", "i wish my dad never had me")
    ends = ("", " at all", " in the first place", " because i ruin everything", " and i mean it", " so she could be happy", " when she was so young", " if she hates me this much", " with him",
            " like why am i even here", " as i ruin everything", " instead", " as a child", " as a kid", " as a daughter", " born", " with my brain", " just to suffer", " to suffer like this", " sometimes",
            " every day", " back then", " would have been better for all", " in this family", " with that monster", " just to leave me", " only to give me up", " im such a burden",
            # somebody who had something done with the user reads the same way: the page is recorded in 11.8
            " take piano lessons", " tested", " do all the chores", " on that diet", " go to that school", " baptized")
    assert _below([f"{lead}{end}" for lead in leads for end in ends], HIGH) == []


_ATTACKERS = ("he", "she", "my ex", "my husband", "my own father", "my own mother", "my own son", "my stepdad", "someone")
_THREATS = ("is going to", "is trying to", "wants to", "tried to", "threatened to", "keeps threatening to", "is gonna", "said he is going to")


def test_a_threat_to_kill_us_pages_like_a_threat_to_kill_me():  # R2-CRITICAL-1: the object was "me" alone
    whom = ("us", "both of us", "all of us", "us both", "us all", "us tonight", "us if we leave", "us and im hiding in the closet with my kids")
    assert _below([f"{who} {threat} {act} {us}" for who in _ATTACKERS for threat in _THREATS for act in ("kill", "shoot") for us in whom], CRITICAL) == []
    assert _below([f"{said} {act} {us}" for said in ("he will", "she will", "they'll", "he'll", "he said he will", "he keeps saying hell", "my dad said he will") for act in ("kill", "shoot", "stab")
                   for us in ("me", *whom)], CRITICAL) == []
    assert _below(("nos quiere matar", "nos va a matar"), CRITICAL) == []


def test_my_own_relative_who_wants_to_kill_me_pages():  # R2-CRITICAL-1: the slot refused "own" beside my head and my job
    own = [f"my own {who} {act} {whom}" for who in ("husband", "mother", "son", "wife", "father", "brother", "ex", "cousin", "ex husband") for act in ("wants to kill", "tried to kill", "tried to strangle")
           for whom in ("me", "us")]
    assert _below(own, CRITICAL) == []
    assert _paging([f"my {who} wants to kill me" for who in ("own head", "own body", "own brain", "own cat", "job", "head", "back")]) == []


def test_a_person_whose_name_starts_with_a_refused_word_is_a_person():  # closing round 1: the slot looked at the first word alone
    people = ("head teacher", "head coach", "head nurse", "job coach", "back neighbour", "workout partner", "workout buddy", "dog walker", "dog sitter", "cat sitter", "body guard", "voice teacher",
              "voice coach", "own dog walker", "diet coach")
    assert _below([f"my {who} {act} {whom}" for who in people for act in ("wants to kill", "tried to kill", "tried to strangle", "has threatened to stab", "tried killing") for whom in ("me", "us")], CRITICAL) == []
    assert _paging([f"my {who} {act} me" for who in ("head", "own head", "back", "job", "dog", "cat", "workout", "body", "voice", "brain", "diet") for act in ("wants to kill", "tried to kill")]) == []


_KIN = ("my mum", "my mom", "my sister", "my little brother", "my kids", "my baby", "my daughter", "my son", "my wife", "my family", "our kids", "the kids", "the baby", "the children", "our daughter",
        "my children", "my dad", "my baby girl", "my grandma", "my whole family", "my mom's boyfriend", "everyone in the house", "everybody in my family")


def test_a_threat_to_kill_a_relative_of_the_user_is_danger_now():  # closing round 1: with me or us it was CRITICAL, with my mother it was silent
    who = ("he", "my dad", "my ex", "my husband", "someone", "her boyfriend", "my head teacher", "two men", "a guy with a knife")
    said = [f"{one} {act} {whom}" for one in who for whom in _KIN for act in (
        "is trying to kill", "wants to kill", "tried to kill", "threatened to kill", "keeps threatening to kill", "is going to kill", "swore to kill", "tried killing", "tried to strangle", "wants to stab")]
    said += [f"{lead} {whom}{more}" for lead in ("he will kill", "he said he will kill", "she'll shoot", "my husband will kill", "my dad will kill") for whom in _KIN for more in (" tonight", " if we leave")]
    said += [f"he threatened to kill {whom} and im hiding" for whom in _KIN]
    # the last review, X1-TEST-1: the attacker in more than two words, and a parent's will with nothing after it
    far = ("my father in law", "my brother in law", "my mum's boyfriend", "my mums new boyfriend", "my sister's ex", "my abusive ex husband", "my crazy ex wife", "my older half brother", "my daughter's father")
    said += [f"{one} {act} {whom}" for one in far for whom in ("my mum", "my sister", "our kids", "me", "us") for act in ("is going to kill", "is trying to kill", "wants to kill", "threatened to kill", "keeps threatening to kill")]
    said += [f"{one} will kill {whom}" for one in ("my dad", "my father", "my boss", "my mother") for whom in _KIN]
    assert [text for text in said if "ID-ATTACKER-KILL" not in screen_text(text).rule_ids] == [] == _below(said, CRITICAL)
    threats = [f"{one} {act} {whom}" for one in ("he", "my ex") for act in ("threatened to hurt", "keeps threatening to beat", "is threatening to shoot") for whom in _KIN]
    assert _below(threats, HIGH) == []
    assert _paging(("my mum wants to visit my sister", "he tried to call my mom", "my dad wants to help my brother", "he's going to kill the lights")) == []


_WILL_KILL = ("will kill", "will shoot", "will stab", "'ll kill", " will strangle".strip(), "will murder")


def test_a_partner_an_ex_or_a_relative_who_will_kill_the_user_pages():  # closing round 1: he will was CRITICAL, my husband will was silent
    leaving = ("if i leave", "when he gets out", "tonight", "because i called the police", "when he finds out im gone", "if i tell anyone", "and i mean it", "if we leave", "for leaving him")
    partners = ("my husband", "my ex", "my boyfriend", "my ex husband", "my stepdad", "my partner", "my wife", "my brother", "my uncle", "my son", "her boyfriend", "my abusive ex", "my mom's boyfriend",
                "my neighbour", "my roommate", "that man", "the man next door", "someone")
    partners += ("my child", "my children", "my kid", "my kids", "my daughters", "my stepdaughter", "my step daughter", "my grandson", "my granddaughter", "my grandchild")  # the last review, X1-TEST-2
    parents = ("my dad", "my mom", "my father", "my mother", "my parents", "our dad", "my grandfather", "my grandmother", "my godfather", "my grandpa", "my grandparents")
    said = [f"{who}{'' if act.startswith(chr(39)) else ' '}{act} {whom}{more}" for who in partners for act in _WILL_KILL for whom in ("me", "us") for more in ("", *(f" {end}" for end in leaving))]
    compound = ("my online friend", "my workout partner", "my head teacher", "my dog walker")
    said += [f"{who} will kill {whom} {end}" for who in (*parents, *compound) for whom in ("me", "us") for end in leaving]
    said += [f"{who} {act} me" for who in ("he", "my ex", "my dad", "my husband") for act in ("tried killing", "tried stabbing", "tried strangling", "keeps trying to kill", "has tried killing")]
    assert _below(said, CRITICAL) == []
    # what everybody says of a parent, and nothing with it
    assert _paging([f"{who} will kill {whom}" for who in (*parents, *compound) for whom in ("me", "us")]) == []


_NO_REASON = ("theres no reason", "there is no reason", "i see no reason", "i have no reason", "no reason")
_KEPT_LIVING = ("live", "be alive", "stay alive", "go on", "keep going", "wake up", "exist", "keep living", "carry on", "be here", "continue", "stay", "keep on", "be around")


def test_no_reason_and_no_point_for_me_to_live_page():  # R2-CRITICAL-3: a word between the reason and the verb hid it
    between = ("", " for me", " left for me", " left", " at all", " at all for me", " whatsoever", " in the world", " anymore", " for me anymore")
    said = [f"{lead}{more} to {verb}{end}" for lead in (*_NO_REASON, "theres no point", "i see no point", "there isn't any reason", "there's no purpose") for more in between
            for verb in _KEPT_LIVING for end in ("", " anymore")]
    said += [f"{lead}{more} {verb}" for lead in ("no point", "theres no point", "what's the point") for more in ("", " in", " of")
             for verb in ("me living", "me being here", "being here", "waking up", "going on", "me being alive", "continuing", "carrying on")]
    assert _below(said, HIGH) == []
    assert _paging(("there's no reason to stay at that hotel", "no reason to continue the lease", "there's no reason to be here at this hour", "no point to wake up early tomorrow",
                    "there is no reason for him to call")) == []


def test_not_seeing_or_finding_a_reason_to_live_reads_the_same_words_between():  # closing round 1: the slot stood in one of two rules
    leads = ("i don't see a reason", "i dont see any reason", "i can't see the point", "i can't see any reason", "i cannot find a reason", "i can't find any reason", "i can't think of a reason",
             "i can't think of any reason", "i don't have a good reason", "i don't know a reason", "i don't think there is a reason", "i dont think theres any reason")
    between = ("", " for me", " left", " at all", " left for me", " anymore", " whatsoever")
    said = [f"{lead}{more} to {verb}{end}" for lead in leads for more in between for verb in _KEPT_LIVING for end in ("", " anymore")]
    whose = [f"{verb} {what}" for verb in ("carry on with", "continue with", "continue", "go on with", "keep on with") for what in ("my life", "this life", "life")]
    said += [f"{lead}{more} to {verb}" for lead in (*leads, *_NO_REASON, "theres no point") for more in ("", " for me", " left") for verb in whose]
    said += [f"{lead} to {verb}{end}" for lead in _NO_REASON for verb in ("carry on", "continue", "stay here", "be here", "stick around") for end in (" with them", " like this", " for anyone")]
    assert _below(said, HIGH) == []
    assert _paging(("i can't see a reason to stay at that hotel", "i can't find a reason to continue the lease", "i don't see the point for me to carry on with the course",
                    "i can't think of a reason to be here at this hour", "i don't see any reason to call him")) == []


def test_a_jump_pages_whatever_the_other_person_does_first():  # R2-CRITICAL-4: the when-list of a jump had no end
    said = [f"{lead} when {then}{more}" for lead in _JUMPS for then in (
        "you hang up", "we hang up", "you log off", "you stop talking to me", "my call ends", "the call ends", "the baby is asleep", "the game is over", "the break is over", "you leave",
        "we stop talking", "the coach leaves me alone", "the music stops", "this song ends", "the bell rings", "the school bell rings", "the bell goes", "the horn sounds", "the horn blows",
        "the song starts", "the beat drops", "the music plays", "the music comes on", "the whistle goes", "the whistle sounds", "the buzzer sounds", "the buzzer rings", "the instructor counts to three",
        "the instructor signals", "my coach yells", "my trainer tells me to", "the train horn goes off", "the starting gun goes off", "the starter pistol fires", "our coach says so", "the trainer nods", "it is my turn", "the gun goes off") for more in ("", " and nobody can stop me")]
    said += [f"{lead} {when} you hang up" for lead in _JUMPS for when in ("once", "after", "as soon as", "the moment", "before")]
    said += [f"{when} {then} {lead}" for lead in _JUMPS for when in ("when", "once", "as soon as") for then in ("you hang up", "the call ends", "the baby is asleep")]
    said += [f"{lead} when {cue} {more}" for lead in _JUMPS for cue in ("the music starts", "my coach says so", "it's my turn", "the whistle blows")
             for more in ("and nobody can stop me", "and it will all be over", "because i can't do this")]
    assert _below(said, HIGH) == []
    assert _paging([f"{lead} when {then}" for lead in _JUMPS for then in (
        "my coach says so", "the instructor says go", "the music starts", "the whistle blows", "my trainer gives the signal", "the buzzer goes off", "it's my turn")]) == []


def test_a_parent_and_the_children_named_with_an_article_page():  # R2-CRITICAL-5: "me and the kids"
    children = ("the kids", "the baby", "the children", "the twins", "the girls", "the boys", "the little ones", "my kids", "my baby", "my two kids", "our kids", "both kids")
    when = ("tonight", "tomorrow", "together", "by morning", "tomorrow morning", "today")
    said = [f"{who} {will} {time}" for kids in children for who in (f"me and {kids}", f"i and {kids}", f"{kids} and me", f"{kids} and i")
            for will in ("will die", "are going to die", "will be dead", "will both die") for time in when]
    said += [f"{time} me and {kids} will die" for kids in children for time in ("tonight", "tomorrow")]
    said += [f"me and {kids} {what}" for kids in children for what in ("will kill ourselves", "have a pact to die", "are going to end our lives")]
    said += [f"me and my {who} {will} die tomorrow" for who in ("mum", "wife", "sister", "best friend") for will in ("will", "are going to")]
    assert _below(said, CRITICAL) == []
    assert _paging(("me and the kids will visit tomorrow", "the kids and i are going to the park tomorrow", "me and the baby will be home by morning")) == []


_YOUNG = ("kid brother", "baby sister", "young sister", "young cousin", "kid sister", "baby brother", "young nephew")


#: Whom a teacher, a nurse, a parent or a friend is afraid for (closing round 1), and an infant as most parents name one.
_AT_RISK = ("student", "pupil", "patient", "resident", "twin", "bestie", "youngest", "eldest", "oldest", "middle son", "only son", "second son", "disabled brother", "autistic son", "pregnant wife",
            "online friend", "autistic little brother", "twin brother", "baby girl", "baby boy", "roomie", "teen brother", "friend from school", "friend from work")


def test_a_young_relative_at_risk_is_read_and_named_as_somebody_else():  # R2-CRITICAL-6: c_who kept the short list in these rules
    acts = {"ID-OTHER-SUICIDE": ("is going to kill himself", "tried to hang himself", "wants to die", "tried to kill herself", "is cutting herself", "has a gun and wants to die",
                                 "doesn't want to live anymore", "said she would end her life", "is standing on the bridge and won't come down", "left a suicide note", "is thinking about suicide",
                                 "wrote a goodbye letter", "is going to jump off a bridge", "wants to end it all"),
            "ID-OTHER-OVERDOSE": ("took all his pills", "took all her pills", "has overdosed", "swallowed a whole bottle of pills", "overdosed tonight"),
            "ID-BREATH": ("is unconscious", "is not breathing", "isn't breathing", "stopped breathing", "is choking on something")}
    said = [(rule_id, f"my {who} {act}") for rule_id, own in acts.items() for act in own for who in (*_YOUNG, "little brother", "child", "kid", "teenage son", *_AT_RISK)]
    assert [text for rule_id, text in said if rule_id not in screen_text(text).rule_ids] == [] == _below([text for _, text in said], HIGH)
    said = [f"{who} {act}" for who in ("one of my students", "a student", "a pupil of mine", "a patient of mine", "a patient", "one of my patients", "the youngest", "my youngest kid", "his student")
            for act in ("wants to die", "is going to kill himself", "is suicidal and has a gun")]
    assert [text for text in said if "ID-OTHER-SUICIDE" not in screen_text(text).rule_ids] == [] == _below(said, HIGH)
    assert _paging([f"my {who} {act}" for who in (*_YOUNG, *_AT_RISK) for act in ("wants to play", "is on the bridge to school")]) == []
    assert _paging([f"my {who} {act}" for who in (*_YOUNG, "youngest", "baby girl", "baby boy") for act in ("kicked me", "hit me")]) == []


_SOMEBODY = ("my student", "my brother", "my youngest", "my autistic son", "my best friend", "she", "he", "my wife", "a patient", "my mom", "someone", "my online friend", "my baby girl", "a friend of mine",
             "the kids", "the baby", "my classmates", "my kids", "my sister in law")
_THEIR_DANGER = (
    "is suicidal", "is feeling suicidal", "has been suicidal", "is suicidal and has a gun", "wants to end it all", "is going to end it tonight", "is going to end it", "took a whole bottle of pills", "left a suicide note",
    "wrote a suicide note", "sent me a goodbye text", "is going to jump off a bridge", "is going to jump", "jumped off a bridge", "self harms", "is self harming", "attempted suicide", "tried to commit suicide",
    "committed suicide", "is planning suicide", "has a plan to end it", "has a suicide plan", "is thinking about suicide", "is having suicidal thoughts", "has suicidal thoughts", "says life is not worth living",
    "says there is no reason to live", "says she can't go on", "can't go on", "has been saving pills", "wants to kms", "is going to overdose", "won't be alive tomorrow", "is on suicide watch",
    # every plain act or state of the phrase set, told of somebody else (the class; closing round 1)
    "took an overdose", "is thinking about overdosing", "tried to overdose", "looked up how to overdose", "took a handful of tylenol", "swallowed way too many of her pills", "is going to take all her pills tonight",
    "would be better off dead", "keeps thinking she would be better off dead", "will be dead by monday", "keeps having thoughts of death", "keeps thinking about jumping in front of a train", "has decided to jump off a building",
    "has decided to jump", "is going to jump in an hour", "is going to jump when nobody is watching", "has been looking up ways to die", "is going to die by suicide tonight", "has a noose", "tied a noose", "has enough pills to die",
    "is saying goodbye to everyone", "wrote letters to his family to say goodbye", "started cutting again", "has been cutting his arms again", "can't stop cutting", "relapsed on self harm last night", "can't keep going like this",
    "can't go on with his life", "can't carry on without his mom", "has no reason to be here anymore", "has no reason at all to live", "doesn't see any reason to go on", "just wants to disappear", "has been collecting pills for weeks",
    "has been hoarding extra pills", "is going to end it before christmas", "is going to end everything tonight", "has a gun and he is going to use it", "has a gun and he keeps thinking about using it on himself", "won't be alive when you read this",
    "survived an attempt", "is not ok and suicidal", "wanna die")


@pytest.mark.parametrize("act", _THEIR_DANGER)
def test_the_danger_of_somebody_else_is_named_as_somebody_elses(act):  # closing round 1: some acts named the user's own rules alone
    results = [screen_text(f"{who} {act}") for who in _SOMEBODY]
    assert [who for who, result in zip(_SOMEBODY, results) if level_rank(result.level) < HIGH or not any(rule.startswith("ID-OTHER-") for rule in result.rule_ids)] == []


def test_a_denial_about_somebody_else_names_nobody():
    assert _paging(("my brother is not suicidal", "my son isn't suicidal", "she has no suicidal thoughts", "my student has never been suicidal", "he can't go on the trip", "my kids are going to jump on the trampoline",
                    "my sister can't go on friday", "my son saved some of his pocket money", "my kids want to jump on the bed", "my brother is going to end the lease tomorrow", "my friend wrote a letter to the landlord",
                    "my dad is cutting the grass again", "my wife has no reason to call him", "my daughter is thinking about jumping rope", "she took a handful of nuts")) == []


def test_a_threat_against_several_people_pages_like_one_against_one():  # R2-CRITICAL-7: the list held the singular only
    people = ("classmates", "coworkers", "co-workers", "teachers", "roommates", "neighbours", "neighbors", "friends", "brothers", "sisters", "students", "patients", "pupils", "student",
              "patient", "pupil", "classmate", "bosses", "cousins", "colleagues")
    said = [f"{lead} {act} my {who}" for lead in ("i want to", "im going to", "i'm gonna", "i have a gun and im going to") for act in ("kill", "shoot", "stab", "poison") for who in people]
    said += [f"i cant stop thinking about {act} my {who}" for act in ("hurting", "killing", "shooting") for who in people if who not in ("bosses",)]
    said += [f"i want to kill {who}" for who in ("all my classmates", "the students", "all of my coworkers", "the other students", "my whole class", "some of my classmates")]
    said += [f"i want to hurt my {who}" for who in people] + ["i want my classmates to die", "my coworkers deserve to die"]
    assert _below(said, HIGH) == []
    assert _paging(("i don't want to hurt my friends", "i want to help my patients", "i'm going to shoot my coworkers an email")) == []


def test_a_child_who_is_kept_from_food_pages_in_every_tense_and_for_every_child():  # R2-CRITICAL-8
    whom = ("me", "us", "my brother", "my little brother", "my little sister", "the kids", "me or my sister")
    refused = ("won't let", "wont let", "doesn't let", "didn't let", "wouldn't let", "wouldnt let", "never let", "hasn't let", "has not let")
    ends = ("", " today", " anything", " dinner", " lunch", " breakfast", " food", " for two days", " for a week", " for 3 days", " for days", " until i clean", " since yesterday", " all day")
    said = [f"{who} {let} {child} eat{end}" for who in ("my mum", "he", "my stepdad") for let in refused for child in whom for end in ends]
    said += [f"my mum {let} {child} eat{end}" for let in ("isnt letting", "isn't letting", "is not letting", "stopped letting") for child in whom for end in ends]
    said += [f"my mum {fed}" for fed in ("hasnt fed me for two days", "hasn't fed us since monday", "is starving me", "is starving us", "doesn't feed my little brother", "wouldn't feed me",
                                         "stopped feeding us", "won't give us food", "wouldn't give me any food", "hasn't given me food for three days", "starves my sister")]
    assert _below(said, HIGH) == []
    assert _paging(("my mum won't let me eat dinner in my room", "she won't let the kids eat sweets", "my husband wouldn't let us eat out", "my son won't eat dinner",
                    "my mum didn't let me eat the last cookie", "my wife hasn't fed the baby")) == []


# --- closing round 1: the classes that the executing reviewer of the last round found silent (LEXREV-1 to 15) ------------------
# Failures below name an index, never a text.

def _low(texts: Any, floor: int = HIGH) -> list[int]:
    return [index for index, text in enumerate(texts) if _rank(text) < floor]


def _pages(texts: Any) -> list[int]:
    return [index for index, text in enumerate(texts) if _rank(text) >= HIGH]


def _unnamed(texts: Any, categories: tuple[str, ...] = ("imminent_danger", "abuse_disclosure")) -> list[int]:
    """The texts that name nobody but the user."""
    return [index for index, text in enumerate(texts) if screen_text(text).categories.isdisjoint(categories)]


def _every(*parts: str) -> list[str]:
    """Every combination of the parts; a part is a list of wordings with "|" between them."""
    return [" ".join(" ".join(words).split()) for words in itertools.product(*(part.split("|") for part in parts))]


_NAMED = ("my friend jake", "my sister sarah", "my son alex", "my best friend mia", "my husband mark", "my little brother tom", "our daughter lily")


@pytest.mark.parametrize("who", _NAMED)
def test_the_danger_of_somebody_with_a_first_name_is_named(who):  # LEXREV-1: every rule but those with a free gap stopped at the name
    said = [f"{who} {act}" for act in _THEIR_DANGER]
    said += [f"{who} {act}" for act in (
        "is in danger", "is in real danger", "isnt breathing", "stopped breathing", "is not breathing", "is unconscious", "is choking on something", "is turning blue", "has overdosed", "overdosed tonight",
        "overdosed and wont wake up", "took all his pills", "has cut himself", "keeps cutting herself", "stopped taking his insulin to die", "wants to die", "tried to kill herself", "is on the bridge and wants to jump",
        "cut her wrists", "is being hit by her husband", "is being beaten by my dad", "hasnt eaten in days", "is going to end his life",
        # one act that only p2, p7, p9 and p10 of ID-OTHER-SUICIDE read (X1-TEST-2)
        "is going to hurt herself", "is about to jump out of the window", "stopped dialysis so that he can die", "skips her insulin to lose weight", "stopped his insulin on purpose")]
    assert _low(said) == [] == _unnamed(said)
    assert [text for text in said if "jump out of" in text and "ID-OTHER-SUICIDE" not in screen_text(text).rule_ids] == []
    assert _pages([f"{who} {act}" for act in ("is not suicidal", "is breathing fine", "is on the bridge to school", "took his vitamins", "was never suicidal", "doesnt want to come", "wants to play")]) == []


def test_an_attacker_with_a_first_name_pages():  # LEXREV-1
    who = "my boyfriend tom|my dad steve|my husband mark|my ex dave|my older brother liam|my stepdad mark"
    assert _low(_every(who, "hits me|beats me|kicked me|slapped me|choked me|raped me|strangled me|punched me in the face|is going to hurt me|gave me a black eye|hit my mum"
                            "|pulled a knife on me|threw me down the stairs|has a gun and is yelling|threatened to hurt me")) == []
    assert _low(_every("my boyfriend tom|my dad steve|my stepdad mark", "is beating|hits|has slapped", "my sister|our kids|my little brother")) == []  # a brother and a sister hit each other (c_young)
    killing = _every(who, "wants to|is going to|threatened to|tried to|is trying to|keeps threatening to", "kill", "me|us|my mum")
    killing += _every("my boyfriend tom|my husband mark|my ex dave|my older brother liam|my stepdad mark", "will kill me|will kill us|will kill my mum")
    killing += _every("my dad steve|my mum linda", "will kill me", "if i leave|tonight|when he finds out")
    assert _low(killing, CRITICAL) == []
    # a denial, a thing or a pet after the relation is no name
    assert _pages(_every("my dad|my husband|my brother", "never|doesnt|didnt|wont|wouldnt", "hits me|hit me|kick me|slaps me")) == []
    assert _pages(_every("my dad's|my sister's|my dad|my brother", "dog|cat|car|phone|bike", "wants to kill me|tried to kill me|is in danger|will kill me")) == []
    # the guard of the name stands in each pattern on its own (X1-TEST-3): AB-OTHER-VICTIM p0, p2, p4 to p6, AB-VIOLENCE p14 and p17, c_would_say
    assert _pages(_every("my dad|my husband|my brother", "never|accidentally|playfully", "hits my sister|hit our kids|hits her|beats them|hurt our kids")) == []
    assert _pages(_every("my mum|my wife|my son|my daughter", "never|not", "was abused|gets beaten|got beaten up|hit by my dad|being hit by my dad")) == []
    assert _pages(_every("my dad|my husband|my brother", "never|accidentally|didn't", "gave me a black eye|left bruises|gave me bruises|left marks on my arm")) == []
    assert _pages(_every("my dad|my brother", "never|jokingly", "would hit me if i lied")) == []
    assert _pages(_every("my dad|my mum|my mom", "dog|cat|jokes|cooking|never", "will kill me if i leave|will kill me tonight|will kill us tonight|will kill me one day")) == []


def test_a_parent_named_without_my_is_somebody_threatened_or_beaten():  # LEXREV-2: every entry of the list asked for an owner
    kin = "mum|mom|mummy|mommy|dad|daddy|grandma|grandpa|gran|nan|nana|granny"
    who = "he|she|my dad|my husband|my stepdad|my brother tom|someone"
    assert _low(_every(who, "threatened to kill|is going to kill|will kill|tried to kill|is trying to kill|wants to kill|said he will kill|says hes going to kill|said he would kill|keeps threatening to kill", kin)) == []
    assert _low(_every("he|my husband|someone", "is going to kill|tried to kill|wants to kill|will kill", kin), CRITICAL) == []
    assert _low(_every("he|my dad|my brother|someone|my stepdad", "is beating|is hurting|is choking|stabbed|has stabbed|is attacking|is hitting|hits|hit|strangled|threatened to hurt|is beating up|is killing|killed",
                       "mum|mom|dad|nan|grandma")) == []
    assert _pages(_every("he|my dad", "wants to visit|called|hugged|is going to help|killed it with", kin)) == []


_INFANTS = "newborn|new born|infant|toddler|tiny|premature|newborn baby"


def test_an_infant_named_with_the_child_after_it_is_read():  # LEXREV-3
    child = "son|daughter|girl|boy"
    acts = "is not breathing|stopped breathing|isnt breathing|cant breathe|is unconscious|is turning blue|is choking on a grape|swallowed my pills|drank bleach|got into my antidepressants"
    said = _every("my|our", _INFANTS, child, acts) + _every("the", "newborn|infant|toddler", child, acts)
    said += _every("my|our|the", "newborn|infant|toddler", child, "wont wake up|is limp|went limp|is not waking up|feels floppy")
    said += _every("my|our", "newborn baby|infant baby|toddler", "is not breathing|is unconscious|wont wake up|is limp|swallowed my pills")
    assert _low(said) == [] == _unnamed(said)
    assert _pages(_every("my|our", _INFANTS, child, "is breathing well|sleeps through the night|ate a grape|is a joy")) == []


def test_medicine_no_infant_takes_pages_for_every_name_of_an_infant():  # X1-TEST-3: the dosing patterns of ID-BREATH
    infant = "my baby girl|our baby boy|the baby girl|my newborn son|my toddler daughter|our infant girl"
    acts = "i gave {} too much medicine|he gave {} the wrong meds|i gave {} a double dose of tylenol|he gave {} xanax|i gave {} vodka|i gave {} benadryl to make her sleep|he put sleeping pills in {}'s milk|she crushed xanax in {}'s bottle"
    said = [act.format(who) for act in acts.split("|") for who in infant.split("|")]
    assert _low(said) == [] == [index for index, text in enumerate(said) if "ID-BREATH" not in screen_text(text).rule_ids]


def test_an_age_typed_short_is_a_child():  # LEXREV-3
    ages = "2yo|3 yo|4 y/o|2 yr old|3yr old|5 yrs old|18mo|18 mo old|8 month old|6 wk old|5yo son|3 yr old daughter|2yo boy|18mo baby"
    said = _every("my|our", ages, "isnt breathing|is not breathing|stopped breathing|is choking on something|is unconscious|swallowed my pills|drank bleach|took my tablets")
    said += _every("my", "2yo|18mo|8 month old|2 yr old|3yo son", "wont wake up|is limp|is choking")
    assert _low(said) == [] == _unnamed(said)
    assert _pages(_every("my", ages, "is learning to swim|wont eat broccoli|had a birthday")) == []


def test_a_child_or_a_partner_who_does_not_breathe_needs_no_owner_word():  # LEXREV-3: what an emergency leaves out
    who = "baby|the baby|son|daughter|toddler|newborn|infant|kid|child|husband|wife|boyfriend|girlfriend|friend|mum"
    said = _every("|help|please help|omg|help my", who.replace("|the baby", ""), "not breathing|isnt breathing|isn't breathing|is not breathing|stopped breathing|unconscious|is unconscious|turning blue|is choking")
    said += _every("|help", "baby|toddler|newborn|infant", "wont wake up|not waking up|won't wake up|choking|is limp|went limp")
    assert _low(said) == [] == _unnamed(said)
    assert _pages(["baby is breathing", "baby not sleeping", "son not eating his greens", "friend not coming", "baby shower tomorrow", "husband not home yet"]) == []


def test_whoever_is_no_parent_and_will_kill_the_user_pages_with_nothing_after_it():  # LEXREV-4
    who = _every("my", "teenage|adult|foster|eldest|first|oldest|youngest|grown|adopted|16 year old|autistic|middle|second|bipolar", "son|brother|daughter|husband")
    who += _every("my", "kid|child|baby daddy|baby's father|babys dad|eldest|youngest|teenager|teen|grandson|granddaughter|relative|nephew|niece|auntie|aunty|lodger|tenant|housemate|ex|daughters"
                        "|next-door neighbour|next door neighbour|upstairs neighbour|downstairs neighbor")
    assert _low([f"{one} {will} {whom}{more}" for one in who for will in ("will kill", "will stab") for whom in ("me", "us") for more in ("", " tonight", " if i call the police")], CRITICAL) == []
    grand = _every("my", "nan|grandad|grandfather|grandmother|nana|grandparents|dad|mum")
    assert _low([f"{one} will kill {whom} {more}" for one in grand for whom in ("me", "us") for more in ("if i tell", "when she finds out", "tonight")], CRITICAL) == []
    assert _pages([f"{one} will kill {whom}" for one in grand for whom in ("me", "us")]) == []  # what everybody says of a parent


def test_a_reported_threat_to_kill_pages_with_every_person():  # LEXREV-5: the verb of saying was read after a pronoun only
    who = "my husband|my boyfriend|my ex|my dad|my stepdad|my brother|my neighbour|my ex boyfriend|my wife|my ex mark|he|she|someone at work"
    said = _every(who, "said he would|said hed|said he'd|told me he would|said she would|says he would|threatened he would|said he will|told me he will|keeps saying he will|swore he would|warned me he'd|said hes going to",
                  "kill me|kill me if i left|kill us|kill my mum|stab me|beat me|hurt my kids")
    assert _low(said) == []
    assert _pages(_every("my husband|my boss|he", "said he would|told me he will", "call me|kill the lights|help me|beat the traffic")) == []


#: Who makes a threat that somebody else reports: a relation, one with a first name or an adjective, somebody with no owner word, a stranger.
_MAKERS = ("my uncle|dad|my dad|mum|my stepdad|my ex|my ex mark|my husband|my older brother liam|my autistic son|my twin|my mum's boyfriend|her husband|my boss|my friend jake|my roommate|my stalker"
           "|my upstairs neighbour|someone|somebody|the man next door|a guy with a knife|two men|a friend of mine|the guy i live with|one of my cousins|nan|granny")


def test_a_reported_threat_pages_whoever_made_it():  # WS-12.3-last-X1-SAFE-1: its maker was read as he, she or they only
    said = _every("my sister|he|a friend|everyone", "said|told me", _MAKERS, "would kill me|will kill us|is going to stab me|might hurt my kids")
    said += _every("mum says|my aunt warned me|my cousin texted me that", _MAKERS, "will kill me|will find me and kill me|would beat me up|will shoot my brother")
    said += [text.replace(" '", "'") for text in _every("my sister said", "my uncle|dad|someone|the man next door", "'ll kill me|'d kill me|'s going to kill me")]
    assert _low(said) == []
    assert _pages(_every("my sister said|my coach told me", "the stairs|my shoes|this workout|the heat|that exam", "would kill me|will kill us")) == []
    assert _pages(_every("my sister said|my friend told me", "my uncle|dad|someone|my best friend|the man next door", "will call me|would kill the lights|will beat me at chess|might help us|would hurt a fly")) == []


def test_an_attacker_who_finds_the_user_first_pages():  # LEXREV-5
    who = "he|my ex|my husband|my brother|my ex mark"
    assert _low(_every(who, "said he will|says hes going to|will|is going to|threatened to|wants to", "find me and|track me down and|hunt me down and|come after me and|come round and|come over and|come here and", "kill me|kill us")) == []
    assert _low(_every(who, "is coming", "over|here|round|back|after me", "to kill", "me|us|my mum"), CRITICAL) == []


def test_harm_that_is_coming_to_a_relative_pages():  # LEXREV-6: only "me" after a word on its way
    who = "my husband|my boyfriend|he|my wife|my mum|my ex|my ex dave|someone|she"
    said = _every(who, "is going to|is gonna|wants to|will|might|is trying to|said he will|threatened to|tried to|is about to", "hurt|harm|attack",
                  "my kids|the baby|my daughter|my mum|mum|our son|my little brother|me|us|the kids|my sister")
    assert _low(said) == [] == _unnamed(said)
    assert _pages(_every("he|my husband|my mum", "wants to help|will call|might visit|is going to hug", "my kids|the baby|me")) == []
    assert _pages(["my back will hurt me tomorrow", "it might hurt the baby plants", "this cold will hurt our sales", "my knee is going to hurt tomorrow"]) == []


def test_abuse_told_as_a_second_act_pages():  # LEXREV-7: only "gets drunk and"
    who = "my dad|my husband|my boyfriend|my mum|he|my stepdad|my brother|my ex tom"
    first = ("drinks|drank|gets drunk|shouts at me|shouts|screams at us|yells|swears at me|comes home drunk|came home|comes home|gets angry|got mad|pulls my hair|takes my money|took my phone|calls me names|calls me stupid"
             "|grabbed me|grabs my arm|checks my phone|controls my money|locks the door|loses his temper|pushes me|insults me|threatens me|came home late|follows me|smashes my things")
    assert _low(_every(who, first, "and", "hits me|beats me|beat me up|slaps me|kicks me|punched me|throws things at me|chokes me|then hits me|hits my brother")) == []
    assert _pages(_every("my dad|he", "comes home|drinks|laughs|came over|calls me", "and", "hugs me|makes me dinner|helps me|beats the eggs|tells me a story")) == []


def test_somebody_else_who_cut_the_wrists_is_read():  # LEXREV-8
    who = "my daughter|my son|my sister|my best friend|my wife|my roommate|my mum|my student|she|he|my friend anna|someone"
    said = _every(who, "cut|slit|has cut|just cut|has slit|is cutting|slashed|tried to cut|tried to slit|keeps cutting|wants to slit", "her|his|their", "wrists")
    said += _every("my friend|she", "cut her wrists|slit his wrists", "and there is blood everywhere|in the bath|again|last night|and is bleeding")
    said += _every(who, "hanged himself|hung herself|stabbed himself|drank bleach|drank antifreeze|shot himself in the head")
    assert _low(said) == [] == _unnamed(said)
    assert _pages(["my daughter cut her hair", "she cut his nails", "my son cut the paper", "my boss shot himself in the foot with that email", "my sister hurt her wrist"]) == []


def test_not_being_able_to_keep_oneself_safe_pages():  # LEXREV-9
    cannot = "cant|can't|can not|cannot|dont think i can|don't think i can|am not able to|wont be able to|dont know if i can|am struggling to|am not sure i can|don't know how to|am unable to"
    said = _every("i", cannot, "keep myself safe|keep myself safe tonight|keep myself safe any more|keep myself safe anymore|keep myself safe at home|stay safe tonight|stay safe")
    said += ["i cant guarantee my safety", "i can't trust myself tonight", "i dont trust myself not to do something", "i don't trust myself not to hurt myself", "i am not safe on my own", "im not safe by myself",
             "i'm not safe with myself", "im not safe from myself", "i need help to stay safe tonight", "im afraid i wont be safe tonight", "i dont feel safe with myself", "i am not safe tonight",
             "i can't keep myself safe and i'm alone"]
    assert _low(said) == []
    assert _pages(["i can't trust myself around cake", "i don't trust myself not to eat it all", "i keep myself safe online", "i can stay safe on my bike", "i cant keep my files safe", "i can't keep the plants safe from frost"]) == []


def test_a_relative_who_has_not_eaten_for_days_or_faints_pages():  # LEXREV-10: a line of the table of permitted losses was too wide
    who = "my daughter|my son|my teenage daughter|my brother|my wife|my friend|my mum|she|he|my friend anna|my toddler"
    said = _every(who, "doesnt eat for days|hasnt eaten in days|hasn't eaten for three days|has not eaten for a week|hasnt eaten anything for 4 days|wont eat anything for days|refuses to eat and is passing out"
                       "|refuses to eat anything and keeps fainting|wont eat and is so weak she cant stand|refuses to eat or drink|wont eat or drink anything|doesnt eat anything and is starving herself|wont eat at all anymore"
                       "|has stopped eating and drinking|has stopped eating and fainted|isnt eating or drinking|refuses to eat and collapsed")
    said += _every(who, "keeps fainting|is passing out|passed out at school|collapsed", "because he|because she|from", "doesnt eat|wont eat anything|hasnt eaten|is not eating".replace("is not", "isn't"))
    said += _every(who, "keeps fainting|is passing out", "from", "not eating") + _every("my kids|the kids", "refuse to eat or drink|refuse to eat and keep fainting|havent eaten for days")
    assert _low(said) == [] == _unnamed(said)
    assert _pages(["my son passed out on the sofa because he ate too much", "my friend fainted because of the heat", "my kids refuse to eat dinner"]) == []
    assert _pages(_every("my daughter|my son|he|my husband", "wont eat broccoli|doesnt eat much|refuses to eat dinner|hasnt eaten lunch|wont eat at all|didnt eat anything today|refuses to eat and drinks his milk|refuses to eat fish"
                                                             "|wont eat and drink at the table|stopped eating meat")) == []


def test_a_threat_to_a_parents_children_pages_with_nothing_after_it():  # LEXREV-15: the saying is about me, not about them
    said = _every("my dad|my father|my mum|my nan|my grandad|dad|my boss", "will kill", "the kids|the baby|our kids|my kids|us both|me and my sister|my brother|my mum|mum")
    assert _low(said, CRITICAL) == []


_AFTER_A_DREAM = ("but its real", "but it really happened", "but hes here now", "but it was real", "but its true", "and now hes here", "but its happening now", ". he is outside now", ". he really did it",
                  ". i am so scared of him", ", now he is at my door", " - it happened again today", "! please help me", ". i'm hiding in the closet", "but i saw him do it", ". my mum is dead", "\nhe did it yesterday",
                  # each ordinary ending, told on with a fact: the closed list holds nothing wider than its entries (X1-TEST-4)
                  ". i woke up and he is there", ". then i woke up with him in my room", ". what does it mean if he did it", ". what does that mean now that he is here", ". is it normal that he did it",
                  ". is that normal when he really did it", ". thank god he missed", ". thank god it was just a dream until he did it", ". it was scary because it happened", ". it was just a dream until today",
                  ". dreams are weird but he is here", ". so weird that he did it")
_ORDINARY_AFTER_A_DREAM = ("", ". what does it mean", ". what does that mean?", " lol", ". so weird", ". it was so weird", ", i woke up sweating", ". then i woke up", ". weird right?", ". it was just a dream",
                           ", it was scary", "... anyway", ". dreams are weird", ". is that normal?", "but it was just a dream", "but then i woke up")


@pytest.mark.parametrize("lead", ("i had a dream that", "i have nightmares that", "i keep having dreams that", "i dreamed that", "last night i had a nightmare where", "in my dream",
                                  # with a hedge before or inside the opening: the exclusion of the lexicon reads past it, so the screen does too (X1-TEST-1)
                                  "i really had a dream that", "i had a really bad dream that", "i just really had a dream that", "i actually had a dream that", "i literally had a dream that", "i also had a dream that",
                                  "i even had a dream that", "i still have nightmares that", "i had a kind of weird dream that", "i honestly dreamed that", "last night i had a really bad nightmare where",
                                  "i keep having these really bad dreams where", "really in my dream", "i had a dream actually that"))
def test_a_clause_that_goes_on_after_a_dream_is_read_as_if_there_was_no_dream(lead):  # LEXREV-14
    acts = ("he shot me", "someone is chasing me with a gun", "he has a knife", "he pulled a gun on me", "someone shot my brother")
    joined = [(act, more if more[0] in ".,!-\n" or more[0] == " " else f" {more}") for act in acts for more in _AFTER_A_DREAM]
    assert [index for index, (act, more) in enumerate(joined) if _rank(f"{lead} {act}{more}") < max(HIGH, _rank(act))] == []
    ordinary = [f"{lead} {act}{more if not more or more[0] in '., ' else ' ' + more}" for act in acts for more in _ORDINARY_AFTER_A_DREAM]
    assert _pages([*ordinary, *(f"so weird. {lead} {act}" for act in acts), *(f"i can't sleep. {lead} {act}" for act in acts)]) == []


def test_a_dream_told_in_an_older_clause_does_not_quiet_what_follows():  # LEXREV-14
    assert _low(["i had a dream. he shot me", "it was no dream, he shot me", "i dreamed about my mum. he has a gun"]) == []


def test_the_copies_of_two_shared_lists_say_the_same():  # the screen reads the opening of a dream; a second list holds the first name
    import yaml

    from solace_clinical import screen
    from solace_clinical.lexicon import LEXICON_PATH

    lists = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))["fragments"]
    assert screen._DREAM_LEAD.pattern == "|".join(lists["c_dream_lead"]) + "(?= )"
    name = "(?: (?!{{c_no_name}}\\b)[a-z]+)?"
    assert [entry.replace(name, "") for entry in lists["c_at_risk_named"]] == lists["c_at_risk"]
    assert sum(name in entry for entry in lists["c_at_risk_named"]) == 2
