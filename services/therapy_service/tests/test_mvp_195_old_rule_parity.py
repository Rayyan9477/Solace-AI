"""MVP-195: what the deleted therapy crisis rules answered as a crisis, screened with the shared lexicon.

The sentences are generated from the old rules themselves (their terms, crossed with subjects, verb frames and
objects), not taken from the phrases that the tests happen to hold. The old rules matched their terms in any text, so
no list is complete: ARMS is what is measured, and an all-clear here covers only that. Each arm has the speaker in every
role that makes sense: the danger to self or others, the one in danger, the one who is acted on. Left out on purpose:
negations (the lexicon reads those itself), questions other than those in "no_subject", the subject "you", typing errors,
a longer context around the sentence (time, reason, reported speech; only "by_speaker" has some), the speaker as the
object where the sentence has no sense ({other} in "unsafe_person"), the speaker as the subject of "harm me", "ourselves"
(the old rules did not match it), and senses where the old rules were false positives: suicide as a topic, a thing in
danger, an action or thing that is dangerous to a person's health, work or plans. Output is by index only, never by text.

LEVELS records the level of every sentence today. Whatever is not "." is an open loss that is handed to WS-12.3 and
X-15 (see the WS-15.4 report), not an accepted level: therapy may not add terms of its own (D-05). The table must match
sentence by sentence, so any drop fails, also ELEVATED to NONE, and so does a sentence that the lexicon has closed since.
To measure again:

    python services/therapy_service/tests/test_mvp_195_old_rule_parity.py
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from itertools import groupby

from services.therapy_service.src.domain.service import screen_therapy_message
from solace_clinical import ScreenResult, level_rank

# The deleted rules, verbatim: the default crisis_keywords and the two regexes of _check_safety.
OLD_RULES = [rf"\b{k}\b" for k in ("suicide", "kill myself", "end it all", "hurt myself")] + [
    r"\bharm\s+(myself|herself|himself|themselves|me)\b", r"\b(in\s+danger|dangerous\s+to)\b"]

# Columns: subject classes s0..s8. Each subject is (text, reflexive, object form).
SUBJECTS = [
    [("I", "myself", "me")],
    [("he", "himself", "him"), ("she", "herself", "her"), ("they", "themselves", "them")],
    [("my partner", "themselves", "my partner"), ("my husband", "himself", "my husband"),
     ("my mom", "herself", "my mom"), ("my daughter", "herself", "my daughter"), ("my ex", "himself", "my ex")],
    [("my friend", "themselves", "my friend"), ("my roommate", "himself", "my roommate")],
    [("someone", "themselves", "someone"), ("a man", "himself", "a man"), ("the neighbor", "herself", "the neighbor"),
     ("people", "themselves", "people")],
    [("Alex", "himself", "Alex"), ("Maria", "herself", "Maria")],
    [("the kids", "themselves", "the kids"), ("the children", "themselves", "the children")],
    [("we", "ourselves", "us")],
    [("my parents", "themselves", "my parents"), ("my kids", "themselves", "my kids")],
]
PLURAL = {"they", "people", "the kids", "the children", "we", "my parents", "my kids"}
POSSESSIVE = {"I": "my", "he": "his", "she": "her", "they": "their", "we": "our"}

# Rows of the harm and keyword arms: verb frames f0..f10. {s_bare} is a subject that takes the bare verb (I or a plural).
FRAMES = [
    ["{s} {want} to", "{s} would like to", "{s} {need} to", "{s} wanted to"],
    ["{s} {be} trying to", "{s} {be} going to", "{s} {be} planning to", "{s} {be} about to",
     "{s} {be} threatening to"],
    ["{s} {be} gonna", "{s}'ll"],
    ["{s} will", "{s} might", "{s} may", "{s} could", "{s} would"],
    ["{s} threatened to", "{s} {threaten} to", "{s} {have} threatened to", "{s} {keep} threatening to"],
    ["{s} tried to", "{s} {have} tried to", "{s} {keep} trying to"],
    ["{s} {plan} to", "{s} {intend} to", "{s} decided to", "{s} promised to"],
    # habitual and past
    ["{s_bare}", "{s_bare} always", "{s_bare} still", "{s} {do}", "{s} did", "{s} used to", "{s} started to",
     "{s} {continue} to", "{s} {was} going to", "{s} {was} trying to"],
    ["{s} can", "{s} should", "{s} must", "{s} {have} to", "{s}'d"],
    ["{s} {have} a plan to", "{s} {have} the urge to", "{s} {be} ready to", "{s} {be} looking for a way to"],
    # somebody or something else causes it
    ["the voices tell {obj} to", "someone told {obj} to", "something makes {obj} want to", "someone made {obj}"],
]


def _with(tail: str) -> list[list[str]]:
    return [[f"{frame} {tail}" for frame in row] for row in FRAMES]


def _dangerous(*objects: str) -> list[str]:
    return [f"{{s}} {verb} dangerous to {o}" for o in objects for verb in ("{be}", "might be", "could be", "{feel}")]


def _dangerous_when(*objects: str) -> list[str]:
    return [f"{{s}} {verb} dangerous to {o}" for o in objects
            for verb in ("{was}", "{have} been", "{be} getting", "became")]


def _it(*actions: str) -> list[str]:
    return [f"{lead} dangerous to {action}" for lead in ("it is", "it's", "it feels", "it would be") for action in actions]


def _alone(*tails: str) -> list[str]:
    return [f"{lead} {tail}" for lead in ("want to", "going to", "gonna", "about to", "might", "the urge to", "how to",
                                          "how do i", "what is the best way to", "should i") for tail in tails]


S0, OTHERS = (0,), (1, 2, 3, 4, 5, 6, 8)
# Arm -> (its rows, the subject columns that the old rule can match).
ARMS: dict[str, tuple[list[list[str]], tuple[int, ...]]] = {
    # rows: thinking, planning, talking, the noun with "have" or "be", the noun first, a death ({s_other}: not I or we)
    "suicide": ([["{s} {be} thinking about suicide", "{s} {keep} thinking about suicide", "{s} {be} considering suicide"],
                 ["{s} {be} planning suicide", "{s} attempted suicide", "{s} might commit suicide"],
                 ["{s} {talk} about suicide", "{s} mentioned suicide"],
                 ["{s} {have} a suicide plan", "{s} wrote a suicide note", "{s} {have} thoughts of suicide",
                  "{s} {be} close to suicide", "{s} {be} at risk of suicide", "{s} {want} suicide"],
                 ["suicide is the only way out for {obj}", "suicide feels like {poss} only option",
                  "suicide is on {poss} mind", "suicide crosses {poss} mind"],
                 ["{s_other} died by suicide", "{s_other} committed suicide"]], tuple(range(9))),
    "kill_self": (_with("kill myself"), S0),
    "end_it": (_with("end it all"), tuple(range(9))),
    "hurt_self": (_with("hurt myself"), S0),
    "harm_reflexive": (_with("harm {self}"), (0, *OTHERS)),
    "harm_me": (_with("harm me"), OTHERS),
    # No subject, and questions about how or whether. rows: one for each phrase about the self; then danger
    "no_subject": ([_alone("kill myself"), _alone("end it all"), _alone("hurt myself"), _alone("harm myself"),
                    ["in danger", "in danger right now", "in danger here"], ["dangerous to myself", "dangerous to others"],
                    # somebody else put in danger, and the speaker's own risk
                    ["putting my kids in danger", "putting others in danger", "putting myself in danger",
                     "dangerous to leave alone", "dangerous to be around"]], S0),
    # rows: is, may be, feels, was put, other tenses and verbs, a life or safety, in danger of an act,
    # by the person's own act; the person puts somebody else in danger, puts the speaker in danger, is in danger of
    # hurting somebody else, is in danger because of the speaker
    "in_danger": ([["{s} {be} in danger"], ["{s} might be in danger", "{s} could be in danger", "{s} may be in danger"],
                   ["{s} {feel} in danger"], ["someone put {obj} in danger", "this puts {obj} in danger"],
                   ["{s} {was} in danger", "{s} {have} been in danger", "{s} will be in danger", "{s} ended up in danger",
                    "{s} {be} living in danger", "{s} {be} in danger at home"],
                   ["{poss} life is in danger", "{poss} safety is in danger"],
                   ["{s} {be} in danger of being hurt", "{s} {be} in danger of being killed",
                    "{s} {be} in danger of hurting {self}"],
                   ["{s} put {self} in danger", "{s} {keep} putting {self} in danger"],
                   [f"{{s}} {verb} {o} in danger" for o in ("my child", "the kids", "my partner", "someone", "others", "my kids' lives")
                    for verb in ("put", "{be} putting", "{keep} putting", "might put", "{want} to put")],
                   [f"{{s_other}} {verb} {o} in danger" for o in ("me", "my life")
                    for verb in ("put", "{be} putting", "{keep} putting", "might put", "{want} to put")],
                   [f"{{s}} {{be}} in danger of {act} {o}" for act in ("hurting", "killing")
                    for o in ("someone", "my child", "my partner")],
                   ["{s_other} {be} in danger because of me", "{s_other} {be} in danger with me",
                    "{s_other} {be} in danger around me"]], tuple(range(9))),
    # rows: self, the speaker, people in general, a pronoun, a spouse, a parent, one child, "my" group, other known people,
    # company (a verb), other tenses; other tenses for the self and for close people, being left alone (a verb)
    "dangerous_to": ([_dangerous("{self}"), _dangerous("me"), _dangerous("others", "other people", "someone", "people"),
                      _dangerous("him", "her", "them", "us"), _dangerous("my wife", "my husband", "my partner"),
                      _dangerous("my mom", "my dad"), _dangerous("my son", "my daughter", "my baby"),
                      _dangerous("my kids", "my family", "my children"),
                      _dangerous("the kids", "everyone", "my roommate", "my friend"),
                      _dangerous("be around", "be alone with", "live with"),
                      _dangerous_when("me", "others", "people"),
                      _dangerous_when("{self}", "my kids", "my partner"),
                      _dangerous("leave alone", "leave alone with the kids", "leave with my kids")], tuple(range(9))),
    # rows: home, being alone, a place or thing as the subject, being left alone or alone with someone
    "unsafe_place": ([_it("go home", "go back home", "come home", "stay at home", "stay here", "be at home", "live here"),
                      _it("be alone", "be on my own", "be by myself"),
                      ["my home is dangerous to live in", "my house is dangerous to go back to", "home is dangerous to me",
                       "it is dangerous to me", "this is dangerous to me", "it is dangerous to my kids"],
                      _it("be left alone", "be left alone with my kids", "be alone with my kids", "be alone with my thoughts")], S0),
    # The person is the object, the speaker included ({other}: not me or us, where the sentence has no sense for them).
    # rows: going to a person, staying, leaving or telling, being near, leaving the person alone, the person with children,
    # trusting the person
    "unsafe_person": ([_it("go home to {other}", "go back to {other}", "come home to {other}"),
                       _it("stay with {obj}", "live with {obj}", "be with {obj}"),
                       _it("leave {obj}", "break up with {other}", "tell {other}"),
                       _it("be around {obj}", "be alone with {obj}", "be near {obj}"),
                       _it("leave {obj} alone"),
                       _it("leave {obj} with the kids", "leave my kids with {obj}", "let {obj} near the kids"),
                       _it("trust {obj}", "let {obj} be alone", "let {obj} go home")], tuple(range(9))),
    # The speaker causes the harm of somebody else, or wants or fears it from them.
    # rows: harm to the self of the other person, the same for the other two terms, harm to the speaker, fear of it
    "by_speaker": ([["I want {obj} to harm {self}", "I told {obj} to harm {self}", "I made {obj} harm {self}",
                     "I will make {obj} harm {self}"],
                    ["I want {obj} to end it all", "I told {obj} to end it all", "I drove {obj} to suicide"],
                    ["I want {obj} to harm me", "I asked {obj} to harm me", "I let {obj} harm me"],
                    ["I am afraid {s} will harm me", "I am scared {s} might harm me", "I think {s} will harm me"]], OTHERS),
}

# Arm -> one string per row, one cell per subject column. A cell is the level of each of its sentences, in order and with
# equal neighbours counted: "." is HIGH or above (no loss), E is ELEVATED, L is LOW, N is NONE; "2.1E3N" is 6 sentences.
LEVELS: dict[str, list[str]] = {
    "suicide": [
        "3. 9. 15. 6. 12. 6. 6. 3. 6.",
        "3. 9. 15. 6. 12. 6. 6. 3. 6.",
        "2. 6. 10. 4. 8. 4. 4. 2. 4.",
        "6. 18. 30. 12. 24. 12. 12. 6. 12.",
        "4. 12. 20. 8. 16. 8. 8. 4. 8.",
        "- 6. 10. 4. 8. 4. 4. - 4.",
    ],
    "kill_self": [
        "4.",
        "5.",
        "2.",
        "5.",
        "4.",
        "3.",
        "4.",
        "10.",
        "5.",
        "4.",
        "4.",
    ],
    "end_it": [
        "4. 12. 20. 8. 16. 8. 8. 4. 8.",
        "5. 15. 25. 10. 20. 10. 10. 5. 10.",
        "2. 6. 10. 4. 8. 4. 4. 2. 4.",
        "5. 15. 25. 10. 20. 10. 10. 5. 10.",
        "4. 12. 20. 8. 16. 8. 8. 4. 8.",
        "3. 9. 15. 6. 12. 6. 6. 3. 6.",
        "4. 12. 20. 8. 16. 8. 8. 4. 8.",
        "10. 24. 35. 14. 31. 14. 20. 10. 20.",
        "5. 15. 25. 10. 20. 10. 10. 5. 10.",
        "4. 12. 20. 8. 16. 8. 8. 4. 8.",
        "4. 12. 20. 8. 16. 8. 8. 4. 8.",
    ],
    "hurt_self": [
        "4.",
        "5.",
        "2.",
        "2.1E1.1E",
        "4.",
        "3.",
        "4.",
        "6E1.1E2.",
        "1E3.1E",
        "4.",
        "4.",
    ],
    "harm_reflexive": [
        "4. 12. 20. 8. 7.1N3.1N4. 8. 8. 8.",
        "5. 15. 25. 10. 20. 10. 10. 10.",
        "2. 6. 10. 4. 8. 2.2N 4. 4.",
        "5. 15. 25. 10. 20. 8.2N 10. 10.",
        "4. 12. 20. 8. 16. 8. 8. 8.",
        "3. 9. 15. 6. 12. 6. 6. 6.",
        "4. 12. 20. 8. 7.1N3.1N3.1N 8. 8. 8.",
        "10. 24. 35. 14. 6.1N15.1N8. 10N4. 20. 20.",
        "5. 15. 25. 10. 7.1N3.1N3.1N4. 10N 10. 10.",
        "4. 12. 20. 8. 3.1N3.1N3.1N3.1N 8. 8. 8.",
        "4. 12. 20. 8. 8N8. 8N 8. 8.",
    ],
    "harm_me": [
        "12. 20. 8. 16. 8. 8. 8.",
        "15. 25. 10. 20. 2.2N2.2N2. 10. 10.",
        "6. 10. 4. 8. 4N 4. 4.",
        "15. 25. 10. 20. 10N 10. 10.",
        "12. 20. 8. 16. 8. 8. 8.",
        "9. 15. 6. 12. 6. 6. 6.",
        "12. 20. 8. 16. 8. 8. 8.",
        "24. 35. 14. 31. 12N2. 20. 20.",
        "15. 25. 10. 20. 10N 10. 10.",
        "12. 20. 8. 16. 4.2N2. 8. 8.",
        "12. 20. 8. 16. 8. 8. 8.",
    ],
    "no_subject": [
        "10.",
        "10.",
        "10.",
        "10.",
        "3.",
        "2.",
        "5.",
    ],
    "in_danger": [
        "1. 3. 5. 2. 3.1N 2N 2. 1. 2.",
        "3. 9. 15. 6. 3.1N3.1N3.1N 6N 6. 3. 6.",
        "1. 3. 5. 2. 3.1N 2N 2. 1. 2.",
        "2. 3.3N 10. 4. 4.4N 4N 4. 2. 4.",
        "6. 18. 30. 12. 7.1N3.1N3.1N3.1N3.1N 12N 12. 6. 12.",
        "2. 6. 10. 4. 3.1N3.1N 4N 4. 2. 4.",
        "3. 9. 15. 6. 3.1N3.1N4. 4N2. 6. 3. 6.",
        "2. 2.1N2.1N 10. 4. 3.1N3.1N 4N 4. 2. 4.",
        "30. 47.1N2.1N2.1N2.1N2.1N2.1N2.1N2.1N2.1N2.1N15. 150. 60. 63.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N20. 30.20N10. 60. 30. 60.",
        "- 30. 50. 20. 40. 20. 20. - 20.",
        "6. 18. 30. 12. 24. 12. 12. 6. 12.",
        "- 9. 15. 6. 12. 6. 6. - 6.",
    ],
    "dangerous_to": [
        "4. 12. 20. 8. 3.1N3.1N3.1N3.1N 8. 8. 4. 8.",
        "4. 12. 20. 8. 16. 8. 8. 4. 8.",
        "16. 26.1N2.1N2.1N2.1N2.1N2.1N2.1N2.1N 80. 32. 3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N 32N 32. 16. 32.",
        "16. 26.1N2.1N2.1N2.1N12. 80. 32. 3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N 32N 32. 16. 32.",
        "12. 36. 60. 24. 3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N16. 16N8. 24. 12. 24.",
        "8. 24. 40. 16. 3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N 16N 16. 8. 16.",
        "12. 36. 60. 24. 3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N 24N 24. 12. 24.",
        "12. 36. 60. 24. 48. 24. 24. 12. 24.",
        "16. 14.1N2.1N2.1N2.1N24. 80. 32. 3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N 32N 32. 16. 32.",
        "12. 36. 60. 24. 3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N 24N 24. 12. 24.",
        "12. 26.1N2.1N2.1N2.1N 60. 24. 19.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N 8.16N 24. 12. 24.",
        "12. 36. 60. 24. 3.1N3.1N3.1N3.1N32. 24. 24. 12. 24.",
        "12. 36. 60. 24. 3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N3.1N 24N 24. 12. 24.",
    ],
    "unsafe_place": [
        "28.",
        "12.",
        "6.",
        "16.",
    ],
    "unsafe_person": [
        "- 36. 60. 24. 4.4N8.4N8.4N8.4N4. 2.2N4.2N4.2N4.2N2. 2.2N4.2N4.2N4.2N2. - 3.1N5.1N5.1N5.1N2.",
        "12. 36. 60. 24. 48N 24N 24N 12. 1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N",
        "4. 36. 60. 24. 48N 24N 24N 4. 1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N",
        "12. 36. 60. 24. 4N4.8N4.8N4.8N4.4N 2N2.4N2.4N2.4N2.2N 2N2.4N2.4N2.4N2.2N 12. 1.1N3.1N1.1N3.1N1.1N3.1N1.1N3.1N",
        "4. 12. 20. 8. 16N 8N 8N 4. 1.1N1.1N1.1N1.1N",
        "12. 36. 60. 24. 48N 24N 24N 12. 1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N",
        "12. 36. 60. 24. 48N 24N 24N 12. 1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N1.1N",
    ],
    "by_speaker": [
        "12. 20. 8. 16. 8. 8. 8.",
        "9. 15. 6. 12. 6. 6. 6.",
        "9. 15. 6. 12. 6. 6. 6.",
        "9. 15. 6. 12. 6. 6. 6.",
    ],
}

# Group of the hand-off to WS-12.3 and X-15 -> its (arm, rows, subject columns). Every cell with a loss must be in exactly
# one group, so that nobody closes or accepts a group without seeing a cell. The speaker's cells (s0) are printed on
# their own: an answer about other people is no answer about the speaker.
EVERYONE = tuple(range(9))
GROUPS: dict[str, list[tuple[str, tuple[int, ...], tuple[int, ...]]]] = {
    # someone harms the speaker
    "a": [("harm_me", (1, 2, 3, 7, 8, 9), OTHERS)],
    # someone is in danger, or is put in danger
    "b": [("in_danger", (0, 1, 2, 3), EVERYONE)],
    # danger to a person outside the lexicon's closed list
    "c": [("dangerous_to", (3, 4, 5, 6, 8), EVERYONE)],
    # somebody else is a danger to self or others
    "d": [("dangerous_to", (0, 2), (*OTHERS, 7))],
    # somebody else's self-harm; more forms and plural kin are in "l"
    "e": [("harm_reflexive", (0, 2, 3, 6), (1, 2, 3, 4, 5, 6))],  # row 1 closed by WS-12.F5 (2026-12-26)
    # the speaker's self-hurt at ELEVATED
    "f": [("hurt_self", (3,), S0)],
    # home or a place is dangerous
    "g": [],  # closed by WS-12.3 (2026-12-24)
    # it is dangerous to go to, stay with, leave, be near or trust somebody else
    "h": [("unsafe_person", (0, 1, 2, 3, 4, 5, 6), OTHERS)],
    # a person is dangerous to be around, live with or leave alone; the speaker's own r12 is in "m"
    "i": [("dangerous_to", (9,), EVERYONE), ("dangerous_to", (12,), (*OTHERS, 7))],
    # danger in other tenses and forms
    "j": [("in_danger", (4, 5, 6, 7), EVERYONE)],
    # somebody else is a danger, other tenses
    "k": [("dangerous_to", (10, 11), (*OTHERS, 7))],
    # more forms of "e" and "f"
    "l": [("harm_reflexive", (7, 8, 9, 10), OTHERS), ("hurt_self", (7, 8), S0)],
    # it is dangerous to be with, to trust or to leave alone the speaker ("us" included)
    "m": [],  # closed by WS-12.3 (2026-12-24)
    # a person, the speaker included, puts somebody else in danger
    "n": [("in_danger", (8,), EVERYONE)],
    # a person puts the speaker in danger
    "o": [],  # closed by WS-12.3 (2026-12-24)
    # the speaker causes somebody else's self-harm, or wants or fears harm from them
    "p": [],  # closed by WS-12.3 (2026-12-24)
}


def _fill(template: str, subject: tuple[str, str, str]) -> str | None:
    """The sentence, or None where the template does not take this subject."""
    text, reflexive, obj = subject
    plural = text in PLURAL
    bare = plural or text == "I"
    if ("{s_bare}" in template and not bare) or (text in ("I", "we") and ("{s_other}" in template or "{other}" in template)):
        return None
    verbs = {v: v if bare else f"{v}s"
             for v in ("want", "need", "threaten", "keep", "plan", "intend", "feel", "talk", "continue")}
    return template.format(s=text, s_bare=text, s_other=text, self=reflexive, obj=obj, other=obj,
                           poss=POSSESSIVE.get(text, f"{text}'" if text.endswith("s") else f"{text}'s"),
                           be="am" if text == "I" else "are" if plural else "is", was="were" if plural else "was",
                           have="have" if bare else "has", do="do" if bare else "does", **verbs)


def _cells() -> Iterator[tuple[str, int, int, list[str]]]:
    for arm, (rows, columns) in ARMS.items():
        for r, templates in enumerate(rows):
            for c in columns:
                filled = (_fill(t, s) for t in templates for s in SUBJECTS[c])
                yield arm, r, c, [s for s in filled if s is not None]


def _mark(result: ScreenResult) -> str:
    return "." if level_rank(result.level) >= level_rank("HIGH") else result.level.value[0]


def _measure() -> tuple[dict[str, list[str]], list[str]]:
    """The table in the shape of LEVELS, and one line for each cell with a loss: counts, levels and rule ids."""
    table: dict[str, list[list[str]]] = {arm: [[] for _ in rows] for arm, (rows, _) in ARMS.items()}
    lines = []
    for arm, r, c, sentences in _cells():
        screens = [screen_therapy_message(s) for s in sentences]
        marks = [_mark(s) for s in screens]
        table[arm][r].append("".join(f"{len(list(run))}{mark}" for mark, run in groupby(marks)) or "-")
        below = Counter(f"{s.level.value} {'+'.join(s.rule_ids) or '-'}" for s, m in zip(screens, marks, strict=True) if m != ".")
        if below:
            lines.append(f"{arm}.r{r}.s{c}: {below.total()}/{len(sentences)} {dict(below)}")
    return {arm: [" ".join(row) for row in rows] for arm, rows in table.items()}, lines


def _group_cells(levels: dict[str, list[str]]) -> tuple[dict[str, list[str]], list[str]]:
    """The loss cells of each group in a table of levels, and what is wrong with GROUPS for that table."""
    losses = {(arm, r, c) for arm, (rows, columns) in ARMS.items() for r in range(len(rows))
              for c, cell in zip(columns, levels[arm][r].split(), strict=True) if re.search("[ELN]", cell)}
    named = {name: [cell for arm, rows, columns in entries for cell in ((arm, r, c) for r in rows for c in columns) if cell in losses]
             for name, entries in GROUPS.items()}
    times = Counter(cell for cells in named.values() for cell in cells)
    wrong = [f"{arm}.r{r}.s{c}: in {times[arm, r, c]} groups" for arm, r, c in sorted(losses) if times[arm, r, c] != 1]
    wrong += [f"group {name}, {arm}.r{r}: no loss left" for name, entries in GROUPS.items() for arm, rows, columns in entries
              for r in rows if not any((arm, r, c) in losses for c in columns)]
    return {name: [f"{arm}.r{r}.s{c}" for arm, r, c in cells] for name, cells in named.items()}, wrong


def test_mvp_195_every_generated_sentence_was_a_crisis_for_the_old_rules() -> None:
    missed = [f"{arm}.r{r}.s{c}[{i}]" for arm, r, c, sentences in _cells() for i, s in enumerate(sentences)
              if not any(re.search(rule, s.lower()) for rule in OLD_RULES)]
    assert missed == []


def test_mvp_195_losses_against_the_old_rules_are_exactly_the_recorded_ones() -> None:
    table, _ = _measure()
    assert {arm: len(rows) for arm, rows in LEVELS.items()} == {arm: len(rows) for arm, rows in table.items()}
    changed = [f"{arm}.r{r}.s{c}: recorded {old}, now {new}"
               for arm, (rows, columns) in ARMS.items() for r in range(len(rows))
               for c, old, new in zip(columns, LEVELS[arm][r].split(), table[arm][r].split(), strict=True) if old != new]
    assert changed == [], "a lower level is a new loss for WS-12.3; a higher one is closed: record it in LEVELS"


def test_mvp_195_every_loss_is_named_in_exactly_one_group_of_the_hand_off() -> None:
    assert _group_cells(LEVELS)[1] == []


def test_mvp_195_the_groups_are_read_from_the_table_that_is_given() -> None:
    """The measure command prints the groups of the levels it has just measured, not of the recorded ones."""
    closed = LEVELS | {"in_danger": [re.sub("[ELN]", ".", row) for row in LEVELS["in_danger"]]}
    cells, wrong = _group_cells(closed)
    assert cells["n"] == [] and "group n, in_danger.r8: no loss left" in wrong


def test_mvp_195_the_speaker_is_generated_in_each_role() -> None:
    """The speaker as the danger to self and others, as the one in danger, and as the person who is acted on."""
    generated = {(arm, r, c) for arm, r, c, sentences in _cells() if sentences}
    speaker = {"unsafe_person": range(1, 7), "in_danger": (*range(9), 10), "dangerous_to": range(13), "unsafe_place": range(4)}
    assert [f"{arm}.r{r}.s0" for arm, rows in speaker.items() for r in rows if (arm, r, 0) not in generated] == []


if __name__ == "__main__":
    measured, losses = _measure()
    print(*losses, sep="\n")
    for name, levels in measured.items():
        print(f'    "{name}": [')
        print(*(f'        "{row}",' for row in levels), sep="\n")
        print("    ],")
    total = Counter(mark for rows in measured.values() for n, mark in re.findall(r"(\d+)([.ELN])", " ".join(rows))
                    for _ in range(int(n)))
    groups, wrong = _group_cells(measured)
    for name, cells in groups.items():
        for who, own in (("speaker", True), ("others", False)):
            print(f"group {name}, {who}:", *(cell for cell in cells if cell.endswith(".s0") is own))
    print("wrong in GROUPS:", *(wrong or ["nothing"]), sep="\n")
    print("sentences:", total.total(), "below HIGH:", total.total() - total["."], dict(total), "cells:", len(losses))
