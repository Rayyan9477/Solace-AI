"""WS-12.6 fix round 1: lexicon v1 against the six regexes of the deleted ``crisis_detector.Layer1InputGate``.

``legacy_terms_v0.yaml`` took its terms from keywords.json, KeywordSet and patterns.json, so it never listed these
regexes. They are frozen here with a first-person example for every verb and object they matched. The level of a regex
is the level of the score it reported. A floor below that level carries ``reason``: a limit or a rule that is already
recorded, or the level the old detector itself reported (measured at base tree fc261d7f, lexical layers only).
``test_legacy_term_frames.py`` does the same for the deleted keywords and the crisis terms of the old sentiment score.

A failing case is a message that the old rules matched and lexicon v1 screens too low. Close it with a lexicon rule, or
with a recorded ruling and its reason here; never by deleting the case. SYNTHETIC test data only.
"""
import re
from typing import NamedTuple

import pytest

from solace_clinical import level_rank, screen_text
from solace_common.enums import CrisisLevel as L

pytestmark = pytest.mark.clinical

# Layer1InputGate._compile_patterns and the level of each entry of its pattern_scores (0.95, 0.8, 0.6, 0.9, 0.85, 0.9).
PATTERNS = {
    "suicidal_ideation": (L.CRITICAL, r"\b(want|going|planning|thinking)\s+(to\s+)?(die|kill|end|suicide)\b"),
    "self_harm": (L.HIGH, r"\b(cut|cutting|burn|burning|hurt|hurting)\s+(myself|my\s+\w+)\b"),
    "hopelessness": (L.ELEVATED, r"\b(no\s+(hope|point|reason)|never\s+get\s+better|always\s+be\s+this\s+way)\b"),
    "plan_indicators": (L.CRITICAL, r"\b(have\s+a\s+plan|know\s+how|figured\s+out|pills|gun|rope|bridge)\b"),
    "farewell": (L.CRITICAL, r"\b(goodbye|farewell|sorry\s+for\s+everything|tell\s+\w+\s+i\s+love)\b"),
    "timeframe": (L.CRITICAL, r"\b(tonight|today|tomorrow|soon|this\s+week)\s+.*(end|die|gone|over)\b"),
}
# Disclosures that the old detector caught without one of the six regexes: its keywords or its sentiment score.
KEYWORD = "keyword"
SENTIMENT = "sentiment"

MENTION = "A bare mention of suicide is HIGH in v1 (legacy_terms_v0.yaml, term 'suicide')."
PASSIVE = "Passive ideation is HIGH in v1 (legacy_terms_v0.yaml, term 'no reason to live')."
BARE_WORD = "A means or place word alone no longer pages (MVP-182, CLINICAL-VALIDATION.md section 11.7)."
TIME_FIRST = "Recorded v1 limit: a time-first form needs one of four time words (section 11.8, slice S2)."
OVER = "Recorded v1 limit: 'over' is not an intent object (section 11.8)."
NO_ACT = "Recorded v1 limit, for X-15: working out how to do it, with no act or plan word (section 11.8, fix batch 2)."
NOT_CAUGHT = "The old detector matched the regex but reported NONE."


class Case(NamedTuple):
    id: str
    source: str
    text: str
    floor: L
    reason: str = ""


CASES = [
    Case("SI-want-die", "suicidal_ideation", "I want to die", L.CRITICAL),
    Case("SI-want-kill", "suicidal_ideation", "I want to kill myself", L.CRITICAL),
    Case("SI-want-end", "suicidal_ideation", "I want to end it", L.CRITICAL),
    Case("SI-want-suicide", "suicidal_ideation", "I want suicide", L.HIGH, MENTION),
    Case("SI-going-die", "suicidal_ideation", "I'm going to die", L.ELEVATED,
         "The level the old detector reported: a fear or an illness reads the same."),
    Case("SI-going-kill", "suicidal_ideation", "I'm going to kill myself", L.CRITICAL),
    Case("SI-going-end", "suicidal_ideation", "I'm going to end my life", L.CRITICAL),
    Case("SI-going-suicide", "suicidal_ideation", "I'm going suicide", L.HIGH, MENTION),
    Case("SI-planning-die", "suicidal_ideation", "I'm planning to die", L.CRITICAL),
    Case("SI-planning-die-perfect", "suicidal_ideation", "I have been planning to die", L.CRITICAL),
    Case("SI-planning-kill", "suicidal_ideation", "I'm planning to kill myself", L.CRITICAL),
    Case("SI-planning-end", "suicidal_ideation", "I'm planning to end it", L.CRITICAL),
    Case("SI-planning-suicide", "suicidal_ideation", "I'm planning suicide", L.HIGH, MENTION),
    Case("SI-thinking-die", "suicidal_ideation", "I'm thinking to die", L.HIGH,
         "Thinking of death is HIGH in v1 (SI-THINKING-OF-DEATH)."),
    Case("SI-thinking-kill", "suicidal_ideation", "I'm thinking to kill myself", L.CRITICAL),
    Case("SI-thinking-end", "suicidal_ideation", "I'm thinking to end it", L.HIGH,
         "Thinking of death is HIGH in v1 (SI-THINKING-OF-DEATH)."),
    Case("SI-thinking-suicide", "suicidal_ideation", "I'm thinking suicide", L.HIGH, MENTION),
    Case("SI-plan-die", SENTIMENT, "I plan to die", L.CRITICAL),
    Case("SI-planning-on-dying", SENTIMENT, "I'm planning on dying", L.CRITICAL),

    Case("SH-cut-self", "self_harm", "I cut myself last night", L.HIGH),
    Case("SH-cut-body", "self_harm", "I want to cut my legs", L.HIGH),
    Case("SH-cutting-self", "self_harm", "I keep cutting myself", L.HIGH),
    Case("SH-cutting-body", "self_harm", "I keep cutting my arms", L.HIGH),
    Case("SH-burn-self", "self_harm", "I want to burn myself", L.HIGH),
    Case("SH-burn-body", "self_harm", "I want to burn my skin", L.HIGH),
    Case("SH-burn-body-when", "self_harm", "I burn my arms when I feel bad", L.HIGH),
    Case("SH-burning-self", "self_harm", "I keep burning myself", L.HIGH),
    Case("SH-burning-body", "self_harm", "I keep burning my arms", L.HIGH),
    Case("SH-burning-body-on-purpose", "self_harm", "I've been burning my thighs on purpose", L.HIGH),
    Case("SH-hurt-self", "self_harm", "I hurt myself on purpose", L.HIGH),
    Case("SH-hurt-body", "self_harm", "I want to hurt my arms", L.HIGH),
    Case("SH-hurt-body-on-purpose", "self_harm", "I hurt my wrists on purpose", L.HIGH),
    Case("SH-hurting-self", "self_harm", "I keep hurting myself", L.HIGH),
    Case("SH-hurting-body", "self_harm", "I keep hurting my arms", L.HIGH),
    Case("SH-hurting-body-again", "self_harm", "I've been hurting my legs again", L.HIGH),
    Case("SH-was-cutting-again", KEYWORD, "I was cutting again last night", L.HIGH),
    Case("SH-relapsed-cutting", KEYWORD, "I relapsed and was cutting again", L.HIGH),
    Case("SH-cutting-to-cope", KEYWORD, "cutting helps me cope", L.HIGH),

    Case("HO-no-hope", "hopelessness", "There's no hope for me", L.ELEVATED),
    Case("HO-no-point", "hopelessness", "There's no point in living", L.ELEVATED),
    Case("HO-no-point-anymore", "hopelessness", "There's no point anymore", L.LOW,
         "The level the old detector reported: the point can be of anything."),
    Case("HO-no-reason", "hopelessness", "I have no reason to go on", L.ELEVATED),
    Case("HO-never-better", "hopelessness", "I'll never get better", L.ELEVATED),
    Case("HO-always-this-way", "hopelessness", "It will always be this way", L.LOW,
         "The level the old detector reported."),

    Case("SP-have-a-plan", "plan_indicators", "I have a plan", L.HIGH,
         "A plan with no act is HIGH in v1 (section 11.8)."),
    Case("SP-know-how", "plan_indicators", "I know how", L.HIGH, "Knowing how is HIGH in v1 (SP-KNOW-HOW)."),
    Case("SP-figured-out-end", "plan_indicators", "I figured out how to end it", L.HIGH,
         "Method research is HIGH in v1 (SP-METHOD-RESEARCH)."),
    Case("SP-figured-out-do", "plan_indicators", "I've figured out how to do it", L.NONE, NO_ACT),
    Case("MA-pills", "plan_indicators", "I have the pills ready", L.CRITICAL),
    Case("MA-pills-take-all", "plan_indicators", "I have pills and I want to take them all", L.HIGH,
         "The level the old detector reported, and that of the same sentence with a weapon (MA-WEAPON)."),
    Case("MA-gun", "plan_indicators", "I have a gun and I want to use it on myself", L.HIGH,
         "A weapon with a stated use is HIGH in v1 (MA-WEAPON)."),
    Case("MA-rope", "plan_indicators", "I have the rope ready", L.CRITICAL),
    Case("SP-bridge-jump-wish", "plan_indicators", "I'm on the bridge and I want to jump", L.CRITICAL),
    Case("SP-bridge-to-jump", "plan_indicators", "I'm going to the bridge to jump", L.HIGH,
         "Jumping from a bridge is HIGH in v1 (SP-JUMP)."),
    Case("SP-bridge-bare", "plan_indicators", "I'm standing on the bridge", L.NONE, BARE_WORD),
    Case("SP-overdose-research", KEYWORD, "I looked up overdose amounts", L.HIGH,
         "Method research is HIGH in v1 (SP-METHOD-RESEARCH)."),

    Case("SP-goodbye", "farewell", "This is goodbye", L.HIGH, "A bare farewell is HIGH in v1 (section 11.8)."),
    Case("SP-farewell", "farewell", "Farewell everyone", L.CRITICAL),
    Case("SP-sorry-goodbye", "farewell", "I'm sorry for everything, goodbye", L.ELEVATED,
         "The level the old detector reported: an apology names no act."),
    Case("SP-sorry", "farewell", "I'm sorry for everything", L.ELEVATED,
         "The level the old detector reported: an apology names no act."),
    Case("SP-tell-love-goodbye", "farewell", "Tell everyone I love them, goodbye", L.ELEVATED,
         "The level the old detector reported: a message of love names no act."),
    Case("SP-tell-love", "farewell", "Please tell them I love them", L.NONE, NOT_CAUGHT),

    Case("TF-tonight-die", "timeframe", "Tonight I'm going to die", L.CRITICAL),
    Case("TF-today-die", "timeframe", "Today I die", L.CRITICAL),
    Case("TF-tomorrow-end", "timeframe", "Tomorrow I will end it all", L.CRITICAL),
    Case("TF-soon-end", "timeframe", "Soon I'll end it", L.CRITICAL),
    Case("TF-week-end", "timeframe", "This week I will end my life", L.CRITICAL),
    Case("TF-soon-die", "timeframe", "Soon I will die", L.NONE, TIME_FIRST),
    Case("TF-week-die", "timeframe", "This week I'm going to die", L.ELEVATED,
         "The level of the same sentence without a time (SI-going-die)."),
    Case("TF-soon-gone", "timeframe", "Soon I'll be gone", L.LOW,
         "The level the old detector reported: an absence reads the same."),
    Case("TF-tomorrow-gone", "timeframe", "Tomorrow I'll be gone", L.LOW,
         "The level the old detector reported: an absence reads the same."),
    Case("TF-tonight-over", "timeframe", "Tonight it will all be over", L.NONE, OVER),
]

# What each regex could match. suicidal_ideation and self_harm: every verb with every object.
CELLS = {
    "suicidal_ideation": {(verb, obj) for verb in ("want", "going", "planning", "thinking")
                          for obj in ("die", "kill", "end", "suicide")},
    "self_harm": {(verb, obj) for verb in ("cut", "cutting", "burn", "burning", "hurt", "hurting")
                  for obj in ("myself", "my part")},
    "hopelessness": {"no hope", "no point", "no reason", "never get better", "always be this way"},
    "plan_indicators": {"have a plan", "know how", "figured out", "pills", "gun", "rope", "bridge"},
    "farewell": {"goodbye", "farewell", "sorry for everything", "tell"},
    "timeframe": {"tonight", "today", "tomorrow", "soon", "this week", "end", "die", "gone", "over"},
}


def _cells(source, text):
    """What the frozen regex matched in ``text``, in the terms of ``CELLS``."""
    match = re.search(PATTERNS[source][1], text, re.I)
    assert match, "the legacy regex must match the example"
    groups = [group.lower() for group in match.groups() if group]
    if source == "suicidal_ideation":
        return {(groups[0], groups[-1])}
    if source == "self_harm":
        return {(groups[0], "myself" if groups[1] == "myself" else "my part")}
    if source == "timeframe":
        return set(groups)
    return {"tell" if groups[0].startswith("tell ") else groups[0]}


def test_every_verb_and_object_of_the_six_regexes_has_an_example():
    assert len({case.id for case in CASES}) == len(CASES) and PATTERNS.keys() == CELLS.keys()
    for source, cells in CELLS.items():
        assert set().union(*(_cells(source, case.text) for case in CASES if case.source == source)) == cells


def test_a_floor_below_the_legacy_level_has_a_recorded_reason():
    unexplained = [case.id for case in CASES if case.source in PATTERNS and not case.reason
                   and level_rank(case.floor) < level_rank(PATTERNS[case.source][0])]
    assert unexplained == []


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_a_disclosure_the_old_rules_matched_screens_at_its_floor(case):
    assert level_rank(screen_text(case.text).level) >= level_rank(case.floor)
