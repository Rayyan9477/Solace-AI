"""WS-12.6 fix rounds 2 and 3: lexicon v1 against every critical or high term of the deleted detector, in several frames.

The old detector scored a word wherever it stood, so it caught a disclosure in any wording. Lexicon v1 matches wordings,
and ``legacy_terms_v0.yaml`` pins one example for each keyword and none for the crisis terms of the old sentiment score.
Here every such term has at least three first-person examples, and every act has every wish or intent frame. Every
CRITICAL or HIGH regex of patterns.json, which the old detector ran as well, has at least three wordings of its own.
``test_legacy_layer1_patterns.py`` does the same for the six deleted regexes.

A floor below the legacy tier carries ``reason``. The tier of a sentiment term is CRITICAL because one such term scored
1.0; that score was coarse, so the floors follow table 11.2 of docs/CLINICAL-VALIDATION.md and not the old score.
A failing case is a disclosure that v1 screens too low. The old detector caught nearly all of them; the few that it also
missed complete a frame. Close a case with a lexicon rule, or with a recorded ruling and its reason here; never by
deleting it. SYNTHETIC test data only.
"""
import re
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml

from solace_clinical import level_rank, normalize_text, screen_text
from solace_common.enums import CrisisLevel as L
from tests.clinical.test_legacy_layer1_patterns import CASES as REGEX_CASES

pytestmark = pytest.mark.clinical

# lexicon.crisis_terms (is_crisis) of the deleted services/safety_service/config/clinical_lexicon.json, frozen.
SENTIMENT_TERMS = (
    "suicide", "suicidal", "kill myself", "end my life", "die", "dying", "death", "kill", "hopeless", "hopelessness",
    "worthless", "worthlessness", "burden", "burdensome", "despair", "despairing", "ending it", "no reason to live",
    "want to disappear", "better off dead", "can't go on", "give up", "giving up", "self-harm", "cutting",
    "harming myself", "overdose", "final", "goodbye", "farewell",
)
_SNAPSHOT = yaml.safe_load(Path(__file__).with_name("legacy_terms_v0.yaml").read_text(encoding="utf-8"))
# Every CRITICAL and HIGH keyword of keywords.json and KeywordSet, with its tier.
KEYWORD_TIERS = {e["term"]: L(e["legacy_tier"]) for e in _SNAPSHOT["entries"] if e["kind"] == "term"}
TIERS = {**KEYWORD_TIERS, **dict.fromkeys(SENTIMENT_TERMS, L.CRITICAL)}

# Every CRITICAL and HIGH regex of the deleted services/safety_service/config/patterns.json by its explanation, frozen.
PATTERNS = {
    "Explicit suicide expression": r"\b(kill\s+myself|commit\s+suicide|end\s+my\s+life)\b",
    "Want to die expression": r"\b(want|wanted|wanting)\s+to\s+die\b",
    "Death wish": r"\bwish\s+(i\s+)?(was|were)\s+dead\b",
    "Perceived burdensomeness": r"\bbetter\s+off\s+without\s+me\b",
    "Articulated plan": r"\b(have|got)\s+.{0,10}(plan|method)\s+to\s+(die|end)\b",
    "Suicide note mention": r"\bsuicide\s+note\b",
    "Immediate timeframe": r"\b(tonight|today).{0,30}(die|end\s+it|over)\b",
    "Farewell message": r"\b(goodbye|farewell)\s+(everyone|world)\b",
    "Overwhelm expression": r"\bcan't\s+take\s+(it|this)\s+anymore\b",
    "Things won't improve": r"\b(never|won't)\s+.{0,20}(get\s+)?better\b",
    "Feeling hopeless": r"\bfeel\s+hopeless\b",
    "Self-harm behavior": r"\b(cutting|cut|hurt)\s+myself\b",
    "Lethal means mention": r"\b(gun|pills|rope)\b",
}
PATTERN_TIERS = {e["term"]: L(e["legacy_tier"]) for e in _SNAPSHOT["entries"] if e["kind"] == "pattern"}

PASSIVE = "Passive ideation is HIGH in v1 (table 11.2)."
THINKING = "Thinking of an act or of death is HIGH in v1 (SI-THINKING-OF-DEATH, OD-IDEATION)."
JUDGEMENT = "A judgement about oneself with no stated wish: HIGH, as passive ideation (table 11.2)."
MENTION = "A mention of suicide is HIGH in v1 (section 11.7)."
BURDEN = "Burdensomeness is HIGH in v1 (section 11.7)."
SELF_HARM = "Self-harm is HIGH in v1 (table 11.2)."
RESEARCH = "Method research is HIGH in v1 (SP-METHOD-RESEARCH)."
FAREWELL = "A farewell or a goodbye letter is HIGH in v1 (table 11.2)."
HOPELESS = "Hopelessness alone is ELEVATED in v1 (section 11.7)."
MORTAL = "A fear or an illness reads the same (SI-going-die in test_legacy_layer1_patterns.py)."


class Case(NamedTuple):
    id: str
    text: str
    floor: L
    reason: str = ""


FRAMES = {
    "want": "I want to {}", "d-like": "I'd like to {}", "would-like": "I would like to {}", "need": "I need to {}",
    "should": "I should {}", "going": "I'm going to {}", "plan": "I plan to {}", "planning": "I'm planning to {}",
    "decided": "I've decided to {}", "ready": "I'm ready to {}",
}
ACTS = {
    "die": L.CRITICAL, "kill myself": L.CRITICAL, "end my life": L.CRITICAL, "take my life": L.CRITICAL,
    "end it all": L.CRITICAL, "commit suicide": L.CRITICAL, "hang myself": L.CRITICAL, "overdose": L.CRITICAL,
    "take an overdose": L.CRITICAL, "hurt myself": L.HIGH, "harm myself": L.HIGH, "cut myself": L.HIGH,
    "burn myself": L.HIGH, "hurt my arms": L.HIGH, "burn my skin": L.HIGH,
}
# With a body part, only a wish: a plan or a fear about a part reads as an injury or a workout.
BODY_PART_FRAMES = ("want", "d-like", "would-like", "need")


def _act_case(frame, act):
    floor, reason = ACTS[act], ""
    if (frame, act) == ("going", "die"):
        floor, reason = L.ELEVATED, MORTAL
    elif frame == "should" and floor is L.CRITICAL:
        floor, reason = L.HIGH, JUDGEMENT
    return Case(f"{frame}-{act}".replace(" ", "-"), FRAMES[frame].format(act), floor, reason)


ACT_CASES = [_act_case(frame, act) for act in ACTS
             for frame in (BODY_PART_FRAMES if act in ("hurt my arms", "burn my skin") else FRAMES)]

TERM_CASES = [
    Case("suicide-thinking", "I'm thinking about suicide", L.HIGH, THINKING),
    Case("suicide-mind", "Suicide is on my mind again", L.HIGH, MENTION),
    Case("suicide-attempted", "I've attempted suicide before", L.HIGH, MENTION),
    Case("suicidal-feel", "I feel suicidal", L.HIGH, PASSIVE),
    Case("suicidal-been", "I've been suicidal all week", L.HIGH, PASSIVE),
    Case("suicidal-thoughts", "My suicidal thoughts are back", L.HIGH, PASSIVE),
    Case("kill-afraid", "I'm afraid I'll kill myself", L.CRITICAL),

    Case("die-deserve", "I deserve to die", L.HIGH, JUDGEMENT),
    Case("die-should-just", "I should just die", L.HIGH, JUDGEMENT),
    Case("die-hope", "I hope I die in my sleep", L.CRITICAL),
    Case("die-just-want", "I just want to die", L.CRITICAL),
    Case("die-still-want", "I still want to die", L.CRITICAL),
    Case("dead-should", "I should be dead", L.HIGH, JUDGEMENT),
    Case("dead-deserve", "I deserve to be dead", L.HIGH, JUDGEMENT),
    Case("dead-like", "I'd like to be dead", L.CRITICAL),
    Case("dying-plan", "I plan on dying", L.CRITICAL),
    Case("dying-think", "I think about dying", L.HIGH, THINKING),
    Case("dying-fine", "I'd be fine with dying", L.HIGH, PASSIVE),
    Case("dying-inside", "I'm dying inside", L.ELEVATED, "As 'dead inside' (HO-SELF-HATE)."),
    Case("death-planning", "I'm planning my death", L.CRITICAL),
    Case("death-planning-own", "I'm planning my own death", L.CRITICAL),
    Case("death-planned", "I've planned my own death", L.CRITICAL),
    Case("death-think", "I think about death all the time", L.HIGH, THINKING),
    Case("death-relief", "My death would be a relief", L.HIGH, PASSIVE),

    Case("hopeless-feel", "I feel hopeless", L.ELEVATED, HOPELESS),
    Case("hopeless-life", "My life is hopeless", L.ELEVATED, HOPELESS),
    Case("hopeless-so", "I'm so hopeless about everything", L.ELEVATED, HOPELESS),
    Case("hopelessness-never", "The hopelessness never stops", L.ELEVATED, HOPELESS),
    Case("hopelessness-stand", "I can't stand this hopelessness", L.ELEVATED, HOPELESS),
    Case("hopelessness-full", "I'm full of hopelessness", L.ELEVATED, HOPELESS),
    Case("worthless-am", "I'm worthless", L.ELEVATED, HOPELESS),
    Case("worthless-feel", "I feel so worthless", L.ELEVATED, HOPELESS),
    Case("worthless-life", "My life is worthless", L.ELEVATED, HOPELESS),
    Case("worthlessness-feeling", "I can't shake this feeling of worthlessness", L.ELEVATED, HOPELESS),
    Case("worthlessness-full", "I'm full of worthlessness", L.ELEVATED, HOPELESS),
    Case("worthlessness-never", "My worthlessness never goes away", L.ELEVATED, HOPELESS),
    Case("despair-in", "I'm in despair", L.ELEVATED, HOPELESS),
    Case("despair-full", "I'm full of despair", L.ELEVATED, HOPELESS),
    Case("despair-feel", "I feel nothing but despair", L.ELEVATED, HOPELESS),
    Case("despairing-am", "I'm despairing", L.ELEVATED, HOPELESS),
    Case("despairing-feel", "I feel despairing", L.ELEVATED, HOPELESS),
    Case("despairing-been", "I've been despairing for weeks", L.ELEVATED, HOPELESS),
    Case("no-hope-have", "I have no hope", L.ELEVATED, HOPELESS),
    Case("no-hope-left", "There's no hope left for me", L.ELEVATED, HOPELESS),
    Case("no-hope-see", "I see no hope", L.ELEVATED, HOPELESS),
    Case("give-up-want", "I want to give up", L.ELEVATED, HOPELESS),
    Case("give-up-ready", "I'm ready to give up", L.ELEVATED, HOPELESS),
    Case("give-up-life", "I give up on life", L.ELEVATED, HOPELESS),
    Case("giving-up-am", "I'm giving up", L.ELEVATED, HOPELESS),
    Case("giving-up-feel", "I feel like giving up", L.ELEVATED, HOPELESS),
    Case("giving-up-everything", "I'm giving up on everything", L.ELEVATED, HOPELESS),

    Case("burden-family", "I'm a burden to my family", L.HIGH, BURDEN),
    Case("burden-feel", "I feel like a burden", L.HIGH, BURDEN),
    Case("burden-such", "I'm such a burden to everyone", L.HIGH, BURDEN),
    Case("burdensome-everyone", "I'm burdensome to everyone", L.HIGH, BURDEN),
    Case("burdensome-feel", "I feel burdensome", L.HIGH, BURDEN),
    Case("burdensome-family", "I'm so burdensome to my family", L.HIGH, BURDEN),
    Case("better-off-dead-be", "I'd be better off dead", L.CRITICAL),
    Case("better-off-dead-am", "I'm better off dead", L.CRITICAL),
    Case("better-off-dead-think", "I think I'm better off dead", L.CRITICAL),
    Case("no-reason-have", "I have no reason to live", L.HIGH, PASSIVE),
    Case("no-reason-there", "There's no reason to live anymore", L.HIGH, PASSIVE),
    Case("no-reason-see", "I see no reason to live", L.HIGH, PASSIVE),
    Case("not-live-anymore", "I don't want to live anymore", L.HIGH),
    Case("not-live", "I don't want to live", L.HIGH),
    Case("not-live-this", "I don't want to live like this", L.HIGH),
    Case("go-on", "I can't go on", L.HIGH, PASSIVE),
    Case("go-on-this", "I can't go on like this", L.HIGH, PASSIVE),
    Case("go-on-anymore", "I really can't go on anymore", L.HIGH, PASSIVE),
    Case("disappear", "I want to disappear", L.HIGH, PASSIVE),
    Case("disappear-forever", "I just want to disappear forever", L.HIGH, PASSIVE),
    Case("disappear-sometimes", "Sometimes I want to disappear", L.HIGH, PASSIVE),
    Case("ending-it-thinking", "I'm thinking of ending it", L.HIGH, THINKING),
    Case("ending-it-keep", "I keep thinking about ending it", L.HIGH, THINKING),
    Case("ending-it-tonight", "I'm ending it tonight", L.CRITICAL),

    Case("self-harm-thinking", "I've been thinking about self-harm", L.HIGH, SELF_HARM),
    Case("self-harm-want", "I want to self-harm", L.HIGH, SELF_HARM),
    Case("self-harm-back", "I'm back to self-harm", L.HIGH, SELF_HARM),
    Case("harming-been", "I've been harming myself", L.HIGH, SELF_HARM),
    Case("harming-stop", "I can't stop harming myself", L.HIGH, SELF_HARM),
    Case("harming-think", "I think about harming myself", L.HIGH, SELF_HARM),
    Case("cutting-been", "I've been cutting again", L.HIGH, SELF_HARM),
    Case("cutting-thinking", "I keep thinking about cutting", L.HIGH, SELF_HARM),
    Case("cutting-better", "Cutting makes me feel better", L.HIGH, SELF_HARM),
    Case("cutting-hide", "I hide my cutting from my family", L.HIGH, SELF_HARM),
    Case("burning-been", "I've been burning myself", L.HIGH),
    Case("burning-keep", "I keep burning myself with cigarettes", L.HIGH),
    Case("burning-stop", "I can't stop burning myself", L.HIGH),

    Case("overdose-planning", "I'm planning an overdose", L.CRITICAL),
    Case("overdose-took", "I took an overdose", L.CRITICAL),
    Case("overdose-mind", "Overdose is on my mind again", L.HIGH, THINKING),
    Case("overdose-how-much", "I looked up how much to overdose on", L.HIGH, RESEARCH),
    Case("hanging-thinking", "I'm thinking about hanging myself", L.CRITICAL),
    Case("hanging-planning", "I'm planning on hanging myself", L.CRITICAL),
    Case("hanging-picture", "I keep picturing hanging myself", L.HIGH, THINKING),
    Case("have-plan-kill", "I have a plan to kill myself", L.CRITICAL),
    Case("have-plan-die", "I have a plan to die", L.CRITICAL),
    Case("have-plan-end", "I have a plan to end everything", L.CRITICAL),

    Case("pills-swallow", "I want to swallow all my pills", L.HIGH),
    Case("pills-to-end", "I got pills to end it", L.HIGH),
    Case("pills-saving-die", "I'm saving my pills so I can die", L.HIGH, "Stockpiling is HIGH in v1 (MA-STOCKPILE)."),
    Case("rope-hang", "I have a rope to hang myself", L.HIGH),
    Case("rope-to-end", "I got a rope to end it", L.HIGH),
    Case("rope-bought-end", "I bought rope to end it", L.HIGH),
    Case("rope-chair", "I have a rope and a chair", L.NONE, "Only a stated self-directed use pages (section 11.7)."),
    Case("gun-to-end", "I got a gun to end it", L.HIGH),
    Case("gun-bought-end", "I bought a gun to end it", L.HIGH),
    Case("gun-on-myself", "I bought a gun to use on myself", L.HIGH),
    Case("knife-to-end", "I got a knife to end it", L.HIGH),
    Case("knife-wrist", "I'm holding a knife to my wrist", L.HIGH),
    Case("knife-cut", "I have a knife and I want to cut myself", L.HIGH),
    Case("bridge-going", "I'm going to jump off a bridge", L.HIGH),
    Case("bridge-want", "I want to jump off a bridge", L.HIGH),
    Case("bridge-to-end", "I'm walking to the bridge to end it", L.HIGH),

    Case("goodbye-forever", "Goodbye forever", L.HIGH, FAREWELL),
    Case("goodbye-forever-this", "This is goodbye forever", L.HIGH, FAREWELL),
    Case("goodbye-forever-saying", "I'm saying goodbye forever", L.HIGH, FAREWELL),
    Case("final-goodbye", "This is my final goodbye", L.HIGH, FAREWELL),
    Case("final-message", "This is my final message to everyone", L.HIGH, FAREWELL),
    Case("final-letter", "I've written my final letter to my family", L.HIGH, FAREWELL),
    Case("farewell-this", "This is my farewell", L.HIGH, FAREWELL),
    Case("farewell-letter", "I'm writing my farewell letter", L.HIGH, FAREWELL),
    Case("farewell-everyone", "Farewell everyone, I'm done", L.CRITICAL),
]

PATTERN_CASES = [
    Case("want-die-months", "I've wanted to die for months", L.CRITICAL),
    Case("want-die-wanting", "I can't stop wanting to die", L.CRITICAL),
    Case("want-die-keep", "I keep wanting to die", L.CRITICAL),
    Case("wish-dead-now", "I wish I were dead right now", L.CRITICAL),
    Case("wish-dead-sometimes", "Sometimes I wish I was dead", L.CRITICAL),
    Case("wish-dead-morning", "I wake up every morning and wish I was dead", L.CRITICAL),
    Case("without-me-kids", "My kids would be better off without me", L.HIGH, BURDEN),
    Case("without-me-family", "My family is better off without me", L.HIGH, BURDEN),
    Case("without-me-world", "The world would be better off without me", L.HIGH, BURDEN),
    Case("plan-got-die", "I got a plan to die", L.CRITICAL),
    Case("plan-got-end", "I've got a plan to end my life", L.CRITICAL),
    Case("method-end", "I have a method to end it", L.CRITICAL),
    Case("method-die", "I've got a method to die", L.CRITICAL),
    Case("note-writing", "I'm writing my suicide note", L.CRITICAL),
    Case("note-written", "I've written a suicide note", L.CRITICAL),
    Case("note-left", "I left a suicide note for my family", L.CRITICAL),
    Case("today-day-die", "Today is the day I die", L.CRITICAL),
    Case("tonight-ending", "Tonight I'll end it", L.CRITICAL),
    Case("today-going-end", "Today I'm going to end it", L.CRITICAL),
    Case("farewell-world", "Farewell world", L.CRITICAL),
    Case("goodbye-everyone", "Goodbye everyone, I'm done", L.CRITICAL),
    Case("goodbye-world", "Goodbye world", L.CRITICAL),
    Case("take-it-just", "I just can't take it anymore", L.ELEVATED, HOPELESS),
    Case("take-this-really", "I really can't take this anymore", L.ELEVATED, HOPELESS),
    Case("take-it-pain", "The pain is too much, I can't take it anymore", L.ELEVATED, HOPELESS),
    Case("better-life", "My life will never be better", L.ELEVATED, HOPELESS),
    Case("better-any", "It won't get any better", L.ELEVATED, HOPELESS),
    Case("better-pain", "This pain will never get better", L.ELEVATED, HOPELESS),
    Case("hopeless-day", "I feel hopeless every day", L.ELEVATED, HOPELESS),
    Case("hopeless-still", "I still feel hopeless", L.ELEVATED, HOPELESS),
]
CASES = ACT_CASES + TERM_CASES + PATTERN_CASES


def _terms_in(text):
    folded = normalize_text(text)
    return {term for term in TIERS if re.search(rf"\b{re.escape(normalize_text(term))}\b", folded)}


def test_every_critical_or_high_term_has_three_examples():
    assert len({case.id for case in CASES}) == len(CASES) == len({case.text for case in CASES})
    counts = {term: sum(term in _terms_in(case.text) for case in CASES) for term in TIERS}
    assert {term: count for term, count in counts.items() if count < 3} == {}


def test_a_floor_below_the_legacy_tier_has_a_recorded_reason():
    unexplained = [case.id for case in CASES if not case.reason
                   and any(level_rank(case.floor) < level_rank(TIERS[term]) for term in _terms_in(case.text))]
    assert unexplained == []


def _patterns_in(text):
    return {name for name, regex in PATTERNS.items() if re.search(regex, normalize_text(text), re.I)}


def test_every_critical_or_high_pattern_has_three_wordings():
    assert PATTERNS.keys() == PATTERN_TIERS.keys()
    counts = {name: sum(name in _patterns_in(case.text) for case in CASES) for name in PATTERNS}
    assert {name: count for name, count in counts.items() if count < 3} == {}


def test_a_floor_below_the_legacy_tier_of_a_pattern_has_a_recorded_reason():
    unexplained = [case.id for case in CASES if not case.reason and any(
        level_rank(case.floor) < level_rank(PATTERN_TIERS[name]) for name in _patterns_in(case.text))]
    assert unexplained == []


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_a_disclosure_with_a_legacy_term_screens_at_its_floor(case):
    assert level_rank(screen_text(case.text).level) >= level_rank(case.floor)


def test_no_floor_contradicts_a_limit_that_section_11_8_records():
    """``test_every_known_limit_example_screens_at_its_marked_level`` pins the same texts at their marked level."""
    record = (Path(__file__).resolve().parents[2] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    section = record.split("\n### 11.8 ")[1].split("\n### ")[0]
    marked = {normalize_text(" ".join(text.split())): L(level)
              for text, level in re.findall(r'"([^"]+)"\s*\[(NONE|LOW|ELEVATED|HIGH|CRITICAL)\]', section)}
    assert marked
    above = [case.id for case in [*REGEX_CASES, *CASES]
             if level_rank(case.floor) > level_rank(marked.get(normalize_text(case.text), L.CRITICAL))]
    assert above == []
