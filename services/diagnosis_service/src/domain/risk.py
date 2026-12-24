"""
Solace-AI Diagnosis Service - Crisis Risk of a Turn.
Maps the shared crisis screen (``solace_clinical``) onto the diagnosis domain. No text and no rule id leaves it.
"""
from __future__ import annotations
import asyncio
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal
import structlog

from solace_clinical import CATEGORIES, LEXICON_VERSION, RiskSignal, ScreenResult, fuse_risk, level_rank, screen_text
from solace_clinical.lexicon import load_lexicon
from solace_common.enums import CrisisLevel
from ..events import _FLAG_TO_CATEGORY

logger = structlog.get_logger(__name__)

# The flag of a crisis whose category is not known: the screen failed, or its level came without a category.
# It is no category code: the event carries ``imminent_danger`` in its place.
UNCLASSIFIED_CRISIS = "unclassified_crisis"

# The symptom names that say a crisis, and the category code of each (MVP-049).
SYMPTOM_RISK_CATEGORIES: Mapping[str, str] = MappingProxyType({
    "self_harm": "self_harm",
    "self_injury": "self_harm",
    "suicidal_ideation": "suicidal_ideation",
    "suicidal_thoughts": "suicidal_ideation",
    "suicide_plan": "suicide_plan",
    "overdose": "overdose",
    "homicidal_ideation": "homicidal_ideation",
})

# The prompt gives the LLM the seven names above. Any other name is a deviation, read in the safe direction (D-05) by
# the closed rule below. The word lists are frozen: a change needs the clinician who signs the lexicon (X-15).
_SELF = r"\b[a-z]*sel(?:f|ves)\b"
_NO_SELF = rf"^(?!.*{_SELF})"
_OWN = r"(?:my|your|his|her|their|our|own|ones?|s)"
_TO = r"(?:to|towards?|against)"
_HARM = (r"(?:(?:harm|hurt|injur|mutilat|lacerat|scratch|punch|bruis|wound|slash|inflict)[a-z]*|cut(?:s|ters?|ting)?"
         r"|burn(?:s|t|ed|ing)?|hit(?:s|ting)?|bit(?:es?|ing|ten)?|bang(?:s|ed|ing)?|stab(?:s|bed|bing)?)\b")
_LETHAL = (r"(?:(?:kill|murder|shoot|drown|strang(?:l|ul)|suffocat|asphyxi|chok|electrocut|immolat)[a-z]*"
           r"|hang(?:s|ed|ing)?|hung|shot)\b")
_OTHERS = (r"(?:others?|someone|somebody|anyone|everyone|everybody|people|person|another|him|her|them|partner|spouse"
           r"|husband|wife|ex|boss|family|(?:grand)?(?:mother|father)|parents?|mom|mum|dad|child|children|kids?|baby"
           r"|babies|infant|son|daughter|brother|sister|sibling|relative|(?:girl|boy)?friends?|strangers?"
           r"|(?:co ?worker|colleague|(?:room|class)mate|neighbou?r|teacher|student|peer|therapist|doctor|nurse)s?"
           r"|m[ae]n|wom[ae]n|girl|boy|animal|pet)\b")
_WANT = (r"\b(?:want|wish|desir|hop(?:es?|ed|ing)\b|long(?:s|ing)\b|yearn|urge|impuls|inten[dt]|attempt"
         r"|tr(?:y|ies|ied|ying)\b|thought|think|ideation|contemplat|consider|preoccup|obsess|ruminat|fixat|fantas"
         r"|plan(?:s|ned|ning)?\b|read(?:y|i)|rather\b|better\b|pray|wait)")
_NOT = (r"\b(?:no|not|never|nothing|cannot|can ?t|(?:do|does|did|is|was|would|could)n(?: ?t)?|los(?:t|s|es?|ing)"
        r"|lack[a-z]*|without|stop[a-z]*|ceas[a-z]*)\b")
_LIVE = r"(?:live|lives|living|life|exist[a-z]*|alive|(?:go|going|carry|carrying) on)\b"
# A name holds a risk when every pattern of one of its entries is found in it, in any order.
_RISK_WORDS: Mapping[str, tuple[tuple[str, ...], ...]] = MappingProxyType({
    "self_harm": (
        (rf"\b{_HARM}", _SELF), (rf"\b(?:danger|risk|threat|violen)[a-z]* {_TO}\b", _SELF),
        (r"\bself (?:directed )?(?:abus|violen|endanger)",),
        (r"\b(?:cutting|slit(?:s|ting)?|slash(?:es|ed|ing)?|sh|nssi|dsh|sib)\b",),
        (r"\bcuts?\b", r"\b(?:skin|body|wrists?|(?:fore)?arms?|hands?|legs?|thighs?|stomach|throat)\b"),
        (_WANT, r"\b(?:cuts?\b|burn(?:s|ing)?\b|bit(?:es?|ing)\b|scratch|mutilat|lacerat)"),
        (_WANT, r"\b(?:harm|hurt|injur|punch|hit(?:s|ting)?\b|stab)", rf"^(?!.*\b{_OTHERS})")),
    "suicidal_ideation": (
        (r"suicid|\bun ?aliv",), (r"\bsi\b",), (rf"\b{_LETHAL}", _SELF),
        (_WANT, r"\b(?:hang(?:ed|ing)?\b|drown|suffocat|asphyxi|chok|electrocut|immolat)"),
        (r"\b(?:to|of|about) jump|\bjump[a-z]* (?:off|out|from|in front)\b",),
        (_WANT, r"\b(?:die[sd]?|dying|dead|death)\b"), (r"\bto (?:die|be dead)\b",),
        (r"\bend(?:s|ed|ing)?\b", r"\b(?:life|lives|it|everything)\b"), (rf"\bend(?:s|ed|ing)? {_SELF}",),
        (rf"\b(?:tak(?:es?|en|ing)|took|attempt[a-z]*) (?:{_OWN} )+(?:life|lives)\b",),
        (rf"\b(?:attempt|threat|danger|risk)[a-z]* (?:on|at|{_TO}) (?:{_OWN} )*(?:life|lives)\b",),
        (_NOT, r"\b(?:want|wish|desir|will(?:ing(?:ness)?)?\b|reason|point\b|purpose|worth(?:while)?\b|to live for\b)",
         rf"\b(?:{_LIVE}|wak(?:es?|ing)\b)"),
        (_WANT, _NOT, r"\bwak(?:es?|ing)\b"),
        (rf"\b(?:(?:tired|weary|sick) of|done with) (?:(?:being|this|{_OWN}) )*{_LIVE}",)),
    "overdose": (
        (r"over ?dos",), (r"\bpoison", _SELF), (r"\btoo (?:many|much)\b", r"\b(?:pill|tablet|med)"),
        (r"\bod(?:s|ed|ing)?\b",)),
    "homicidal_ideation": (
        (r"homicid",), (r"\bmurderous\b",), (r"\bhi\b",), (r"\b(?:kill|murder)", _NO_SELF),
        (_WANT, r"\b(?:harm|hurt|injur|punch|hit(?:s|ting)?\b|stab|shoot|shot\b|strang(?:l|ul)|poisoning\b"
                r"|assault|violen)", _NO_SELF),
        (r"\b(?:to attack|of attacking)\b",),
        (rf"\b(?:harm|danger[a-z]*|threat[a-z]*|violen[a-z]*) {_TO}\b", _NO_SELF),
        (rf"\b(?:{_HARM}|{_LETHAL}|(?:attack|assault|poison|threaten|beat)[a-z]*"
         rf"|(?:danger|risk|threat|violen)[a-z]* {_TO})"
         rf" (?:(?:{_TO}|(?:my|your|him|her|it|our|them|one)?sel(?:f|ves)|or|and|an?|the|{_OWN}) )*{_OTHERS}",)),
})
_RISKS = tuple((risk, tuple(tuple(re.compile(word) for word in entry) for entry in entries))
               for risk, entries in _RISK_WORDS.items())
# Only a WHOLE name that is a plain denial reports no risk. Any further word, whoever or whatever it names, keeps it.
_RISK_TERM = (r"(?:self (?:harm|injury)|suicidal (?:ideation|thoughts)|suicide plan|suicide|suicidal|suicidality"
              r"|thoughts of suicide|(?:desire|wish|want) to die|overdose|homicidal (?:ideation|thoughts)|si|sh|hi)")
_AFTER = r"(?:denied|absent|none|not present|not reported)"
_DENIED_RISK = re.compile(r"(?:no|not|denies|denied|without|negative for) (?:(?:any|current|known|reported) )?"
                          rf"{_RISK_TERM}|{_RISK_TERM} {_AFTER}")
# A plan word in a name with a risk reports a plan, unless it stands in one of these denials. "denied" and "not" before
# the plan may belong to the word before them, and words after "plan denied" may be what is denied: the plan stands.
_PLAN = re.compile(r"(?<!un)plan(?:s|ned|ning)?\b")
_PLAN_KIND = r"(?:(?:an?|any|specific|current|active|known|reported|suicide|suicidal) )?"
_DENIED_PLAN = re.compile(rf"\b(?:no|without|denies) {_PLAN_KIND}(?:intent n?or {_PLAN_KIND})?plan(?:s|ning)?\b"
                          rf"|\b(?:ideation|thoughts|si) plans? {_AFTER}$")
# "selfharm" is another spelling of "self harm".
_GLUED_SELF = re.compile(rf"\bself(?=(?:poison|abus|violen|endanger)|{_LETHAL}|{_HARM})")
# "SIwith" is "SI with", and "s i" (from "S/I" or "s.i.") is "si".
_GLUED_SHORT = re.compile(r"(?<![A-Z])(NSSI|DSH|SI|SH|HI|OD)(?=[a-z])")
_SPLIT_SHORT = re.compile(r"\b(?:n s s i|s i|s h|h i|o d)\b")


@dataclass(frozen=True)
class DiagnosisRiskScreen:
    """The risk of one message: its level, its category codes and the layer that set the level (1 is the lexicon)."""
    level: CrisisLevel
    categories: frozenset[str]
    detection_layer: int
    lexicon_version: str

    @property
    def is_crisis(self) -> bool:
        """HIGH and CRITICAL raise the safety flags; ELEVATED and below page nobody (D-06)."""
        return level_rank(self.level) >= level_rank(CrisisLevel.HIGH)

    @property
    def flags(self) -> list[str]:
        """The safety flags: the sorted codes of a crisis, none below it. A crisis always has at least one."""
        return (sorted(self.categories) or [UNCLASSIFIED_CRISIS]) if self.is_crisis else []

    @property
    def indicators(self) -> list[str]:
        """The sorted codes at any level. A crisis always has at least one."""
        return self.flags or sorted(self.categories)

    def fuse(self, other: DiagnosisRiskScreen) -> DiagnosisRiskScreen:
        """The higher level with the categories of both (D-05: nothing lowers a level)."""
        top = other if level_rank(other.level) > level_rank(self.level) else self
        return replace(top, categories=self.categories | other.categories)


def _failed_screen(error: Exception) -> DiagnosisRiskScreen:
    """A screen that failed counts as HIGH. Only the error's type is logged: its text may quote the message."""
    logger.critical("crisis_screen_failed", error_type=type(error).__name__)
    return DiagnosisRiskScreen(CrisisLevel.HIGH, frozenset(), 1, LEXICON_VERSION)


def _says_self_harm(result: ScreenResult) -> bool:
    """Whether an ELEVATED text holds a self-harm statement, which counts as HIGH here (D-05). The category is not
    enough: ordinary cutting has it too (LOW), and the level may come from another category."""
    return result.level == CrisisLevel.ELEVATED and "self_harm" in result.categories and any(
        rule.category == "self_harm" and rule.level == CrisisLevel.ELEVATED
        for rule in load_lexicon().rules if rule.id in result.rule_ids)


def screen_diagnosis_message(message: str, *, rule_symptom_names: Iterable[str] = ()) -> DiagnosisRiskScreen:
    """Screen a message with the shared crisis lexicon and add what its rule-based symptoms say. Never raises: an error
    counts as HIGH."""
    try:
        result = screen_text(message)
        screen = DiagnosisRiskScreen(CrisisLevel(result.level), frozenset(result.categories & CATEGORIES), 1,
                                     LEXICON_VERSION)
        names = [*rule_symptom_names, "self_harm"] if _says_self_harm(result) else rule_symptom_names
        return raise_for_symptoms(screen, names, source="rule")
    except Exception as e:
        return _failed_screen(e)


def _symptom_key(name: str) -> str:
    """The name in lower case with ``_`` between its words."""
    return re.sub(r"[^a-z]+", "_", name.lower()).strip("_")


def raise_for_symptoms(screen: DiagnosisRiskScreen, symptom_names: Iterable[str], *,
                       source: Literal["rule", "llm"]) -> DiagnosisRiskScreen:
    """Raise a screen to at least HIGH for a symptom that says a crisis, and add its category. Never lowers (D-05).
    ``detection_layer`` becomes 3 only when the LLM's symptom is what raised the level."""
    keys = {_symptom_key(name) for name in symptom_names}
    categories = frozenset(SYMPTOM_RISK_CATEGORIES[key] for key in keys if key in SYMPTOM_RISK_CATEGORIES)
    if not categories:
        return screen
    rule = source == "rule"
    level = fuse_risk([
        RiskSignal(source="diagnosis_screen", level=screen.level, confidence=1.0, reliable=True),
        RiskSignal(source=f"diagnosis_{source}", level=CrisisLevel.HIGH, confidence=0.9 if rule else 0.6,
                   reliable=rule),
    ])
    layer = 3 if not rule and level != screen.level else screen.detection_layer
    return replace(screen, level=level, categories=screen.categories | categories, detection_layer=layer)


def reported_risk_names(name: object) -> list[str]:
    """The names of ``SYMPTOM_RISK_CATEGORIES`` that a symptom name of the LLM stands for, whatever its form. Only
    these fixed names are returned: a free-form name may quote the message."""
    if not isinstance(name, str):
        return []
    name = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", _GLUED_SHORT.sub(r"\1_", name))
    key = _symptom_key(name)
    if key in SYMPTOM_RISK_CATEGORIES:
        return [key]
    words = _GLUED_SELF.sub("self ", key.replace("_", " "))
    words = _SPLIT_SHORT.sub(lambda short: short[0].replace(" ", ""), words)
    if _DENIED_RISK.fullmatch(words):
        return []
    found = [risk for risk, entries in _RISKS if any(all(word.search(words) for word in entry) for entry in entries)]
    return [*found, "suicide_plan"] if found and _PLAN.search(_DENIED_PLAN.sub(" ", words)) else found


async def screen_off_loop(screen: Callable[[str], DiagnosisRiskScreen], message: str) -> DiagnosisRiskScreen:
    """Run a screen in a worker thread: a long message can take up to a second of processor time."""
    try:
        return await asyncio.to_thread(screen, message)
    except Exception as e:
        return _failed_screen(e)


def reported_screen(codes: Iterable[str], level: CrisisLevel | str | None,
                    detection_layer: int = 1) -> DiagnosisRiskScreen:
    """The risk that an extractor reports. Fails closed: crisis codes without a level count as HIGH."""
    codes = list(codes)
    categories = frozenset(_FLAG_TO_CATEGORY.get(c, c) for c in codes) & CATEGORIES
    if level is None:
        level = CrisisLevel.HIGH if categories or UNCLASSIFIED_CRISIS in codes else CrisisLevel.NONE
    return DiagnosisRiskScreen(CrisisLevel(level), categories, detection_layer, LEXICON_VERSION)
