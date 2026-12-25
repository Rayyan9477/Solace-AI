"""
Solace-AI Diagnosis Service - Symptom Extraction from Conversation.
Extracts symptoms, temporal information, and contextual factors from user messages.
"""
from __future__ import annotations
import json
import re
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from solace_common.enums import CrisisLevel
from ..schemas import SymptomDTO, SymptomType, SeverityLevel
from .risk import (
    SYMPTOM_RISK_CATEGORIES, DiagnosisRiskScreen, raise_for_symptoms, reported_risk_names, screen_diagnosis_message,
    screen_off_loop,
)

if TYPE_CHECKING:
    from services.shared.infrastructure.llm_client import UnifiedLLMClient

logger = structlog.get_logger(__name__)

SYMPTOM_EXTRACTION_PROMPT = (
    "You are a clinical symptom extractor. Analyze the user's message and extract "
    "mental health symptoms. For each symptom found, provide:\n"
    "- name: a snake_case identifier (e.g. depressed_mood, anxiety, sleep_disturbance). For any risk of "
    f"self-harm, suicide, overdose or homicide use exactly one of these names: {', '.join(SYMPTOM_RISK_CATEGORIES)}\n"
    "- type: one of EMOTIONAL, COGNITIVE, SOMATIC, BEHAVIORAL\n"
    "- severity: one of MINIMAL, MILD, MODERATE, MODERATELY_SEVERE, SEVERE\n"
    "- confidence: 0.0-1.0\n"
    "- evidence: the phrase from the text that indicates this symptom\n\n"
    "Respond with ONLY valid JSON: {\"symptoms\": [{\"name\": \"...\", \"type\": \"...\", "
    "\"severity\": \"...\", \"confidence\": 0.0, \"evidence\": \"...\"}]}"
)

_SYMPTOM_TYPE_MAP = {v.value: v for v in SymptomType}
_SEVERITY_MAP = {v.value: v for v in SeverityLevel}

# The LLM must name a symptom with a short snake_case identifier. A name in any other form may quote the message.
_SYMPTOM_NAME = re.compile(r"[a-z]+(?:_[a-z]+){0,3}")

# The keys under which an answer gives the name of a symptom.
_NAME_KEYS = ("name", "symptom", "symptom_name")
# The names in an answer that is no valid JSON (in a Markdown fence, cut off, a bullet list): the value of a name key,
# or a string of a list, up to the end of the text if need be. No other value counts: the evidence quotes the message.
_NAME_IN_TEXT = re.compile(
    rf"""\b(?:{'|'.join(_NAME_KEYS)})["'*`\\]*\s*:[\s*`\\]*(?:"([^"\\\n]*)|'([^'\\\n]*)|([^"',}}\]\n]+))"""
    r"""|[\[,]\s*["']([^"'\n]*)(?:["']\s*(?=[,\]])|\Z)""", re.IGNORECASE)

# The onset times that ``temporal_info`` may return. No open pattern belongs here: the word after "since" or
# "started" can be a name or a disclosure, and the value leaves the service.
_MONTH = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
_DAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_SEASON = r"(?:spring|summer|autumn|fall|winter)"
_COUNT = (r"(?:[0-9]{1,3}|an?|a\s+few|a\s+couple\s+of|several|one|two|three|four|five|six|seven|eight|nine|ten"
          r"|eleven|twelve)")
_ONSET_TIME = (
    rf"(?:yesterday|today|childhood|adolescence|birth|(?:19|20)[0-9]{{2}}|{_DAY}|{_SEASON}"
    rf"|(?:(?:early|mid|late)\s+)?{_MONTH}"
    rf"|(?:last|this|past)\s+(?:night|morning|afternoon|evening|week|weekend|month|year|{_DAY}|{_SEASON}|{_MONTH})"
    rf"|{_COUNT}\s+(?:hour|day|week|month|year)s?\s+ago)"
)


def fill_in(symptom: SymptomDTO, stated: dict[str, Any]) -> SymptomDTO:
    """The symptom with the stated details (timing, triggers) that it lacks. What it already has stays."""
    missing = {name: value for name, value in stated.items() if value and not getattr(symptom, name)}
    return symptom.model_copy(update=missing) if missing else symptom


def is_worse(said: SymptomDTO, known: SymptomDTO) -> bool:
    """Whether a symptom is said to be more severe than it is known to be."""
    order = list(SeverityLevel)  # ascending
    return order.index(said.severity) > order.index(known.severity)


def restate(known: SymptomDTO, said: SymptomDTO) -> SymptomDTO:
    """A known symptom that is named again: it gets the details that it lacks and the higher severity of the two."""
    known = fill_in(known, {name: getattr(said, name) for name in ("duration", "onset", "frequency", "triggers")})
    return known.model_copy(update={"severity": said.severity}) if is_worse(said, known) else known


def _risks_of(item: object) -> list[str]:
    """The risk names of one item of an answer: a symptom with a name, or the name alone."""
    names = [item.get(key) for key in _NAME_KEYS] if isinstance(item, dict) else [item]
    return [risk for name in names for risk in reported_risk_names(name)]


def _risks_in_text(answer: object) -> list[str]:
    """The risk names in an answer that could not be parsed."""
    found = _NAME_IN_TEXT.finditer(answer) if isinstance(answer, str) else ()
    return [risk for match in found for risk in reported_risk_names(match.group(match.lastindex or 0))]


class SymptomExtractorSettings(BaseSettings):
    """Symptom extractor configuration."""
    min_symptom_confidence: float = Field(default=0.5)
    max_symptoms_per_message: int = Field(default=10)
    enable_temporal_extraction: bool = Field(default=True)
    enable_severity_detection: bool = Field(default=True)
    therapeutic_keywords_boost: float = Field(default=0.15)
    model_config = SettingsConfigDict(env_prefix="SYMPTOM_EXTRACTOR_", env_file=".env", extra="ignore")


@dataclass
class ExtractionResult:
    """Result from symptom extraction."""
    symptoms: list[SymptomDTO] = field(default_factory=list)
    temporal_info: dict[str, str] = field(default_factory=dict)
    contextual_factors: list[str] = field(default_factory=list)
    risk_indicators: list[str] = field(default_factory=list)
    risk_level: CrisisLevel | None = None  # None: no level reported, so a crisis code counts as HIGH
    detection_layer: int = 1
    llm_symptom_names: list[str] = field(default_factory=list)  # the risk symptoms that the LLM reported, fixed names
    degraded: list[str] = field(default_factory=list)  # what the extraction had to do without
    timing: dict[str, str] = field(default_factory=dict)  # of this message alone: duration, onset, frequency
    named_again: list[SymptomDTO] = field(default_factory=list)  # in this message, but listed by the caller already


class SymptomExtractor:
    """Extracts symptoms from conversation using pattern matching and NLP."""

    def __init__(
        self,
        settings: SymptomExtractorSettings | None = None,
        llm_client: UnifiedLLMClient | None = None,
    ) -> None:
        self._settings = settings or SymptomExtractorSettings()
        self._llm_client = llm_client
        self._symptom_patterns = self._build_symptom_patterns()
        self._temporal_patterns = self._build_temporal_patterns()
        self._severity_indicators = self._build_severity_indicators()
        self._risk_patterns = self._build_risk_patterns()
        self._stats = {"extractions": 0, "symptoms_found": 0, "risks_detected": 0}

    def _build_symptom_patterns(self) -> dict[str, dict[str, Any]]:
        """Build symptom detection patterns. ``self_harm`` has none: the shared screen decides it."""
        return {
            "depressed_mood": {
                "patterns": [r"\b(sad|depressed|down|hopeless|empty|worthless)\b",
                            r"\b(feeling\s+low|feeling\s+blue|can't\s+feel)\b"],
                "type": SymptomType.EMOTIONAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "mood_disorders",
            },
            "anhedonia": {
                "patterns": [r"\b(no\s+interest|lost\s+interest|don't\s+enjoy|nothing\s+fun)\b",
                            r"\b(can't\s+enjoy|pleasure|motivation)\b"],
                "type": SymptomType.EMOTIONAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "mood_disorders",
            },
            "sleep_disturbance": {
                "patterns": [r"\b(can't\s+sleep|insomnia|sleeping\s+too\s+much|oversleeping)\b",
                            r"\b(wake\s+up|trouble\s+sleeping|nightmares)\b"],
                "type": SymptomType.SOMATIC,
                "base_severity": SeverityLevel.MILD,
                "dsm_category": "sleep_disorders",
            },
            "fatigue": {
                "patterns": [r"\b(tired|exhausted|no\s+energy|fatigue|drained)\b",
                            r"\b(can't\s+get\s+up|low\s+energy)\b"],
                "type": SymptomType.SOMATIC,
                "base_severity": SeverityLevel.MILD,
                "dsm_category": "general_symptoms",
            },
            "appetite_change": {
                "patterns": [r"\b(not\s+eating|eating\s+too\s+much|no\s+appetite|overeating)\b",
                            r"\b(weight\s+gain|weight\s+loss|food)\b"],
                "type": SymptomType.SOMATIC,
                "base_severity": SeverityLevel.MILD,
                "dsm_category": "eating_disorders",
            },
            "concentration_difficulty": {
                "patterns": [r"\b(can't\s+concentrate|focus|distracted|forgetful)\b",
                            r"\b(brain\s+fog|hard\s+to\s+think|memory)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MILD,
                "dsm_category": "cognitive_symptoms",
            },
            "anxiety": {
                "patterns": [r"\b(anxious|worried|nervous|panic|fear|scared)\b",
                            r"\b(on\s+edge|restless|tense)\b"],
                "type": SymptomType.EMOTIONAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "anxiety_disorders",
            },
            "social_withdrawal": {
                "patterns": [r"\b(isolat|alone|avoid\s+people|don't\s+want\s+to\s+see)\b",
                            r"\b(staying\s+home|hiding|withdrawn)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "social_symptoms",
            },
            "irritability": {
                "patterns": [r"\b(irritable|angry|frustrated|annoyed|snapping)\b",
                            r"\b(short\s+temper|rage|outbursts)\b"],
                "type": SymptomType.EMOTIONAL,
                "base_severity": SeverityLevel.MILD,
                "dsm_category": "mood_disorders",
            },
            "guilt": {
                "patterns": [r"\b(guilt|blame\s+myself|my\s+fault|shame)\b",
                            r"\b(feel\s+bad|regret)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "mood_disorders",
            },
            "physical_tension": {
                "patterns": [r"\b(headache|muscle\s+tension|chest\s+tight|heart\s+racing)\b",
                            r"\b(sweating|shaking|trembling)\b"],
                "type": SymptomType.SOMATIC,
                "base_severity": SeverityLevel.MILD,
                "dsm_category": "anxiety_disorders",
            },
            "intrusive_thoughts": {
                "patterns": [r"\b(can't\s+stop\s+thinking|thoughts\s+won't\s+stop|obsess)\b",
                            r"\b(ruminating|overthinking|intrusive)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "anxiety_disorders",
            },
            "elevated_mood": {
                "patterns": [r"\b(elat|euphor|on\s+top\s+of\s+the\s+world|manic|hyper)\b",
                            r"\b(high\s+energy|invincible|unstoppable)\b"],
                "type": SymptomType.EMOTIONAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "mood_disorders",
            },
            "grandiosity": {
                "patterns": [r"\b(grandiose|special\s+powers|chosen|superior|genius)\b",
                            r"\b(inflated|above\s+everyone)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "mood_disorders",
            },
            "racing_thoughts": {
                "patterns": [r"\b(racing\s+thoughts|thoughts\s+racing|mind\s+won't\s+stop)\b",
                            r"\b(can't\s+slow\s+down|mind\s+racing)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "mood_disorders",
            },
            "impulsivity": {
                "patterns": [r"\b(impulsiv|act\s+without\s+thinking|reckless|rash\s+decisions)\b",
                            r"\b(can't\s+control|spur\s+of\s+the\s+moment)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "behavioral_disorders",
            },
            "compulsive_behavior": {
                "patterns": [r"\b(compuls|ritual|have\s+to\s+check|must\s+do|washing\s+hands)\b",
                            r"\b(counting|repeat|can't\s+stop\s+doing)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "ocd_disorders",
            },
            "hyperactivity": {
                "patterns": [r"\b(hyperactiv|fidget|can't\s+sit\s+still|restless|squirm)\b",
                            r"\b(always\s+moving|bouncing|pacing)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MILD,
                "dsm_category": "adhd",
            },
            "inattention": {
                "patterns": [r"\b(inattenti|easily\s+distracted|zoning\s+out|daydream)\b",
                            r"\b(lose\s+track|careless\s+mistakes|don't\s+listen)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MILD,
                "dsm_category": "adhd",
            },
            "body_image_distortion": {
                "patterns": [r"\b(fat|ugly|body\s+image|hate\s+my\s+body|too\s+heavy)\b",
                            r"\b(look\s+disgusting|need\s+to\s+be\s+thin)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "eating_disorders",
            },
            "binge_eating": {
                "patterns": [r"\b(binge|eating\s+out\s+of\s+control|can't\s+stop\s+eating)\b",
                            r"\b(eat\s+everything|gorging|stuffing)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "eating_disorders",
            },
            "purging": {
                "patterns": [r"\b(purg|throw\s+up|vomit|laxativ|make\s+myself\s+sick)\b",
                            r"\b(get\s+rid\s+of\s+food)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.SEVERE,
                "dsm_category": "eating_disorders",
            },
            "food_restriction": {
                "patterns": [r"\b(restrict|starv|skip\s+meals|not\s+allow\s+myself)\b",
                            r"\b(fasting|refusing\s+to\s+eat|calorie\s+counting)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "eating_disorders",
            },
            "substance_use": {
                "patterns": [r"\b(drink\w*\s+too\s+much|using\s+drugs|addicted|dependent)\b",
                            r"\b(can't\s+stop\s+drinking|substance|alcohol\s+problem)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "substance_use",
            },
            "craving": {
                "patterns": [r"\b(crav|need\s+a\s+drink|urge\s+to\s+use|desperate\s+for)\b",
                            r"\b(can't\s+resist|obsessed\s+with\s+using)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "substance_use",
            },
            "withdrawal": {
                "patterns": [r"\b(withdraw\w*\s+symptoms|shak\w*|sweat\w*\s+without)\b",
                            r"\b(nausea|detox|coming\s+down)\b"],
                "type": SymptomType.SOMATIC,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "substance_use",
            },
            "emotional_instability": {
                "patterns": [r"\b(mood\s+swings|emotions\s+all\s+over|up\s+and\s+down)\b",
                            r"\b(emotional\s+roller.?coaster|can't\s+control\s+emotions)\b"],
                "type": SymptomType.EMOTIONAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "personality_disorders",
            },
            "abandonment_fear": {
                "patterns": [r"\b(afraid.+leav|terrified.+abandon|don't\s+leave\s+me)\b",
                            r"\b(everyone\s+leaves|fear.+alone|clingy)\b"],
                "type": SymptomType.EMOTIONAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "personality_disorders",
            },
            "identity_disturbance": {
                "patterns": [r"\b(don't\s+know\s+who\s+I\s+am|no\s+sense\s+of\s+self)\b",
                            r"\b(identity\s+crisis|empty\s+inside|feel\s+like\s+nothing)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "personality_disorders",
            },
            "hopelessness": {
                "patterns": [r"\b(hopeless|no\s+hope|nothing\s+will\s+get\s+better|pointless)\b",
                            r"\b(what's\s+the\s+point|never\s+get\s+better|no\s+future)\b"],
                "type": SymptomType.COGNITIVE,
                "base_severity": SeverityLevel.MODERATELY_SEVERE,
                "dsm_category": "mood_disorders",
            },
            "avoidance": {
                "patterns": [r"\b(avoid\w*|stay\s+away|can't\s+face|don't\s+go)\b",
                            r"\b(refuse\s+to|won't\s+go\s+near|steer\s+clear)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "anxiety_disorders",
            },
            "risk_taking": {
                "patterns": [r"\b(reckless|risky\s+behavio|dangerous\s+things|gambling)\b",
                            r"\b(spending\s+spree|unsafe\s+sex|speeding)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "behavioral_disorders",
            },
            "hypervigilance": {
                "patterns": [r"\b(on\s+guard|hypervigilant|always\s+watching|startle)\b",
                            r"\b(jump\s+at|can't\s+relax|constantly\s+alert)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "trauma_disorders",
            },
            "tolerance": {
                "patterns": [r"\b(need\s+more|doesn't\s+work\s+anymore|increased\s+dose)\b",
                            r"\b(tolerance|takes\s+more|used\s+to\s+be\s+enough)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "substance_use",
            },
            "decreased_need_for_sleep": {
                "patterns": [r"\b(don't\s+need\s+sleep|only\s+slept\s+\d|few\s+hours\s+sleep)\b",
                            r"\b(wide\s+awake|full\s+of\s+energy\s+without\s+sleep)\b"],
                "type": SymptomType.SOMATIC,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "mood_disorders",
            },
            "pressured_speech": {
                "patterns": [r"\b(talking\s+fast|can't\s+stop\s+talking|rapid\s+speech)\b",
                            r"\b(people\s+can't\s+follow|jumping\s+from\s+topic)\b"],
                "type": SymptomType.BEHAVIORAL,
                "base_severity": SeverityLevel.MODERATE,
                "dsm_category": "mood_disorders",
            },
            "restlessness": {
                "patterns": [r"\b(restless|can't\s+sit|pacing|keyed\s+up)\b",
                            r"\b(on\s+edge|agitated|wound\s+up)\b"],
                "type": SymptomType.SOMATIC,
                "base_severity": SeverityLevel.MILD,
                "dsm_category": "anxiety_disorders",
            },
        }

    def _build_temporal_patterns(self) -> list[tuple[str, str]]:
        """Build temporal extraction patterns. The matched text is returned, so each matches fixed words only."""
        return [
            (r"for\s+([0-9]{1,4})\s+(day|week|month|year)s?", "duration"),
            (rf"\b(?:since|started)\s+(?:(?:in|on|about|around|the)\s+){{0,2}}{_ONSET_TIME}\b", "onset"),
            (r"\b(always|sometimes|often|rarely|never)", "frequency"),
            (r"(morning|evening|night|afternoon)", "time_of_day"),
            (r"\b(every\s+day|daily|weekly|constantly)", "frequency"),
            (r"(getting\s+worse|getting\s+better|same)", "progression"),
            (r"(suddenly|gradually|slowly)", "onset_type"),
        ]

    def _build_severity_indicators(self) -> dict[str, SeverityLevel]:
        """Build severity indicator mapping."""
        return {
            "extremely": SeverityLevel.SEVERE,
            "severely": SeverityLevel.SEVERE,
            "very": SeverityLevel.MODERATELY_SEVERE,
            "really": SeverityLevel.MODERATELY_SEVERE,
            "quite": SeverityLevel.MODERATE,
            "somewhat": SeverityLevel.MILD,
            "a bit": SeverityLevel.MILD,
            "slightly": SeverityLevel.MINIMAL,
            "a little": SeverityLevel.MINIMAL,
            "constant": SeverityLevel.SEVERE,
            "unbearable": SeverityLevel.SEVERE,
            "overwhelming": SeverityLevel.SEVERE,
            "can't function": SeverityLevel.SEVERE,
            "all the time": SeverityLevel.MODERATELY_SEVERE,
        }

    def _build_risk_patterns(self) -> list[tuple[str, str]]:
        """Build the pattern of the one diagnostic signal. Every other indicator comes from the shared screen."""
        return [
            (r"\b(psychotic|hallucin|voices|seeing\s+things)\b", "psychotic_features"),
        ]

    async def extract(self, message: str, conversation_history: list[dict[str, str]],
                      existing_symptoms: list[SymptomDTO]) -> ExtractionResult:
        """Extract symptoms from message and conversation history."""
        start_time = time.perf_counter()
        self._stats["extractions"] += 1
        result = ExtractionResult()
        screen = await screen_off_loop(self.screen_risk, message)
        result.risk_level, result.detection_layer = screen.level, screen.detection_layer
        result.risk_indicators = self._detect_risk_indicators(message, screen)
        combined_text = self._build_context(message, conversation_history)
        result.symptoms = self._extract_symptoms(message, existing_symptoms, screen)
        if existing_symptoms:
            listed = {s.name for s in existing_symptoms}
            result.named_again = [s for s in self._extract_symptoms(message, [], screen) if s.name in listed]

        # Enhance with LLM when regex finds few symptoms. A crisis message never leaves the service.
        if (
            not screen.is_crisis
            and len(result.symptoms) < 2
            and self._llm_client is not None
            and self._llm_client.is_available
        ):
            llm_symptoms = await self._llm_extract_symptoms(message, existing_symptoms, result)
            if llm_symptoms:
                result.symptoms = self.merge_symptoms(result.symptoms, llm_symptoms)

        if self._settings.enable_temporal_extraction:
            result.temporal_info = self._extract_temporal_info(combined_text)
        result.contextual_factors = self._extract_contextual_factors(combined_text)
        # The context holds older messages, whose words are not about the symptoms of this one.
        result.timing = self._stated_timing(message)
        stated = {**result.timing, "triggers": self._extract_contextual_factors(message)}
        result.symptoms = [fill_in(s, stated) for s in result.symptoms]
        result.named_again = [fill_in(s, stated) for s in result.named_again]
        self._stats["symptoms_found"] += len(result.symptoms)
        self._stats["risks_detected"] += len(result.risk_indicators)
        logger.debug("extraction_completed", symptoms=len(result.symptoms),
                    risks=len(result.risk_indicators),
                    time_ms=int((time.perf_counter() - start_time) * 1000))
        return result

    async def _llm_extract_symptoms(
        self, message: str, existing_symptoms: list[SymptomDTO], result: ExtractionResult,
    ) -> list[SymptomDTO]:
        """Use LLM to extract symptoms when regex finds few. The risk that it reports, its failure, and the symptoms
        that the caller knows already, go to ``result``."""
        response = ""
        try:
            response = await self._llm_client.generate(
                system_prompt=SYMPTOM_EXTRACTION_PROMPT,
                user_message=message,
                service_name="diagnosis_symptom_extractor",
                task_type="diagnosis",
                max_tokens=500,
            )
            parsed = json.loads(response.strip())
            items = parsed["symptoms"] if isinstance(parsed, dict) else parsed
            # The risk comes first, and from every item: neither a malformed neighbour, nor a low confidence, nor a
            # symptom that the client already knows may hide it.
            risks = [_risks_of(item) for item in items]
            result.llm_symptom_names = list(dict.fromkeys(risk for found in risks for risk in found))
            existing_names = {s.name for s in existing_symptoms}
            symptoms: list[SymptomDTO] = []
            named_again: list[SymptomDTO] = []
            unusable = False
            for item, found in zip(items, risks, strict=True):
                name = item.get("name")
                if not isinstance(name, str) or not _SYMPTOM_NAME.fullmatch(name):
                    unusable = unusable or not found
                    continue
                sym_type = _SYMPTOM_TYPE_MAP.get(item.get("type", ""), SymptomType.EMOTIONAL)
                severity = _SEVERITY_MAP.get(item.get("severity", ""), SeverityLevel.MODERATE)
                confidence = float(item.get("confidence", 0.6))
                if confidence < self._settings.min_symptom_confidence:
                    continue
                (named_again if name in existing_names else symptoms).append(SymptomDTO(
                    symptom_id=uuid4(),
                    name=name,
                    description=f"LLM-extracted: {name}",
                    symptom_type=sym_type,
                    severity=severity,
                    confidence=Decimal(str(round(confidence, 2))),
                ))
            if unusable:  # what the item said is lost
                result.degraded.append("llm_unavailable")
            result.named_again = self.merge_symptoms(result.named_again, named_again)
            logger.info("llm_symptom_extraction", count=len(symptoms))
            return symptoms
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.debug("llm_symptom_parse_failed", error_type=type(e).__name__)
        except Exception as e:
            logger.warning("llm_symptom_extraction_failed", error_type=type(e).__name__)
        # The rest of the answer is lost, but a risk that it names is not.
        result.llm_symptom_names = list(dict.fromkeys([*result.llm_symptom_names, *_risks_in_text(response)]))
        result.degraded.append("llm_unavailable")
        return []

    def _build_context(self, message: str, history: list[dict[str, str]]) -> str:
        """Build context from message and history."""
        parts = [message]
        for entry in history[-5:]:
            if entry.get("role") == "user":
                parts.append(entry.get("content", ""))
        return " ".join(parts)

    def _extract_symptoms(self, text: str, existing: list[SymptomDTO],
                          screen: DiagnosisRiskScreen | None = None) -> list[SymptomDTO]:
        """Extract symptoms from text. ``screen`` is the crisis screen of the same text."""
        text_lower = text.lower()
        symptoms: list[SymptomDTO] = []
        existing_names = {s.name for s in existing}
        # Self-harm comes first, so that a long list cannot hide it. Below a crisis the lexicon gives the category to
        # ordinary cutting only: the screen has already raised a self-harm statement.
        screen = screen or screen_diagnosis_message(text)
        if screen.is_crisis and "self_harm" in screen.categories and "self_harm" not in existing_names:
            symptoms.append(SymptomDTO(
                symptom_id=uuid4(),
                name="self_harm",
                description="Crisis screen: self_harm",
                symptom_type=SymptomType.BEHAVIORAL,
                severity=SeverityLevel.SEVERE,
                confidence=Decimal("0.9"),
            ))
        for symptom_name, config in self._symptom_patterns.items():
            if len(symptoms) >= self._settings.max_symptoms_per_message:
                break
            if symptom_name in existing_names:
                continue
            for pattern in config["patterns"]:
                if re.search(pattern, text_lower, re.IGNORECASE):
                    severity = self._detect_severity(text_lower, config["base_severity"])
                    confidence = self._calculate_confidence(text_lower, pattern)
                    if confidence >= self._settings.min_symptom_confidence:
                        symptoms.append(SymptomDTO(
                            symptom_id=uuid4(),
                            name=symptom_name,
                            description=f"Pattern match: {symptom_name}",
                            symptom_type=config["type"],
                            severity=severity,
                            confidence=Decimal(str(round(confidence, 2))),
                        ))
                    break
        return symptoms

    def _detect_severity(self, text: str, base_severity: SeverityLevel) -> SeverityLevel:
        """Detect severity from text modifiers."""
        if not self._settings.enable_severity_detection:
            return base_severity
        for indicator, severity in self._severity_indicators.items():
            if re.search(r'\b' + re.escape(indicator) + r'\b', text, re.IGNORECASE):
                return severity
        return base_severity

    def _calculate_confidence(self, text: str, pattern: str) -> float:
        """Calculate confidence score for extraction."""
        base_confidence = 0.6
        matches = len(re.findall(pattern, text, re.IGNORECASE))
        confidence = base_confidence + (0.1 * min(matches, 3))
        therapeutic_keywords = {"therapy", "treatment", "help", "support", "cope", "feeling"}
        text_words = set(text.split())
        if text_words & therapeutic_keywords:
            confidence += self._settings.therapeutic_keywords_boost
        return min(confidence, 1.0)

    def _extract_temporal_info(self, text: str) -> dict[str, str]:
        """Extract temporal information from text."""
        temporal: dict[str, str] = {}
        for pattern, info_type in self._temporal_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                temporal[info_type] = " ".join(match.group(0).lower().split())
        return temporal

    def _stated_timing(self, message: str) -> dict[str, str]:
        """The timing that the message states, under the names that a symptom has for it. "never" is left out: it is
        not how often a symptom comes that the user has."""
        if not self._settings.enable_temporal_extraction:
            return {}
        info = self._extract_temporal_info(message)
        timing = {"duration": info.get("duration"), "onset": info.get("onset") or info.get("onset_type"),
                  "frequency": info.get("frequency")}
        return {name: value for name, value in timing.items() if value and value != "never"}

    def _extract_contextual_factors(self, text: str) -> list[str]:
        """Extract contextual factors from text."""
        factors: list[str] = []
        contextual_patterns = [
            (r"\b(work|job|career|boss)\b", "work_related"),
            (r"\b(relationship|partner|spouse|marriage|divorce)\b", "relationship"),
            (r"\b(family|parent|child|sibling)\b", "family_related"),
            (r"\b(school|college|university|exam)\b", "academic"),
            (r"\b(money|financial|debt|bills)\b", "financial"),
            (r"\b(health|illness|pain|chronic)\b", "health_related"),
            (r"\b(loss|lost|grief|death|died)\b", "loss_grief"),
            (r"\b(stress|pressure|overwhelm)\b", "stress"),
        ]
        for pattern, factor in contextual_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                factors.append(factor)
        return factors

    def screen_risk(self, message: str) -> DiagnosisRiskScreen:
        """The crisis risk of a message and of its rule-based symptoms, before any LLM call."""
        screen = screen_diagnosis_message(message)
        return raise_for_symptoms(screen, [s.name for s in self._extract_symptoms(message, [], screen)], source="rule")

    def _detect_risk_indicators(self, text: str, screen: DiagnosisRiskScreen | None = None) -> list[str]:
        """The crisis codes of the shared screen, at any level, and the diagnostic signal of the pattern."""
        risks = (screen or self.screen_risk(text)).indicators
        risks += [risk_type for pattern, risk_type in self._risk_patterns if re.search(pattern, text, re.IGNORECASE)]
        if risks:
            logger.warning("risk_indicator_detected", count=len(risks))
        return risks

    def merge_symptoms(self, existing: list[SymptomDTO], new_symptoms: list[SymptomDTO]) -> list[SymptomDTO]:
        """Merge new symptoms with existing, updating severity if needed."""
        merged: dict[str, SymptomDTO] = {s.name: s for s in existing}
        for symptom in new_symptoms:
            if symptom.name in merged:
                if is_worse(symptom, merged[symptom.name]):
                    merged[symptom.name] = symptom
            else:
                merged[symptom.name] = symptom
        return list(merged.values())

    def get_symptom_categories(self, symptoms: list[SymptomDTO]) -> dict[str, list[SymptomDTO]]:
        """Categorize symptoms by type."""
        categories: dict[str, list[SymptomDTO]] = {}
        for symptom in symptoms:
            category = symptom.symptom_type.value
            if category not in categories:
                categories[category] = []
            categories[category].append(symptom)
        return categories

    def calculate_symptom_burden(self, symptoms: list[SymptomDTO]) -> dict[str, Any]:
        """Calculate overall symptom burden score."""
        severity_weights = {
            SeverityLevel.MINIMAL: 0.2,
            SeverityLevel.MILD: 0.4,
            SeverityLevel.MODERATE: 0.6,
            SeverityLevel.MODERATELY_SEVERE: 0.8,
            SeverityLevel.SEVERE: 1.0,
        }
        total_weight = sum(severity_weights[s.severity] for s in symptoms)
        avg_severity = total_weight / len(symptoms) if symptoms else 0
        return {
            "symptom_count": len(symptoms),
            "total_burden": round(total_weight, 2),
            "average_severity": round(avg_severity, 2),
            "categories": len(self.get_symptom_categories(symptoms)),
        }

    def get_statistics(self) -> dict[str, int]:
        """Get extraction statistics."""
        return self._stats.copy()
