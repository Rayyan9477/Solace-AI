"""
Solace-AI Personality Service - OCEAN Trait Ensemble Detection.
Detects Big Five personality traits using text analysis, LIWC features, and LLM zero-shot.
"""
from __future__ import annotations
import re
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from ..schemas import (
    PersonalityTrait, AssessmentSource, OceanScoresDTO, TraitScoreDTO,
)
from ..ml.liwc_features import LIWCDictionary, LIWCProcessor
from ..ml.llm_detector import TEXT_NOTE, TEXT_RULE, count_lost_answer
from ..ml.roberta_model import RoBERTaPersonalityDetector

logger = structlog.get_logger(__name__)


class TraitDetectorSettings(BaseSettings):
    """Trait detector configuration."""
    min_text_length: int = Field(default=50)
    max_text_length: int = Field(default=10000)
    # B-4: 0 by default — roberta_model is a seeded-random stub (no fine-tuned
    # checkpoint wired). At its old weight 0.5 it diluted real signal toward neutral.
    # The ensemble renormalizes by total weight, so LLM+LIWC carry it. Raise this
    # only once load_weights() is wired to a real checkpoint.
    ensemble_weights_roberta: float = Field(default=0.0, ge=0.0, le=1.0)
    ensemble_weights_llm: float = Field(default=0.6, ge=0.0, le=1.0)
    ensemble_weights_liwc: float = Field(default=0.4, ge=0.0, le=1.0)
    # Legacy text weight kept for backward compatibility but no longer used
    # in the default ensemble. The LIWC processor replaces the old text detector.
    ensemble_weights_text: float = Field(default=0.2, ge=0.0, le=1.0)
    confidence_base: float = Field(default=0.5)
    confidence_sample_factor: float = Field(default=0.1)
    llm_temperature: float = Field(default=0.3)
    enable_llm_detection: bool = Field(default=True)
    cache_ttl_seconds: int = Field(default=300)
    model_config = SettingsConfigDict(env_prefix="PERSONALITY_TRAIT_", env_file=".env", extra="ignore")


@dataclass
class LIWCFeatures:
    """LIWC-style linguistic feature extraction results."""
    word_count: int = 0
    i_words_ratio: float = 0.0
    we_words_ratio: float = 0.0
    social_words_ratio: float = 0.0
    positive_emotion_ratio: float = 0.0
    negative_emotion_ratio: float = 0.0
    cognitive_process_ratio: float = 0.0
    achievement_words_ratio: float = 0.0
    tentative_words_ratio: float = 0.0
    insight_words_ratio: float = 0.0
    question_marks_ratio: float = 0.0
    exclamation_ratio: float = 0.0


@dataclass
class TraitDetectionResult:
    """Result of a single trait detection method."""
    detection_id: UUID = field(default_factory=uuid4)
    source: AssessmentSource = AssessmentSource.TEXT_ANALYSIS
    scores: dict[PersonalityTrait, float] = field(default_factory=dict)
    confidence: float = 0.5
    evidence: list[str] = field(default_factory=list)
    has_evidence: bool = True  # False for a placeholder: nothing was read from the text
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class DetectionOutcome:
    """Ensemble scores and the detectors that contributed to them (LIWC, LLM, RoBERTa order)."""
    scores: OceanScoresDTO
    contributing_sources: tuple[AssessmentSource, ...]


class LIWCFeatureExtractor:
    """Extracts LIWC-style linguistic features from text."""
    _I_WORDS = {"i", "me", "my", "mine", "myself"}
    _WE_WORDS = {"we", "us", "our", "ours", "ourselves"}
    _SOCIAL_WORDS = {"friend", "family", "talk", "share", "together", "meet", "call", "group", "team", "people"}
    _POSITIVE_WORDS = {"happy", "love", "good", "great", "wonderful", "joy", "exciting", "beautiful", "hope", "kind"}
    _NEGATIVE_WORDS = {"sad", "angry", "hate", "bad", "terrible", "awful", "hurt", "pain", "fear", "worry", "anxious"}
    _COGNITIVE_WORDS = {"think", "know", "believe", "understand", "consider", "realize", "reason", "decide", "analyze"}
    _ACHIEVEMENT_WORDS = {"work", "achieve", "success", "goal", "complete", "accomplish", "win", "effort", "try", "improve"}
    _TENTATIVE_WORDS = {"maybe", "perhaps", "might", "possibly", "could", "guess", "seem", "appear", "probably", "unsure"}
    _INSIGHT_WORDS = {"realize", "understand", "discover", "learn", "insight", "aware", "recognize", "comprehend", "notice"}

    def extract(self, text: str) -> LIWCFeatures:
        """Extract LIWC features from text."""
        words = re.findall(r'\b[a-z]+\b', text.lower())
        word_count = len(words) if words else 1
        features = LIWCFeatures(
            word_count=len(words),
            i_words_ratio=self._count_matches(words, self._I_WORDS) / word_count,
            we_words_ratio=self._count_matches(words, self._WE_WORDS) / word_count,
            social_words_ratio=self._count_matches(words, self._SOCIAL_WORDS) / word_count,
            positive_emotion_ratio=self._count_matches(words, self._POSITIVE_WORDS) / word_count,
            negative_emotion_ratio=self._count_matches(words, self._NEGATIVE_WORDS) / word_count,
            cognitive_process_ratio=self._count_matches(words, self._COGNITIVE_WORDS) / word_count,
            achievement_words_ratio=self._count_matches(words, self._ACHIEVEMENT_WORDS) / word_count,
            tentative_words_ratio=self._count_matches(words, self._TENTATIVE_WORDS) / word_count,
            insight_words_ratio=self._count_matches(words, self._INSIGHT_WORDS) / word_count,
            question_marks_ratio=text.count("?") / word_count,
            exclamation_ratio=text.count("!") / word_count,
        )
        return features

    def _count_matches(self, words: list[str], word_set: set[str]) -> int:
        """Count how many words match the target set."""
        return sum(1 for w in words if w in word_set)


class TextBasedDetector:
    """Detects OCEAN traits using the full LIWC processor for feature extraction."""
    _WORDS = re.compile(r"[^\W\d_]+")
    # Everyday words of the languages next to English that users are likeliest to write. Some are words of the English
    # lists too ("me", "no", "was"): those speak for neither side. "im", "met" and "plus" are left out: English uses them.
    _OTHER_LANGUAGE_WORDS = frozenset((
        # Spanish, Portuguese
        "de la el los las que y en un una es se mi por para pero como muy lo le su me no he a son al del con mas ya ni te "
        "hoy ayer siempre nunca nada nadie todo toda todos cuando porque donde estoy esta este eso tengo tiene hay fui soy "
        "quiero puedo siento mucho mucha poco casi bien mal ella sus dormir trabajo vida ganas miedo "
        "não um uma os do da meu minha eu mais muito com em nem tudo isso estou tenho hoje sempre quando quero sinto ele "
        "ela seu sua sem foi noite trabalho amigos "
        # French, Italian
        "je et les des du est ce il mon ne pas une au qui sur dans on avec tout tous toute chaque toujours jamais rien "
        "personne mais ma mes ses nous vous elle suis qu moi peux veux fait sans trop encore soir jour travail aucun aucune "
        "di che ho è mio mia sono della più i in non gli per si alla nel tutto tutti niente nessuno mai ogni molto anche "
        "oggi ieri sto questo questa ti ci bene lavoro giorno notte piango "
        # German, Dutch
        "ich und der die das ist nicht ein eine mein zu auch aber mich habe wir am an so was will er "
        "mir du sie den dem auf mit von für bei bin sind kann nur noch schon sehr mehr immer nie nichts alles keine kein "
        "keiner niemand weg weh weil wenn wie wo heute gestern oft viel ganz jetzt zum zur aus nach arbeit "
        "ik het een en niet mijn te is we van dat ze zij hij je maar ook nog als voor naar om op uit bij wat geen niets "
        "altijd nooit heel veel meer moe heb heeft zijn mij nu zo wel weer slecht nergens "
        # Tagalog
        "ang ng ako ko sa na at ay mga hindi wala walang naman lang ba po siya niya ka mo ito yung kasi gusto ayaw ayoko "
        "laging akong kong aking pa din rin si nang dahil kaya pagod"
    ).split())
    # Words of the English lists that those languages borrow or spell the same way ("male" is Italian for "badly").
    _BORROWED_WORDS = frozenset((
        "stress boss team job control doctor hospital business project office professional pressure panic hobby "
        "fun game movie music entertainment relax budget bonus cash club partner power master sex sexual lady "
        "talk live snack lunch dinner food plan top set nice free sure clear ok okay lol omg ah hm hmm uh "
        "male content patient grave rage cause effort danger hostile mine tense influence complete determine assume suppose "
        "mate pal kind hand arm face man men her all also still hell of had been want win god effect come late arrive "
        "visible cure diagnose symptom moment minute area place as serve include continue change offer lose fall ring open "
        "real major important simple possible large long best certain later last once six million second similar future past "
        "passion attraction romance sensual idiot song u may far down close week correct bond contrast observe notice stare "
        "stand let use create bad gain help warm hard half "
        "terrible miserable vulnerable pain excellent sensation muscle parent mutual echo for"
    ).split())
    # "I am", "he was", "we don't", "I'm": English, although each word alone is in the first list or not in the LIWC lists.
    _ENGLISH_PAIRS = re.compile(r"\b(?:i|he|we)(?: (?:am|is|was|will|do|\w+n['\u2019]?t)|['\u2019](?:m|s|d|ve|ll|re))\b")

    def __init__(self) -> None:
        self._liwc = LIWCProcessor()
        self._known_words = frozenset().union(*LIWCDictionary().get_categories().values())
        self._english_words = self._known_words - self._OTHER_LANGUAGE_WORDS - self._BORROWED_WORDS

    def _can_read(self, text: str) -> bool:
        """The LIWC lists know a word of the text, and it is English as far as short word lists can tell.

        How many words they know does not matter: terse English can have one in twenty. The text needs an English word
        that the other languages do not share or borrow. It is still in another language when that one has at least as
        many words of its own here, and they are a fifth of the text or more; fewer are names ("Las Vegas").
        """
        text = text.lower()
        words = self._WORDS.findall(text)
        english = sum(word in self._english_words for word in words) + len(self._ENGLISH_PAIRS.findall(text))
        foreign = sum(word not in self._known_words and (word in self._OTHER_LANGUAGE_WORDS or not word.isascii())
                      for word in words)
        return english > foreign or (english > 0 and 5 * foreign < len(words))

    async def detect(self, text: str) -> TraitDetectionResult:
        """Detect traits using full LIWC-based personality analysis."""
        try:
            ocean_scores = await self._liwc.process(text)
            scores = {
                PersonalityTrait.OPENNESS: ocean_scores.openness,
                PersonalityTrait.CONSCIENTIOUSNESS: ocean_scores.conscientiousness,
                PersonalityTrait.EXTRAVERSION: ocean_scores.extraversion,
                PersonalityTrait.AGREEABLENESS: ocean_scores.agreeableness,
                PersonalityTrait.NEUROTICISM: ocean_scores.neuroticism,
            }
            evidence = [
                marker
                for ts in ocean_scores.trait_scores
                for marker in ts.evidence_markers
            ]
            return TraitDetectionResult(
                source=AssessmentSource.LIWC_FEATURES,
                scores=scores,
                confidence=ocean_scores.overall_confidence,
                evidence=evidence,
                has_evidence=bool(ocean_scores.trait_scores) and self._can_read(text),  # no scores: too few words
            )
        except Exception as e:
            logger.warning("liwc_detection_failed", error_type=type(e).__name__)
            return TraitDetectionResult(
                source=AssessmentSource.LIWC_FEATURES,
                scores={trait: 0.5 for trait in PersonalityTrait},
                confidence=0.3,
                evidence=[],
                has_evidence=False,
            )


class LLMBasedDetector:
    """Detects OCEAN traits using LLM zero-shot analysis."""
    _DETECTION_PROMPT = f"""Analyze the following text and estimate Big Five (OCEAN) personality traits.
Return a JSON object with scores from 0.0 to 1.0 for each trait:
- openness: intellectual curiosity, creativity, preference for novelty
- conscientiousness: organization, dependability, self-discipline
- extraversion: sociability, assertiveness, positive emotions
- agreeableness: cooperation, trust, empathy toward others
- neuroticism: emotional instability, anxiety, moodiness

Also provide brief evidence for each score.

Respond ONLY with valid JSON in this format:
{{{{"openness": 0.0, "conscientiousness": 0.0, "extraversion": 0.0, "agreeableness": 0.0, "neuroticism": 0.0, "evidence": ["marker1", "marker2"]}}}}

{TEXT_NOTE}

{{text}}"""

    def __init__(self, llm_client: Any) -> None:
        self._llm_client = llm_client

    async def detect(self, text: str) -> TraitDetectionResult | None:
        """Detect traits using LLM zero-shot analysis. None when there is no usable reply."""
        prompt = self._DETECTION_PROMPT.format(text=text[:2000])
        try:
            response = await self._llm_client.generate(
                system_prompt=f"You are a psychology expert analyzing personality traits from text. {TEXT_RULE}",
                user_message=prompt,
                service_name="personality_detection",
                temperature=0.3,
            )
            parsed = self._parse_response(response)
            if parsed is None:
                logger.warning("llm_response_parse_failed")
                count_lost_answer(None)
                return None
            scores, evidence = parsed
            return TraitDetectionResult(source=AssessmentSource.LLM_ZERO_SHOT, scores=scores, confidence=0.65, evidence=evidence)
        except Exception as e:
            logger.warning("llm_detection_failed", error_type=type(e).__name__)
            count_lost_answer(e)
            return None

    def _parse_response(self, response: str) -> tuple[dict[PersonalityTrait, float], list[str]] | None:
        """Parse the LLM JSON reply. None unless it holds all five traits as numbers in [0,1]."""
        json_match = re.search(r'\{[^{}]+\}', response, re.DOTALL)
        if not json_match:
            return None
        try:
            data = json.loads(json_match.group())
        except ValueError:
            return None
        scores: dict[PersonalityTrait, float] = {}
        for trait in PersonalityTrait:
            score = self._safe_float(data.get(trait.value))
            if score is None:
                return None
            scores[trait] = score
        evidence = data.get("evidence", [])
        if not isinstance(evidence, list):
            evidence = []
        return scores, [marker for marker in evidence if isinstance(marker, str)]

    def _safe_float(self, value: Any) -> float | None:
        """The value as a score, or None. Nothing is guessed or clamped into range."""
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        if not math.isfinite(value) or not 0 <= value <= 1:
            return None
        return float(value)


class TraitDetector:
    """Ensemble trait detector combining RoBERTa, LLM, and LIWC detection methods."""

    def __init__(self, settings: TraitDetectorSettings | None = None, llm_client: Any = None) -> None:
        self._settings = settings or TraitDetectorSettings()
        self._text_detector = TextBasedDetector()
        self._llm_client = llm_client
        self._llm_detector = LLMBasedDetector(llm_client) if llm_client else None
        self._roberta: RoBERTaPersonalityDetector | None = None
        try:
            self._roberta = RoBERTaPersonalityDetector()
        except Exception as e:
            logger.warning("roberta_detector_unavailable", error_type=type(e).__name__)
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize the trait detector."""
        if self._roberta is not None:
            try:
                await self._roberta.initialize()
            except Exception as e:
                logger.warning("roberta_initialization_failed", error_type=type(e).__name__)
                self._roberta = None
        self._initialized = True
        logger.info(
            "trait_detector_initialized",
            llm_enabled=self._llm_detector is not None,
            roberta_enabled=self._roberta is not None,
        )

    async def detect(self, text: str, sources: list[AssessmentSource] | None = None) -> OceanScoresDTO:
        """Detect OCEAN traits using ensemble of detection methods."""
        return (await self.assess(text, sources)).scores

    async def assess(self, text: str, sources: list[AssessmentSource] | None = None) -> DetectionOutcome:
        """Run the requested detectors and name the ones that contributed.

        LIWC also runs when no requested detector gave evidence. A result without evidence does not
        count: with none, and for text below the minimum length, the scores are neutral and there is no
        contributor.
        """
        if len(text) < self._settings.min_text_length:
            logger.warning("text_too_short", length=len(text), min_required=self._settings.min_text_length)
            return DetectionOutcome(self._neutral_scores(), ())
        text = text[:self._settings.max_text_length]
        sources = sources or [AssessmentSource.ENSEMBLE]
        results: list[TraitDetectionResult] = []

        # LIWC-based detection (replaced the old inline TextBasedDetector)
        liwc_requested = any(
            source in sources
            for source in (AssessmentSource.ENSEMBLE, AssessmentSource.LIWC_FEATURES, AssessmentSource.TEXT_ANALYSIS)
        )
        if liwc_requested:
            results.append(await self._text_detector.detect(text))

        # LLM zero-shot detection
        # is_available is the shared client's PHI-egress gate; it is never bypassed.
        if (
            self._settings.enable_llm_detection
            and self._llm_detector
            and (AssessmentSource.ENSEMBLE in sources or AssessmentSource.LLM_ZERO_SHOT in sources)
            and getattr(self._llm_client, "is_available", True)
        ):
            # B-1: guard the LLM path (mirrors the RoBERTa block) so an LLM/format
            # failure degrades to the LIWC/RoBERTa ensemble instead of 500-ing /detect.
            try:
                llm_result = await self._llm_detector.detect(text)
                if llm_result is not None:
                    results.append(llm_result)
            except Exception as e:
                logger.warning("llm_detection_failed", error_type=type(e).__name__)

        # RoBERTa detection: an untrained head gives numbers that say nothing about the text.
        if self._roberta is not None and self._settings.ensemble_weights_roberta > 0 and self._roberta.is_trained:
            try:
                roberta_scores = await self._roberta.detect(text)
                roberta_result = TraitDetectionResult(
                    source=AssessmentSource.TEXT_ANALYSIS,
                    scores={
                        PersonalityTrait.OPENNESS: roberta_scores.openness,
                        PersonalityTrait.CONSCIENTIOUSNESS: roberta_scores.conscientiousness,
                        PersonalityTrait.EXTRAVERSION: roberta_scores.extraversion,
                        PersonalityTrait.AGREEABLENESS: roberta_scores.agreeableness,
                        PersonalityTrait.NEUROTICISM: roberta_scores.neuroticism,
                    },
                    confidence=roberta_scores.overall_confidence,
                    evidence=[m for ts in roberta_scores.trait_scores for m in ts.evidence_markers],
                    has_evidence=bool(roberta_scores.trait_scores),  # none for a text that is too short
                )
                results.append(roberta_result)
            except Exception as e:
                logger.warning("roberta_detection_failed", error_type=type(e).__name__)

        if not liwc_requested and not self._contributors(results):
            results.insert(0, await self._text_detector.detect(text))

        return DetectionOutcome(self._ensemble_scores(results), self._contributors(results))

    def _weighted(self, results: list[TraitDetectionResult]) -> list[tuple[TraitDetectionResult, float]]:
        """The results that have evidence and a positive weight, each with its weight times confidence."""
        backed = [r for r in results if r.has_evidence]
        weights = self._source_weights()
        weighted = ((r, weights.get(r.source, 0.0) * r.confidence) for r in backed)
        return [(r, weight) for r, weight in weighted if weight > 0]

    def _contributors(self, results: list[TraitDetectionResult]) -> tuple[AssessmentSource, ...]:
        """The sources that enter the ensemble."""
        return tuple(r.source for r, _ in self._weighted(results))

    def _ensemble_scores(self, results: list[TraitDetectionResult]) -> OceanScoresDTO:
        """Combine multiple detection results into ensemble scores.

        Each result counts with its configured weight (``ensemble_weights_*``)
        times its confidence, divided by the total of the results that count.

        Note: MultimodalFusion (ml/multimodal.py) is available for
        text+voice+behavioral fusion (1408-dim combined vector).
        Currently using direct weighted average for text-only MVP.
        Wire MultimodalFusion.fuse() when voice/behavioral modalities
        are added.
        """
        counted = self._weighted(results)
        if not counted:
            return self._neutral_scores()

        weighted_scores: dict[PersonalityTrait, float] = {trait: 0.0 for trait in PersonalityTrait}
        total_weight = 0.0
        all_evidence: list[str] = []
        for result, weight in counted:
            total_weight += weight
            for trait, score in result.scores.items():
                weighted_scores[trait] += score * weight
            all_evidence.extend(result.evidence)
        for trait in PersonalityTrait:
            weighted_scores[trait] /= total_weight
        overall_confidence = sum(r.confidence for r, _ in counted) / len(counted)
        trait_scores = self._build_trait_scores(weighted_scores, overall_confidence, all_evidence)
        return OceanScoresDTO(
            openness=weighted_scores[PersonalityTrait.OPENNESS],
            conscientiousness=weighted_scores[PersonalityTrait.CONSCIENTIOUSNESS],
            extraversion=weighted_scores[PersonalityTrait.EXTRAVERSION],
            agreeableness=weighted_scores[PersonalityTrait.AGREEABLENESS],
            neuroticism=weighted_scores[PersonalityTrait.NEUROTICISM],
            overall_confidence=overall_confidence,
            trait_scores=trait_scores,
        )

    def _source_weights(self) -> dict[AssessmentSource, float]:
        """The configured ensemble weight of each source, whichever sources gave a result."""
        return {
            AssessmentSource.TEXT_ANALYSIS: self._settings.ensemble_weights_roberta,
            AssessmentSource.LLM_ZERO_SHOT: self._settings.ensemble_weights_llm,
            AssessmentSource.LIWC_FEATURES: self._settings.ensemble_weights_liwc,
        }

    def _build_trait_scores(self, scores: dict[PersonalityTrait, float], confidence: float, evidence: list[str]) -> list[TraitScoreDTO]:
        """Build detailed trait score objects."""
        result = []
        margin = 0.15 * (1 - confidence)
        for trait, value in scores.items():
            lower = max(0.0, value - margin)
            upper = min(1.0, value + margin)
            trait_evidence = [e for e in evidence if trait.value[:4] in e.lower()] or evidence[:2]
            result.append(TraitScoreDTO(trait=trait, value=value, confidence_lower=lower, confidence_upper=upper, sample_count=1, evidence_markers=trait_evidence[:3]))
        return result

    def _neutral_scores(self) -> OceanScoresDTO:
        """Return neutral scores when detection fails."""
        return OceanScoresDTO(openness=0.5, conscientiousness=0.5, extraversion=0.5, agreeableness=0.5, neuroticism=0.5, overall_confidence=0.3, trait_scores=[])

    async def shutdown(self) -> None:
        """Shutdown the trait detector."""
        if self._roberta is not None:
            try:
                await self._roberta.shutdown()
            except Exception:
                pass
        self._initialized = False
        logger.info("trait_detector_shutdown")
