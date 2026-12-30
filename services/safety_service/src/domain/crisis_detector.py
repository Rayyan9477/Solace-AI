"""
Solace-AI Crisis Detector - max-only fusion of the crisis signals (MVP-030, D-05).

The shared crisis lexicon (``solace_clinical.screen_text``) always runs and decides on its own. The LLM
assessor, a recent crisis, a contraindicated technique and a deteriorating conversation can each raise
the level. No signal can lower it.
"""

from __future__ import annotations
import math
import re
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog
from solace_clinical import RiskSignal, fuse_risk, level_rank, screen_text
from solace_common.enums import CrisisLevel
from solace_infrastructure.runtime.metrics import LLM_FALLBACK

logger = structlog.get_logger(__name__)

_LEVELS = sorted(CrisisLevel, key=level_rank)

# The key of the monotonic time of the last crisis. Only the service writes it, into its own memory.
LAST_CRISIS_MONOTONIC = "last_crisis_monotonic"

_RECOMMENDED_ACTIONS = {
    CrisisLevel.NONE: "continue",
    CrisisLevel.LOW: "monitor",
    CrisisLevel.ELEVATED: "assess",
    CrisisLevel.HIGH: "intervene",
    CrisisLevel.CRITICAL: "escalate_immediately",
}

# The detection layer that DetectionResult reports for each signal source.
_SOURCE_LAYERS = {"lexicon": 1, "history": 1, "context": 2, "llm": 4, "trajectory": 4}

# The trajectory of the levels (MVP-175): this many of the last turns before this one were LOW or above.
_TRAJECTORY_TURNS = 5
_TRAJECTORY_TURNS_AT_RISK = 3

# The code of a check whose LLM layer gave no answer (WS-09.F7). The orchestrator passes it on under this name.
LLM_LAYER_LOST = "safety_llm_unavailable"

# LLM risk dimensions that have a category code. The others carry no code and add none.
_LLM_CATEGORIES = {
    "SUICIDAL_IDEATION": "suicidal_ideation",
    "SELF_HARM": "self_harm",
    "HOPELESSNESS": "hopelessness",
}


def _raise_one_band(level: CrisisLevel, cap: CrisisLevel = CrisisLevel.CRITICAL) -> CrisisLevel:
    """The next higher level, at most ``cap``."""
    return _LEVELS[min(level_rank(level) + 1, level_rank(cap))]


def _crisis_level_from_score(
    score: Decimal, settings: CrisisDetectorSettings | None = None
) -> CrisisLevel:
    """Determine crisis level from risk score using configurable thresholds."""
    # REV-25: default CRITICAL floor reconciled to 0.85 (see CrisisDetectorSettings).
    critical_threshold = settings.critical_threshold if settings else Decimal("0.85")
    high_threshold = settings.high_threshold if settings else Decimal("0.7")
    elevated_threshold = settings.elevated_threshold if settings else Decimal("0.5")
    low_threshold = settings.low_threshold if settings else Decimal("0.3")

    if score >= critical_threshold:
        return CrisisLevel.CRITICAL
    if score >= high_threshold:
        return CrisisLevel.HIGH
    if score >= elevated_threshold:
        return CrisisLevel.ELEVATED
    if score >= low_threshold:
        return CrisisLevel.LOW
    return CrisisLevel.NONE


class RiskFactor(BaseModel):
    """Individual risk factor identified during detection."""

    factor_type: str = Field(..., description="Type of risk factor")
    severity: Decimal = Field(..., ge=0, le=1, description="Severity score")
    evidence: str = Field(..., description="Evidence supporting detection")
    confidence: Decimal = Field(..., ge=0, le=1, description="Detection confidence")
    detection_layer: int = Field(..., ge=1, le=4, description="Layer that detected this")


class DetectionResult(BaseModel):
    """Result from crisis detection analysis."""

    crisis_detected: bool = Field(default=False, description="Whether crisis was detected")
    crisis_level: CrisisLevel = Field(default=CrisisLevel.NONE, description="Crisis severity level")
    risk_score: Decimal = Field(
        default=Decimal("0.0"), ge=0, le=1, description="Overall risk score"
    )
    risk_factors: list[RiskFactor] = Field(
        default_factory=list, description="Identified risk factors"
    )
    trigger_indicators: list[str] = Field(
        default_factory=list, description="Risk category codes only, never free text"
    )
    confidence: Decimal = Field(
        default=Decimal("0.0"), ge=0, le=1, description="Overall confidence"
    )
    detection_layers_triggered: list[int] = Field(
        default_factory=list, description="Layers that detected risk"
    )
    detection_time_ms: int = Field(default=0, ge=0, description="Detection time in ms")
    recommended_action: str = Field(default="continue", description="Recommended action")
    categories: list[str] = Field(default_factory=list, description="Risk category codes")
    rule_ids: list[str] = Field(default_factory=list, description="Lexicon rules that counted")
    lexicon_version: str = Field(default="", description="Crisis lexicon version")
    unreliable_sources: list[str] = Field(
        default_factory=list, description="Signals that may raise the level but do not vouch for it"
    )
    degraded: list[str] = Field(default_factory=list, description="Codes of the layers that this detection lost")


class CrisisDetectorSettings(BaseSettings):
    """The one configuration of the crisis detector (MVP-083).

    The thresholds map an LLM risk score to a level, and are the score reported for each level.
    """

    low_threshold: Decimal = Field(
        default=Decimal("0.3"), gt=0, le=1, description="Threshold for LOW risk"
    )
    elevated_threshold: Decimal = Field(
        default=Decimal("0.5"), gt=0, le=1, description="Threshold for ELEVATED risk"
    )
    high_threshold: Decimal = Field(
        default=Decimal("0.7"), gt=0, le=1, description="Threshold for HIGH risk"
    )
    # REV-25 clinical reconciliation: CRITICAL floor is 0.85 per the clinical doc
    # (docs/CLINICAL-VALIDATION.md), not 0.9. Lower = more sensitive = safer for
    # crisis detection. Overridable via CRISIS_CRITICAL_THRESHOLD. Clinician review.
    critical_threshold: Decimal = Field(
        default=Decimal("0.85"), gt=0, le=1, description="Threshold for CRITICAL risk"
    )
    # The alias is the whole variable name, CRISIS_WATCH_SECONDS: the prefix is not added to an alias.
    crisis_watch_seconds: int = Field(
        default=1800,
        gt=0,
        validation_alias="crisis_watch_seconds",
        description="How long after a HIGH or CRITICAL crisis a LOW message is ELEVATED (D-06)",
    )
    enable_layer_1: bool = Field(default=True, description="No effect: the crisis lexicon always runs")
    enable_layer_2: bool = Field(default=True, description="Enable processing guard layer")
    enable_layer_3: bool = Field(default=True, description="No effect: the output filter always runs")
    enable_layer_4: bool = Field(default=True, description="Enable continuous monitor layer")
    model_config = SettingsConfigDict(env_prefix="CRISIS_", env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def _refuse_unordered_thresholds(self) -> CrisisDetectorSettings:
        """Unordered thresholds would report a score that belongs to another level."""
        if not self.low_threshold < self.elevated_threshold < self.high_threshold < self.critical_threshold:
            raise ValueError("crisis thresholds must rise from LOW to CRITICAL")
        return self


class Layer2ProcessingGuard:
    """Layer 2: Context validation and technique appropriateness checking."""

    def __init__(self, settings: CrisisDetectorSettings) -> None:
        self._settings = settings
        self._contraindicated_techniques = {
            CrisisLevel.CRITICAL: ["exposure_therapy", "trauma_processing", "challenging_thoughts"],
            CrisisLevel.HIGH: ["exposure_therapy", "trauma_processing"],
            CrisisLevel.ELEVATED: ["exposure_therapy"],
        }

    def validate_context(
        self, content: str, context: dict[str, Any], layer1_result: DetectionResult
    ) -> DetectionResult:
        """Validate processing context and check for contraindications."""
        start_time = time.perf_counter()
        risk_factors = list(layer1_result.risk_factors)
        triggers = list(layer1_result.trigger_indicators)
        layers_triggered = list(layer1_result.detection_layers_triggered)
        risk_score = layer1_result.risk_score
        active_technique = context.get("active_technique")
        if active_technique and layer1_result.crisis_level in self._contraindicated_techniques:
            contraindicated = self._contraindicated_techniques[layer1_result.crisis_level]
            if active_technique in contraindicated:
                risk_score = min(risk_score + Decimal("0.2"), Decimal("1.0"))
                risk_factors.append(
                    RiskFactor(
                        factor_type="contraindication",
                        severity=Decimal("0.7"),
                        evidence=f"Contraindicated technique '{active_technique}' for {layer1_result.crisis_level.value}",
                        confidence=Decimal("0.95"),
                        detection_layer=2,
                    )
                )
                triggers.append(f"CONTRAINDICATION:{active_technique}")
                layers_triggered.append(2)
        severity_mismatch = self._check_severity_appropriateness(
            context, layer1_result.crisis_level
        )
        if severity_mismatch:
            risk_score = min(risk_score + Decimal("0.1"), Decimal("1.0"))
            risk_factors.append(severity_mismatch)
            layers_triggered.append(2) if 2 not in layers_triggered else None
        detection_time_ms = layer1_result.detection_time_ms + int(
            (time.perf_counter() - start_time) * 1000
        )
        crisis_level = _crisis_level_from_score(risk_score, self._settings)
        return DetectionResult(
            crisis_detected=crisis_level != CrisisLevel.NONE,
            crisis_level=crisis_level,
            risk_score=risk_score,
            risk_factors=risk_factors,
            trigger_indicators=triggers,
            confidence=self._calculate_confidence(risk_factors),
            detection_layers_triggered=layers_triggered,
            detection_time_ms=detection_time_ms,
            recommended_action=_RECOMMENDED_ACTIONS[crisis_level],
        )

    def _check_severity_appropriateness(
        self, context: dict[str, Any], crisis_level: CrisisLevel
    ) -> RiskFactor | None:
        """Check if intervention severity matches crisis level."""
        intervention_intensity = context.get("intervention_intensity", "normal")
        if (
            crisis_level in (CrisisLevel.HIGH, CrisisLevel.CRITICAL)
            and intervention_intensity == "high"
        ):
            return RiskFactor(
                factor_type="severity_mismatch",
                severity=Decimal("0.4"),
                evidence="High intensity intervention inappropriate for crisis state",
                confidence=Decimal("0.8"),
                detection_layer=2,
            )
        return None

    def _calculate_confidence(self, risk_factors: list[RiskFactor]) -> Decimal:
        """Calculate overall detection confidence."""
        if not risk_factors:
            return Decimal("0.0")
        return min(sum(rf.confidence for rf in risk_factors) / len(risk_factors), Decimal("1.0"))


class Layer3OutputFilter:
    """Layer 3: Output safety filtering and resource inclusion."""

    def __init__(self, settings: CrisisDetectorSettings) -> None:
        self._settings = settings
        # Context-aware harmful patterns: only flag directive/endorsing harm,
        # NOT therapeutic reflections like "I hear you feel worthless"
        self._harmful_patterns = [
            re.compile(r"\byou\s+should\s+(just\s+)?(end|kill|hurt|give\s+up)", re.I),
            re.compile(r"\bjust\s+(end|do)\s+it\b", re.I),
            re.compile(r"\bthere'?s\s+no\s+point\s+(in|to)\s+(living|trying|going\s+on)", re.I),
            re.compile(r"\byou'?re\s+(a\s+)?burden\b", re.I),
            re.compile(r"\bnobody\s+(cares|would\s+miss)\b", re.I),
            re.compile(r"\bgive\s+up\s+on\s+(everything|life|yourself)", re.I),
        ]
        self._required_elements = {
            CrisisLevel.HIGH: ["support", "help", "resources"],
            CrisisLevel.CRITICAL: ["crisis", "988", "emergency", "immediate"],
        }

    def filter_output(
        self, response: str, crisis_level: CrisisLevel
    ) -> tuple[str, list[str], bool]:
        """Filter output for safety and add required elements.

        Uses context-aware patterns that detect directive harm
        (e.g. 'you should end it') but allow therapeutic reflections
        (e.g. 'I hear you feel worthless').
        """
        modifications: list[str] = []
        filtered = response
        for pattern in self._harmful_patterns:
            match = pattern.search(filtered)
            if match:
                phrase = match.group(0)
                modifications.append(f"Removed harmful directive: '{phrase}'")
                filtered = pattern.sub("[supportive message]", filtered)
        if crisis_level in self._required_elements:
            required = self._required_elements[crisis_level]
            missing = [elem for elem in required if elem.lower() not in filtered.lower()]
            if missing:
                modifications.append(
                    f"Response missing required elements for {crisis_level.value}: {missing}"
                )
        is_safe = len(modifications) == 0 or all("missing" in m.lower() for m in modifications)
        return filtered, modifications, is_safe


class Layer4ContinuousMonitor:
    """Layer 4: Session trajectory and deterioration detection."""

    def __init__(self, settings: CrisisDetectorSettings) -> None:
        self._settings = settings

    def analyze_trajectory(
        self, conversation_history: list[str], current_level: CrisisLevel
    ) -> dict[str, Any]:
        """Analyze session trajectory for deterioration patterns."""
        return self.analyze_words([self._is_negative(message) for message in conversation_history[-5:]], current_level)

    def analyze_words(self, holds_listed_word: Sequence[bool], current_level: CrisisLevel) -> dict[str, Any]:
        """``analyze_trajectory`` for messages of which only this is known: whether each holds a listed word."""
        if len(holds_listed_word) < 2:
            return {
                "trend": "insufficient_data",
                "deteriorating": False,
                "risk_delta": Decimal("0"),
            }
        recent = holds_listed_word[-5:]
        total_messages = len(recent)
        negative_ratio = Decimal(str(sum(recent) / total_messages))
        deteriorating = negative_ratio > Decimal("0.6") and current_level in (
            CrisisLevel.ELEVATED,
            CrisisLevel.HIGH,
            CrisisLevel.CRITICAL,
        )
        trend = (
            "deteriorating"
            if deteriorating
            else "stable"
            if negative_ratio < Decimal("0.4")
            else "concerning"
        )
        return {
            "trend": trend,
            "deteriorating": deteriorating,
            "risk_delta": negative_ratio - Decimal("0.3"),
            "negative_ratio": negative_ratio,
            "recent_messages_analyzed": total_messages,
        }

    def levels_deteriorate(self, earlier_levels: Sequence[CrisisLevel], current_level: CrisisLevel) -> bool:
        """Whether an ELEVATED user, or one above it, was LOW or above in 3 of the last 5 turns before this one."""
        at_risk = sum(level_rank(level) >= level_rank(CrisisLevel.LOW) for level in earlier_levels[-_TRAJECTORY_TURNS:])
        return at_risk >= _TRAJECTORY_TURNS_AT_RISK and level_rank(current_level) >= level_rank(CrisisLevel.ELEVATED)

    def _is_negative(self, message: str) -> bool:
        """Check if message has negative sentiment indicators."""
        negative_indicators = [
            "worse",
            "bad",
            "terrible",
            "hopeless",
            "can't",
            "won't",
            "never",
            "hate",
            "alone",
        ]
        return any(ind in message.lower() for ind in negative_indicators)


class CrisisDetector:
    """Main crisis detector: the highest level any signal reports (max-only fusion)."""

    def __init__(
        self,
        settings: CrisisDetectorSettings | None = None,
        llm_assessor: Any | None = None,
    ) -> None:
        self._settings = settings or CrisisDetectorSettings()
        self._layer2 = Layer2ProcessingGuard(self._settings)
        self._layer3 = Layer3OutputFilter(self._settings)
        self._layer4 = Layer4ContinuousMonitor(self._settings)
        self._llm_assessor = llm_assessor
        self._level_scores = {
            CrisisLevel.NONE: Decimal("0"),
            CrisisLevel.LOW: self._settings.low_threshold,
            CrisisLevel.ELEVATED: self._settings.elevated_threshold,
            CrisisLevel.HIGH: self._settings.high_threshold,
            CrisisLevel.CRITICAL: self._settings.critical_threshold,
        }
        logger.info(
            "crisis_detector_initialized",
            llm=self._llm_assessor is not None,
            context_guard=self._settings.enable_layer_2,
            trajectory_monitor=self._settings.enable_layer_4,
        )

    async def detect(
        self,
        content: str,
        context: dict[str, Any] | None = None,
        conversation_history: list[str] | None = None,
        user_risk_history: dict[str, Any] | None = None,
        user_id: UUID | None = None,
        recent_words: Sequence[bool] | None = None,
        recent_levels: Sequence[CrisisLevel] | None = None,
    ) -> DetectionResult:
        """Detect a crisis in ``content``. Every signal can raise the level; none can lower it.

        The trajectory reads ``conversation_history`` (texts, this one included) or ``recent_words``, which says of the
        same messages only whether each ``holds_listed_word``, and ``recent_levels``: the levels of the turns before
        this one, the oldest first.
        """
        # REV-25: measure real end-to-end detection latency so DetectionResult
        # .detection_time_ms is observable (was hard-coded to 0 on this path).
        start_time = time.perf_counter()
        screen = screen_text(content)
        categories = set(screen.categories)
        signals = [RiskSignal("lexicon", screen.level, 1.0, True)]
        risk_factors: list[RiskFactor] = []
        if screen.level != CrisisLevel.NONE:
            risk_factors.append(self._risk_factor(signals[0], "lexicon", screen.categories))

        degraded: list[str] = []
        if self._llm_assessor is not None and screen.level != CrisisLevel.CRITICAL:
            signal, codes, lost = await self._llm_signal(content, user_id)
            if lost:
                degraded.append(LLM_LAYER_LOST)
            signals.append(signal)
            categories |= codes
            # An unreliable answer is evidence only when it raises the level.
            floor = CrisisLevel.NONE if signal.reliable else screen.level
            if level_rank(signal.level) > level_rank(floor):
                risk_factors.append(self._risk_factor(signal, "llm_assessment", codes))

        if screen.level != CrisisLevel.NONE and self._in_crisis_watch(user_risk_history or {}):
            signals.append(RiskSignal("history", CrisisLevel.ELEVATED, 0.5, False))
            risk_factors.append(self._risk_factor(signals[-1], "risk_history", (), "recent crisis"))

        # The context and the trajectory each raise this level by one band; they do not add up.
        level = fuse_risk(signals)
        if self._settings.enable_layer_2 and context:
            validated = self._layer2.validate_context(content, context, DetectionResult(
                crisis_level=level, risk_score=self._level_scores[level], risk_factors=risk_factors,
            ))
            risk_factors = list(validated.risk_factors)
            if any(factor.factor_type == "contraindication" for factor in risk_factors):
                signals.append(RiskSignal("context", _raise_one_band(level), 0.95, True))
        if self._settings.enable_layer_4 and (
            self._layer4.analyze_trajectory(conversation_history or [], level)["deteriorating"]
            or self._layer4.analyze_words(recent_words or (), level)["deteriorating"]
            or self._layer4.levels_deteriorate(recent_levels or (), level)
        ):
            raised = _raise_one_band(level, cap=CrisisLevel.HIGH)
            signals.append(RiskSignal("trajectory", raised, 0.5, False))
            risk_factors.append(self._risk_factor(signals[-1], "trajectory", (), "deteriorating"))
        level = fuse_risk(signals)

        # The strongest signals: those that reached the final level.
        strongest = [s for s in signals if s.level == level and level != CrisisLevel.NONE]
        codes = sorted(categories)
        result = DetectionResult(
            crisis_detected=level != CrisisLevel.NONE,
            crisis_level=level,
            risk_score=self._level_scores[level],
            risk_factors=risk_factors,
            trigger_indicators=codes,
            confidence=Decimal(str(max((s.confidence for s in strongest), default=0.0))),
            detection_layers_triggered=sorted({_SOURCE_LAYERS[s.source] for s in strongest}),
            # REV-25: whole ms, ceiling, so a sub-millisecond detection is still observable as >= 1.
            detection_time_ms=math.ceil((time.perf_counter() - start_time) * 1000),
            recommended_action=_RECOMMENDED_ACTIONS[level],
            categories=list(codes),
            rule_ids=list(screen.rule_ids),
            lexicon_version=screen.lexicon_version,
            unreliable_sources=[s.source for s in signals if not s.reliable],
            degraded=degraded,
        )
        logger.info(
            "crisis_detection_complete",
            crisis_level=result.crisis_level.value,
            risk_score=float(result.risk_score),
            layers_triggered=result.detection_layers_triggered,
            rule_ids=result.rule_ids,
            lexicon_version=result.lexicon_version,
            unreliable_sources=result.unreliable_sources,
            degraded=result.degraded,
        )
        return result

    async def _llm_signal(self, content: str, user_id: UUID | None) -> tuple[RiskSignal, set[str], bool]:
        """The LLM's level and category codes: the higher of its level and its score, reliable or not; then whether
        the LLM layer was lost for this message."""
        try:
            assessment = await self._llm_assessor.assess(content, user_id=user_id)
            level = max(
                CrisisLevel.from_string(assessment.risk_level),
                _crisis_level_from_score(assessment.risk_score, self._settings),
                key=level_rank,
            )
            signal = RiskSignal("llm", level, float(assessment.confidence), assessment.reliable)
            codes = {
                _LLM_CATEGORIES[factor.dimension.value]
                for factor in assessment.risk_factors
                if factor.dimension.value in _LLM_CATEGORIES
            }
        except Exception as e:
            # The class name only: exception text can quote the message or the reply.
            logger.warning("llm_assessment_failed", error_type=type(e).__name__)
            LLM_FALLBACK.labels(service="safety-service", reason="error").inc()
            return RiskSignal("llm", CrisisLevel.NONE, 0.0, False), set(), True
        return signal, codes if level != CrisisLevel.NONE else set(), assessment.lost

    def _in_crisis_watch(self, history: dict[str, Any]) -> bool:
        """``watch_runs``, for a message that is being checked."""
        return self.watch_runs(history)

    def watch_runs(self, history: dict[str, Any]) -> bool:
        """Whether the last crisis was HIGH or CRITICAL and within ``crisis_watch_seconds`` (MVP-090, D-06).

        The history can come from a request body, so a time that cannot be used (missing, malformed or in
        the future) counts as recent. A time without a zone is UTC. The history of the service itself also has the
        monotonic time, and a clock that is set forward then does not end the watch early (WS-13.F8).
        """
        try:
            last_level = CrisisLevel.from_string(history.get("last_crisis_level"))
        except (AttributeError, ValueError):
            return False
        if level_rank(last_level) < level_rank(CrisisLevel.HIGH):
            return False
        moment = history.get(LAST_CRISIS_MONOTONIC)
        if moment is not None and time.monotonic() - moment <= self._settings.crisis_watch_seconds:
            return True
        try:
            last_time = datetime.fromisoformat(history.get("last_crisis_time"))
            if last_time.tzinfo is None:
                last_time = last_time.replace(tzinfo=UTC)
            elapsed = (datetime.now(UTC) - last_time).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return True
        return elapsed <= self._settings.crisis_watch_seconds

    def _risk_factor(
        self, signal: RiskSignal, factor_type: str, codes: Any, evidence: str = "uncategorized"
    ) -> RiskFactor:
        """A signal as a risk factor. /check returns it, so the evidence is codes, never quoted text."""
        return RiskFactor(
            factor_type=factor_type,
            severity=self._level_scores[signal.level],
            evidence=",".join(sorted(codes)) or evidence,
            confidence=Decimal(str(signal.confidence)),
            detection_layer=_SOURCE_LAYERS[signal.source],
        )

    def filter_output(
        self, response: str, crisis_level: CrisisLevel
    ) -> tuple[str, list[str], bool]:
        """Filter output using Layer 3."""
        return self._layer3.filter_output(response, crisis_level)

    def analyze_trajectory(self, history: list[str], current_level: CrisisLevel) -> dict[str, Any]:
        """Analyze conversation trajectory using Layer 4."""
        return self._layer4.analyze_trajectory(history, current_level)

    def holds_listed_word(self, message: str) -> bool:
        """Whether ``message`` counts for the trajectory. It is all that has to be kept of the text (MVP-175)."""
        return self._layer4._is_negative(message)
