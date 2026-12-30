"""Solace-AI clinical core (IF-07).

The one shared definition of crisis-screening text normalization, the risk categories,
max-only risk fusion (MVP-030, D-05), crisis lexicon v1 and ``screen_text`` (D-05 provisional),
the per-locale versioned crisis resources (D-29), the ``escalation_reason`` format (IF-06,
crisis-review F10) and the published score bands of the questionnaires (WS-15.F7). No I/O at import;
the lexicon file is read once, on the first ``screen_text`` or ``load_lexicon`` call, and cached.
"""

from .escalation_reason import ESCALATION_REASON_PATTERN, format_escalation_reason, parse_escalation_reason
from .fusion import CATEGORIES, RiskSignal, fuse_risk, level_rank
from .lexicon import LEXICON_VERSION
from .normalize import normalize_text
from .resources import (
    DEFAULT_LOCALE,
    FALLBACK_RESOURCES_VERSION,
    RESOURCE_VERSIONS,
    RESOURCES_VERSION,
    UNDETERMINED_LOCALE,
    CrisisResourceSet,
    canonical_locale,
    crisis_resource_set,
    crisis_resources,
    resolve_locale,
    resources_version,
    served_locale,
    supported_locales,
)
from .score_bands import SCORE_BANDS, band_of, score_band
from .screen import ScreenResult, screen_text

__all__ = [
    # Normalization
    "normalize_text",
    # Categories and fusion
    "CATEGORIES",
    "RiskSignal",
    "fuse_risk",
    "level_rank",
    # Crisis lexicon v1 and the shared screen (D-05 provisional)
    "LEXICON_VERSION",
    "ScreenResult",
    "screen_text",
    # Crisis resources (D-29)
    "DEFAULT_LOCALE",
    "UNDETERMINED_LOCALE",
    "RESOURCES_VERSION",
    "RESOURCE_VERSIONS",
    "FALLBACK_RESOURCES_VERSION",
    "CrisisResourceSet",
    "crisis_resource_set",
    "crisis_resources",
    "resources_version",
    "served_locale",
    "supported_locales",
    "resolve_locale",
    "canonical_locale",
    # Escalation reason (IF-06)
    "ESCALATION_REASON_PATTERN",
    "format_escalation_reason",
    "parse_escalation_reason",
    # Score bands of the questionnaires
    "SCORE_BANDS",
    "band_of",
    "score_band",
]
