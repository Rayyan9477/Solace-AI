"""Solace-AI clinical core (IF-07).

The one shared definition of crisis-screening text normalization, the risk categories,
max-only risk fusion (MVP-030, D-05), the per-locale versioned crisis resources (D-29) and the
``escalation_reason`` format (IF-06, crisis-review F10). Pure: no I/O at import or call time.
"""

from .escalation_reason import ESCALATION_REASON_PATTERN, format_escalation_reason, parse_escalation_reason
from .fusion import CATEGORIES, RiskSignal, fuse_risk, level_rank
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
    supported_locales,
)

__all__ = [
    # Normalization
    "normalize_text",
    # Categories and fusion
    "CATEGORIES",
    "RiskSignal",
    "fuse_risk",
    "level_rank",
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
    "supported_locales",
    "resolve_locale",
    "canonical_locale",
    # Escalation reason (IF-06)
    "ESCALATION_REASON_PATTERN",
    "format_escalation_reason",
    "parse_escalation_reason",
]
