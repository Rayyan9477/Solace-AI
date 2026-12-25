"""Versioned crisis resources, one registry entry per locale (IF-07, D-29).

Only ``en-US`` is populated, with exactly the set shown today. The country decides which numbers
work, so a person in the US or its territories gets it in any language (``es-US``, ``es-PR``). Any other locale, a malformed
tag or the undetermined tag ``und`` is served a generic fallback (the local emergency number
and an international helpline directory): never an empty list and never an error. A missing
locale means ``en-US``. Each fallback served logs WARNING ``crisis_resources_locale_fallback``
with the reason alone (the runtime adds the ids of the request, so the locale beside them would say
where a user lives) and increments
``solace_crisis_resources_fallback_total{reason}``.

A country is added as one clinician-verified ``_REGISTRY`` entry with its own version, before
its users join. The fallback copy is provisional until the D-29 clinician sign-off.

Serving is pure: static module data, no I/O, and no dependency on the LLM, another service,
Kafka or the database. ``DEFAULT_LOCALE`` is a clinical constant, not a setting.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import structlog
from prometheus_client import REGISTRY, Counter

DEFAULT_LOCALE: str = "en-US"
UNDETERMINED_LOCALE: str = "und"
FALLBACK_RESOURCES_VERSION: str = "fallback-1.0.0"

#: The profile locale grammar (WS-08.7 ``normalize_locale``): ``ll`` or ``lll``, optionally
#: followed by ``-`` or ``_`` and a two-letter region, ASCII letters only, any case.
_LOCALE_TAG = re.compile(r"^([a-z]{2,3})(?:[-_]([a-z]{2}))?$", re.IGNORECASE | re.ASCII)

_FALLBACK_LOCALE_KEY = "fallback"
_REASON_UNSUPPORTED = "unsupported_locale"
_REASON_UNKNOWN = "unknown_locale"


def _entries(*entries: dict[str, str]) -> tuple[Mapping[str, str], ...]:
    return tuple(MappingProxyType(dict(entry)) for entry in entries)


@dataclass(frozen=True)
class LocaleResources:
    """One locale's clinician-verified crisis resources and their version."""

    version: str
    resources: tuple[Mapping[str, str], ...]


_REGISTRY: Mapping[str, LocaleResources] = MappingProxyType(
    {
        "en-US": LocaleResources(
            version="1.0.0",
            resources=_entries(
                {"name": "988 Suicide and Crisis Lifeline", "contact": "Call or text 988", "kind": "phone"},
                {"name": "Crisis Text Line", "contact": "Text HOME to 741741", "kind": "text"},
                {"name": "Emergency services", "contact": "Call 911 if you are in immediate danger", "kind": "phone"},
            ),
        ),
    }
)

#: The entry of a country for its users whose own language has none. 988 covers the five US territories too, which have
#: region codes of their own (SAMHSA, FCC).
_ENTRY_OF_REGION: Mapping[str, str] = MappingProxyType(
    dict.fromkeys(("US", "PR", "GU", "VI", "AS", "MP"), DEFAULT_LOCALE)
)

#: Served for every unsupported or unknown locale. Provisional copy until D-29 sign-off.
#: Read-only registry data: serve it through ``crisis_resource_set`` or ``crisis_resources``,
#: which hand out plain dict copies.
FALLBACK_RESOURCES: tuple[Mapping[str, str], ...] = _entries(
    {
        "name": "Local emergency services",
        "contact": "Call your local emergency number if you are in immediate danger",
        "kind": "phone",
    },
    {"name": "Find A Helpline (international directory)", "contact": "https://findahelpline.com", "kind": "url"},
)

RESOURCE_VERSIONS: Mapping[str, str] = MappingProxyType({loc: entry.version for loc, entry in _REGISTRY.items()})
RESOURCES_VERSION: str = RESOURCE_VERSIONS[DEFAULT_LOCALE]


def _counter(name: str, documentation: str, labelnames: tuple[str, ...]) -> Any:
    """Create a counter on the default registry, or reuse the one an earlier import registered."""
    try:
        return Counter(name, documentation, labelnames)
    except ValueError:
        existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
        if isinstance(existing, Counter) and tuple(getattr(existing, "_labelnames", ())) == labelnames:
            return existing
        raise


CRISIS_RESOURCES_FALLBACK = _counter(
    "solace_crisis_resources_fallback_total",
    "Crisis resource requests served the generic fallback, by reason.",
    ("reason",),
)


@dataclass(frozen=True)
class CrisisResourceSet:
    """The resources served for one request: the registry key (or ``"fallback"``) and version.

    Each entry in ``resources`` is a fresh plain ``dict`` made for this call (W122-CRI-2), so a
    caller can put it into graph state, a checkpoint, a WebSocket frame or ``json.dumps`` as is,
    and a caller that mutates it never changes what the next call serves. The registry itself
    stays read-only.
    """

    locale: str
    resources: tuple[Mapping[str, str], ...]
    version: str
    fallback: bool


def _copies(entries: tuple[Mapping[str, str], ...]) -> tuple[dict[str, str], ...]:
    return tuple(dict(entry) for entry in entries)


def _fallback_set() -> CrisisResourceSet:
    return CrisisResourceSet(
        locale=_FALLBACK_LOCALE_KEY,
        resources=_copies(FALLBACK_RESOURCES),
        version=FALLBACK_RESOURCES_VERSION,
        fallback=True,
    )


def supported_locales() -> frozenset[str]:
    """Return the locales that have clinician-verified resources (today ``{"en-US"}``)."""
    return frozenset(_REGISTRY)


def canonical_locale(tag: object) -> str | None:
    """Return ``ll`` or ``ll-CC`` for a tag in the profile grammar, else ``None``. Never raises."""
    try:
        if not isinstance(tag, str):
            return None
        match = _LOCALE_TAG.fullmatch(tag)
        if match is None:
            return None
        language, region = match.group(1).lower(), match.group(2)
        return f"{language}-{region.upper()}" if region else language
    except Exception:
        return None


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _region(locale: str) -> str | None:
    _, _, region = locale.partition("-")
    return region or None


def resolve_locale(claim: object, requested: object = None) -> str:
    """Return the locale to serve for a token claim and an optional request-supplied locale.

    A ``None`` or blank claim means ``DEFAULT_LOCALE``; a malformed claim is
    ``UNDETERMINED_LOCALE``; a well-formed claim is returned canonical. ``requested`` replaces
    it only when ``requested`` is a supported locale with the same region as the resolved
    claim, so it can refine the language but never leave the supported set or change the
    country (a claim without a region is never given one). Never raises.
    """
    try:
        resolved = DEFAULT_LOCALE if _is_blank(claim) else canonical_locale(claim)
        if resolved is None:
            return UNDETERMINED_LOCALE
        wanted = canonical_locale(requested)
        if wanted is not None and wanted in _REGISTRY and _region(wanted) == _region(resolved):
            return wanted
        return resolved
    except Exception:
        return UNDETERMINED_LOCALE


def _lookup(locale: object) -> tuple[str | None, str | None]:
    """Return ``(registry key, None)`` or ``(None, fallback reason)``."""
    try:
        if _is_blank(locale):
            return DEFAULT_LOCALE, None
        canonical = canonical_locale(locale)
        if canonical is None or canonical == UNDETERMINED_LOCALE:
            return None, _REASON_UNKNOWN
        key = canonical if canonical in _REGISTRY else _ENTRY_OF_REGION.get(_region(canonical) or "")
        if key is not None:
            return key, None
        return None, _REASON_UNSUPPORTED
    except Exception:
        return None, _REASON_UNKNOWN


def served_locale(locale: object) -> str:
    """The locale of the entry that ``crisis_resource_set(locale)`` serves, ``und`` for the fallback. A pure lookup."""
    return _lookup(locale)[0] or UNDETERMINED_LOCALE


def _record_fallback(reason: str) -> None:
    try:
        structlog.get_logger("solace_clinical").warning("crisis_resources_locale_fallback", reason=reason)
    except Exception:
        pass
    try:
        CRISIS_RESOURCES_FALLBACK.labels(reason=reason).inc()
    except Exception:
        pass


def crisis_resource_set(locale: object = DEFAULT_LOCALE) -> CrisisResourceSet:
    """Serve the crisis resources for ``locale``, with their version. Never raises, never empty.

    ``None`` or blank means ``DEFAULT_LOCALE``. A supported tag in any accepted spelling is
    served its registry entry, or the one of its country; anything else is served the generic fallback, which is logged
    and counted. Callers that need the list and the version call this once. The entries are
    fresh plain dicts (see ``CrisisResourceSet``).
    """
    try:
        key, reason = _lookup(locale)
        if key is not None:
            entry = _REGISTRY[key]
            return CrisisResourceSet(
                locale=key, resources=_copies(entry.resources), version=entry.version, fallback=False
            )
        _record_fallback(reason or _REASON_UNKNOWN)
    except Exception:
        pass
    return _fallback_set()


def crisis_resources(locale: str | None = DEFAULT_LOCALE) -> list[dict[str, str]]:
    """Return fresh copies of the resources ``crisis_resource_set(locale)`` serves."""
    return [dict(resource) for resource in crisis_resource_set(locale).resources]


def resources_version(locale: object = DEFAULT_LOCALE) -> str:
    """Return the version ``crisis_resource_set(locale)`` would serve. A pure lookup: no log, no count."""
    try:
        key, _ = _lookup(locale)
        if key is not None:
            return _REGISTRY[key].version
    except Exception:
        pass
    return FALLBACK_RESOURCES_VERSION


__all__ = [
    "CRISIS_RESOURCES_FALLBACK",
    "DEFAULT_LOCALE",
    "FALLBACK_RESOURCES",
    "FALLBACK_RESOURCES_VERSION",
    "RESOURCES_VERSION",
    "RESOURCE_VERSIONS",
    "UNDETERMINED_LOCALE",
    "CrisisResourceSet",
    "LocaleResources",
    "canonical_locale",
    "crisis_resource_set",
    "crisis_resources",
    "resolve_locale",
    "resources_version",
    "served_locale",
    "supported_locales",
]
