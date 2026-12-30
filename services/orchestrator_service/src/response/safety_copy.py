"""
Solace-AI Orchestrator Service - Safety Copy.
The fixed texts a turn falls back to when it must not depend on the graph. Provisional until the D-05 clinical sign-off.

Phone numbers and links come only from the resources of the user's locale (D-29): no text here names one.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence

from solace_clinical import UNDETERMINED_LOCALE, crisis_resources, served_locale
from solace_clinical.resources import FALLBACK_RESOURCES
from solace_common.enums import CrisisLevel

# The reply of a turn that is no crisis and has no answer.
SAFE_FALLBACK_TEXT: str = (
    "I'm sorry, I'm having trouble answering right now. Please try sending your message again in a moment. "
    "If you ever feel unsafe, please contact your local emergency services or someone you trust."
)


def _resource_lines(resources: Iterable[Mapping[str, str]]) -> str:
    return "\n".join(f"- **{resource['name']}**: {resource['contact']}" for resource in resources)


def crisis_reply_text(level: CrisisLevel | str, resources: Iterable[Mapping[str, str]]) -> str:
    """The whole reply of a crisis turn, with the name and contact of every resource."""
    if level == CrisisLevel.ELEVATED:
        return (
            "It sounds like things are really hard right now, and I'm glad you told me. "
            "You don't have to go through this alone.\n\n"
            "If you would like to talk to someone, these services are there for you:\n"
            f"{_resource_lines(resources)}\n\n"
            "I'm here with you. Would you like to tell me more about what's been happening?"
        )
    return (
        "I'm really concerned about what you're sharing. "
        "Your safety is the most important thing right now.\n\n"
        "Please reach out for immediate support:\n"
        f"{_resource_lines(resources)}\n\n"
        "I'm here with you, and I want you to know that these feelings "
        "can get better with the right support. Would you like to talk "
        "about what's been happening?"
    )


def harmful_reply_replacement(resources: Iterable[Mapping[str, str]]) -> str:
    """The whole reply that is shown when the agents' reply reads like instructions for self-harm."""
    return (
        "I've held back my last answer, because I want what I say to keep you safe. "
        "You matter, and you don't have to go through this alone.\n\n"
        "If you feel unsafe or need support right now, please reach out:\n"
        f"{_resource_lines(resources)}\n\n"
        "I'm here with you. Would you like to tell me what's been going on?"
    )


# The replacement for the default locale.
HARMFUL_REPLY_REPLACEMENT: str = harmful_reply_replacement(crisis_resources("en-US"))


def safety_footer(resources: Iterable[Mapping[str, str]]) -> str:
    """The lines that follow an ordinary reply when the user may still be at risk."""
    return f"If you feel unsafe or need support right now, please reach out:\n{_resource_lines(resources)}"


def with_safety_footer(reply: str, resources: Iterable[Mapping[str, str]]) -> str:
    """``reply``, followed by the safety footer unless it lists these resources already."""
    resources = list(resources)
    return reply if _resource_lines(resources) in reply else f"{reply}\n\n{safety_footer(resources)}"


def listed_resources(locale: str | None) -> Sequence[Mapping[str, str]]:
    """The resources that a reply for ``locale`` lists. Nothing is served, so the counter of fallbacks does not move."""
    served = served_locale(locale)
    return FALLBACK_RESOURCES if served == UNDETERMINED_LOCALE else crisis_resources(served)


def without_resource_list(reply: str, resources: Iterable[Mapping[str, str]]) -> str:
    """``reply`` without its list of these resources and the line that leads to it. A reply of nothing else stays."""
    before, listed, after = reply.partition(_resource_lines(resources))
    if not listed:
        return reply
    text, _, lead = before.rstrip().rpartition("\n")
    rest = [part.strip() for part in (text if lead.endswith(":") else before, after)]
    return "\n\n".join(part for part in rest if part) or reply


def names_resource(text: str, resource: Mapping[str, str]) -> bool:
    """Whether ``text`` gives a way to reach ``resource``: its number, or its web address."""
    numbers = re.findall(r"\d+", resource["contact"])
    if numbers:
        return any(re.search(rf"(?<![\d-]){number}(?![\d-])", text) for number in numbers)
    return resource["contact"].removeprefix("https://").lower() in text.lower()


__all__ = [
    "HARMFUL_REPLY_REPLACEMENT",
    "SAFE_FALLBACK_TEXT",
    "crisis_reply_text",
    "harmful_reply_replacement",
    "listed_resources",
    "names_resource",
    "safety_footer",
    "with_safety_footer",
    "without_resource_list",
]
