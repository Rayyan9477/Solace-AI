"""What an event payload may carry: ids and category codes, never text that a person wrote (D-24, MVP-054).

Producers send codes. This is the net below them: ``EventPublisher`` runs every payload through ``redact_payload`` before
it is stored or sent. It is no validation, because a refused event could be a crisis page: a value that is not allowed is
replaced by a fixed one, and the event goes out. A redaction is a defect of the producer, so it is counted and logged.

An event type without a rule passes unchanged. The string fields of all registered types are listed in
``tests/solace_events/test_mvp_054_payload_redaction.py``, so a new one needs a decision: a rule here, or a place in that list.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

from solace_clinical import CATEGORIES, parse_escalation_reason
from solace_common.enums import SeverityLevel

from .schemas import BaseEvent

# Gives the value itself if it may stay, else what replaces it. Never raises, for any value.
_Rule = Callable[[Any], Any]
_Event = TypeVar("_Event", bound=BaseEvent)

_CODE = re.compile(r"[a-z0-9_.:-]{1,64}")
# Closed sets, not a pattern: PTSD, F32 and a name in capitals have the form of PHQ-9 as well.
_INSTRUMENTS = frozenset({  # diagnosis service: every questionnaire that domain/severity.py scores
    "PHQ-9", "GAD-7", "PHQ-15", "PCL-5", "C-SSRS", "AUDIT", "MDQ", "ASRS"})
_CONTENT_TYPES = frozenset({  # memory service: what it stores itself, and its ContentType
    "message", "fact", "session_summary", "user_message", "assistant_message", "system_message", "user_fact",
    "therapeutic_event", "crisis_event", "assessment_result"})
_SEVERITIES = frozenset(level.value for level in SeverityLevel)
# The name of a technique says how a person is treated, and an id leads to it in the catalogue: neither is ever sent.
_NO_TECHNIQUE = frozenset({"withheld"})  # therapy service: what it writes instead


def _category(value: Any) -> Any:
    return value if isinstance(value, str) and value in CATEGORIES else "uncategorized"


def _escalation_reason(value: Any) -> Any:
    """A blank reason stays: the pager tells "no reason" from "a reason that was dropped"."""
    if isinstance(value, str) and (not value.strip() or parse_escalation_reason(value) is not None):
        return value
    return "unspecified"


def _deletion_reason(value: Any) -> Any:
    """Any code: the user service sends constants, and no client can set the reason."""
    return value if value is None or isinstance(value, str) and _CODE.fullmatch(value) else _redacted(value)


def _one_of(allowed: frozenset[str]) -> _Rule:
    return lambda value: value if isinstance(value, str) and value in allowed else _redacted(value)


def _no_entries(_value: Any) -> Any:
    return {}


def _text(replacement: str | None) -> _Rule:
    """A field for text: only an empty one stays."""
    return lambda value: value if isinstance(value, str) and not value else replacement


_redacted, _blank, _none = _text("redacted"), _text(""), _text(None)

# Event type -> (path, rule). ``a[*]`` is every element of the list ``a``.
# The parts of a safety plan, the clinical flags, the focus of a session, the client info and the names in the three
# tables of scores have no agreed codes, and no service sends them yet. So nothing of them stays, not even one word: it
# could be a name, a phone number or a diagnosis. The first producer brings a closed set of codes for its field, and the
# rule then allows these.
_RULES: dict[str, tuple[tuple[str, _Rule], ...]] = {
    "session.started": (("client_info", _no_entries),),
    "safety.crisis.detected": (("trigger_indicators[*]", _category),),
    "safety.assessment.completed": (("risk_factors[*].evidence", _category), ("protective_factors[*]", _category)),
    "safety.escalation.triggered": (("escalation_reason", _escalation_reason),),
    "safety.escalation.resolved": (("resolution_notes", _redacted),),
    "safety.crisis.resolved": (("resolution_notes", _none),),
    "safety.incident.created": (("description", _redacted),),
    "safety.incident.resolved": (("resolution_notes", _redacted),),
    "safety.plan.created": (("plan_components[*]", _redacted),),
    "safety.plan.activated": (("activation_reason", _redacted),),
    "safety.plan.updated": (("updated_components[*]", _redacted), ("update_reason", _blank)),
    "safety.output.filtered": (("filter_reason", _redacted),),
    "safety.risk.level_changed": (("change_reason", _none),),
    "diagnosis.completed": (("assessment_instruments_used[*]", _one_of(_INSTRUMENTS)), *(
        (f"{hypothesis}.{field}", _redacted) for hypothesis in ("primary_hypothesis", "differential_hypotheses[*]")
        for field in ("condition_code", "condition_name", "evidence_summary"))),
    "diagnosis.assessment.completed": (
        ("instrument_code", _one_of(_INSTRUMENTS)), ("severity_category", _one_of(_SEVERITIES)),
        ("subscale_scores", _no_entries), ("clinical_flags[*]", _redacted)),
    "therapy.session.started": (("planned_focus[*]", _redacted),),
    "therapy.intervention.delivered": (("technique", _one_of(_NO_TECHNIQUE)), ("selection_rationale", _no_entries)),
    "therapy.progress.milestone": (("milestone_description", _redacted), ("improvement_metrics", _no_entries)),
    "homework.assigned": (("homework_description", _redacted), ("technique_name", _one_of(_NO_TECHNIQUE))),
    "treatment.response": (("technique_name", _one_of(_NO_TECHNIQUE)), ("notes", _blank)),
    "memory.stored": (("content_type", _one_of(_CONTENT_TYPES)),),  # a client of the memory service names it
    # The memory service has its own classes for these two types.
    "memory.retrieved": (("query_text", _redacted),),
    "memory.knowledge_graph.updated": (("entities_affected[*]", _redacted),),
    "notification.failed": (("error_message", _redacted),),
    "user.created": (("email", _blank), ("display_name", _blank)),
    "user.deleted": (("reason", _deletion_reason),),
    "system.error": (("message", _redacted), ("stack_trace", _none)),
}


def _apply(payload: dict[str, Any], keys: list[str], rule: _Rule) -> dict[str, Any]:
    """``payload`` with ``rule`` applied at ``keys``; the same object if nothing had to change.

    A part of the wrong shape on the way could hold text anywhere, so it goes: a list element is dropped, and a single
    object becomes None. What is left can still be read with the schema of the event.
    """
    name, inner = keys[0].removesuffix("[*]"), keys[1:]
    if name not in payload:
        return payload
    value = list(payload[name]) if isinstance(payload[name], tuple) else payload[name]
    if keys[0].endswith("[*]"):
        items = value if isinstance(value, list) else [value]
        clean: Any = ([_apply(item, inner, rule) for item in items if _holds(item, inner)] if inner
                      else [rule(item) for item in items])
    elif inner:
        clean = _apply(value, inner, rule) if _holds(value, inner) else None
    else:
        clean = rule(value)
    return payload if clean == value else {**payload, name: clean}


def _holds(value: Any, keys: list[str]) -> bool:
    return isinstance(value, dict) and keys[0].removesuffix("[*]") in value


def redact_payload(event_type: str, payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``payload`` without text, and the paths of the fields that had to be replaced (``[*]`` for any index).

    ``payload`` itself is not changed. Never raises: a value of the wrong type is replaced as well.
    """
    paths = []
    for path, rule in _RULES.get(event_type, ()):
        clean = _apply(payload, path.split("."), rule)
        if clean is not payload:
            payload = clean
            paths.append(path)
    return payload, paths


def redact_free_text(event: _Event) -> tuple[_Event, list[str]]:
    """``event`` without text, and the paths of the fields that had to be replaced.

    Never raises, also not for an event that is invalid in another field. An object that is no model cannot be rebuilt:
    it comes back **unchanged**. The publisher gets such events too, so it uses ``redact_payload``.
    """
    if not isinstance(event, BaseModel):
        return event, []
    payload, paths = redact_payload(event.event_type, event.to_dict())
    if not paths:
        return event, []
    changed = {path.split(".")[0].removesuffix("[*]") for path in paths}
    return event.model_copy(update={name: _field(event, name, payload[name]) for name in changed}), paths


def _field(event: BaseModel, name: str, value: Any) -> Any:
    """``value`` from a payload with the type that the field has in the model, or as it is if it does not fit."""
    try:
        return TypeAdapter(type(event).model_fields[name].annotation).validate_python(value)
    except (KeyError, ValidationError):
        return value


__all__ = ["redact_free_text", "redact_payload"]
