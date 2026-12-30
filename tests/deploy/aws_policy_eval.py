"""An offline evaluator of the identity policies in infrastructure/aws-staging (WS-03.F8). It calls nothing.

``decide(policies, action, resource, context, boundary=...)`` answers with the words of ``iam simulate-principal-policy``:
``allowed``, ``implicitDeny`` or ``explicitDeny``. It knows Allow and Deny, ``*`` and ``?`` in actions and resources, policy
variables in resources, the condition operators that the files use, and a permissions boundary as an intersection. Whatever
else a document holds is a ValueError, so a gap can never read as an answer.

Not covered: policies on the resource itself (a bucket policy can give a role session what the boundary only leaves out; a
Deny of the boundary still binds) and policies of an organization. Rules: IAM User Guide, "Policy evaluation logic",
"JSON policy elements: Resource", "Single-valued vs. multivalued context keys" and "Permissions boundaries".
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

ALLOWED, IMPLICIT_DENY, EXPLICIT_DENY = "allowed", "implicitDeny", "explicitDeny"
_ELEMENTS = {"Sid", "Effect", "Action", "Resource", "Condition"}
_OPERATORS = {"StringEquals", "StringEqualsIfExists", "StringLike", "Null", "ForAllValues:StringEquals", "ForAllValues:StringLike"}
_VARIABLE = re.compile(r"\$\{([^}]+)\}")


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list | tuple) else [value]


def _like(pattern: str, text: str) -> bool:
    regex = "".join({"*": ".*", "?": "."}.get(char, re.escape(char)) for char in pattern)
    return re.fullmatch(regex, text, re.S) is not None


def _arn_like(pattern: str, arn: str) -> bool:
    """A star at the end of a segment may go beyond the colon, any other wildcard stays inside its segment."""
    regex = ""
    for at, char in enumerate(pattern):
        if char == "*":
            regex += ".*" if pattern[at + 1:at + 2] in ("", ":") else "[^:]*"
        else:
            regex += "[^:]" if char == "?" else re.escape(char)
    return re.fullmatch(regex, arn, re.S) is not None


def _checked(statement: Mapping[str, Any]) -> Mapping[str, Any]:
    unknown = set(statement) - _ELEMENTS
    if unknown or not {"Effect", "Action", "Resource"} <= set(statement) or statement["Effect"] not in ("Allow", "Deny"):
        raise ValueError(f"not an identity statement that is known here: {statement.get('Sid') or sorted(statement)}")
    for operator, keys in statement.get("Condition", {}).items():
        values = [str(v) for wanted in keys.values() for v in _list(wanted)]
        if operator not in _OPERATORS or any("${" in v for v in values):
            raise ValueError(f"condition not known here: {operator}")
        if operator == "Null" and not set(values) <= {"true", "false"}:
            raise ValueError("Null takes true or false")
    return statement


def _resource_matches(pattern: str, resource: str, context: Mapping[str, list[str]]) -> bool:
    """Compare with the variables filled in; a value is text, so a star in it is not a wildcard."""
    names = _VARIABLE.findall(pattern)
    if any(len(context.get(name.lower(), [])) != 1 for name in names):
        return False
    if any(set("*?") & set(context[name.lower()][0]) for name in names):
        return False
    return _arn_like(_VARIABLE.sub(lambda m: context[m[1].lower()][0], pattern), resource)


def _holds(operator: str, wanted: list[str], given: list[str] | None) -> bool:
    if operator == "Null":
        return (given is None) is (wanted[0] == "true")
    same = _like if operator.endswith("StringLike") else str.__eq__
    if operator.startswith("ForAllValues:"):
        return all(any(same(w, g) for w in wanted) for g in given or [])
    if given is None:
        return operator.endswith("IfExists")
    if len(given) != 1:
        raise ValueError(f"{operator} compares one value; several need a set operator")
    return any(same(w, given[0]) for w in wanted)


def _applies(statement: Mapping[str, Any], action: str, resource: str, context: Mapping[str, list[str]]) -> bool:
    return (any(_like(a.lower(), action.lower()) for a in _list(statement["Action"]))
            and any(_resource_matches(r, resource, context) for r in _list(statement["Resource"]))
            and all(_holds(operator, [str(v) for v in _list(wanted)], context.get(key.lower()))
                    for operator, keys in statement.get("Condition", {}).items() for key, wanted in keys.items()))


def _effects(policies: Iterable[Mapping[str, Any]], action: str, resource: str, context: Mapping[str, list[str]]) -> set[str]:
    statements = [_checked(s) for policy in policies for s in _list(policy["Statement"])]
    return {s["Effect"] for s in statements if _applies(s, action, resource, context)}


def decide(policies: Iterable[Mapping[str, Any]], action: str, resource: str = "*", context: Mapping[str, Any] | None = None,
           *, boundary: Mapping[str, Any] | None = None) -> str:
    """The decision for one action on one resource. ``context`` holds the condition keys of the request."""
    if not re.fullmatch(r"[a-z0-9-]+:[A-Za-z0-9]+", action):
        raise ValueError(f"not one action: {action}")
    if resource != "*" and not resource.startswith("arn:"):
        raise ValueError(f"not an ARN: {resource}")
    given = {key.lower(): [str(v) for v in _list(value)] for key, value in (context or {}).items()}
    found = [_effects(policies, action, resource, given)]
    if boundary is not None:
        found.append(_effects([boundary], action, resource, given))
    if any("Deny" in effects for effects in found):
        return EXPLICIT_DENY
    return ALLOWED if all("Allow" in effects for effects in found) else IMPLICIT_DENY
