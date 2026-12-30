"""Solace-AI Testing Library - Contract testing helpers.

The IF-20 file-based contracts (MVP-357) are at the end of this module: REST contracts under
``tests/contracts/<consumer>__<provider>/`` and event contracts under
``tests/contracts/events/<producer>__<consumer>/``, with ``verify_provider``, ``assert_request_matches``,
``verify_event_producer`` and ``verify_event_consumer``. Their mismatch messages name paths, keys and rules,
never the offending values, so a contract failure cannot copy message text or PHI into a test log.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, TYPE_CHECKING
from urllib.parse import parse_qs, quote, urlsplit
from uuid import UUID

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
import structlog

from solace_clinical import CATEGORIES, parse_escalation_reason
from solace_events.schemas import EVENT_REGISTRY, BaseEvent, deserialize_event

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = structlog.get_logger(__name__)


class HttpMethod(str, Enum):
    """HTTP methods for API contracts."""
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    PATCH = "PATCH"
    DELETE = "DELETE"


class ContractStatus(str, Enum):
    """Contract verification status."""
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class SchemaType(str, Enum):
    """Schema type identifiers."""
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    ARRAY = "array"
    OBJECT = "object"
    NULL = "null"


class FieldMatcher(BaseModel):
    """Matcher for validating field values."""
    field_type: SchemaType
    required: bool = True
    pattern: str | None = None
    min_value: float | None = None
    max_value: float | None = None
    min_length: int | None = None
    max_length: int | None = None
    enum_values: list[Any] | None = None
    nested_schema: dict[str, FieldMatcher] | None = None
    items_schema: FieldMatcher | None = None

    def validate(self, value: Any) -> tuple[bool, str | None]:
        if value is None:
            return (False, "Required field is null") if self.required else (True, None)
        if not self._check_type(value):
            return False, f"Expected {self.field_type}, got {type(value).__name__}"
        if self.pattern and isinstance(value, str) and not re.match(self.pattern, value):
            return False, f"Value does not match pattern: {self.pattern}"
        if self.min_value is not None and isinstance(value, (int, float)) and value < self.min_value:
            return False, f"Value {value} below minimum {self.min_value}"
        if self.max_value is not None and isinstance(value, (int, float)) and value > self.max_value:
            return False, f"Value {value} above maximum {self.max_value}"
        if self.min_length is not None and hasattr(value, "__len__") and len(value) < self.min_length:
            return False, f"Length {len(value)} below minimum {self.min_length}"
        if self.max_length is not None and hasattr(value, "__len__") and len(value) > self.max_length:
            return False, f"Length {len(value)} above maximum {self.max_length}"
        if self.enum_values is not None and value not in self.enum_values:
            return False, f"Value {value} not in allowed values: {self.enum_values}"
        return True, None

    def _check_type(self, value: Any) -> bool:
        checks = {
            SchemaType.STRING: lambda v: isinstance(v, str),
            SchemaType.INTEGER: lambda v: isinstance(v, int) and not isinstance(v, bool),
            SchemaType.NUMBER: lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
            SchemaType.BOOLEAN: lambda v: isinstance(v, bool),
            SchemaType.ARRAY: lambda v: isinstance(v, list),
            SchemaType.OBJECT: lambda v: isinstance(v, dict),
            SchemaType.NULL: lambda v: v is None,
        }
        return checks.get(self.field_type, lambda v: True)(value)


class ContractRequest(BaseModel):
    """API request specification."""
    method: HttpMethod
    path: str
    headers: dict[str, str] = Field(default_factory=dict)
    query_params: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] | None = None
    body_schema: dict[str, FieldMatcher] | None = None


class ContractResponse(BaseModel):
    """API response specification."""
    status: int
    headers: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] | None = None
    body_schema: dict[str, FieldMatcher] | None = None


class ContractDefinition(BaseModel):
    """API contract definition."""
    name: str
    description: str = ""
    consumer: str
    provider: str
    request: ContractRequest
    response: ContractResponse
    version: str = "1.0.0"
    tags: list[str] = Field(default_factory=list)

    def contract_id(self) -> str:
        data = f"{self.consumer}:{self.provider}:{self.request.method}:{self.request.path}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]


class EventContractDefinition(BaseModel):
    """Event schema contract definition."""
    name: str
    description: str = ""
    event_type: str
    producer: str
    consumer: str
    event_schema: dict[str, FieldMatcher]
    version: str = "1.0.0"
    topic: str = ""

    def contract_id(self) -> str:
        data = f"{self.producer}:{self.consumer}:{self.event_type}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]


class VerificationResult(BaseModel):
    """Result of contract verification."""
    contract_id: str
    contract_name: str
    status: ContractStatus = ContractStatus.PENDING
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    verified_at: datetime | None = None
    duration_ms: float = 0.0

    def is_successful(self) -> bool:
        return self.status == ContractStatus.PASSED


class ContractVerifier:
    """Verifier for contract compliance."""

    def __init__(self) -> None:
        self._results: list[VerificationResult] = []

    def verify_api_contract(self, contract: ContractDefinition, actual_response: dict[str, Any]) -> VerificationResult:
        start = time.monotonic()
        result = VerificationResult(contract_id=contract.contract_id(), contract_name=contract.name)
        actual_status = actual_response.get("status", 0)
        if actual_status != contract.response.status:
            result.errors.append(f"Status mismatch: expected {contract.response.status}, got {actual_status}")
        if contract.response.body_schema:
            actual_body = actual_response.get("body", actual_response.get("json", {}))
            result.errors.extend(self._validate_schema(actual_body, contract.response.body_schema))
        for header, expected in contract.response.headers.items():
            actual_headers = actual_response.get("headers", {})
            if header not in actual_headers:
                result.warnings.append(f"Missing header: {header}")
            elif actual_headers[header] != expected:
                result.errors.append(f"Header mismatch for {header}: expected {expected}, got {actual_headers[header]}")
        result.status = ContractStatus.PASSED if not result.errors else ContractStatus.FAILED
        result.verified_at = datetime.now(timezone.utc)
        result.duration_ms = (time.monotonic() - start) * 1000
        self._results.append(result)
        return result

    def verify_event_contract(self, contract: EventContractDefinition, event_data: dict[str, Any]) -> VerificationResult:
        start = time.monotonic()
        result = VerificationResult(contract_id=contract.contract_id(), contract_name=contract.name)
        result.errors.extend(self._validate_schema(event_data, contract.event_schema))
        result.status = ContractStatus.PASSED if not result.errors else ContractStatus.FAILED
        result.verified_at = datetime.now(timezone.utc)
        result.duration_ms = (time.monotonic() - start) * 1000
        self._results.append(result)
        return result

    def _validate_schema(self, data: dict[str, Any], schema: dict[str, FieldMatcher], path: str = "") -> list[str]:
        errors = []
        for field_name, matcher in schema.items():
            field_path = f"{path}.{field_name}" if path else field_name
            value = data.get(field_name)
            valid, error = matcher.validate(value)
            if not valid:
                errors.append(f"{field_path}: {error}")
            if matcher.nested_schema and value is not None and isinstance(value, dict):
                errors.extend(self._validate_schema(value, matcher.nested_schema, field_path))
            if matcher.items_schema and value is not None and isinstance(value, list):
                for i, item in enumerate(value):
                    valid, error = matcher.items_schema.validate(item)
                    if not valid:
                        errors.append(f"{field_path}[{i}]: {error}")
        return errors

    def get_results(self) -> list[VerificationResult]:
        return self._results.copy()

    def clear_results(self) -> None:
        self._results.clear()

    def get_summary(self) -> dict[str, Any]:
        passed = sum(1 for r in self._results if r.status == ContractStatus.PASSED)
        failed = sum(1 for r in self._results if r.status == ContractStatus.FAILED)
        return {"total": len(self._results), "passed": passed, "failed": failed}


class ContractRegistry:
    """Registry for managing contracts."""

    def __init__(self) -> None:
        self._api_contracts: dict[str, ContractDefinition] = {}
        self._event_contracts: dict[str, EventContractDefinition] = {}

    def register_api_contract(self, contract: ContractDefinition) -> str:
        contract_id = contract.contract_id()
        self._api_contracts[contract_id] = contract
        logger.info("Registered API contract", id=contract_id, name=contract.name)
        return contract_id

    def register_event_contract(self, contract: EventContractDefinition) -> str:
        contract_id = contract.contract_id()
        self._event_contracts[contract_id] = contract
        logger.info("Registered event contract", id=contract_id, name=contract.name)
        return contract_id

    def get_api_contract(self, contract_id: str) -> ContractDefinition | None:
        return self._api_contracts.get(contract_id)

    def get_event_contract(self, contract_id: str) -> EventContractDefinition | None:
        return self._event_contracts.get(contract_id)

    def get_contracts_for_consumer(self, consumer: str) -> list[ContractDefinition]:
        return [c for c in self._api_contracts.values() if c.consumer == consumer]

    def get_contracts_for_provider(self, provider: str) -> list[ContractDefinition]:
        return [c for c in self._api_contracts.values() if c.provider == provider]

    def export_contracts(self) -> dict[str, Any]:
        return {
            "api_contracts": [c.model_dump() for c in self._api_contracts.values()],
            "event_contracts": [c.model_dump() for c in self._event_contracts.values()],
        }


class ConsumerContractTest:
    """Consumer-driven contract test helper."""

    def __init__(self, consumer: str, registry: ContractRegistry | None = None) -> None:
        self.consumer = consumer
        self.registry = registry or ContractRegistry()
        self.verifier = ContractVerifier()

    def expect_request(self, provider: str, method: HttpMethod, path: str,
                       response_status: int = 200, response_body: dict[str, Any] | None = None) -> ContractDefinition:
        contract = ContractDefinition(
            name=f"{self.consumer} -> {provider}: {method.value} {path}",
            consumer=self.consumer, provider=provider,
            request=ContractRequest(method=method, path=path),
            response=ContractResponse(status=response_status, body=response_body),
        )
        self.registry.register_api_contract(contract)
        return contract

    def verify_all(self, provider_responses: dict[str, dict[str, Any]]) -> list[VerificationResult]:
        results = []
        for contract_id, contract in self.registry._api_contracts.items():
            if contract.consumer == self.consumer:
                response = provider_responses.get(contract_id, {"status": 0})
                results.append(self.verifier.verify_api_contract(contract, response))
        return results


class ProviderContractTest:
    """Provider contract verification helper."""

    def __init__(self, provider: str, registry: ContractRegistry | None = None) -> None:
        self.provider = provider
        self.registry = registry or ContractRegistry()
        self.verifier = ContractVerifier()
        self._state_handlers: dict[str, Callable[[], None]] = {}

    def given_state(self, state: str, handler: Callable[[], None]) -> None:
        self._state_handlers[state] = handler

    def verify_contract(self, contract: ContractDefinition, api_client: Any) -> VerificationResult:
        """Verify a contract against an actual API response.

        Args:
            contract: The contract definition to verify.
            api_client: An object with a ``request`` method that accepts
                ``method``, ``url``, ``headers``, ``params``, and ``json_data``
                keyword arguments and returns a dict with ``status``, ``headers``,
                and ``json``/``body`` keys.  Both sync and async callables are
                supported.
        """
        import asyncio

        start = time.monotonic()
        result = VerificationResult(
            contract_id=contract.contract_id(), contract_name=contract.name,
        )
        if api_client is None:
            result.status = ContractStatus.PASSED
            result.verified_at = datetime.now(timezone.utc)
            result.duration_ms = (time.monotonic() - start) * 1000
            return result
        try:
            request_kwargs: dict[str, Any] = {
                "method": contract.request.method.value,
                "url": contract.request.path,
                "headers": contract.request.headers or None,
                "params": contract.request.query_params or None,
                "json_data": contract.request.body,
            }
            response = api_client.request(**request_kwargs)
            if asyncio.iscoroutine(response):
                response = asyncio.get_event_loop().run_until_complete(response)
            result = self.verifier.verify_api_contract(contract, response)
        except Exception as e:
            result.errors.append(f"Provider verification failed: {e}")
            result.status = ContractStatus.FAILED
            result.verified_at = datetime.now(timezone.utc)
            result.duration_ms = (time.monotonic() - start) * 1000
            logger.error("provider_contract_verification_error", contract=contract.name, error=str(e))
        return result

    def verify_all_consumer_contracts(self, api_client: Any) -> list[VerificationResult]:
        return [self.verify_contract(c, api_client) for c in self.registry.get_contracts_for_provider(self.provider)]


# ---------------------------------------------------------------------------------------------------------------
# IF-20: file-based contracts (MVP-357, WS-05.7)
#
# REST: tests/contracts/<consumer>__<provider>/<interaction>.json. The consumer workstream writes the file, its
# suite calls assert_request_matches on the request it builds, and the provider's suite calls verify_provider
# against its real FastAPI app. Events: tests/contracts/events/<producer>__<consumer>/<event_type>.json. The
# example is a real BaseEvent.to_dict() output; producers call verify_event_producer on their real event and
# consumers call verify_event_consumer with their real handler. The protocol is in tests/contracts/README.md.
# ---------------------------------------------------------------------------------------------------------------

_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_RULE_PATH = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\[\*\])?(\.[A-Za-z_][A-Za-z0-9_]*(\[\*\])?)*$")
_RULE_KINDS = frozenset({"categories", "uuid", "escalation_reason"})
_EQUALS = "equals:"
_UUID_TEXT = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_METHODS = frozenset(m.value for m in HttpMethod)
_MISSING = object()


def _unfilled(path: str, *sources: Mapping[str, Any] | None) -> list[str]:
    """The ``{name}`` placeholders of ``path`` that no source gives a non-empty value."""
    return [name for name in _PLACEHOLDER.findall(path)
            if all(not isinstance(source, Mapping) or source.get(name) in (None, "") for source in sources)]


class ContractFileRequest(BaseModel):
    """The request half of a REST contract file: what the consumer sends.

    ``path_example`` gives the provider check a value for each ``{name}`` placeholder (``body_example`` is the
    fallback, for routes that also carry the id in the body), so a body-less GET or DELETE keeps
    ``body_example`` null. ``query_example`` holds the query parameters; ``path`` never carries a query string.
    Every placeholder must have a value at load time.
    """
    model_config = ConfigDict(extra="forbid")
    method: str
    path: str
    headers_required: list[str] = Field(default_factory=list)
    # a list for a route whose body is a JSON array (/batch): never empty, or it would pin nothing
    body_example: dict[str, Any] | Annotated[list[dict[str, Any]], Field(min_length=1)] | None = None
    path_example: dict[str, StrictStr | StrictInt] | None = None
    query_example: dict[str, StrictStr | StrictInt | StrictFloat | StrictBool] | None = None

    @field_validator("path_example", "query_example")
    @classmethod
    def _no_blank_entries(cls, value: dict[str, Any] | None, info: ValidationInfo) -> dict[str, Any] | None:
        for key, item in (value or {}).items():
            if not key.strip():
                raise ValueError(f"{info.field_name} has a blank key")
            if isinstance(item, str) and not item.strip():
                raise ValueError(f"{info.field_name} value for {key} is blank")
        return value

    @model_validator(mode="after")
    def _placeholders_have_values(self) -> ContractFileRequest:
        names = set(_PLACEHOLDER.findall(self.path))
        stray = sorted(set(self.path_example or {}) - names)
        if stray:
            raise ValueError(f"path_example key(s) {', '.join(stray)} name no placeholder in path")
        missing = _unfilled(self.path, self.path_example, self.body_example)
        if missing:
            raise ValueError(f"path placeholder(s) {', '.join(missing)} have no value in path_example or body_example")
        return self

    @field_validator("method")
    @classmethod
    def _known_method(cls, value: str) -> str:
        if value.upper() not in _METHODS:
            raise ValueError(f"method must be one of {sorted(_METHODS)}")
        return value.upper()

    @field_validator("path")
    @classmethod
    def _path_template(cls, value: str) -> str:
        if not value.startswith("/") or any(c in value for c in "?#"):
            raise ValueError("path must start with '/' and carry no query string or fragment")
        if any(c in _PLACEHOLDER.sub("", value) for c in "{}"):
            raise ValueError("path placeholders must look like {name}")
        return value


class ContractFileResponse(BaseModel):
    """The response half of a REST contract file: the status and a JSON Schema (draft 2020-12) for the body."""
    model_config = ConfigDict(extra="forbid")
    status: int = Field(ge=100, le=599)
    body_schema: dict[str, Any]

    @field_validator("body_schema")
    @classmethod
    def _valid_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            Draft202012Validator.check_schema(value)
        except SchemaError as exc:
            where = "/".join(str(p) for p in exc.absolute_path) or "$"
            raise ValueError(f"body_schema is not a valid draft 2020-12 schema at {where} ({exc.validator})") from None
        return value


class ContractFile(BaseModel):
    """A REST contract file: ``tests/contracts/<consumer>__<provider>/<interaction>.json``."""
    model_config = ConfigDict(extra="forbid")
    consumer: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    interaction: str = Field(min_length=1)
    request: ContractFileRequest
    response: ContractFileResponse


class EventContract(BaseModel):
    """An event contract file: ``tests/contracts/events/<producer>__<consumer>/<event_type>.json``.

    ``rules`` maps a dotted path (``metadata.source_service``; ``[*]`` iterates a list, as in
    ``risk_factors[*].evidence``) to one rule:

    - ``categories``: the value, or every item of a list value, is a code in ``solace_clinical.CATEGORIES``;
    - ``uuid``: the value is a UUID string in the canonical hyphenated form (bare hex, braces and ``urn:uuid:``
      are refused, though pydantic's UUID type accepts them);
    - ``equals:<json literal>``: the value equals the literal, JSON type included (``true`` is not ``1``);
    - ``escalation_reason``: the value is ``"unspecified"`` or ``solace_clinical.parse_escalation_reason``
      accepts it (IF-06's ``auto|manual:<LEVEL>[:codes]``, crisis-review F10).
    """
    model_config = ConfigDict(extra="forbid")
    consumer: str = Field(min_length=1)
    producer: str = Field(min_length=1)
    event_type: str = Field(min_length=1)
    example: dict[str, Any]
    rules: dict[str, str] = Field(default_factory=dict)

    @field_validator("rules")
    @classmethod
    def _known_rules(cls, value: dict[str, str]) -> dict[str, str]:
        for path, rule in value.items():
            if not _RULE_PATH.match(path):
                raise ValueError(f"rule path {path!r} is not a dotted path")
            if rule.startswith(_EQUALS):
                try:
                    json.loads(rule[len(_EQUALS):])
                except ValueError:
                    raise ValueError(f"rule for {path!r}: equals needs a JSON literal") from None
            elif rule not in _RULE_KINDS:
                raise ValueError(f"rule for {path!r} is not one of {sorted(_RULE_KINDS)} or equals:<json literal>")
        return value


def _label(contract: ContractFile) -> str:
    return f"{contract.consumer}__{contract.provider}/{contract.interaction}"


def _report(title: str, errors: list[str]) -> str:
    return title + "\n" + "\n".join(f"  - {error}" for error in errors)


def _loc(parts: Any) -> str:
    out = ""
    for part in parts:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out


def _schema_errors(exc: ValidationError) -> list[str]:
    """Pydantic errors as ``<path>: <error type> (schema)``; the input values are never included."""
    return [f"{_loc(e['loc']) or '$'}: {e['type']} (schema)"
            for e in exc.errors(include_url=False, include_input=False, include_context=False)]


def _short(service: str) -> str:
    return service.removesuffix("-service")


def _json_files(contracts_dir: Path, *, skip_events: bool) -> list[Path]:
    root = Path(contracts_dir)
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*.json")
                  if not p.name.endswith(".schema.json")
                  and not (skip_events and "events" in p.relative_to(root).parts[:-1]))


def _file_errors(exc: ValidationError) -> list[str]:
    """Like ``_schema_errors``, plus the text of this module's own contract-file validators (``value_error``).

    Those texts name keys, placeholders and rules from the file, never a value, and tell the file's writer what
    to fix (for example a path placeholder with no value).
    """
    return [f"{_loc(e['loc']) or '$'}: {e['msg'] if e['type'] == 'value_error' else e['type']} (schema)"
            for e in exc.errors(include_url=False, include_input=False, include_context=False)]


def _load_file(path: Path, model: type[BaseModel]) -> Any:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: not a JSON file") from exc
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"{path}: not a valid {model.__name__}: {'; '.join(_file_errors(exc))}") from exc


def _check_pair_directory(path: Path, first: str, second: str) -> None:
    """A file under a ``<a>__<b>`` directory must name that pair (``-service`` suffixes ignored)."""
    pair = path.parent.name
    if "__" in pair and pair != f"{_short(first)}__{_short(second)}":
        raise ValueError(f"{path}: directory {pair} does not match {first}__{second}")


def load_contracts(contracts_dir: Path) -> list[ContractFile]:
    """Load every REST contract file under ``contracts_dir``, recursively, sorted by path.

    ``events/`` subtrees and ``*.schema.json`` files are skipped. A missing directory loads as ``[]``.
    """
    contracts = []
    for path in _json_files(contracts_dir, skip_events=True):
        contract = _load_file(path, ContractFile)
        _check_pair_directory(path, contract.consumer, contract.provider)
        contracts.append(contract)
    return contracts


def load_event_contracts(contracts_dir: Path) -> list[EventContract]:
    """Load every event contract file under ``contracts_dir`` (recursively), sorted by path."""
    contracts = []
    for path in _json_files(contracts_dir, skip_events=False):
        contract = _load_file(path, EventContract)
        _check_pair_directory(path, contract.producer, contract.consumer)
        if path.name != f"{contract.event_type}.json":
            raise ValueError(f"{path}: an event contract file is named <event_type>.json")
        contracts.append(contract)
    return contracts


# --- REST: provider side ---------------------------------------------------------------------------------------


def _fill_path(request: ContractFileRequest) -> tuple[str, list[str]]:
    """Fill ``{name}`` placeholders from ``path_example``, then ``body_example``; return the path and the names
    with no value (the model already refuses those at load; this is the provider check's own guard)."""
    sources = (request.path_example, request.body_example)
    missing = _unfilled(request.path, *sources)
    if missing:
        return request.path, missing

    def value(name: str) -> Any:
        return next(s[name] for s in sources if isinstance(s, Mapping) and s.get(name) not in (None, ""))

    return _PLACEHOLDER.sub(lambda m: quote(str(value(m.group(1))), safe=""), request.path), []


def _body_violation(error: Any) -> str:
    where = "body" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in error.absolute_path)
    if error.validator == "required":
        return f"{where}: {error.message}"  # names a property from the schema, never an instance value
    return f"{where}: fails {error.validator!r}"


async def _exercise(client: httpx.AsyncClient, contract: ContractFile, headers: dict[str, str]) -> list[str]:
    path, missing = _fill_path(contract.request)
    if missing:
        return [f"request: path placeholder(s) {', '.join(missing)} have no value in path_example or body_example"]
    kwargs: dict[str, Any] = {"headers": headers}
    if contract.request.query_example:
        kwargs["params"] = contract.request.query_example
    if contract.request.body_example is not None:
        kwargs["json"] = contract.request.body_example
    try:
        response = await client.request(contract.request.method, path, **kwargs)
    except Exception as exc:  # the provider raised; record the type only, its message may carry values
        logger.warning("contract_provider_raised", contract=_label(contract), error_type=type(exc).__name__)
        return [f"the app raised {type(exc).__name__}"]
    if response.status_code != contract.response.status:
        return [f"expected status {contract.response.status}, got {response.status_code}"]
    if response.content:
        try:
            body = response.json()
        except ValueError:
            return ["body: not JSON"]
    else:
        body = None
    validator = Draft202012Validator(contract.response.body_schema)
    violations = sorted(validator.iter_errors(body), key=lambda e: [str(p) for p in e.absolute_path])
    return [_body_violation(e) for e in violations]


async def _exercise_all(app: Any, contracts: list[ContractFile],
                        headers: list[dict[str, str]]) -> list[tuple[list[str], float]]:
    outcomes = []
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        for contract, contract_headers in zip(contracts, headers):
            start = time.monotonic()
            errors = await _exercise(client, contract, contract_headers)
            outcomes.append((errors, (time.monotonic() - start) * 1000))
    return outcomes


def verify_provider(app: FastAPI, contracts_dir: Path, *,
                    auth_headers: Callable[[str], dict]) -> list[VerificationResult]:
    """Drive ``app`` with every REST contract under ``contracts_dir``; return one passed result per contract.

    Synchronous: the requests run through ``httpx.ASGITransport`` in a private event loop on a worker thread,
    so this works from sync tests and from inside a running loop (async tests). ``auth_headers(consumer)``
    supplies each request's headers; ``{name}`` path placeholders are filled from ``path_example``, then
    ``body_example``; ``query_example`` is sent as the query string, and a null ``body_example`` sends no body. Raises
    AssertionError listing every mismatch (status, JSON-Schema path and validator, never values), and when
    the directory holds no contract file at all. The app runs on that private loop, so it must not hold
    objects bound to the caller's loop (an asyncpg pool, for example); in-memory fakes are fine.
    """
    contracts = load_contracts(Path(contracts_dir))
    if not contracts:
        raise AssertionError(f"no contract files under {contracts_dir}")
    headers = [dict(auth_headers(c.consumer)) for c in contracts]
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="contract-provider") as pool:
        outcomes = pool.submit(asyncio.run, _exercise_all(app, contracts, headers)).result()
    results, problems = [], []
    for contract, (errors, duration_ms) in zip(contracts, outcomes):
        results.append(VerificationResult(
            contract_id=_label(contract), contract_name=contract.interaction, errors=errors,
            status=ContractStatus.FAILED if errors else ContractStatus.PASSED,
            verified_at=datetime.now(timezone.utc), duration_ms=duration_ms))
        problems += [f"{_label(contract)}: {error}" for error in errors]
    if problems:
        raise AssertionError(_report("the provider does not satisfy its consumers' contracts:", problems))
    return results


# --- REST: consumer side ---------------------------------------------------------------------------------------


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _decode_body(raw: Any) -> Any:
    if isinstance(raw, (bytes, bytearray, str)):
        if not raw:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return _MISSING
    return raw


def _query_values(value: Any) -> list[str]:
    items = value if isinstance(value, (list, tuple)) else [value]
    return ["" if item is None else str(item) for item in items]


def _request_parts(request: httpx.Request | Mapping[str, Any]
                   ) -> tuple[str, str, dict[str, Any], Any, dict[str, list[str]]]:
    """``(method, path, headers, body, query)``; the query merges the path's or URL's query string and ``params``."""
    if isinstance(request, httpx.Request):
        query = {key: request.url.params.get_list(key) for key in request.url.params.keys()}
        return request.method, request.url.path, dict(request.headers), _decode_body(request.content), query
    if isinstance(request, Mapping):
        target = urlsplit(str(request.get("path") or request.get("url", "")))
        query = parse_qs(target.query, keep_blank_values=True)
        for key, value in dict(request.get("params") or {}).items():
            query.setdefault(str(key), []).extend(_query_values(value))
        body = request["json"] if "json" in request else _decode_body(request.get("body", request.get("content")))
        return str(request.get("method", "")), target.path, dict(request.get("headers") or {}), body, query
    raise TypeError(f"request must be an httpx.Request or a mapping, got {type(request).__name__}")


def _path_pattern(template: str) -> re.Pattern[str]:
    parts = re.split(r"(\{[A-Za-z_][A-Za-z0-9_]*\})", template)
    return re.compile("".join("[^/]+" if _PLACEHOLDER.fullmatch(p) else re.escape(p) for p in parts))


def _object_errors(where: str, body: Any, example: Mapping[str, Any]) -> list[str]:
    """What ``body`` lacks of the object ``example``: every key with the same JSON type, a null one with any."""
    if not isinstance(body, Mapping):
        return [f"{where}: not a JSON object"]
    errors = []
    for key, expected in example.items():
        if key not in body:
            errors.append(f"{where}.{key}: missing")
        elif expected is not None and _json_type(body[key]) != _json_type(expected):
            errors.append(f"{where}.{key}: expected a JSON {_json_type(expected)}, got {_json_type(body[key])}")
    return errors


def assert_request_matches(contract: ContractFile | Mapping[str, Any],
                           request: httpx.Request | Mapping[str, Any]) -> None:
    """Check a consumer's request against its contract; raise AssertionError listing every mismatch.

    ``contract`` may be a ``ContractFile`` or the raw ``json.loads`` dict of the file. ``request`` may be an
    ``httpx.Request`` or a mapping with ``method``, ``path`` (or ``url``, either may carry a query string),
    ``params``, ``headers`` and ``json`` (or ``body``). Checks: the method; the path against the template
    (``{name}`` matches any one non-empty segment, whatever ``path_example`` says); every ``headers_required``
    header present and non-empty (names case-insensitive); every ``query_example`` key present in the query
    with a non-empty value; every ``body_example`` key present with the same JSON type (a null example value
    accepts any type; a null ``body_example`` checks no body). A list ``body_example`` asks for a non-empty JSON
    array whose items each have every key that all example items have, typed as in the first one; how many items
    there are is free. Extra body keys and query keys are allowed.
    """
    if not isinstance(contract, ContractFile):
        contract = ContractFile.model_validate(contract)
    method, path, headers, body, query = _request_parts(request)
    errors = []
    if method.upper() != contract.request.method:
        errors.append(f"method: expected {contract.request.method}")
    if not _path_pattern(contract.request.path).fullmatch(path):
        errors.append(f"path: does not match the template {contract.request.path}")
    present = {str(k).lower(): v for k, v in headers.items()}
    for name in contract.request.headers_required:
        if not str(present.get(name.lower()) or "").strip():
            errors.append(f"header {name}: missing or empty")
    for name in contract.request.query_example or {}:
        if not any(value.strip() for value in query.get(name, [])):
            errors.append(f"query {name}: missing or empty")
    example = contract.request.body_example
    if isinstance(example, list):
        shared = {key: value for key, value in example[0].items() if all(key in item for item in example)}
        if not isinstance(body, list) or not body:
            errors.append("body: not a JSON array with items")
        else:
            for number, item in enumerate(body):
                errors += _object_errors(f"body[{number}]", item, shared)
    elif example is not None:
        errors += _object_errors("body", body, example)
    if errors:
        raise AssertionError(_report(f"{_label(contract)}: the request does not match the contract:", errors))


# --- events ----------------------------------------------------------------------------------------------------


def _rule_kind(rule: str) -> str:
    return "equals" if rule.startswith(_EQUALS) else rule


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _check_value(where: str, value: Any, rule: str) -> list[str]:
    kind = _rule_kind(rule)
    if kind == "categories":
        if isinstance(value, list):
            return [f"{where}[{n}]: not a risk category code (rule categories)"
                    for n, item in enumerate(value) if not (isinstance(item, str) and item in CATEGORIES)]
        if isinstance(value, str) and value in CATEGORIES:
            return []
        return [f"{where}: not a risk category code (rule categories)"]
    if kind == "uuid":
        ok = isinstance(value, str) and bool(_UUID_TEXT.match(value))
        return [] if ok else [f"{where}: not a UUID (rule uuid)"]
    if kind == "escalation_reason":
        ok = isinstance(value, str) and (value == "unspecified" or parse_escalation_reason(value) is not None)
        return [] if ok else [
            f"{where}: not 'unspecified' or an auto|manual:<LEVEL>[:codes] reason (rule escalation_reason)"]
    literal = rule[len(_EQUALS):]
    try:
        ok = _canonical(value) == _canonical(json.loads(literal))
    except (TypeError, ValueError):
        ok = False
    return [] if ok else [f"{where}: must equal {literal} (rule equals)"]


def _apply_rule(data: Any, path: str, rule: str) -> tuple[list[str], int]:
    """Errors of one rule over ``data`` and the number of values it checked."""
    segments = path.split(".")
    kind = _rule_kind(rule)
    errors: list[str] = []
    checked = 0

    def walk(node: Any, index: int, here: str) -> None:
        nonlocal checked
        segment = segments[index]
        star = segment.endswith("[*]")
        key = segment[:-3] if star else segment
        here = f"{here}.{key}" if here else key
        if not isinstance(node, Mapping) or key not in node:
            errors.append(f"{here}: missing (rule {kind})")
            return
        targets = [(here, node[key])]
        if star:
            if not isinstance(node[key], list):
                errors.append(f"{here}: not a list (rule {kind})")
                return
            targets = [(f"{here}[{n}]", item) for n, item in enumerate(node[key])]
        for where, value in targets:
            if index + 1 < len(segments):
                walk(value, index + 1, where)
            else:
                checked += 1
                errors.extend(_check_value(where, value, rule))

    walk(data, 0, "")
    return errors, checked


def _rule_errors(contract: EventContract, data: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for path, rule in contract.rules.items():
        errors.extend(_apply_rule(data, path, rule)[0])
    return errors


def _key_names(keys: set[str]) -> str:
    names = sorted(k for k in keys if isinstance(k, str) and _IDENTIFIER.match(k))
    others = len(keys) - len(names)
    return ", ".join(names + ([f"{others} non-identifier key(s)"] if others else [])) or "none"


def _registry_class(contract: EventContract) -> tuple[type[BaseEvent] | None, list[str]]:
    cls = EVENT_REGISTRY.get(contract.event_type)
    if cls is None:
        return None, [f"event_type: {contract.event_type!r} is not in solace_events EVENT_REGISTRY"]
    return cls, []


def validate_event_contract(contract: EventContract) -> list[str]:
    """Errors of the contract itself; ``[]`` when the example is valid and every rule holds on it.

    The example must validate as the ``EVENT_REGISTRY`` class of ``event_type``, be exactly that model's
    ``to_dict()`` output (so it is a real event, not a hand-written approximation), and satisfy every rule;
    a rule whose path matches nothing in the example is an error, so no rule is vacuous.
    """
    cls, errors = _registry_class(contract)
    if cls is None:
        return errors
    if contract.example.get("event_type") != contract.event_type:
        errors.append("event_type: the example's event_type is not the contract's")
    try:
        canonical = cls.model_validate(contract.example).to_dict()
    except ValidationError as exc:
        errors.extend(_schema_errors(exc))
    else:
        differs = {k for k in set(canonical) | set(contract.example)
                   if canonical.get(k, _MISSING) != contract.example.get(k, _MISSING)}
        if differs:
            errors.append(f"$: the example is not {cls.__name__}.to_dict() output (differs at: {_key_names(differs)})")
    for path, rule in contract.rules.items():
        rule_errors, checked = _apply_rule(contract.example, path, rule)
        errors.extend(rule_errors)
        if not rule_errors and checked == 0:
            errors.append(f"{path}: the rule matches no value in the example (rule {_rule_kind(rule)})")
    return errors


def _json_default(value: Any) -> Any:
    if isinstance(value, (UUID, Decimal)):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(type(value).__name__)


def verify_event_producer(contract: EventContract, produced: BaseEvent | Mapping[str, Any]) -> list[str]:
    """Errors of a producer's real event against its contract; ``[]`` when it satisfies the contract.

    Checks: the same ``event_type``; the event validates as the ``EVENT_REGISTRY`` class; every rule holds; the
    top-level key set equals the example's (catches a renamed or dropped field). Messages never echo values.
    """
    if isinstance(produced, BaseEvent):
        data = produced.to_dict()
    elif isinstance(produced, Mapping):
        try:
            data = json.loads(json.dumps(dict(produced), default=_json_default))
        except (TypeError, ValueError):
            return ["$: the produced event is not JSON-serialisable"]
    else:
        return [f"$: expected a BaseEvent or a mapping, got {type(produced).__name__}"]
    cls, errors = _registry_class(contract)
    if data.get("event_type") != contract.event_type:
        errors.append(f"event_type: is not the contract's {contract.event_type!r}")
    if cls is not None:
        try:
            cls.model_validate(data)
        except ValidationError as exc:
            errors.extend(_schema_errors(exc))
    missing, unexpected = set(contract.example) - set(data), set(data) - set(contract.example)
    if missing or unexpected:
        errors.append(f"$: top-level keys differ from the contract example "
                      f"(missing: {_key_names(missing)}; unexpected: {_key_names(unexpected)})")
    errors.extend(_rule_errors(contract, data))
    return errors


async def verify_event_consumer(contract: EventContract,
                                handler: Callable[[BaseEvent], Awaitable[None]]) -> None:
    """Deliver the contract's example to a consumer's real handler, as the consumer would receive it.

    The contract must be valid (``validate_event_contract``), else AssertionError. The example goes through a
    JSON round trip and ``solace_events.schemas.deserialize_event``, then ``await handler(event)``; whatever
    the handler raises propagates. The caller asserts the handler's effects.
    """
    errors = validate_event_contract(contract)
    if errors:
        raise AssertionError(_report(
            f"event contract {contract.producer}__{contract.consumer}/{contract.event_type} is invalid:", errors))
    event = deserialize_event(json.loads(json.dumps(contract.example)))
    if event is None:  # pragma: no cover - validate_event_contract already resolved the class
        raise AssertionError(f"{contract.event_type!r} did not deserialize")
    outcome = handler(event)
    if inspect.isawaitable(outcome):
        await outcome
