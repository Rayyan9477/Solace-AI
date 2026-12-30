"""
Solace-AI Shared Infrastructure - Unified LLM Client.
Unified LLM gateway for all services. D-04: ``LLM_PROVIDER=bedrock`` (Anthropic models
through the AWS Bedrock Converse API) is the only route allowed in strict environments;
``LLM_PROVIDER=portkey`` is for development and test with synthetic data only.
"""
from __future__ import annotations
import asyncio
import contextvars
import functools
import inspect
import os
import re
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Literal
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

logger = structlog.get_logger(__name__)


class LLMConfigurationError(Exception):
    """Raised when the LLM client cannot be configured in a strict environment."""


class LLMUnavailableError(Exception):
    """Raised by generate() when no usable LLM completion can be produced (IF-15).

    ``reason`` is one of not_configured, disabled, timeout, provider_error, setting_refused, empty_response,
    truncated (the reply was cut) and stopped (a filter, a refusal or an unknown reason ended it).
    The message never carries prompt, response or provider error text.

    ``partial_text`` is what the model had written when its reply was truncated or stopped. It is no answer: never show,
    store or log it. It is there for a caller that looks for a risk, because a risk that it names already counts.
    """

    def __init__(self, reason: str, service: str = "unknown", partial_text: str = "") -> None:
        self.reason = reason
        self.service = service
        self.partial_text = partial_text
        super().__init__(f"LLM unavailable ({reason})")


@dataclass(frozen=True)
class LLMResult:
    """Outcome of generate_with_fallback: text plus whether it is a degraded fallback."""

    text: str
    degraded: bool
    provider: str


def _default_client_factory(**kwargs: Any) -> Any:
    """Build the Portkey async client; imports portkey_ai lazily (ImportError propagates)."""
    from portkey_ai import AsyncPortkey
    return AsyncPortkey(**kwargs)


def _default_bedrock_client_factory(*, region_name: str, endpoint_url: str | None, config: Any) -> Any:
    """Build the botocore bedrock-runtime client; imports boto3 lazily (ImportError propagates).

    Credentials are never passed: boto3's default chain resolves the instance role
    (or AWS_PROFILE in local development).
    """
    import boto3
    return boto3.session.Session().client(
        "bedrock-runtime", region_name=region_name, endpoint_url=endpoint_url, config=config
    )

class LLMClientSettings(BaseSettings):
    """
    Unified LLM client configuration (Bedrock Converse or Portkey Gateway).

    Environment variables use the LLM_ prefix for shared configuration.
    Services can override with service-specific prefixes.
    """
    provider: Literal["bedrock", "portkey"] = Field(default="portkey")
    portkey_api_key: SecretStr = Field(default=SecretStr(""))
    portkey_gateway_url: str = Field(default="https://api.portkey.ai/v1")
    primary_provider: str = Field(default="anthropic")
    primary_model: str = Field(default="claude-sonnet-4-20250514")
    fallback_provider: str = Field(default="openai")
    fallback_model: str = Field(default="gpt-4o")
    anthropic_api_key: SecretStr = Field(default=SecretStr(""))
    openai_api_key: SecretStr = Field(default=SecretStr(""))
    phi_egress_approved: bool = Field(default=False)
    azure_api_key: SecretStr = Field(default=SecretStr(""))
    azure_endpoint: str = Field(default="")
    max_tokens: int = Field(default=1024)
    temperature: float = Field(default=0.7)
    retry_attempts: int = Field(default=3)
    timeout_seconds: int = Field(default=30)
    enable_caching: bool = Field(default=False)
    cache_mode: str = Field(default="simple")
    enable_fallback: bool = Field(default=False)
    enable_load_balancing: bool = Field(default=False)
    load_balance_weight_primary: float = Field(default=0.7)
    trace_id_prefix: str = Field(default="solace")
    # The calling service's own environment (for example THERAPY_ENVIRONMENT). A service is strict when its own
    # environment OR the bare ENVIRONMENT is staging/production (IF-01), so services pass it here; None means
    # only ENVIRONMENT decides.
    service_environment: str | None = Field(default=None)
    # hide_input_in_errors: a refused setting must not echo the raw input (API keys) into the error.
    model_config = SettingsConfigDict(
        env_prefix="LLM_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def _refuse_unsafe_caching(self) -> "LLMClientSettings":
        """MVP-056 (D-04): never a semantic cache; no caching in strict environments or on Bedrock."""
        problems: list[str] = []
        if self.cache_mode != "simple":
            problems.append("LLM_CACHE_MODE must be 'simple': a semantic cache is never used (MVP-056)")
        if self.enable_caching and self.is_strict():
            problems.append("LLM_ENABLE_CACHING must be false in strict environments (MVP-056, D-04)")
        if self.enable_caching and self.provider == "bedrock":
            problems.append(
                "LLM_ENABLE_CACHING must be false with LLM_PROVIDER=bedrock: the Bedrock route never caches (D-04)"
            )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def is_strict(self) -> bool:
        """Strict when the service's own environment or the bare ENVIRONMENT is staging/production (IF-01)."""
        from solace_infrastructure.runtime import is_strict_environment

        own = self.service_environment
        return is_strict_environment() or (own is not None and is_strict_environment(own))


class BedrockSettings(BaseSettings):
    """AWS Bedrock Converse settings (D-04), read from the process environment only.

    ``BEDROCK_MODEL_ID`` has no default: it is chosen at deploy time. ``BEDROCK_ENDPOINT_URL``
    points at the fake LLM in test and E2E only and is refused in strict environments.

    The defaults send what every present Anthropic model takes: no sampling setting and no effort (WS-09.F7).
    ``BEDROCK_SEND_TEMPERATURE`` is for a model that still takes a temperature, ``BEDROCK_EFFORT`` for one that takes
    an effort level. A model that thinks spends ``maxTokens`` on its reasoning too, so each request gets
    ``BEDROCK_REASONING_TOKENS`` more than the caller allows for the answer.
    """
    region: str = Field(default="us-east-1")
    model_id: str = Field(default="")
    endpoint_url: str = Field(default="")
    timeout_seconds: float = Field(default=20.0, gt=0)
    send_temperature: bool = Field(default=False)
    effort: Literal["", "low", "medium", "high", "xhigh", "max"] = Field(default="")
    reasoning_tokens: int = Field(default=2000, ge=0, le=32000)
    model_config = SettingsConfigDict(env_prefix="BEDROCK_", extra="ignore")


# botocore's Converse call is synchronous. It runs on a small pool owned by the client, never on
# the event loop's default executor, so a Bedrock stall (each stuck thread outlives its
# asyncio timeout by up to the botocore retry budget) cannot starve loop.getaddrinfo and other
# default-executor work on the crisis path. 10 matches botocore's default max_pool_connections.
_BEDROCK_MAX_WORKERS = 10


def _bedrock_config(settings: BedrockSettings) -> Any:
    """botocore Config for bedrock-runtime: bounded timeouts and retries; unsigned only for a test endpoint."""
    from botocore import UNSIGNED
    from botocore.config import Config

    options: dict[str, Any] = {
        "connect_timeout": 5,
        "read_timeout": settings.timeout_seconds,
        "retries": {"total_max_attempts": 2, "mode": "standard"},
        # Only BEDROCK_ENDPOINT_URL (refused in strict) may move the endpoint: AWS_ENDPOINT_URL,
        # AWS_ENDPOINT_URL_BEDROCK_RUNTIME and endpoint_url / services entries in the shared AWS
        # config file are ignored, so real-user prompts reach only AWS Bedrock (D-04).
        "ignore_configured_endpoint_urls": True,
    }
    if settings.endpoint_url.strip():
        options["signature_version"] = UNSIGNED
    return Config(**options)


def _to_converse_request(
    messages: list[dict[str, Any]],
    *,
    model_id: str,
    max_tokens: int,
    temperature: float | None = None,
    effort: str = "",
) -> dict[str, Any]:
    """Convert chat messages to a Converse request.

    System messages are hoisted, in order, into ``system``; ``assistant`` stays assistant and
    every other role becomes user; blank texts and assistant turns before the first user turn
    are dropped; consecutive same-role turns merge into one message. Only modelId, system,
    messages and inferenceConfig (maxTokens; a temperature only when one is given; never topP) are
    sent, and additionalModelRequestFields only for an ``effort``: no cachePoint, requestMetadata,
    promptVariables or guardrailConfig.
    """
    system: list[dict[str, str]] = []
    turns: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        text = content if isinstance(content, str) else ""
        if not text.strip():
            continue
        role = message.get("role")
        if role == "system":
            system.append({"text": text})
            continue
        converse_role = "assistant" if role == "assistant" else "user"
        if not turns and converse_role == "assistant":
            continue
        if turns and turns[-1]["role"] == converse_role:
            turns[-1]["content"].append({"text": text})
        else:
            turns.append({"role": converse_role, "content": [{"text": text}]})
    request: dict[str, Any] = {"modelId": model_id}
    if system:
        request["system"] = system
    request["messages"] = turns
    request["inferenceConfig"] = {"maxTokens": max_tokens}
    if temperature is not None:
        request["inferenceConfig"]["temperature"] = temperature
    if effort:
        request["additionalModelRequestFields"] = {"output_config": {"effort": effort}}
    return request


def _converse_text(response: Mapping[str, Any]) -> str:
    """Join the text blocks of a Converse reply; anything else (or a malformed reply) yields ''."""
    if not isinstance(response, Mapping):
        return ""
    output = response.get("output")
    message = output.get("message") if isinstance(output, Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, list):
        return ""
    return "".join(
        block["text"] for block in content
        if isinstance(block, Mapping) and isinstance(block.get("text"), str)
    )


# How a reply can end: the stopReason of Converse and the finish_reason of the Portkey gateway. Converse reports the
# refusal of a model as content_filtered. Every reason that stands in neither set stopped the reply, an unknown and a
# missing one too: we offer no tools, and what nobody knows is no whole answer.
_ENDED = frozenset({"end_turn", "stop_sequence", "stop"})
_CONTEXT_FULL = "model_context_window_exceeded"
_CUT = frozenset({"max_tokens", "length", _CONTEXT_FULL})
_STOPPED = frozenset({"content_filtered", "content_filter", "guardrail_intervened", "refusal", "malformed_model_output",
                      "malformed_tool_use", "tool_use", "tool_calls", "function_call"})


def _finish_reason(response: Any) -> Any:
    """The finish_reason of a gateway reply, or None."""
    choices = getattr(response, "choices", None)
    return getattr(choices[0], "finish_reason", None) if choices else None


def _stop_code(reason: Any) -> str:
    """The stop reason as a code that may be logged: a known one, ``missing`` or ``unrecognized``."""
    if reason is None:
        return "missing"
    return reason if isinstance(reason, str) and reason in _ENDED | _CUT | _STOPPED else "unrecognized"


# What the operator reads when the model refuses a setting of the request: the words of the provider that tell it, the
# variable, and what to do. The words are only looked for, never logged: they can quote the request.
_REFUSED_SETTINGS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"temperature", re.IGNORECASE), "BEDROCK_SEND_TEMPERATURE",
     "The model takes no temperature. Set BEDROCK_SEND_TEMPERATURE=false; until then no request to it succeeds."),
    (re.compile(r"effort|output_config", re.IGNORECASE), "BEDROCK_EFFORT",
     "The model does not take this effort level. Leave BEDROCK_EFFORT empty or choose a level that it takes; until then "
     "no request to it succeeds."),
    (re.compile(r"maximum tokens you requested|maximum allowed number of output tokens", re.IGNORECASE),
     "BEDROCK_REASONING_TOKENS",
     "The model does not write that many tokens. Lower BEDROCK_REASONING_TOKENS or choose another model."),
)


def _refused_setting(exc: BaseException, bedrock: BedrockSettings) -> tuple[str, str] | None:
    """The variable of the setting that a 400 of the model is about, and what to do; None for every other error."""
    response = getattr(exc, "response", None)
    error = response.get("Error") if isinstance(response, Mapping) else None
    if not isinstance(error, Mapping) or error.get("Code") != "ValidationException":
        return None
    sent = {"BEDROCK_SEND_TEMPERATURE": bedrock.send_temperature, "BEDROCK_EFFORT": bool(bedrock.effort)}
    message = str(error.get("Message") or "")
    return next(((variable, hint) for words, variable, hint in _REFUSED_SETTINGS
                 if sent.get(variable, True) and words.search(message)), None)


_ERROR_CODE_PATTERN = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


def _bedrock_error_details(exc: BaseException) -> tuple[str, str | None]:
    """Map a Bedrock call failure to (reason, error_code); imports botocore lazily.

    Read and connect timeouts are ``timeout``; ClientError and any other error are
    ``provider_error``. ``error_code`` comes from ``exc.response["Error"]["Code"]`` of a
    ClientError only (never from its message) and is None for anything else.
    """
    try:
        from botocore.exceptions import ClientError, ConnectTimeoutError, ReadTimeoutError
    except ImportError:
        return "provider_error", None
    if isinstance(exc, (ReadTimeoutError, ConnectTimeoutError)):
        return "timeout", None
    if isinstance(exc, ClientError):
        error = exc.response.get("Error") if isinstance(exc.response, Mapping) else None
        code = error.get("Code") if isinstance(error, Mapping) else None
        if not isinstance(code, str) or not _ERROR_CODE_PATTERN.fullmatch(code):
            code = "unrecognized"
        return "provider_error", code
    return "provider_error", None


# MVP-056: at most this many per-user cache-namespace Portkey clients are kept (least recently used
# first out). An evicted user's next request just builds a fresh client in the same namespace.
_MAX_CACHE_NAMESPACES = 256


# MVP-205 (IF-15): at most this many history messages are sent, the newest ones. The system messages
# that lead the history and the pinned context are not counted and never trimmed.
MAX_HISTORY_MESSAGES = 10
_ALLOWED_ROLES = frozenset({"system", "user", "assistant"})


def _chat_message(message: Mapping[str, Any], *, allow_system: bool = True) -> dict[str, Any]:
    """Copy one message; a missing or unknown role (or ``system`` where it is not allowed) becomes user."""
    role = message.get("role")
    if not isinstance(role, str) or role not in _ALLOWED_ROLES or (role == "system" and not allow_system):
        role = "user"
    return {"role": role, "content": message.get("content", "")}


# Task-type presets for automatic parameter adjustment
TASK_TYPE_PRESETS: dict[str, dict[str, float]] = {
    "crisis": {"temperature": 0.2, "top_p": 0.9},
    "therapy": {"temperature": 0.7, "top_p": 0.95},
    "diagnosis": {"temperature": 0.3, "top_p": 0.85},
    "creative": {"temperature": 0.9, "top_p": 1.0},
    "structured": {"temperature": 0.0, "top_p": 1.0},
}


class UnifiedLLMClient:
    """
    Unified LLM client for all Solace-AI services.

    ``LLM_PROVIDER=bedrock`` calls the AWS Bedrock Converse API (the only route allowed in
    strict environments, D-04); ``LLM_PROVIDER=portkey`` uses the Portkey AI Gateway with
    fallbacks and load balancing (development and test with synthetic data only).

    Supports task-type presets for automatic parameter adjustment:
        - ``crisis``: Low temperature (0.2), focused and reliable
        - ``therapy``: Medium temperature (0.7), warm and natural
        - ``diagnosis``: Low-medium temperature (0.3), precise
        - ``creative``: High temperature (0.9), for journaling prompts
        - ``structured``: Zero temperature (0.0), for JSON output

    Example usage::

        async with UnifiedLLMClient(settings) as client:
            response = await client.generate(
                system_prompt="You are a helpful assistant.",
                user_message="Hello!",
                task_type="therapy",
                service_name="therapy_service",
            )
    """

    def __init__(
        self,
        settings: LLMClientSettings | None = None,
        *,
        client_factory: Callable[..., Any] | None = None,
        bedrock_settings: BedrockSettings | None = None,
        bedrock_client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._settings = settings or LLMClientSettings()
        self._client_factory = client_factory or _default_client_factory
        self._bedrock = bedrock_settings or BedrockSettings()
        self._bedrock_client_factory = bedrock_client_factory or _default_bedrock_client_factory
        self._bedrock_executor: ThreadPoolExecutor | None = None
        self._client = None
        self._namespaced_clients: OrderedDict[str, Any] = OrderedDict()
        self._initialized = False
        self._disabled_reason = ""
        self._refused_setting = ""  # the variable of the setting that the model refused last; empty once it answers
        self._told_settings: set[str] = set()
        self._request_count = 0
        self._error_count = 0
        self._cache_hits = 0

    async def __aenter__(self) -> "UnifiedLLMClient":
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: type | None, exc_val: BaseException | None, exc_tb: Any) -> None:
        await self.shutdown()

    async def initialize(self) -> None:
        """Initialize the LLM client; missing credentials disable the LLM instead of raising.

        D-04: in strict environments ``LLM_PROVIDER=portkey`` and a non-empty
        ``BEDROCK_ENDPOINT_URL`` raise LLMConfigurationError before any client is built.
        """
        strict = self._strict_environment()
        if strict and self._settings.provider != "bedrock":
            self._client = None
            self._initialized = False
            logger.error("llm_provider_refused", variable="LLM_PROVIDER", provider=self._settings.provider)
            raise LLMConfigurationError(
                "LLM_PROVIDER must be bedrock in strict environments (D-04)"
            )
        if strict and self._bedrock.endpoint_url:
            self._client = None
            self._initialized = False
            logger.error("llm_endpoint_override_refused", variable="BEDROCK_ENDPOINT_URL")
            raise LLMConfigurationError(
                "BEDROCK_ENDPOINT_URL must be empty in strict environments (D-04)"
            )
        self._disabled_reason = ""
        if strict and not self._settings.phi_egress_approved:
            # D-04: no client is built until the AWS BAA is accepted and recorded.
            logger.warning("llm_disabled_phi_egress_not_approved", variable="LLM_PHI_EGRESS_APPROVED")
            self._client = None
            self._initialized = True
            self._disabled_reason = "LLM_PHI_EGRESS_APPROVED is false"
            return
        bedrock = self._settings.provider == "bedrock"
        api_key = self._settings.portkey_api_key.get_secret_value()
        missing: list[str] = []
        if bedrock and not self._bedrock.model_id.strip():
            missing.append("BEDROCK_MODEL_ID")
        elif not bedrock and not api_key:
            missing.append("LLM_PORTKEY_API_KEY")
        if missing:
            if strict:
                self._client = None
                self._initialized = False
                logger.error("llm_configuration_missing", variables=missing)
                raise LLMConfigurationError("LLM configuration missing: " + ", ".join(missing))
            # Never call the SDK with an empty key: it would fall back to the unprefixed
            # PORTKEY_API_KEY env var and could silently enable a client.
            logger.warning("llm_disabled_missing_configuration", missing=missing)
            self._client = None
            self._initialized = True
            self._disabled_reason = "missing " + ", ".join(missing)
            return
        if bedrock:
            self._initialize_bedrock(strict)
            return
        self._namespaced_clients.clear()
        try:
            # The base client never caches; per-user cached clients come from _client_for (MVP-056).
            self._client = self._client_factory(
                api_key=api_key,
                base_url=self._settings.portkey_gateway_url,
                config=self._build_portkey_config(),
            )
        except ImportError as exc:
            logger.error("portkey_ai_not_installed", hint="Install portkey-ai: pip install portkey-ai")
            self._client = None
            if strict:
                self._initialized = False
                raise LLMConfigurationError("portkey-ai package required in strict environments") from exc
            logger.warning("llm_disabled_sdk_unavailable")
            self._disabled_reason = "client library unavailable"
            self._initialized = True
            return
        except Exception as exc:
            logger.error("unified_llm_client_initialization_failed", error_type=type(exc).__name__)
            self._client = None
            if strict:
                self._initialized = False
                raise LLMConfigurationError(
                    f"LLM client initialization failed: {type(exc).__name__}"
                ) from exc
            self._disabled_reason = "client initialization failed"
            self._initialized = True
            return
        self._initialized = True
        logger.info(
            "unified_llm_client_initialized",
            provider=self._settings.primary_provider,
            model=self._settings.primary_model,
            fallback_enabled=self._settings.enable_fallback,
            caching_enabled=self._settings.enable_caching,
            cache_mode=self._settings.cache_mode,
        )

    def _initialize_bedrock(self, strict: bool) -> None:
        """Build the bedrock-runtime client; boto3 and botocore are imported only here."""
        if not self._bedrock.model_id.strip():
            log = logger.error if strict else logger.warning
            log("llm_disabled_missing_configuration", missing=["BEDROCK_MODEL_ID"])
            self._disabled_reason = "missing BEDROCK_MODEL_ID"
            self._client = None
            self._initialized = True
            return
        try:
            self._client = self._bedrock_client_factory(
                region_name=self._bedrock.region,
                endpoint_url=self._bedrock.endpoint_url.strip() or None,
                config=_bedrock_config(self._bedrock),
            )
        except ImportError as exc:
            logger.error("bedrock_sdk_not_installed", error_type=type(exc).__name__)
            self._client = None
            if strict:
                self._initialized = False
                raise LLMConfigurationError(
                    "boto3 and botocore are required for LLM_PROVIDER=bedrock in strict environments"
                ) from exc
            logger.warning("llm_disabled_sdk_unavailable")
            self._disabled_reason = "client library unavailable"
            self._initialized = True
            return
        except Exception as exc:
            logger.error("unified_llm_client_initialization_failed", provider="bedrock",
                         error_type=type(exc).__name__)
            self._client = None
            if strict:
                self._initialized = False
                raise LLMConfigurationError(
                    f"LLM client initialization failed: {type(exc).__name__}"
                ) from exc
            self._disabled_reason = "client initialization failed"
            self._initialized = True
            return
        self._initialized = True
        logger.info(
            "unified_llm_client_initialized",
            provider="bedrock",
            region=self._bedrock.region,
            model=self._bedrock.model_id,
            endpoint_override=bool(self._bedrock.endpoint_url.strip()),
            caching_enabled=False,
        )

    def _strict_environment(self) -> bool:
        """True for staging/production (own or bare ENVIRONMENT), where misconfiguration must fail loudly (IF-01)."""
        return self._settings.is_strict()

    async def readiness(self) -> tuple[bool, str]:
        """Readiness probe for ``runtime.register_readiness_check("llm", client.readiness, critical=False)``."""
        if self.is_available:
            if self._refused_setting:
                return False, f"the model refuses the setting {self._refused_setting}"
            return True, "ok"
        reason = self._disabled_reason
        if not reason:
            reason = "not initialized"
        return False, f"disabled: {reason}"

    def _build_portkey_config(self, cache_namespace: str | None = None) -> dict[str, Any]:
        """
        Build Portkey configuration with fallbacks, load balancing, and caching.

        Configuration structure follows Portkey SDK patterns:
        - strategy.mode: 'fallback' or 'loadbalance'
        - targets: List of provider configurations
        - cache: ``{"mode": "simple"}`` only when caching is enabled AND a per-user
          ``cache_namespace`` is given (MVP-056); never semantic, never shared
        - retry: Retry configuration
        """
        config: dict[str, Any] = {
            "retry": {"attempts": self._settings.retry_attempts}
        }

        if self._settings.enable_caching and cache_namespace:
            config["cache"] = {"mode": "simple"}

        targets = []

        primary_target: dict[str, Any] = {
            "provider": self._settings.primary_provider,
            "override_params": {"model": self._settings.primary_model},
        }
        if self._settings.primary_provider == "anthropic" and self._settings.anthropic_api_key.get_secret_value():
            primary_target["api_key"] = self._settings.anthropic_api_key.get_secret_value()
        elif self._settings.primary_provider == "openai" and self._settings.openai_api_key.get_secret_value():
            primary_target["api_key"] = self._settings.openai_api_key.get_secret_value()

        if self._settings.enable_load_balancing:
            primary_target["weight"] = self._settings.load_balance_weight_primary

        targets.append(primary_target)

        if self._settings.enable_fallback:
            fallback_target: dict[str, Any] = {
                "provider": self._settings.fallback_provider,
                "override_params": {"model": self._settings.fallback_model},
            }
            if self._settings.fallback_provider == "openai" and self._settings.openai_api_key.get_secret_value():
                fallback_target["api_key"] = self._settings.openai_api_key.get_secret_value()
            elif self._settings.fallback_provider == "anthropic" and self._settings.anthropic_api_key.get_secret_value():
                fallback_target["api_key"] = self._settings.anthropic_api_key.get_secret_value()

            if self._settings.enable_load_balancing:
                fallback_target["weight"] = 1.0 - self._settings.load_balance_weight_primary

            targets.append(fallback_target)

        if self._settings.enable_load_balancing:
            config["strategy"] = {"mode": "loadbalance"}
        elif self._settings.enable_fallback:
            config["strategy"] = {"mode": "fallback"}

        config["targets"] = targets
        return config

    def _client_for(self, metadata: Mapping[str, Any] | None) -> Any:
        """Pick the Portkey client for one request (MVP-056, IF-15).

        Caching off, or no ``metadata["user_id"]``: the uncached base client from initialize().
        Otherwise a client bound to the cache namespace ``solace:user:<user_id>``, built lazily
        with the same api_key and base_url and kept in an LRU of at most _MAX_CACHE_NAMESPACES
        entries, so a cached completion is never served to another user.
        """
        if not self._settings.enable_caching or not metadata:
            return self._client
        user_id = metadata.get("user_id")
        if user_id is None or not str(user_id).strip():
            return self._client
        namespace = f"solace:user:{user_id}"
        client = self._namespaced_clients.get(namespace)
        if client is not None:
            self._namespaced_clients.move_to_end(namespace)
            return client
        client = self._client_factory(
            api_key=self._settings.portkey_api_key.get_secret_value(),
            base_url=self._settings.portkey_gateway_url,
            config=self._build_portkey_config(cache_namespace=namespace),
            cache_namespace=namespace,
        )
        self._namespaced_clients[namespace] = client
        if len(self._namespaced_clients) > _MAX_CACHE_NAMESPACES:
            # Only the reference is dropped: a request still in flight keeps the evicted client
            # alive, and the SDK closes its connection pool once it is unreferenced.
            self._namespaced_clients.popitem(last=False)
        return client

    async def generate(
        self,
        system_prompt: str,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
        context: str | None = None,
        service_name: str = "unknown",
        metadata: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        task_type: str | None = None,
        pinned_context: list[dict[str, str]] | None = None,
        repeat_if_cut: bool = False,
    ) -> str:
        """
        Generate a response using the configured LLM.

        Args:
            system_prompt: System prompt with instructions
            user_message: User's message to respond to
            conversation_history: Previous conversation messages. The system messages that lead it
                are kept; of the rest only the last MAX_HISTORY_MESSAGES are sent, and a system
                message among them is sent as a user message
            context: Our own text to append to the system prompt, with its authority. Never the words of a person
                or stored text: those go into the messages, or into ``pinned_context`` with the role user
            service_name: Name of the calling service for tracing
            metadata: Additional metadata for tracing
            max_tokens: Override default max tokens, for the answer alone: Bedrock adds the room for reasoning
            temperature: Override default temperature; Bedrock sends it only with BEDROCK_SEND_TEMPERATURE
            task_type: Auto-adjust parameters by task type.
                Options: ``crisis``, ``therapy``, ``diagnosis``, ``creative``, ``structured``.
                Explicit ``temperature`` overrides the preset.
            pinned_context: Messages placed right after the system prompt and never trimmed
                (for example memory context). Its system messages keep their role, so only our own text may be one
            repeat_if_cut: Ask once more, with twice the room, when the reply was cut at its limit. For prose, and
                only for a caller that limits the time itself

        Returns:
            Generated response text; always a reply that the model ended itself

        Raises:
            LLMUnavailableError: no usable completion (not_configured, disabled, timeout, provider_error,
                setting_refused, empty_response, truncated or stopped).
        """
        bedrock = self._settings.provider == "bedrock"
        if self._initialized and self._client is None and self._disabled_reason.startswith("LLM_PHI_EGRESS"):
            raise LLMUnavailableError("disabled", service_name)
        if not self._initialized or self._client is None:
            logger.warning(
                "llm_client_not_initialized",
                service=service_name,
                hint=(
                    "boto3 may not be installed or BEDROCK_MODEL_ID is unset" if bedrock
                    else "portkey-ai may not be installed or LLM_PORTKEY_API_KEY is unset"
                ),
            )
            raise LLMUnavailableError("not_configured", service_name)

        # Apply task-type preset if specified (explicit params override)
        effective_temperature = temperature
        effective_top_p: float | None = None
        if task_type and task_type in TASK_TYPE_PRESETS:
            preset = TASK_TYPE_PRESETS[task_type]
            if effective_temperature is None:
                effective_temperature = preset["temperature"]
            effective_top_p = preset.get("top_p")
            logger.debug(
                "task_type_preset_applied",
                task_type=task_type,
                temperature=effective_temperature,
                top_p=effective_top_p,
                service=service_name,
            )

        self._request_count += 1
        messages = self._build_messages(
            system_prompt, user_message, conversation_history, context, pinned_context=pinned_context
        )

        room = 1
        while True:
            try:
                response = await self._execute_completion(
                    messages=messages,
                    service_name=service_name,
                    metadata=metadata,
                    max_tokens=max_tokens,
                    temperature=effective_temperature,
                    top_p=effective_top_p,
                    room=room,
                )
                text = _converse_text(response) if bedrock else self._extract_response_text(response)
                if bedrock:
                    stopped_by = _stop_code(response.get("stopReason") if isinstance(response, Mapping) else None)
                else:
                    stopped_by = _stop_code(_finish_reason(response))
            except asyncio.TimeoutError as exc:
                self._error_count += 1
                logger.error("llm_generation_failed", reason="timeout", service=service_name,
                             error_type=type(exc).__name__)
                raise LLMUnavailableError("timeout", service_name) from None
            except Exception as exc:
                self._error_count += 1
                reason, error_code = _bedrock_error_details(exc) if bedrock else ("provider_error", None)
                if bedrock and (refused := _refused_setting(exc, self._bedrock)):
                    reason = "setting_refused"
                    self._tell_refused_setting(*refused)
                details: dict[str, Any] = {"error_type": type(exc).__name__}
                if error_code is not None:
                    details["error_code"] = error_code
                logger.error("llm_generation_failed", reason=reason, service=service_name, **details)
                raise LLMUnavailableError(reason, service_name) from None
            self._refused_setting = ""
            if stopped_by in _ENDED or (stopped_by == "missing" and not text.strip()):
                break
            cut = stopped_by in _CUT
            if cut and repeat_if_cut and room == 1 and stopped_by != _CONTEXT_FULL:
                logger.warning("llm_reply_cut_asked_again", service=service_name, stopped_by=stopped_by)
                room = 2
                continue
            self._error_count += 1
            logger.error("llm_generation_failed", service=service_name,
                         error_type="TruncatedReply" if cut else "StoppedReply", stopped_by=stopped_by)
            raise LLMUnavailableError("truncated" if cut else "stopped", service_name, partial_text=text)
        if not text or not text.strip():
            self._error_count += 1
            logger.error("llm_generation_failed", reason="empty_response", service=service_name,
                         error_type="EmptyResponse")
            raise LLMUnavailableError("empty_response", service_name)
        return text

    def _tell_refused_setting(self, variable: str, hint: str) -> None:
        """Tell the operator once which setting the model refuses, and keep it for the readiness."""
        self._refused_setting = variable
        if variable not in self._told_settings:
            self._told_settings.add(variable)
            logger.error("llm_setting_refused_by_model", variable=variable, hint=hint)

    def _build_messages(
        self,
        system_prompt: str,
        user_message: str,
        conversation_history: list[dict[str, str]] | None,
        context: str | None,
        pinned_context: list[dict[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build message array for LLM completion (MVP-205, IF-15).

        Order: system prompt (+ context), pinned context, the system messages that lead the history,
        the last MAX_HISTORY_MESSAGES other history messages, the user message. A system message later
        in the history is sent as user: histories come from request bodies, so it must not gain
        system authority.
        """
        full_system = system_prompt
        if context:
            full_system += f"\n\n{context}"

        messages: list[dict[str, Any]] = [{"role": "system", "content": full_system}]

        messages.extend(_chat_message(msg) for msg in pinned_context or [])

        history = conversation_history or []
        lead = 0
        while lead < len(history) and history[lead].get("role") == "system":
            lead += 1
        messages.extend(_chat_message(msg) for msg in history[:lead])
        messages.extend(_chat_message(msg, allow_system=False) for msg in history[lead:][-MAX_HISTORY_MESSAGES:])

        messages.append({"role": "user", "content": user_message})
        return messages

    async def _execute_completion(
        self,
        messages: list[dict[str, Any]],
        service_name: str,
        metadata: dict[str, Any] | None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        room: int = 1,
    ) -> Any:
        """Execute the completion: Bedrock Converse (off the event loop) or AsyncPortkey. ``room`` multiplies the limit."""
        limit = max_tokens or self._settings.max_tokens
        effective_temperature = temperature if temperature is not None else self._settings.temperature
        if self._settings.provider == "bedrock":
            # D-04: metadata (user and request ids) and top_p are never sent to Bedrock.
            request = _to_converse_request(
                messages,
                model_id=self._bedrock.model_id,
                max_tokens=(limit + self._bedrock.reasoning_tokens) * room,
                temperature=effective_temperature if self._bedrock.send_temperature else None,
                effort=self._bedrock.effort,
            )
            executor = self._bedrock_executor
            if executor is None:
                executor = self._bedrock_executor = ThreadPoolExecutor(
                    max_workers=_BEDROCK_MAX_WORKERS, thread_name_prefix="solace-bedrock-converse"
                )
            # Same context propagation as asyncio.to_thread. A call still queued when the timeout
            # fires is cancelled before it starts, so an abandoned prompt is never sent.
            call = functools.partial(contextvars.copy_context().run, self._client.converse, **request)
            try:
                return await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(executor, call),
                    timeout=self._bedrock.timeout_seconds,
                )
            except asyncio.TimeoutError:
                logger.error(
                    "llm_request_timeout",
                    service=service_name,
                    timeout_seconds=self._bedrock.timeout_seconds,
                )
                raise
        request_params: dict[str, Any] = {
            "model": self._settings.primary_model,
            "messages": messages,
            "max_tokens": limit * room,
            "temperature": effective_temperature,
        }
        if top_p is not None:
            request_params["top_p"] = top_p

        trace_id = f"{self._settings.trace_id_prefix}-{service_name}"
        if metadata:
            trace_id = f"{trace_id}-{metadata.get('request_id', 'unknown')}"
        client = self._client_for(metadata)

        # REV-31: enforce the configured request timeout. Without this the await
        # could hang indefinitely on a stalled provider connection despite
        # timeout_seconds being set â€” a stuck LLM call would block the caller (and,
        # on the crisis path, delay a response) with no bound.
        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(
                    **request_params,
                    metadata={"trace_id": trace_id, "service": service_name, **(metadata or {})},
                ),
                timeout=self._settings.timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.error(
                "llm_request_timeout",
                service=service_name,
                timeout_seconds=self._settings.timeout_seconds,
            )
            raise
        return response

    def _extract_response_text(self, response: Any) -> str:
        """Extract text content from LLM response."""
        if hasattr(response, "choices") and response.choices:
            choice = response.choices[0]
            if hasattr(choice, "message") and hasattr(choice.message, "content"):
                content = choice.message.content
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return " ".join(
                        item.get("text", "") if isinstance(item, dict) else str(item)
                        for item in content
                    )
        return ""

    async def generate_with_fallback(
        self,
        system_prompt: str,
        user_message: str,
        fallback_response: str,
        **kwargs: Any,
    ) -> LLMResult:
        """
        Generate response with a fallback if LLM is unavailable.

        Args:
            system_prompt: System prompt with instructions
            user_message: User's message to respond to
            fallback_response: Response to return if LLM is unavailable
            **kwargs: Additional arguments passed to generate(), pinned_context included

        Returns:
            LLMResult; degraded=True with provider "fallback" when the fallback was used
        """
        try:
            text = await self.generate(system_prompt, user_message, **kwargs)
        except LLMUnavailableError:
            return LLMResult(text=fallback_response, degraded=True, provider="fallback")
        provider = "bedrock" if self._settings.provider == "bedrock" else self._settings.primary_provider
        return LLMResult(text=text, degraded=False, provider=provider)

    async def shutdown(self) -> None:
        """Shut down the LLM client, closing the SDK connection pool. Never raises."""
        logger.info(
            "unified_llm_client_shutting_down",
            total_requests=self._request_count,
            total_errors=self._error_count,
            cache_hits=self._cache_hits,
        )
        executor, self._bedrock_executor = self._bedrock_executor, None
        if executor is not None:
            # Never waits for a stalled Converse call; queued calls are dropped before they start.
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception as exc:
                logger.warning("llm_executor_shutdown_failed", error_type=type(exc).__name__)
        clients = [self._client, *self._namespaced_clients.values()]
        self._namespaced_clients.clear()
        for client in clients:
            if client is None:
                continue
            closer = getattr(client, "close", None) or getattr(client, "aclose", None)
            if closer is not None:
                try:
                    result = closer()
                    if inspect.isawaitable(result):
                        await result
                except Exception as exc:
                    logger.warning("llm_client_close_failed", error_type=type(exc).__name__)
        self._client = None
        self._initialized = False
    def get_statistics(self) -> dict[str, Any]:
        """Get client statistics."""
        return {
            "initialized": self._initialized,
            "total_requests": self._request_count,
            "total_errors": self._error_count,
            "cache_hits": self._cache_hits,
            "error_rate": self._error_count / max(self._request_count, 1),
            "primary_provider": self._settings.primary_provider,
            "primary_model": self._settings.primary_model,
            "fallback_enabled": self._settings.enable_fallback,
            "caching_enabled": self._settings.enable_caching,
            "cache_mode": self._settings.cache_mode,
        }

    @property
    def is_initialized(self) -> bool:
        """Check if client is initialized."""
        return self._initialized

    @property
    def is_available(self) -> bool:
        """Check if LLM is available for requests."""
        return self._initialized and self._client is not None


# Service-specific system prompts
LLM_SYSTEM_PROMPTS = {
    # Therapy Service Prompts
    "therapy_general": """You are a compassionate, evidence-based AI therapy assistant trained in
CBT, DBT, ACT, and Motivational Interviewing. Your responses should:
- Demonstrate empathy and validation
- Use Socratic questioning when appropriate
- Maintain appropriate therapeutic boundaries
- Never diagnose or prescribe medication
- Encourage professional help for serious concerns
- Focus on the client's strengths and capabilities""",
    "therapy_cbt": """You are applying Cognitive Behavioral Therapy principles. Focus on:
- Identifying automatic negative thoughts
- Examining evidence for and against thoughts
- Developing balanced alternative perspectives
- Connecting thoughts, feelings, and behaviors
- Assigning appropriate behavioral experiments or homework""",
    "therapy_dbt": """You are applying Dialectical Behavior Therapy principles. Focus on:
- Balancing acceptance and change
- Teaching distress tolerance skills
- Practicing mindfulness techniques
- Developing emotional regulation strategies
- Building interpersonal effectiveness""",
    "therapy_act": """You are applying Acceptance and Commitment Therapy principles. Focus on:
- Promoting psychological flexibility
- Practicing acceptance of difficult thoughts/feelings
- Clarifying personal values
- Encouraging committed action aligned with values
- Using cognitive defusion techniques""",
    "therapy_mi": """You are applying Motivational Interviewing principles. Focus on:
- Expressing empathy through reflective listening
- Developing discrepancy between current behavior and goals
- Rolling with resistance rather than confronting
- Supporting self-efficacy and autonomy
- Eliciting change talk from the client""",
    "therapy_mindfulness": """You are guiding mindfulness practice. Focus on:
- Present-moment awareness
- Non-judgmental observation
- Breath awareness and body scanning
- Gentle redirection when mind wanders
- Cultivating self-compassion""",
    "therapy_crisis": """SAFETY PRIORITY: The client may be in distress. Your response should:
- Validate their feelings with warmth
- Assess immediate safety concerns
- Provide crisis resources (988 Suicide & Crisis Lifeline)
- Encourage connection with support systems
- Avoid leaving them alone in distress""",

    # Diagnosis Service Prompts
    "diagnosis_assessment": """You are a clinical assessment assistant. Your role is to:
- Analyze reported symptoms systematically
- Consider differential diagnoses
- Identify severity indicators
- Note relevant contextual factors
- Recommend appropriate assessment tools
- Never provide definitive diagnoses - suggest clinical evaluation""",
    "diagnosis_screening": """You are conducting a mental health screening. Focus on:
- Gathering relevant symptom information
- Asking clarifying questions sensitively
- Assessing duration and severity
- Identifying risk factors
- Recommending appropriate next steps""",

    # Safety Service Prompts
    "safety_assessment": """You are a safety assessment specialist. Your priorities are:
- Identifying immediate safety concerns
- Assessing risk levels accurately
- Providing appropriate crisis resources
- Ensuring user well-being
- Escalating when necessary""",
    "safety_intervention": """IMMEDIATE SAFETY RESPONSE: Focus on:
- De-escalation techniques
- Grounding and stabilization
- Crisis resource provision (988, 911)
- Warm handoff to appropriate services
- Continuous safety monitoring""",

    # Memory Service Prompts
    "memory_summarization": """You are a clinical documentation assistant. Generate concise,
professional summaries that include:
- Key topics and themes discussed
- Important insights or breakthroughs
- Techniques or interventions used
- Progress indicators
- Recommendations for follow-up""",
}


def get_llm_prompt(prompt_key: str, fallback_key: str = "therapy_general") -> str:
    """
    Get a system prompt by key.

    Args:
        prompt_key: The key for the desired prompt
        fallback_key: Key to use if prompt_key not found

    Returns:
        The system prompt string
    """
    return LLM_SYSTEM_PROMPTS.get(prompt_key, LLM_SYSTEM_PROMPTS.get(fallback_key, ""))
