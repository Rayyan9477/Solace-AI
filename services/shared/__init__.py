"""
Solace-AI Shared Services Module.
Common infrastructure components shared across all microservices.
"""
from .infrastructure import (
    LLMClientSettings,
    LLMResult,
    LLMUnavailableError,
    UnifiedLLMClient,
    LLM_SYSTEM_PROMPTS,
    get_llm_prompt,
)
from .service_base import ServiceBase

__all__ = [
    "LLMClientSettings",
    "LLMResult",
    "LLMUnavailableError",
    "UnifiedLLMClient",
    "LLM_SYSTEM_PROMPTS",
    "get_llm_prompt",
    "ServiceBase",
]
