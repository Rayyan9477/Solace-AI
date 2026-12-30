"""
Solace-AI Therapy Service - Infrastructure Layer.
Re-exports shared LLM client and provides therapy-specific utilities.
"""
from services.shared.infrastructure import (
    LLMClientSettings,
    UnifiedLLMClient,
    LLM_SYSTEM_PROMPTS,
    get_llm_prompt,
)
from services.shared.infrastructure.prompt_context import crisis_prompt
from .context_assembler import (
    ContextAssembler,
    ContextAssemblerSettings,
    MemoryContext,
    get_context_assembler,
    initialize_context_assembler,
)


# Therapy-specific aliases for backward compatibility
TherapyLLMClient = UnifiedLLMClient


# Therapy-specific prompt keys
THERAPY_MODALITY_PROMPTS = {
    "general": "therapy_general",
    "cbt": "therapy_cbt",
    "dbt": "therapy_dbt",
    "act": "therapy_act",
    "mi": "therapy_mi",
    "mindfulness": "therapy_mindfulness",
    "crisis": "therapy_crisis",
}


def get_therapy_prompt(
    modality: str, is_crisis: bool = False, resources: list[dict[str, str]] | None = None
) -> str:
    """
    Get the appropriate therapy system prompt.

    Args:
        modality: Therapy modality (cbt, dbt, act, mi, mindfulness)
        is_crisis: Whether this is a crisis situation
        resources: ``crisis_resources`` of the user's locale. The crisis prompt then names these in place of
            the US line; without them it is the shared text

    Returns:
        System prompt string for the specified modality
    """
    if is_crisis:
        return crisis_prompt(resources)
    prompt_key = THERAPY_MODALITY_PROMPTS.get(modality.lower(), "therapy_general")
    return get_llm_prompt(prompt_key)


__all__ = [
    "LLMClientSettings",
    "UnifiedLLMClient",
    "TherapyLLMClient",
    "LLM_SYSTEM_PROMPTS",
    "get_llm_prompt",
    "get_therapy_prompt",
    "THERAPY_MODALITY_PROMPTS",
    # Context assembly for Memory Service integration
    "ContextAssembler",
    "ContextAssemblerSettings",
    "MemoryContext",
    "get_context_assembler",
    "initialize_context_assembler",
]
