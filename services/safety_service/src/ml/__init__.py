"""
Solace-AI Safety Service - ML Components.
The LLM signal of the crisis detector. The word list is the shared package ``solace_clinical``.
"""
from .llm_assessor import LLMAssessor, RiskAssessment, LLMAssessorConfig

__all__ = [
    "LLMAssessor",
    "RiskAssessment",
    "LLMAssessorConfig",
]
