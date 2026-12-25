"""
Solace-AI Orchestrator Service - Agents Module.
Specialized agents for multi-agent orchestration via LangGraph.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..infrastructure.clients import set_agent_runtime
from .safety_agent import (
    SafetyAgent,
    SafetyAgentSettings,
    SafetyServiceClient,
    SafetyCheckRequest,
    SafetyCheckResult,
    SafetyCheckType,
    CrisisLevel,
    RiskFactorDTO,
    ProtectiveFactorDTO,
    safety_agent_node,
)
from .diagnosis_agent import (
    DiagnosisAgent,
    DiagnosisAgentSettings,
    DiagnosisServiceClient,
    DiagnosisPhase,
    SymptomType,
    SeverityLevel,
    SymptomDTO,
    HypothesisDTO,
    DifferentialDTO,
    AssessmentResult,
    diagnosis_agent_node,
)
from .therapy_agent import (
    TherapyAgent,
    TherapyAgentSettings,
    TherapyServiceClient,
    SessionPhase,
    TherapyModality,
    TechniqueCategory,
    TechniqueDTO,
    HomeworkDTO,
    TherapyResponse,
    therapy_agent_node,
)
from .personality_agent import (
    PersonalityAgent,
    PersonalityAgentSettings,
    PersonalityServiceClient,
    PersonalityTrait,
    CommunicationStyleType,
    AssessmentSource,
    TraitScoreDTO,
    OceanScoresDTO,
    StyleParametersDTO,
    PersonalityDetectionResult,
    StyleResponse,
    personality_agent_node,
)
from .chat_agent import (
    ChatAgent,
    ChatAgentSettings,
    ConversationTone,
    TopicCategory,
    TopicClassification,
    ChatResponse,
    TopicClassifier,
    ResponseGenerator,
    chat_agent_node,
)

if TYPE_CHECKING:
    from ..infrastructure.clients import ServiceClientFactory
    from ..infrastructure.thread_registry import ThreadRegistry


def configure_agent_runtime(*, clients: ServiceClientFactory, threads: ThreadRegistry | None = None) -> None:
    """
    Give the agents what the service owns: the clients of their providers, which the caller closes, and the registry
    that keeps a thread's provider sessions. Call it before the graph is built.
    """
    set_agent_runtime(clients, threads)


__all__ = [
    "configure_agent_runtime",
    # Safety Agent
    "SafetyAgent",
    "SafetyAgentSettings",
    "SafetyServiceClient",
    "SafetyCheckRequest",
    "SafetyCheckResult",
    "SafetyCheckType",
    "CrisisLevel",
    "RiskFactorDTO",
    "ProtectiveFactorDTO",
    "safety_agent_node",
    # Diagnosis Agent
    "DiagnosisAgent",
    "DiagnosisAgentSettings",
    "DiagnosisServiceClient",
    "DiagnosisPhase",
    "SymptomType",
    "SeverityLevel",
    "SymptomDTO",
    "HypothesisDTO",
    "DifferentialDTO",
    "AssessmentResult",
    "diagnosis_agent_node",
    # Therapy Agent
    "TherapyAgent",
    "TherapyAgentSettings",
    "TherapyServiceClient",
    "SessionPhase",
    "TherapyModality",
    "TechniqueCategory",
    "TechniqueDTO",
    "HomeworkDTO",
    "TherapyResponse",
    "therapy_agent_node",
    # Personality Agent
    "PersonalityAgent",
    "PersonalityAgentSettings",
    "PersonalityServiceClient",
    "PersonalityTrait",
    "CommunicationStyleType",
    "AssessmentSource",
    "TraitScoreDTO",
    "OceanScoresDTO",
    "StyleParametersDTO",
    "PersonalityDetectionResult",
    "StyleResponse",
    "personality_agent_node",
    # Chat Agent
    "ChatAgent",
    "ChatAgentSettings",
    "ConversationTone",
    "TopicCategory",
    "TopicClassification",
    "ChatResponse",
    "TopicClassifier",
    "ResponseGenerator",
    "chat_agent_node",
]
