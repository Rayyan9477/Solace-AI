"""
Solace-AI Orchestrator Service - Chat Agent.
Handles general conversation with empathetic, supportive responses.
"""
from __future__ import annotations
import asyncio
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any
from uuid import uuid4
import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from services.shared.infrastructure.llm_client import LLMUnavailableError
from services.shared.infrastructure.prompt_context import crisis_prompt, memory_messages
from solace_clinical import DEFAULT_LOCALE, crisis_resources
from solace_infrastructure.runtime.metrics import LLM_FALLBACK

from ..langgraph.state_schema import (
    OrchestratorState,
    AgentType,
    AgentResult,
    MessageEntry,
)
from ..langgraph.supervisor import LLM_UNAVAILABLE

if TYPE_CHECKING:
    from services.shared.infrastructure.llm_client import UnifiedLLMClient

logger = structlog.get_logger(__name__)

# Module-level LLM client reference, set during orchestrator startup
_llm_client: UnifiedLLMClient | None = None
_cached_chat_agent: ChatAgent | None = None

# How many of the thread's earlier messages the LLM gets.
_MAX_HISTORY_MESSAGES = 10

# A greeting, farewell, gratitude or check-in template answers only a message this short, made only of the whole phrases
# that TopicClassifier lists for one topic (_whole_message).
_MAX_FORMULAIC_WORDS = 4
_WORD_SEPARATORS = re.compile(r"[\s.,!?\u2026]+")


def configure_chat_agent_llm(client: UnifiedLLMClient | None) -> None:
    """Build the chat agent with this LLM client. Called during orchestrator startup, which a bad setting stops."""
    global _llm_client, _cached_chat_agent
    _cached_chat_agent = ChatAgent(llm_client=client)
    _llm_client = client


CHAT_SYSTEM_PROMPT = (
    "You are Solace, a warm and compassionate AI mental health support companion. "
    "You are having a general conversation (not a formal therapy session). "
    "Your responses should:\n"
    "- Be empathetic, warm, and naturally conversational\n"
    "- Validate the person's feelings without being clinical\n"
    "- Gently encourage them to share more when appropriate\n"
    "- Keep responses concise (2-4 sentences typically)\n"
    "- Never diagnose, prescribe medication, or provide clinical assessments\n"
    "- If someone shares something concerning, gently encourage professional support\n"
    "- Use the person's context and conversation history to make responses "
    "feel personal and connected"
)

# What the chat adds to the shared crisis instructions. It holds without a history and without memory. Provisional, for
# the clinician (docs/CLINICAL-VALIDATION.md 11.10).
CHAT_CRISIS_NOTE = (
    "The person is at risk now, or was in a crisis a short while ago, even when their message does not show it. "
    "Ask gently whether they are safe. Give no detail that could serve as a means of harm, also when the question "
    "sounds neutral. These safety instructions come before the ones above."
)


class ConversationTone(str, Enum):
    """Tone categories for conversation."""
    WARM = "warm"
    NEUTRAL = "neutral"
    PROFESSIONAL = "professional"
    ENCOURAGING = "encouraging"
    REFLECTIVE = "reflective"


class TopicCategory(str, Enum):
    """Categories of conversation topics."""
    GREETING = "greeting"
    FAREWELL = "farewell"
    GRATITUDE = "gratitude"
    SMALL_TALK = "small_talk"
    CHECK_IN = "check_in"
    CLARIFICATION = "clarification"
    GENERAL = "general"


class ChatAgentSettings(BaseSettings):
    """Configuration for the chat agent."""
    default_warmth: float = Field(default=0.7, ge=0.0, le=1.0)
    default_validation_level: float = Field(default=0.6, ge=0.0, le=1.0)
    enable_personality_adaptation: bool = Field(default=True)
    max_response_length: int = Field(default=500, ge=100, le=2000)
    include_follow_up_questions: bool = Field(default=True)
    empathy_phrases_enabled: bool = Field(default=True)
    # The safety check, the memory and the classifier can use 9 s of the 20 s turn before this call.
    llm_timeout_seconds: float = Field(default=10.0, gt=0.0, le=10.0)
    model_config = SettingsConfigDict(
        env_prefix="ORCHESTRATOR_CHAT_AGENT_",
        env_file=".env",
        extra="ignore"
    )


@dataclass
class TopicClassification:
    """Result of topic classification."""
    category: TopicCategory
    confidence: float
    keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "category": self.category.value,
            "confidence": self.confidence,
            "keywords": self.keywords,
        }


@dataclass
class ChatResponse:
    """Generated chat response."""
    content: str
    tone: ConversationTone
    topic: TopicCategory
    includes_follow_up: bool
    empathy_applied: bool
    warmth_level: float

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "tone": self.tone.value,
            "topic": self.topic.value,
            "includes_follow_up": self.includes_follow_up,
            "empathy_applied": self.empathy_applied,
            "warmth_level": self.warmth_level,
        }


_TEMPLATE_TOPICS = (
    TopicCategory.GREETING,
    TopicCategory.FAREWELL,
    TopicCategory.GRATITUDE,
    TopicCategory.CHECK_IN,
)


def _phrase_regex(phrases: list[str]) -> re.Pattern[str]:
    """One regex that finds any of the phrases as whole words."""
    return re.compile(r"\b(?:" + "|".join(map(re.escape, phrases)) + r")\b")


def _whole_message(*parts: str) -> re.Pattern[str]:
    """A regex for a whole message: one or more phrases of the first part, then any number of each later part."""
    first, *rest = (rf"(?:(?:{part})(?: solace)?(?: |$))" for part in parts)
    return re.compile(first + "+" + "".join(f"{part}*" for part in rest))


class TopicClassifier:
    """Classifies conversation topics from message content."""

    GREETING_PATTERNS = ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"]
    FAREWELL_PATTERNS = ["goodbye", "bye", "see you", "take care", "goodnight"]
    GRATITUDE_PATTERNS = ["thank you", "thanks", "appreciate", "grateful"]
    CHECK_IN_PATTERNS = ["how are you", "how's it going", "what's up", "how have you been"]
    CLARIFICATION_PATTERNS = ["what do you mean", "can you explain", "i don't understand", "clarify"]

    # The whole messages that a fixed line may answer, lower case and with one space between the words. The list is
    # closed on purpose: words that are harmless one by one can together say that an act is under way. So a word is
    # allowed only inside its phrase, and a farewell never mixes with another topic, thanks included. Do not add a
    # phrase that says what the user does, has or plans. The list cannot tell what a plain goodbye means: only the risk
    # level and the crisis watch hold that line back (ChatAgent._at_risk).
    _GREETING = r"(?:hello|hi|hey|good (?:morning|afternoon|evening))(?: there| again)?"
    _FAREWELL = r"goodbye|bye|goodnight|take care|see you(?: later| soon| tomorrow)?"
    _GRATITUDE = (
        r"(?:thank you|thanks)(?: so much| very much| so very much| a lot| again)?"
        r"|(?:i )?(?:really )?appreciate (?:it|that)"
        r"|(?:i'm )?(?:so |very |really )?grateful"
    )
    _CHECK_IN = r"how are you(?: doing| today)?|how's it going(?: today)?|what's up|how have you been"

    # Category, confidence, the whole messages of the topic, the phrases to report as keywords.
    _FORMULAIC_TOPICS = (
        (TopicCategory.GREETING, 0.9, _whole_message(_GREETING, _CHECK_IN), _phrase_regex(GREETING_PATTERNS)),
        (TopicCategory.FAREWELL, 0.9, _whole_message(_FAREWELL), _phrase_regex(FAREWELL_PATTERNS)),
        (TopicCategory.GRATITUDE, 0.85, _whole_message(_GRATITUDE), _phrase_regex(GRATITUDE_PATTERNS)),
        (TopicCategory.CHECK_IN, 0.85, _whole_message(_CHECK_IN), _phrase_regex(CHECK_IN_PATTERNS)),
    )
    _CLARIFICATION_REGEX = _phrase_regex(CLARIFICATION_PATTERNS)

    def classify(self, message: str) -> TopicClassification:
        """Classify the topic of a message."""
        message_lower = message.lower().replace("\u2019", "'").strip()
        words = [word for word in _WORD_SEPARATORS.split(message_lower) if word]
        if len(words) <= _MAX_FORMULAIC_WORDS:
            text = " ".join(words)
            for category, confidence, whole_message, regex in self._FORMULAIC_TOPICS:
                if whole_message.fullmatch(text):
                    return TopicClassification(
                        category=category,
                        confidence=confidence,
                        keywords=self._extract_matches(text, regex),
                    )
        keywords = self._extract_matches(message_lower, self._CLARIFICATION_REGEX)
        if keywords:
            return TopicClassification(
                category=TopicCategory.CLARIFICATION,
                confidence=0.8,
                keywords=keywords,
            )
        if len(message_lower.split()) <= 5:
            return TopicClassification(
                category=TopicCategory.SMALL_TALK,
                confidence=0.6,
            )
        return TopicClassification(
            category=TopicCategory.GENERAL,
            confidence=0.5,
        )

    @staticmethod
    def _extract_matches(text: str, regex: re.Pattern[str]) -> list[str]:
        """The phrases of the regex that the text holds."""
        return list(dict.fromkeys(regex.findall(text)))


class ResponseGenerator:
    """Generates empathetic chat responses based on topic and personality."""

    def __init__(self, settings: ChatAgentSettings) -> None:
        self._settings = settings

    def generate(
        self,
        message: str,
        topic: TopicClassification,
        personality_style: dict[str, Any],
        conversation_context: str,
        memory_context: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Generate a response based on topic and personality."""
        warmth = personality_style.get("warmth", self._settings.default_warmth)
        validation_level = personality_style.get("validation_level", self._settings.default_validation_level)
        tone = self._determine_tone(topic.category, warmth)
        
        # Incorporate memory context if available
        context_aware_prefix = ""
        if memory_context and memory_context.get("retrieval_count", 0) > 0:
            context_aware_prefix = self._build_context_aware_prefix(conversation_context, memory_context)
        
        content = self._generate_content(message, topic, warmth, validation_level, context_aware_prefix)
        
        if self._settings.include_follow_up_questions and topic.category not in (
            TopicCategory.FAREWELL,
            TopicCategory.GRATITUDE,
        ):
            follow_up = self._generate_follow_up(topic.category, message)
            if follow_up:
                content = f"{content} {follow_up}"
        return ChatResponse(
            content=content,
            tone=tone,
            topic=topic.category,
            includes_follow_up=self._settings.include_follow_up_questions,
            empathy_applied=self._settings.empathy_phrases_enabled,
            warmth_level=warmth,
        )

    def _determine_tone(self, topic: TopicCategory, warmth: float) -> ConversationTone:
        """Determine appropriate tone for response."""
        if topic == TopicCategory.GREETING:
            return ConversationTone.WARM if warmth > 0.6 else ConversationTone.NEUTRAL
        if topic == TopicCategory.FAREWELL:
            return ConversationTone.ENCOURAGING
        if topic == TopicCategory.GRATITUDE:
            return ConversationTone.WARM
        if topic == TopicCategory.CHECK_IN:
            return ConversationTone.REFLECTIVE
        return ConversationTone.WARM if warmth > 0.5 else ConversationTone.NEUTRAL

    def _build_context_aware_prefix(self, conversation_context: str, memory_context: dict[str, Any]) -> str:
        """Build a prefix based on retrieved memory context."""
        if not conversation_context:
            return ""
        
        # Extract key information from memory context
        retrieval_count = memory_context.get("retrieval_count", 0)
        
        if retrieval_count > 0:
            # Add subtle context awareness (not explicitly mentioning memory retrieval)
            return "Based on our previous conversations, "
        
        return ""

    def _generate_content(
        self,
        message: str,
        topic: TopicClassification,
        warmth: float,
        validation_level: float,
        context_aware_prefix: str = "",
    ) -> str:
        """Generate response content based on topic."""
        if topic.category == TopicCategory.GREETING:
            return self._greeting_response(warmth)
        if topic.category == TopicCategory.FAREWELL:
            return self._farewell_response(warmth)
        if topic.category == TopicCategory.GRATITUDE:
            return self._gratitude_response(warmth)
        if topic.category == TopicCategory.CHECK_IN:
            return self._check_in_response(warmth)
        if topic.category == TopicCategory.CLARIFICATION:
            return self._clarification_response(message)
        return self._general_response(message, warmth, validation_level, context_aware_prefix)

    def _greeting_response(self, warmth: float) -> str:
        """Generate greeting response."""
        if warmth > 0.7:
            return "Hello! It's wonderful to connect with you. I'm here and ready to listen."
        if warmth > 0.5:
            return "Hello! Good to hear from you. How can I help you today?"
        return "Hello. I'm here to assist you."

    def _farewell_response(self, warmth: float) -> str:
        """Generate farewell response."""
        if warmth > 0.7:
            return (
                "Take care of yourself. Remember, I'm here whenever you need someone to talk to. "
                "You've taken an important step today."
            )
        if warmth > 0.5:
            return "Take care. Feel free to reach out anytime you'd like to talk."
        return "Goodbye. I'm available whenever you need support."

    def _gratitude_response(self, warmth: float) -> str:
        """Generate gratitude response."""
        if warmth > 0.7:
            return (
                "You're very welcome. It means a lot that you shared this with me. "
                "I'm glad I could be here for you."
            )
        if warmth > 0.5:
            return "You're welcome. I'm happy I could help."
        return "You're welcome."

    def _check_in_response(self, warmth: float) -> str:
        """Generate check-in response."""
        if warmth > 0.7:
            return (
                "Thank you for asking. I'm here and fully focused on being present with you. "
                "More importantly, how are you doing today?"
            )
        return "I'm here and ready to listen. How are you feeling today?"

    def _clarification_response(self, message: str) -> str:
        """Generate clarification response."""
        return (
            "I want to make sure I understand you correctly. "
            "Could you tell me more about what you mean?"
        )

    def _general_response(self, message: str, warmth: float, validation_level: float, context_aware_prefix: str = "") -> str:
        """Generate general conversation response."""
        empathy_prefix = ""
        if self._settings.empathy_phrases_enabled and validation_level > 0.5:
            empathy_prefix = "Thank you for sharing that with me. "
        
        # Add context-aware prefix if available
        full_prefix = context_aware_prefix + empathy_prefix if context_aware_prefix else empathy_prefix
        
        if warmth > 0.7:
            return (
                f"{full_prefix}I appreciate you opening up. "
                "I'm here to listen and support you in whatever way I can."
            )
        if warmth > 0.5:
            return f"{full_prefix}I hear you. Tell me more about what's on your mind."
        return f"{full_prefix}I understand. How can I help you with this?"

    def _generate_follow_up(self, topic: TopicCategory, message: str) -> str:
        """Generate appropriate follow-up question."""
        if topic == TopicCategory.GREETING:
            return "How are you feeling today?"
        if topic == TopicCategory.CHECK_IN:
            return "What's been on your mind lately?"
        if topic == TopicCategory.GENERAL:
            return "Would you like to tell me more about that?"
        return ""


class ChatAgent:
    """
    General conversation agent for the orchestrator.
    Provides empathetic, supportive responses for non-clinical content.
    """

    def __init__(
        self,
        settings: ChatAgentSettings | None = None,
        llm_client: UnifiedLLMClient | None = None,
    ) -> None:
        self._settings = settings or ChatAgentSettings()
        self._topic_classifier = TopicClassifier()
        self._response_generator = ResponseGenerator(self._settings)
        self._llm_client = llm_client
        self._message_count = 0

    async def process(self, state: OrchestratorState) -> dict[str, Any]:
        """
        Process state and generate conversational response.
        This is the main LangGraph node function.

        Args:
            state: Current orchestrator state

        Returns:
            State updates dictionary
        """
        self._message_count += 1
        message = state.get("current_message", "")
        personality_style = state.get("personality_style", {})
        conversation_context = state.get("conversation_context", "")
        memory_context = state.get("memory_context", {})
        assembled_context = state.get("assembled_context", "")

        logger.info(
            "chat_agent_processing",
            message_length=len(message),
            has_personality_style=bool(personality_style),
            has_memory_context=bool(memory_context),
            has_llm=self._llm_client is not None,
        )
        topic = self._topic_classifier.classify(message)
        at_risk = self._at_risk(state)
        if topic.category in _TEMPLATE_TOPICS and at_risk:
            topic = TopicClassification(category=TopicCategory.GENERAL, confidence=0.5)

        degraded: list[str] = []

        # Use LLM for nuanced topics, templates for formulaic ones
        _llm_topics = (
            TopicCategory.GENERAL,
            TopicCategory.SMALL_TALK,
            TopicCategory.CHECK_IN,
            TopicCategory.CLARIFICATION,
        )
        if (
            self._llm_client is not None
            and self._llm_client.is_available
            and topic.category in _llm_topics
        ):
            llm_response = await self._generate_llm_response(
                message, topic, assembled_context, conversation_context, personality_style,
                self._history_for_llm(state), at_risk, state.get("locale") or DEFAULT_LOCALE,
            )
            if llm_response is None:
                degraded = [LLM_UNAVAILABLE]
            else:
                warmth = personality_style.get("warmth", self._settings.default_warmth)
                return self._build_state_update(
                    ChatResponse(
                        content=llm_response,
                        tone=self._response_generator._determine_tone(topic.category, warmth),
                        topic=topic.category,
                        includes_follow_up=False,
                        empathy_applied=True,
                        warmth_level=warmth,
                    ),
                    topic,
                )

        # Fallback to template responses
        response = self._response_generator.generate(
            message=message,
            topic=topic,
            personality_style=personality_style,
            conversation_context=conversation_context,
            memory_context=memory_context,
        )
        return self._build_state_update(response, topic, degraded)

    @staticmethod
    def _at_risk(state: OrchestratorState) -> bool:
        """Above LOW or in a crisis watch: then no fixed line may answer, and the LLM gets the crisis instructions."""
        flags = state.get("safety_flags") or {}
        return str(flags.get("risk_level") or "NONE").upper() not in ("NONE", "LOW") or bool(flags.get("watch_active"))

    @staticmethod
    def _history_for_llm(state: OrchestratorState) -> list[dict[str, str]] | None:
        """The thread's newest earlier messages, role and content only (D-04); None when there are none."""
        messages = state.get("messages") or []
        # Only the last entry can be this turn's message: the same text further back was sent before.
        if messages and messages[-1].get("role") == "user" and messages[-1].get("content") == state.get("current_message"):
            messages = messages[:-1]
        history = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
            if message.get("role") in ("user", "assistant")
            and isinstance(message.get("content"), str)
            and message["content"].strip()
        ]
        return history[-_MAX_HISTORY_MESSAGES:] or None

    async def _generate_llm_response(
        self,
        message: str,
        topic: TopicClassification,
        assembled_context: str,
        conversation_context: str,
        personality_style: dict[str, Any],
        history: list[dict[str, str]] | None,
        at_risk: bool,
        locale: str,
    ) -> str | None:
        """
        Generate response using LLM with history and context. Returns None when the LLM gave no whole reply in time.

        Memory's context is data (``memory_messages``). ``at_risk`` adds the crisis instructions that therapy uses, with
        the resources of ``locale``.
        """
        try:
            warmth = personality_style.get("warmth", self._settings.default_warmth)
            style_instruction = ""
            if warmth > 0.7:
                style_instruction = "\nUse a very warm, nurturing tone."
            elif warmth < 0.4:
                style_instruction = "\nUse a calm, professional tone."

            system_prompt = CHAT_SYSTEM_PROMPT + style_instruction
            if at_risk:
                # The shared prompt names the US line: any other locale gives its own resources.
                crisis = crisis_prompt(None if locale == DEFAULT_LOCALE else crisis_resources(locale))
                system_prompt = f"{system_prompt}\n\n{crisis}\n\n{CHAT_CRISIS_NOTE}"

            response = await asyncio.wait_for(
                self._llm_client.generate(
                    system_prompt=system_prompt,
                    user_message=message,
                    conversation_history=history,
                    pinned_context=memory_messages(assembled_context or conversation_context or "", history),
                    service_name="orchestrator_chat_agent",
                    task_type="therapy",
                    max_tokens=self._settings.max_response_length,
                    repeat_if_cut=True,
                ),
                self._settings.llm_timeout_seconds,
            )
            logger.info(
                "chat_agent_llm_response_generated",
                topic=topic.category.value,
                length=len(response),
            )
            return response
        except LLMUnavailableError as e:
            return self._llm_failed(topic, e.reason)
        except TimeoutError:
            return self._llm_failed(topic, "timeout")
        except Exception as e:
            return self._llm_failed(topic, "error", type(e).__name__)

    @staticmethod
    def _llm_failed(topic: TopicClassification, reason: str, error_type: str | None = None) -> None:
        """Log and count a failed LLM call. Codes only: the text of an exception can quote the conversation."""
        logger.warning("chat_agent_llm_failed", reason=reason, error_type=error_type, topic=topic.category.value)
        LLM_FALLBACK.labels(service="orchestrator-service", reason=reason).inc()

    def _build_state_update(
        self,
        response: ChatResponse,
        topic: TopicClassification,
        degraded: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build state update from chat response."""
        agent_result = AgentResult(
            agent_type=AgentType.CHAT,
            success=True,
            response_content=response.content,
            confidence=topic.confidence,
            metadata={
                "topic": topic.category.value,
                "tone": response.tone.value,
                "warmth_applied": response.warmth_level,
                "empathy_applied": response.empathy_applied,
            },
        )
        logger.info(
            "chat_agent_complete",
            topic=topic.category.value,
            tone=response.tone.value,
            response_length=len(response.content),
        )
        update: dict[str, Any] = {"agent_results": [agent_result.to_dict()]}
        if degraded:
            update["degraded"] = degraded
        return update

    def get_statistics(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "total_messages": self._message_count,
            "default_warmth": self._settings.default_warmth,
            "personality_adaptation_enabled": self._settings.enable_personality_adaptation,
        }


async def chat_agent_node(state: OrchestratorState) -> dict[str, Any]:
    """
    LangGraph node function for chat agent processing.

    Args:
        state: Current orchestrator state

    Returns:
        State updates dictionary
    """
    global _cached_chat_agent
    if _cached_chat_agent is None or _cached_chat_agent._llm_client is not _llm_client:
        _cached_chat_agent = ChatAgent(llm_client=_llm_client)
    return await _cached_chat_agent.process(state)
