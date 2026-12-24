"""
Solace-AI Memory Service - LLM Context Assembly.
Assembles context for LLM within token budget with priority-based inclusion.
"""
from __future__ import annotations
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, TYPE_CHECKING
from uuid import UUID, uuid4
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

if TYPE_CHECKING:
    from .service import MemoryRecord

logger = structlog.get_logger(__name__)

# Order in which the selected sections are written into the context. Which sections are
# selected is decided by priority; an unknown section type is written last.
_DISPLAY_ORDER = ("system_prompt", "safety_context", "user_profile", "therapeutic_context",
                  "previous_summary", "known_facts", "retrieved_context", "recent_messages", "current_input")
# Most tokens kept free for the newest turns when the current message would use up the budget
_NEWEST_TURN_FLOOR = 100
# Counted for the header of the history section
_HISTORY_HEADER_TOKENS = 5
# Between the two kept ends of a shortened message
_CUT_MARK = " ... "
# The control characters and the two Unicode separators: every character that can start a new line is one
_LINE_BREAKS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")


def one_line(text: Any) -> str:
    """``text`` without line breaks, so that stored text cannot write a header or a turn of its own."""
    return _LINE_BREAKS.sub(" ", str(text)).strip()


def speaker(record: Any) -> str:
    """Who said a stored turn: the assistant or, for every other stored role, the user."""
    return "assistant" if getattr(record, "metadata", {}).get("role") == "assistant" else "user"


class ContextAssemblerSettings(BaseSettings):
    """Configuration for context assembly."""
    default_token_budget: int = Field(default=8000, description="Default token budget")
    system_prompt_budget: int = Field(default=1000, description="System prompt token allocation")
    safety_context_budget: int = Field(default=500, description="Safety context token allocation")
    safety_context_minimum: int = Field(
        default=100, description="Safety allocation at any budget: room for a crisis history with every category")
    user_profile_budget: int = Field(default=500, description="User profile token allocation")
    recent_messages_budget: int = Field(default=4000, description="Recent messages token allocation")
    retrieved_context_budget: int = Field(default=2000, description="Retrieved context allocation")
    previous_summary_budget: int = Field(default=500, description="Previous session summary cap")
    known_facts_budget: int = Field(default=500, description="Known facts cap")
    response_buffer: int = Field(default=1000, description="Reserved for response")
    max_recent_messages: int = Field(default=20, description="Max recent messages to include")
    relevance_threshold: Decimal = Field(default=Decimal("0.5"), ge=0, le=1)
    chars_per_token: int = Field(default=4, description="Approximate chars per token")
    enable_compression: bool = Field(default=True, description="Enable context compression")
    model_config = SettingsConfigDict(env_prefix="CONTEXT_", env_file=".env", extra="ignore")


@dataclass
class TokenAllocation:
    """Token allocation for context sections."""
    system_prompt: int = 0
    safety_context: int = 0
    user_profile: int = 0
    recent_messages: int = 0
    retrieved_context: int = 0
    therapeutic_context: int = 0
    remaining: int = 0


class ContextSection(BaseModel):
    """A section of assembled context."""
    section_type: str = Field(...)
    content: str = Field(default="")
    token_count: int = Field(default=0)
    priority: int = Field(default=5, ge=1, le=10)
    source: str = Field(default="unknown")


class ContextAssemblyOutput(BaseModel):
    """Output from context assembly."""
    context_id: UUID = Field(default_factory=uuid4)
    assembled_context: str = Field(default="")
    total_tokens: int = Field(default=0)
    token_breakdown: dict[str, int] = Field(default_factory=dict)
    sources_used: list[str] = Field(default_factory=list)
    retrieval_count: int = Field(default=0)
    sections_included: int = Field(default=0)
    truncated: bool = Field(default=False)


class ContextAssembler:
    """Assembles LLM context from multiple memory sources within token budget."""

    def __init__(self, settings: ContextAssemblerSettings | None = None) -> None:
        self._settings = settings or ContextAssemblerSettings()
        self._system_prompt_template = self._load_system_prompt_template()
        self._safety_context_cache: dict[UUID, str] = {}

    @property
    def max_recent_messages(self) -> int:
        """The most stored turns that a context can hold."""
        return self._settings.max_recent_messages

    async def assemble(self, user_id: UUID, session_id: UUID | None, current_message: str | None,
                       token_budget: int, include_safety: bool, include_therapeutic: bool,
                       retrieval_query: str | None, priority_topics: list[str],
                       working_memory: list[Any], session_memory: list[Any],
                       user_profile: dict[str, Any], previous_summary: str | None = None,
                       facts: Sequence[str] = ()) -> ContextAssemblyOutput:
        """Assemble context for LLM within token budget."""
        start_time = time.perf_counter()
        allocation = self._calculate_allocation(token_budget)
        sections: list[ContextSection] = []
        sources_used: list[str] = []
        retrieval_count = 0
        system_section = self._build_system_prompt_section(allocation.system_prompt)
        if system_section.content:
            sections.append(system_section)
            sources_used.append("system_prompt")
        if include_safety:
            safety_section = self._build_safety_section(user_id, user_profile, allocation.safety_context)
            if safety_section.content:
                sections.append(safety_section)
                sources_used.append("safety_context")
        profile_section = self._build_user_profile_section(user_profile, allocation.user_profile)
        if profile_section.content:
            sections.append(profile_section)
            sources_used.append("user_profile")
        therapeutic_section: ContextSection | None = None
        if include_therapeutic:
            therapeutic_section = self._build_therapeutic_section(user_profile, allocation.therapeutic_context)
            if therapeutic_section.content:
                sources_used.append("therapeutic_context")
        recent = self._recent_records(working_memory, session_memory, current_message)
        turn_tokens = [self._estimate_tokens(self._turn_line(msg)) for msg in recent]
        reserved = sum(s.token_count for s in sections if s.priority >= 8)
        current_section: ContextSection | None = None
        message_cut = False
        if current_message:
            # A message too long for the budget is shortened, so that the safety section and
            # the newest turn keep their place. It is not shortened for the turns before the
            # newest, but once it is, they get their part of the floor as well.
            room = self._message_room(token_budget, reserved, turn_tokens[-1:])
            shown = one_line(current_message)
            if self._estimate_tokens(shown) > room:
                room = self._message_room(token_budget, reserved, turn_tokens)
                shown = self._compress_message(shown, max(room, 10), keep_end=True) or ""
                message_cut = True
            current_section = ContextSection(
                section_type="current_input", content=f"\n[Current Message]\nUser: {shown}",
                token_count=self._estimate_tokens(shown) + 10, priority=10, source="current_input",
            )
            reserved += current_section.token_count
        left = token_budget - reserved
        if therapeutic_section and therapeutic_section.content:
            reserved += therapeutic_section.token_count
        # History gets only what the other sections of priority 8 or higher leave, so it is
        # never cut from its end, which is where the newest turns are. It may take the room of
        # the therapeutic section to reach the floor, but never more than is left.
        messages_section = self._build_recent_messages_section(
            working_memory, session_memory,
            max(min(allocation.recent_messages, token_budget - reserved), min(_NEWEST_TURN_FLOOR, left)),
            current_message=current_message,
        )
        if messages_section.content:
            sections.append(messages_section)
            sources_used.append("recent_messages")
        # Same priority as the history, but the newest turn is selected first
        if therapeutic_section and therapeutic_section.content:
            sections.append(therapeutic_section)
        # Below the history in priority, so they never take its room
        for section in (self._build_previous_summary_section(previous_summary), self._build_facts_section(facts)):
            if section.content:
                sections.append(section)
                sources_used.append(section.source)
        if retrieval_query or priority_topics:
            retrieved_section, count = self._build_retrieved_section(
                session_memory, retrieval_query, priority_topics, allocation.retrieved_context
            )
            if retrieved_section.content:
                sections.append(retrieved_section)
                sources_used.append("retrieved_context")
                retrieval_count = count
        if current_section:
            sections.append(current_section)
            sources_used.append("current_input")
        sections.sort(key=lambda s: s.priority, reverse=True)
        final_context, token_breakdown, truncated = self._assemble_sections(sections, token_budget)
        total_tokens = sum(token_breakdown.values())
        assembly_time_ms = int((time.perf_counter() - start_time) * 1000)
        logger.debug("context_assembled", user_id=str(user_id), total_tokens=total_tokens,
                     sections=len(sections), time_ms=assembly_time_ms)
        return ContextAssemblyOutput(
            assembled_context=final_context, total_tokens=total_tokens,
            token_breakdown=token_breakdown, sources_used=sources_used,
            retrieval_count=retrieval_count, sections_included=len(sections),
            truncated=truncated or message_cut,
        )

    @staticmethod
    def _message_room(token_budget: int, reserved: int, turn_tokens: list[int]) -> int:
        """Tokens for the current message beside the given turns: at least half of the budget."""
        # The turns count up to the floor; an empty history is only its header
        history_floor = min(_NEWEST_TURN_FLOOR, _HISTORY_HEADER_TOKENS + sum(turn_tokens))
        return max(token_budget - reserved - history_floor, token_budget // 2) - 10

    def _calculate_allocation(self, total_budget: int) -> TokenAllocation:
        """Calculate token allocation for each section."""
        available = total_budget - self._settings.response_buffer
        system = min(self._settings.system_prompt_budget, available // 8)
        safety = max(min(self._settings.safety_context_budget, available // 16),
                     self._settings.safety_context_minimum)
        profile = min(self._settings.user_profile_budget, available // 16)
        therapeutic = available // 16
        recent = min(self._settings.recent_messages_budget, available // 2)
        retrieved = min(self._settings.retrieved_context_budget, available // 4)
        remaining = available - (system + safety + profile + therapeutic + recent + retrieved)
        return TokenAllocation(
            system_prompt=system, safety_context=safety, user_profile=profile,
            recent_messages=recent, retrieved_context=retrieved,
            therapeutic_context=therapeutic, remaining=max(0, remaining),
        )

    def _build_system_prompt_section(self, budget: int) -> ContextSection:
        """Build system prompt section."""
        prompt = self._system_prompt_template
        if self._estimate_tokens(prompt) > budget:
            prompt = self._truncate_to_tokens(prompt, budget)
        return ContextSection(
            section_type="system_prompt", content=f"[System]\n{prompt}",
            token_count=self._estimate_tokens(prompt), priority=10, source="system_prompt",
        )

    def _build_safety_section(self, user_id: UUID, profile: dict[str, Any], budget: int) -> ContextSection:
        """Build safety context section."""
        safety_info = profile.get("safety", {})
        if not safety_info:
            return ContextSection(section_type="safety_context", priority=9, source="safety_context")
        parts = ["[Safety Context - CRITICAL INFORMATION]"]
        if crisis_history := safety_info.get("crisis_history"):
            parts.append(f"Crisis History: {crisis_history}")
        if safety_plan := safety_info.get("safety_plan"):
            parts.append(f"Safety Plan Active: {safety_plan}")
        if risk_factors := safety_info.get("risk_factors"):
            parts.append(f"Known Risk Factors: {', '.join(risk_factors)}")
        if emergency_contacts := safety_info.get("emergency_contacts"):
            parts.append(f"Emergency Contacts: Available")
        if protective_factors := safety_info.get("protective_factors"):
            parts.append(f"Protective Factors: {', '.join(protective_factors)}")
        content = self._joined(parts)
        if self._estimate_tokens(content) > budget:
            content = self._truncate_to_tokens(content, budget)
        return ContextSection(
            section_type="safety_context", content=content,
            token_count=self._estimate_tokens(content), priority=9, source="safety_context",
        )

    def _build_user_profile_section(self, profile: dict[str, Any], budget: int) -> ContextSection:
        """Build user profile section."""
        facts = profile.get("facts", {})
        if not facts:
            return ContextSection(section_type="user_profile", priority=7, source="user_profile")
        parts = ["[User Profile]"]
        for key, value in list(facts.items())[:10]:
            parts.append(f"- {key}: {value}")
        if preferences := profile.get("preferences", {}):
            parts.extend(["", "Preferences:"])
            for key, value in list(preferences.items())[:5]:
                parts.append(f"- {key}: {value}")
        content = self._joined(parts)
        if self._estimate_tokens(content) > budget:
            content = self._truncate_to_tokens(content, budget)
        return ContextSection(
            section_type="user_profile", content=content,
            token_count=self._estimate_tokens(content), priority=7, source="user_profile",
        )

    def _build_therapeutic_section(self, profile: dict[str, Any], budget: int) -> ContextSection:
        """Build therapeutic context section."""
        therapeutic = profile.get("therapeutic", {})
        if not therapeutic:
            return ContextSection(section_type="therapeutic_context", priority=8, source="therapeutic")
        parts = ["[Therapeutic Context]"]
        if treatment_plan := therapeutic.get("treatment_plan"):
            parts.append(f"Active Treatment: {treatment_plan}")
        if current_phase := therapeutic.get("current_phase"):
            parts.append(f"Treatment Phase: {current_phase}")
        if techniques := therapeutic.get("effective_techniques"):
            parts.append(f"Effective Techniques: {', '.join(techniques[:5])}")
        if homework := therapeutic.get("pending_homework"):
            parts.append(f"Pending Homework: {homework}")
        if goals := therapeutic.get("active_goals"):
            parts.append(f"Active Goals: {', '.join(goals[:3])}")
        content = self._joined(parts)
        if self._estimate_tokens(content) > budget:
            content = self._truncate_to_tokens(content, budget)
        return ContextSection(
            section_type="therapeutic_context", content=content,
            token_count=self._estimate_tokens(content), priority=8, source="therapeutic",
        )

    @staticmethod
    def _joined(parts: Sequence[str]) -> str:
        """The lines of a section; stored text inside one of them cannot break it into more."""
        return "\n".join(one_line(part) for part in parts)

    def _build_previous_summary_section(self, summary: str | None) -> ContextSection:
        """Build the section with the summary of the user's previous session."""
        shown = one_line(summary or "")
        # It has no label in front of it: one that does not start with a word could look like a header
        if shown and not shown[0].isalnum():
            shown = f"- {shown}"
        content = f"[Previous Session Summary]\n{shown}" if shown else ""
        return self._capped_section("previous_summary", content, self._settings.previous_summary_budget, priority=7)

    def _build_facts_section(self, facts: Sequence[str]) -> ContextSection:
        """Build the section with the known facts about the user."""
        content = self._joined(["[Known Facts]", *(f"- {fact}" for fact in facts)]) if facts else ""
        return self._capped_section("known_facts", content, self._settings.known_facts_budget, priority=6)

    def _capped_section(self, section_type: str, content: str, cap: int, priority: int) -> ContextSection:
        """A section of at most ``cap`` tokens; empty without content."""
        content = self._truncate_to_tokens(content, cap)
        return ContextSection(section_type=section_type, content=content, priority=priority, source=section_type,
                              token_count=self._estimate_tokens(content) if content else 0)

    def _recent_records(self, working_memory: list[Any], session_memory: list[Any],
                        current_message: str | None) -> list[Any]:
        """Return the newest stored turns, oldest first, without the current message."""
        # Deduplicate records that appear in both working and session memory
        seen: set[Any] = set()
        unique_records: list[Any] = []
        for record in list(working_memory) + list(session_memory):
            rid = getattr(record, 'record_id', None) or id(record)
            if rid not in seen:
                seen.add(rid)
                unique_records.append(record)
        all_messages = sorted(unique_records, key=lambda m: getattr(m, 'created_at', datetime.min.replace(tzinfo=timezone.utc)))
        # The current message has its own section; do not repeat its stored record
        if current_message and all_messages:
            last = all_messages[-1]
            if speaker(last) == "user" and getattr(last, 'content', None) == current_message:
                all_messages = all_messages[:-1]
        return all_messages[-self._settings.max_recent_messages:]

    @staticmethod
    def _turn_line(msg: Any) -> str:
        """Write one stored turn as a line of the history."""
        content = msg.content if hasattr(msg, 'content') else str(msg)
        return f"{speaker(msg).capitalize()}: {one_line(content)}"

    def _build_recent_messages_section(self, working_memory: list[Any],
                                        session_memory: list[Any], budget: int,
                                        current_message: str | None = None) -> ContextSection:
        """Build recent messages section: filled newest-first, written oldest-to-newest."""
        recent = self._recent_records(working_memory, session_memory, current_message)
        kept: list[str] = []
        total_tokens = _HISTORY_HEADER_TOKENS
        for msg in reversed(recent):
            line = self._turn_line(msg)
            line_tokens = self._estimate_tokens(line)
            if total_tokens + line_tokens > budget:
                room = budget - total_tokens - 10
                # The newest message is always kept, compressed if it alone is too large
                if not kept:
                    kept.append(self._compress_message(line, max(room, 10), keep_end=True))
                    total_tokens += self._estimate_tokens(kept[-1])
                elif self._settings.enable_compression:
                    compressed = self._compress_message(line, room, keep_end=True)
                    if compressed:
                        kept.append(compressed)
                        total_tokens += self._estimate_tokens(compressed)
                break
            kept.append(line)
            total_tokens += line_tokens
        parts = ["[Conversation History]", *reversed(kept)]
        content = "\n".join(parts)
        return ContextSection(
            section_type="recent_messages", content=content,
            token_count=total_tokens, priority=8, source="recent_messages",
        )

    def _build_retrieved_section(self, memory_records: list[Any], query: str | None,
                                  priority_topics: list[str], budget: int) -> tuple[ContextSection, int]:
        """Build retrieved context section using RAG-style retrieval."""
        if not query and not priority_topics:
            return ContextSection(section_type="retrieved_context", priority=6, source="retrieved"), 0
        search_terms = [query] if query else []
        search_terms.extend(priority_topics)
        relevant_records = []
        tier_authority = {"tier_5": 1.0, "tier_4": 0.8, "tier_3": 0.6, "tier_2": 0.4, "tier_1": 0.2}
        for record in memory_records:
            content = record.content if hasattr(record, 'content') else str(record)
            content_lower = content.lower()
            matched = sum(1 for term in search_terms if term.lower() in content_lower)
            total_terms = max(len(search_terms), 1)
            semantic_score = min(matched / total_terms, 1.0)
            if semantic_score == 0:
                continue
            import math
            age_days = 0.0
            if hasattr(record, 'created_at') and record.created_at:
                from datetime import datetime, timezone
                now = datetime.now(timezone.utc)
                created = record.created_at if record.created_at.tzinfo else record.created_at.replace(tzinfo=timezone.utc)
                age_days = max((now - created).total_seconds() / 86400, 0.0)
            recency_score = math.exp(-age_days / 30.0)
            importance = float(record.importance_score) if hasattr(record, 'importance_score') else 0.5
            tier = getattr(record, 'tier', 'tier_3')
            authority = tier_authority.get(str(tier), 0.5)
            score = (semantic_score * 0.4) + (recency_score * 0.3) + (importance * 0.2) + (authority * 0.1)
            relevant_records.append((record, score))
        relevant_records.sort(key=lambda x: x[1], reverse=True)
        parts = ["[Retrieved Context]"]
        total_tokens = 5
        count = 0
        for record, score in relevant_records[:10]:
            content = one_line(record.content if hasattr(record, 'content') else record)
            line_tokens = self._estimate_tokens(content)
            if total_tokens + line_tokens > budget:
                break
            parts.append(f"- {content}")
            total_tokens += line_tokens
            count += 1
        content = "\n".join(parts) if count > 0 else ""
        return ContextSection(
            section_type="retrieved_context", content=content,
            token_count=total_tokens if count > 0 else 0, priority=6, source="retrieved",
        ), count

    def _assemble_sections(self, sections: list[ContextSection],
                           budget: int) -> tuple[str, dict[str, int], bool]:
        """Select sections in the given (priority) order; write them in display order."""
        parts: list[tuple[str, str]] = []
        breakdown: dict[str, int] = {}
        total_tokens = 0
        truncated = False
        for section in sections:
            if not section.content:
                continue
            if total_tokens + section.token_count <= budget:
                parts.append((section.section_type, section.content))
                breakdown[section.section_type] = section.token_count
                total_tokens += section.token_count
            else:
                remaining = budget - total_tokens
                if remaining > 50:
                    truncated_content = self._truncate_to_tokens(section.content, remaining)
                    parts.append((section.section_type, truncated_content))
                    breakdown[section.section_type] = self._estimate_tokens(truncated_content)
                    total_tokens += breakdown[section.section_type]
                truncated = True
                break
        parts.sort(key=lambda part: _DISPLAY_ORDER.index(part[0])
                   if part[0] in _DISPLAY_ORDER else len(_DISPLAY_ORDER))
        return "\n\n".join(content for _, content in parts), breakdown, truncated

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        return max(1, len(text) // self._settings.chars_per_token)

    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to approximately max_tokens."""
        max_chars = max_tokens * self._settings.chars_per_token
        if len(text) <= max_chars:
            return text
        truncated = text[:max_chars - 20]
        last_period = truncated.rfind('.')
        last_newline = truncated.rfind('\n')
        break_point = max(last_period, last_newline)
        if break_point > max_chars // 2:
            return truncated[:break_point + 1] + "..."
        return truncated + "..."

    def _compress_message(self, message: str, max_tokens: int, keep_end: bool = False) -> str | None:
        """Compress a message to fit within token budget.

        With keep_end the middle is cut, not the end: one third of the room goes to the start
        and two thirds to the ending, where the latest words are.
        """
        if max_tokens < 10:
            return None
        max_chars = max_tokens * self._settings.chars_per_token
        if len(message) <= max_chars:
            return message
        if keep_end:
            kept_chars = max(max_chars - len(_CUT_MARK), 3)
            head = kept_chars // 3
            return message[:head] + _CUT_MARK + message[head - kept_chars:]
        return message[:max_chars - 3] + "..."

    def _load_system_prompt_template(self) -> str:
        """Load the default system prompt template."""
        return (
            "You are Solace-AI, a compassionate and professional AI therapeutic assistant. "
            "Your role is to provide supportive, evidence-based mental health guidance while "
            "maintaining appropriate boundaries. Always prioritize user safety. If you detect "
            "signs of crisis or immediate danger, provide crisis resources and encourage "
            "professional help. Use therapeutic techniques appropriately based on the user's "
            "treatment context. Be warm, empathetic, and non-judgmental in all interactions."
        )

    def get_token_budget_breakdown(self, total_budget: int) -> dict[str, int]:
        """Get a breakdown of how tokens would be allocated."""
        allocation = self._calculate_allocation(total_budget)
        return {
            "system_prompt": allocation.system_prompt,
            "safety_context": allocation.safety_context,
            "user_profile": allocation.user_profile,
            "therapeutic_context": allocation.therapeutic_context,
            "previous_summary": self._settings.previous_summary_budget,
            "known_facts": self._settings.known_facts_budget,
            "recent_messages": allocation.recent_messages,
            "retrieved_context": allocation.retrieved_context,
            "remaining": allocation.remaining,
            "response_buffer": self._settings.response_buffer,
        }
