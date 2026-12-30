"""
Solace-AI Therapy Service - Response Generation Helpers.
Helper functions for generating therapeutic responses, summaries, and recommendations.
"""
from __future__ import annotations
import re
from typing import Any

from ..schemas import SessionPhase, RiskLevel, TechniqueDTO, TreatmentPlanDTO, SessionSummaryDTO


def _listed(resources: list[dict[str, str]]) -> str:
    """The ``crisis_resources`` entries, one per line."""
    return "\n".join(f"• {resource['name']}: {resource['contact']}" for resource in resources)


def _names(text: str, resource: dict[str, str]) -> bool:
    """Whether ``text`` gives the user a way to reach ``resource``: its number, or its address.

    The name alone does not count, because "contact emergency services" gives no one to call.
    """
    contact = resource["contact"]
    numbers = re.findall(r"\d+", contact)
    if numbers:
        return any(re.search(rf"(?<![\d-]){number}(?![\d-])", text) for number in numbers)
    return contact.removeprefix("https://").lower() in text.lower()


class ResponseGenerator:
    """Helper class for generating therapeutic responses and summaries."""

    @staticmethod
    def generate_therapeutic_response(
        session: Any,
        message: str,
        technique: TechniqueDTO | None,
        conversation_history: list[dict[str, str]],
    ) -> str:
        """Generate therapeutic response with empathy and technique integration."""
        phase_map = {
            SessionPhase.PRE_SESSION: "Let's prepare to begin our session.",
            SessionPhase.OPENING: "Thank you for sharing that with me. How are you feeling today?",
            SessionPhase.WORKING: "I appreciate you opening up about this. Let's explore that together.",
            SessionPhase.CLOSING: "That's a valuable insight. Let's think about how you can use this going forward.",
            SessionPhase.POST_SESSION: "Thank you for our session today. Take care until we meet again.",
        }
        response = phase_map.get(session.current_phase, "I'm here to support you.")
        if technique:
            response += f"\n\nI'd like to try a technique called '{technique.name}' with you. {technique.description}"
        if session.current_phase == SessionPhase.CLOSING and session.insights_gained:
            response += f"\n\nToday we covered: {', '.join(session.insights_gained[:2])}."
        return response

    @staticmethod
    def generate_initial_message(session_number: int, treatment_plan: TreatmentPlanDTO) -> str:
        """Generate initial session greeting. It recommends a human clinician when the plan needs one (D-05), and says
        no score, severity or diagnosis."""
        if session_number == 1:
            welcome = "Welcome to your first session. This is a safe space where we can work together on your well-being."
            question = "How are you feeling today?"
        else:
            welcome = f"Welcome back to session {session_number}. I'm glad you're here."
            question = "How have things been since we last spoke?"
        if treatment_plan.referral_required:
            welcome += (" I also recommend that you talk with a licensed clinician, such as a doctor or a therapist. "
                        "I can support you along the way, but I can't replace that care.")
        return f"{welcome} {question}"

    @staticmethod
    def generate_suggested_agenda(treatment_plan: TreatmentPlanDTO, session_number: int) -> list[str]:
        """Generate suggested session agenda."""
        agenda = ["Check in on current mood and wellbeing"]
        if session_number > 1:
            agenda.append("Review homework from last session")
        phase_items = {1: "Build understanding of your experience", 2: "Practice core therapeutic skills"}
        agenda.append(phase_items.get(treatment_plan.current_phase, "Consolidate progress and skills"))
        agenda.append("Identify today's focus area")
        return agenda

    @staticmethod
    def generate_session_summary(session: Any, duration_minutes: int) -> SessionSummaryDTO:
        """Generate comprehensive session summary."""
        return SessionSummaryDTO(
            session_id=session.session_id,
            user_id=session.user_id,
            session_number=session.session_number,
            duration_minutes=duration_minutes,
            techniques_used=session.techniques_used,
            skills_practiced=session.skills_practiced,
            insights_gained=session.insights_gained,
            homework_assigned=session.homework_assigned,
            session_rating=session.session_rating,
            summary_text=ResponseGenerator.generate_summary_text(session),
            next_session_focus=ResponseGenerator.generate_next_focus(session),
        )

    @staticmethod
    def generate_summary_text(session: Any) -> str:
        """Generate natural language summary."""
        parts = [f"Session {session.session_number} covered {len(session.topics_covered)} key areas."]
        if session.techniques_used:
            parts.append(f"We worked with {', '.join([t.name for t in session.techniques_used[:2]])}.")
        if session.skills_practiced:
            parts.append(f"You practiced {len(session.skills_practiced)} skills.")
        if session.insights_gained:
            parts.append("You gained important insights about your experience.")
        return " ".join(parts)

    @staticmethod
    def generate_next_focus(session: Any) -> str:
        """Generate next session focus suggestion."""
        if len(session.skills_practiced) > 0:
            return f"Continue practicing {session.skills_practiced[0]} and build on today's progress."
        return "Continue building on the skills and insights from today's session."

    @staticmethod
    def generate_recommendations(session: Any) -> list[str]:
        """Generate post-session recommendations."""
        recs = []
        if session.current_risk != RiskLevel.NONE:
            recs.append("Maintain awareness of safety resources")
        if session.homework_assigned:
            recs.append("Complete assigned homework before next session")
        if session.skills_practiced:
            recs.append(f"Practice {session.skills_practiced[0]} in daily life")
        recs.extend(["Monitor mood and note any significant changes", "Schedule next session within one week"])
        return recs

    @staticmethod
    def generate_next_steps(session: Any) -> list[str]:
        """Generate immediate next steps for user."""
        phase_steps = {
            SessionPhase.OPENING: ["Share more about what brings you here today"],
            SessionPhase.WORKING: ["Continue exploring your thoughts and feelings"],
            SessionPhase.CLOSING: ["Reflect on today's insights"],
            SessionPhase.POST_SESSION: ["Practice techniques between sessions"],
        }
        return phase_steps.get(session.current_phase, ["Continue our work together"])

    @staticmethod
    def generate_crisis_response(resources: list[dict[str, str]]) -> str:
        """Generate crisis intervention response. It names only the given ``crisis_resources`` entries."""
        return (
            "I'm hearing that you're going through something very serious right now. Your safety is the top priority. "
            "I want to make sure you have immediate support.\n\n"
            f"Please reach out to a crisis counselor:\n{_listed(resources)}\n\n"
            "These services are available 24/7 and trained professionals can help you right now. "
            "Would you like to talk about what's happening?"
        )

    @staticmethod
    def generate_safety_checkin_response(resources: list[dict[str, str]]) -> str:
        """Generate the reply of a session at risk when the LLM gave none. It names only the given entries."""
        return (
            "I'm glad you're here. Before we go on, I'd like to check in on how safe you feel right now.\n\n"
            f"If you don't feel safe, or things get harder, please reach out right away:\n{_listed(resources)}\n\n"
            "Do you feel safe at the moment, and is there someone you trust who can be with you?"
        )

    @staticmethod
    def generate_safety_next_steps() -> list[str]:
        """Generate the next steps beside the safety check-in, which itself lists the resources."""
        return [
            "Say whether you feel safe right now",
            "Reach out to one of the listed services if you don't feel safe",
            "Stay with someone you trust if you can",
        ]

    @staticmethod
    def with_resources(reply: str, resources: list[dict[str, str]]) -> str:
        """Return ``reply``, with the ``crisis_resources`` entries added unless it names every one of them: one way to
        reach somebody is not enough for a person who cannot speak freely, or who is in danger now (WS-15.F7)."""
        if all(_names(reply, resource) for resource in resources):
            return reply
        return f"{reply}\n\nIf you need support right away, you can reach out here:\n{_listed(resources)}"
