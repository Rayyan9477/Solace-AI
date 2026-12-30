"""
Solace-AI Therapy Service - Session State Management.
Manages therapy session lifecycle, phase transitions, and state tracking.
"""
from __future__ import annotations
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from abc import ABC, abstractmethod
from ..schemas import SessionPhase, RiskLevel, TechniqueDTO, HomeworkDTO
from .models import SessionState, PhaseTransitionResult

logger = structlog.get_logger(__name__)

# So long after an erasure is the user refused, also with a new session: longer than an access token lives and a turn
# runs. It ends, because the direct delete route erases this service only and leaves the account alive.
ERASURE_LOCK_SECONDS = 7200


def erasure_lock_end() -> datetime:
    """The end of the lock of an erasure that starts now. Whatever the user began before that time is erased."""
    return datetime.now(timezone.utc) + timedelta(seconds=ERASURE_LOCK_SECONDS)


class SessionRemoved(RuntimeError):
    """The session was ended, deleted or erased, so it is not written again. Not a conflict, and not a failure."""

    def __init__(self, session_id: UUID) -> None:
        self.session_id = session_id
        super().__init__(f"session has been removed: {session_id}")


class SessionErased(SessionRemoved):
    """A worker has erased the user, so neither this session nor this plan is written. What the user began before
    ``until`` is refused, and leaves the memory of every worker."""

    def __init__(self, entity_id: UUID, until: datetime | None = None) -> None:
        super().__init__(entity_id)
        self.until = until or erasure_lock_end()


def count_user_turns(session: SessionState) -> int:
    """How often the user has spoken. The phase rules count this: the replies in ``messages`` are not engagement."""
    return sum(1 for message in session.messages if message.get("role") == "user")


class SessionRepository(ABC):
    """Repository interface for persistent session storage."""

    @abstractmethod
    async def save_session(self, session: SessionState) -> None: ...

    @abstractmethod
    async def get_session(self, session_id: UUID) -> SessionState | None: ...

    @abstractmethod
    async def get_active_sessions(self, user_id: UUID | None = None) -> list[SessionState]: ...

    @abstractmethod
    async def delete_session(self, session_id: UUID) -> None: ...

    @abstractmethod
    async def get_session_count(self, user_id: UUID) -> int: ...


class SessionManagerSettings(BaseSettings):
    """Session manager configuration."""
    min_opening_duration_sec: int = Field(default=180)
    max_session_duration_min: int = Field(default=60)
    min_engagement_score: float = Field(default=0.3)
    enable_flexible_transitions: bool = Field(default=False)
    track_detailed_metrics: bool = Field(default=True)
    model_config = SettingsConfigDict(env_prefix="SESSION_MANAGER_", env_file=".env", extra="ignore")


class SessionManager:
    """
    Manages therapy session state and phase transitions.

    Implements session state machine with flexible phase transitions based on
    clinical criteria, user engagement, and safety considerations.
    """

    def __init__(self, settings: SessionManagerSettings | None = None) -> None:
        self._settings = settings or SessionManagerSettings()
        self._active_sessions: dict[UUID, SessionState] = {}
        # When a request last asked for each of them (monotonic): by that they leave the memory (WS-15.F7).
        self._last_used: dict[UUID, float] = {}
        self._user_session_counts: dict[UUID, int] = {}
        logger.info("session_manager_initialized", settings_applied=True)

    def create_session(
        self,
        user_id: UUID,
        treatment_plan_id: UUID,
        context: dict[str, Any],
        session_number: int | None = None,
    ) -> tuple[UUID, SessionState]:
        """
        Create new therapy session.

        Args:
            user_id: User identifier
            treatment_plan_id: Associated treatment plan
            context: Initial session context
            session_number: The number that the stores give it (MVP-318). It gets a higher one when this process has
                given that number meanwhile, and without one the next that this process knows of

        Returns:
            Tuple of (session_id, session_state)
        """
        session_number = self.next_number(user_id, session_number or 1)

        session = SessionState(
            user_id=user_id,
            treatment_plan_id=treatment_plan_id,
            session_number=session_number,
            current_phase=SessionPhase.PRE_SESSION,
        )

        self.put_session(session)

        logger.info(
            "session_created",
            session_id=str(session.session_id),
            user_id=str(user_id),
            session_number=session_number
        )

        return session.session_id, session

    def next_number(self, user_id: UUID, at_least: int) -> int:
        """Give out a number that is higher than all that this process knows of the user."""
        number = max(at_least, self._user_session_counts.get(user_id, 0) + 1)
        self.note_session_number(user_id, number)
        return number

    def note_session_number(self, user_id: UUID, session_number: int) -> None:
        """Take note of a number that a session of the user has: the next one is higher."""
        self._user_session_counts[user_id] = max(session_number, self._user_session_counts.get(user_id, 0))

    def get_session(self, session_id: UUID) -> SessionState | None:
        """
        Retrieve active session state.

        Args:
            session_id: Session identifier

        Returns:
            Session state or None if not found
        """
        session = self._active_sessions.get(session_id)
        if session is not None:
            self._last_used[session_id] = time.monotonic()
        return session

    def put_session(self, session: SessionState) -> None:
        """Insert/replace a session in the in-process working cache.

        Used by the orchestrator to hydrate the cache from the durable store on a
        cache miss (REV-16 read-through), so subsequent in-request mutations alias
        the same object.
        """
        self._active_sessions[session.session_id] = session
        self._last_used[session.session_id] = time.monotonic()

    def update_state(
        self,
        session_id: UUID,
        updates: dict[str, Any],
    ) -> SessionState | None:
        """
        Update session state with new values.

        Args:
            session_id: Session identifier
            updates: Dictionary of state updates

        Returns:
            Updated session state or None if session not found
        """
        session = self._active_sessions.get(session_id)
        if not session:
            logger.warning("session_not_found", session_id=str(session_id))
            return None

        for key, value in updates.items():
            if hasattr(session, key):
                if key == "topics_covered" and isinstance(value, str):
                    if value not in session.topics_covered:
                        session.topics_covered.append(value)
                elif key == "skills_practiced" and isinstance(value, str):
                    if value not in session.skills_practiced:
                        session.skills_practiced.append(value)
                elif key == "insights_gained" and isinstance(value, str):
                    if value not in session.insights_gained:
                        session.insights_gained.append(value)
                elif key == "techniques_used" and isinstance(value, TechniqueDTO):
                    session.techniques_used.append(value)
                elif key == "homework_assigned" and isinstance(value, HomeworkDTO):
                    session.homework_assigned.append(value)
                elif key == "messages" and isinstance(value, dict):
                    session.messages.append(value)
                elif key == "safety_flags" and isinstance(value, str):
                    if value not in session.safety_flags:
                        session.safety_flags.append(value)
                elif key == "agenda_items" and isinstance(value, list):
                    session.agenda_items.extend(value)
                else:
                    setattr(session, key, value)

        logger.debug(
            "session_state_updated",
            session_id=str(session_id),
            updates_applied=list(updates.keys())
        )

        return session

    def transition_phase(
        self,
        session_id: UUID,
        target_phase: SessionPhase,
        trigger: str = "automatic",
    ) -> PhaseTransitionResult:
        """
        Attempt to transition session to new phase.

        Args:
            session_id: Session identifier
            target_phase: Desired phase to transition to
            trigger: Reason for transition attempt

        Returns:
            PhaseTransitionResult with transition status and details
        """
        session = self._active_sessions.get(session_id)
        if not session:
            return PhaseTransitionResult(
                from_phase=SessionPhase.PRE_SESSION,
                to_phase=target_phase,
                trigger=trigger,
                allowed=False,
            )

        current_phase = session.current_phase
        validation = self.validate_transition(session, target_phase)

        if not validation["allowed"]:
            logger.info(
                "phase_transition_blocked",
                session_id=str(session_id),
                from_phase=current_phase.value,
                to_phase=target_phase.value,
                reason=validation["reason"]
            )
            return PhaseTransitionResult(
                from_phase=current_phase,
                to_phase=target_phase,
                trigger=trigger,
                allowed=False,
                criteria_met=validation.get("criteria_met", []),
            )

        session.current_phase = target_phase
        transition_record = {
            "from_phase": current_phase.value,
            "to_phase": target_phase.value,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trigger": trigger,
        }
        session.phase_history.append(transition_record)

        logger.info(
            "phase_transition_completed",
            session_id=str(session_id),
            from_phase=current_phase.value,
            to_phase=target_phase.value,
            trigger=trigger
        )

        return PhaseTransitionResult(
            from_phase=current_phase,
            to_phase=target_phase,
            trigger=trigger,
            allowed=True,
            criteria_met=validation.get("criteria_met", []),
        )

    def validate_transition(
        self,
        session: SessionState,
        target_phase: SessionPhase,
    ) -> dict[str, Any]:
        """
        Validate if phase transition is allowed.

        Args:
            session: Current session state
            target_phase: Desired target phase

        Returns:
            Dictionary with 'allowed' boolean and transition details
        """
        current = session.current_phase
        criteria_met = []

        # A crisis closes the session from any phase: no phase criteria may stop it.
        if session.current_risk in [RiskLevel.HIGH, RiskLevel.CRITICAL]:
            if target_phase == SessionPhase.CLOSING:
                return {
                    "allowed": True,
                    "criteria_met": ["crisis_override"],
                    "reason": "crisis_escalation",
                }

        if current == SessionPhase.PRE_SESSION and target_phase == SessionPhase.OPENING:
            criteria_met.append("session_initialized")
            return {"allowed": True, "criteria_met": criteria_met}

        if current == SessionPhase.OPENING and target_phase == SessionPhase.WORKING:
            duration_sec = (datetime.now(timezone.utc) - session.started_at).total_seconds()
            if duration_sec >= self._settings.min_opening_duration_sec:
                criteria_met.append("min_duration_met")
            if session.mood_rating is not None:
                criteria_met.append("mood_check_completed")
            if count_user_turns(session) >= 4:
                criteria_met.append("engagement_established")
            if session.current_risk == RiskLevel.NONE or session.current_risk == RiskLevel.LOW:
                criteria_met.append("safety_cleared")
            elif (session.checkin_until is not None and session.checkin_turns_left <= 0
                    and datetime.now(timezone.utc) >= session.checkin_until):
                criteria_met.append("safety_cleared")  # the risk stays, but D-06 knows no permanent lock

            if len(criteria_met) >= 3 or self._settings.enable_flexible_transitions:
                return {"allowed": True, "criteria_met": criteria_met}
            return {
                "allowed": False,
                "reason": "insufficient_opening_criteria",
                "criteria_met": criteria_met,
            }

        if current == SessionPhase.WORKING and target_phase == SessionPhase.CLOSING:
            if len(session.techniques_used) > 0:
                criteria_met.append("technique_delivered")
            if len(session.skills_practiced) > 0:
                criteria_met.append("skill_practiced")
            duration_min = (datetime.now(timezone.utc) - session.started_at).total_seconds() / 60
            if duration_min >= 15:
                criteria_met.append("sufficient_work_time")
            if session.engagement_score < self._settings.min_engagement_score:
                criteria_met.append("engagement_declining")

            if len(criteria_met) >= 2 or duration_min >= 25:
                return {"allowed": True, "criteria_met": criteria_met}
            return {
                "allowed": False,
                "reason": "insufficient_working_criteria",
                "criteria_met": criteria_met,
            }

        if current in (SessionPhase.CLOSING, SessionPhase.POST_SESSION) and target_phase == SessionPhase.WORKING:
            # The user goes on. A live session in POST_SESSION is one whose end has failed.
            return {"allowed": True, "criteria_met": ["user_goes_on"]}

        if current == SessionPhase.CLOSING and target_phase == SessionPhase.POST_SESSION:
            if len(session.insights_gained) > 0 or count_user_turns(session) > 10:
                criteria_met.append("session_reviewed")
            if len(session.homework_assigned) > 0 or session.session_rating is not None:
                criteria_met.append("closure_activities_completed")

            if len(criteria_met) >= 1 or self._settings.enable_flexible_transitions:
                return {"allowed": True, "criteria_met": criteria_met}
            return {
                "allowed": False,
                "reason": "insufficient_closing_criteria",
                "criteria_met": criteria_met,
            }

        if self._settings.enable_flexible_transitions:
            # Only allow forward transitions even in flexible mode
            phase_order = [
                SessionPhase.PRE_SESSION, SessionPhase.OPENING,
                SessionPhase.WORKING, SessionPhase.CLOSING,
                SessionPhase.POST_SESSION,
            ]
            try:
                current_idx = phase_order.index(session.current_phase)
                target_idx = phase_order.index(target_phase)
                if target_idx > current_idx:
                    return {"allowed": True, "criteria_met": ["flexible_forward_transition"]}
            except ValueError:
                pass

        return {"allowed": False, "reason": "invalid_transition_path"}

    def calculate_engagement_score(self, session: SessionState) -> float:
        """
        Calculate user engagement score for session.

        Args:
            session: Session state

        Returns:
            Engagement score between 0.0 and 1.0
        """
        score = 0.0

        if count_user_turns(session) > 0:
            score += 0.3

        avg_length = sum(len(m.get("content", "")) for m in session.messages if m.get("role") == "user")
        avg_length = avg_length / max(len([m for m in session.messages if m.get("role") == "user"]), 1)
        if avg_length > 50:
            score += 0.2
        elif avg_length > 20:
            score += 0.1

        if len(session.skills_practiced) > 0:
            score += min(len(session.skills_practiced) * 0.15, 0.3)

        if len(session.insights_gained) > 0:
            score += min(len(session.insights_gained) * 0.1, 0.2)

        return min(score, 1.0)

    def delete_session(self, session_id: UUID) -> bool:
        """
        Delete session from active sessions.

        Args:
            session_id: Session identifier

        Returns:
            True if session was deleted, False if not found
        """
        if session_id in self._active_sessions:
            session = self._active_sessions[session_id]
            self.drop_session(session_id)
            logger.info("session_deleted", session_id=str(session_id), user_id=str(session.user_id))
            return True
        return False

    def drop_session(self, session_id: UUID) -> None:
        """Take a session out of the memory. It goes on where it is stored."""
        self._active_sessions.pop(session_id, None)
        self._last_used.pop(session_id, None)

    def last_used(self, session_id: UUID) -> float | None:
        """When a request last asked for a cached session, on the monotonic clock; None when it is not cached."""
        return self._last_used.get(session_id, 0.0) if session_id in self._active_sessions else None

    def least_used_first(self) -> list[SessionState]:
        """The cached sessions, the one that was unused for the longest time first. This is no use of them."""
        return sorted(self._active_sessions.values(), key=lambda session: self._last_used.get(session.session_id, 0.0))

    def purge_user(self, user_id: UUID, before: datetime | None = None) -> int:
        """Forget the user's sessions, or only those that started ``before``, and count on from what stays. Returns the
        number of sessions removed."""
        sessions = self.get_user_sessions(user_id)
        purged = [s.session_id for s in sessions if before is None or s.started_at < before]
        for session_id in purged:
            self.drop_session(session_id)
        if len(purged) < len(sessions):
            self._user_session_counts[user_id] = len(sessions) - len(purged)
        else:
            self._user_session_counts.pop(user_id, None)
        return len(purged)

    def get_session_metrics(self, session_id: UUID) -> dict[str, Any]:
        """
        Get detailed session metrics.

        Args:
            session_id: Session identifier

        Returns:
            Dictionary of session metrics
        """
        session = self._active_sessions.get(session_id)
        if not session:
            return {}

        duration_sec = (datetime.now(timezone.utc) - session.started_at).total_seconds()
        engagement = self.calculate_engagement_score(session)

        return {
            "session_id": str(session_id),
            "duration_minutes": int(duration_sec / 60),
            "message_count": len(session.messages),
            "current_phase": session.current_phase.value,
            "techniques_used_count": len(session.techniques_used),
            "skills_practiced_count": len(session.skills_practiced),
            "engagement_score": round(engagement, 2),
            "risk_level": session.current_risk.value,
            "homework_assigned_count": len(session.homework_assigned),
        }

    def get_user_sessions(self, user_id: UUID) -> list[SessionState]:
        """
        Retrieve all active sessions for a given user.

        Args:
            user_id: User identifier

        Returns:
            List of SessionState objects belonging to the user
        """
        return [
            session
            for session in self._active_sessions.values()
            if session.user_id == user_id
        ]

    def get_active_session_count(self) -> int:
        """Get count of active sessions."""
        return len(self._active_sessions)

    def get_user_session_count(self, user_id: UUID) -> int:
        """The highest session number of the user that this process knows of."""
        return self._user_session_counts.get(user_id, 0)
