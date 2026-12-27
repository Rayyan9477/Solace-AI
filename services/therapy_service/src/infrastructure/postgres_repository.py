"""
Solace-AI Therapy Service - PostgreSQL Repository Implementations.

PostgreSQL-backed repositories for therapy domain entity persistence, on the service's one default
pool (``solace_app``, FORCE row level security): outside ``acting_as_user`` reads return nothing and
writes are refused.

``THERAPY_PHI_FIELDS`` is encrypted at rest with the IF-13 codec, bound to ``table.column`` and the
row's ``user_id``. A JSONB column in it holds one JSON string: the encrypted ``json.dumps`` of its
value. A stored value that cannot be read raises ``PHIDecryptError``; it is never read as empty. The names of
techniques (``_ONCE_CLEAR``) stood in clear before WS-15.F4: such a list is still read, and the next write seals it.

No row of a user is written after their erasure (MVP-198): every write asks for the marker of the erasure
(``erased_until``, in Redis) under a lock that the deletes take too, and raises ``SessionErased``.

Architecture Layer: Infrastructure
Principles: Repository Pattern, Dependency Inversion
"""
from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, ClassVar, TypeVar
from uuid import UUID

import structlog
from asyncpg import UniqueViolationError

from solace_infrastructure.database import ConnectionPoolManager
from solace_security.phi_codec import PHICodec, PHIDecryptError

from ..domain.entities import (
    HomeworkEntity,
    InterventionEntity,
    TherapySessionEntity,
    TreatmentGoalEntity,
    TreatmentPlanEntity,
)
from ..domain.session_manager import SessionErased
from ..domain.value_objects import OutcomeMeasure, Technique
from ..schemas import (
    GoalStatus,
    HomeworkStatus,
    OutcomeInstrument,
    ResponseStatus,
    RiskLevel,
    SessionPhase,
    SeverityLevel,
    SteppedCareLevel,
    TechniqueCategory,
    TherapyModality,
    TreatmentPhase,
)
from .redis_session_repository import max_risk
from .repository import Repository

logger = structlog.get_logger(__name__)
_J = TypeVar("_J", list, dict)

# ``treatment_plans.severity`` is NOT NULL: this stands for a severity that nobody has stated.
_NO_SEVERITY = "unspecified"
# The key in ``therapy_sessions.change_history`` of the time at which an ended session was counted on its plan, or
# was deleted: from then on it is not counted.
_COUNTED = "counted_on_plan_at"

# Encrypted at rest, the names of the techniques (skills_*) included. Severity, scores, ratings, phases, modalities, the care
# level, response_status, current_risk, counts and dates stay readable: docs/KNOWN-LIMITATIONS.md 2.8 lists them.
THERAPY_PHI_FIELDS: dict[str, tuple[str, ...]] = {
    "treatment_plans": (
        "primary_diagnosis", "secondary_diagnoses", "treatment_goals", "termination_reason", "contraindications",
        "skills_acquired", "skills_in_progress",
    ),
    "therapy_sessions": (
        "agenda_items", "topics_covered", "skills_practiced", "insights_gained", "safety_flags", "summary",
        "next_session_focus",
    ),
    "outcome_measures": ("notes", "subscale_scores"),
}
# The columns of THERAPY_PHI_FIELDS that a release before WS-15.F4 wrote as a clear list, in strict too.
_ONCE_CLEAR = ("skills_acquired", "skills_in_progress", "skills_practiced")
# Keeps the writes for a user and their erasure apart, until the transaction is over. The writes share it.
_ERASURE_LOCK = "hashtext('therapy_erasure:' || $1::text)"
# Taken after that one, by the writes of the same session record.
_SESSION_LOCK = "hashtext('therapy_session:' || $1::text)"

# What the user began before the time that this returns is erased (``RedisSessionRepository.erased_until``).
ErasedUntil = Callable[[UUID], Awaitable[datetime | None]]


class _PostgresRepository:
    """The default pool, the table name and the PHI encryption that the four repositories share."""

    POOL_NAME = "default"
    TABLE: ClassVar[str]

    def __init__(self, codec: PHICodec, schema: str = "public", *, erased_until: ErasedUntil | None = None) -> None:
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", schema):
            raise ValueError(f"Invalid schema name: {schema}")
        self._codec = codec
        self._erased_until = erased_until
        self._schema = schema
        self._table = f"{schema}.{self.TABLE}"  # table name from config, not user input

    def _acquire(self):
        """Get a connection from the service's default pool; it carries the acting user for RLS."""
        return ConnectionPoolManager.acquire(self.POOL_NAME)

    def _transaction(self):
        """The same connection with an open transaction: every statement of the block is kept, or none."""
        return ConnectionPoolManager.transaction(self.POOL_NAME)

    async def _refuse_erased(
        self, conn: Any, entity_id: UUID, user_id: UUID, moment: datetime, *, on_outage_go_on: bool = False
    ) -> None:
        """Raise ``SessionErased`` when what the user began at ``moment`` is erased. First in the transaction of a write.

        An erasure cannot see rows that are not committed. So it waits for this transaction and deletes them then, or
        this one has waited for its delete, and then the marker, which is set before every delete, is there."""
        await conn.execute(f"SELECT pg_advisory_xact_lock_shared({_ERASURE_LOCK})", str(user_id))
        if self._erased_until is None:
            return
        try:
            until = await self._erased_until(user_id)
        except Exception as e:
            if not on_outage_go_on:
                raise
            logger.warning("therapy_erasure_marker_not_read", table=self.TABLE, error_type=type(e).__name__)
            return
        if until is not None and moment < until:
            raise SessionErased(entity_id, until)

    async def _delete_rows_of(self, user_id: UUID) -> int:
        """Delete every row of the user, also of the writes that are under way. Returns the number of rows, from the
        asyncpg command tag (``DELETE <n>``)."""
        async with self._transaction() as conn:
            await conn.execute(f"SELECT pg_advisory_xact_lock({_ERASURE_LOCK})", str(user_id))
            result = await conn.execute(f"DELETE FROM {self._table} WHERE user_id = $1", user_id)
        try:
            return int(result.split()[-1])
        except (ValueError, IndexError, AttributeError):
            return 0

    def _encrypt(self, column: str, value: str | None, owner_id: UUID) -> str | None:
        return self._codec.encrypt(value, field=f"{self.TABLE}.{column}", owner_id=owner_id)

    def _encrypt_json(self, column: str, value: list | dict, owner_id: UUID) -> str | None:
        return self._encrypt(column, json.dumps(value), owner_id)

    def _decrypt(self, row: dict[str, Any], column: str) -> str | None:
        return self._codec.decrypt(row[column], field=f"{self.TABLE}.{column}", owner_id=row["user_id"])

    def _plain_text(self, row: dict[str, Any], column: str) -> str:
        """The text of a PHI column, for a JSONB one its JSON. Clear JSON goes through the codec too, which refuses it in
        strict; only a clear list of a column in ``_ONCE_CLEAR`` is taken as it is."""
        stored = row[column]
        text = stored if isinstance(stored, str) else json.dumps(stored)
        if isinstance(stored, list) and column in _ONCE_CLEAR:
            return text
        return self._decrypt({**row, column: text}, column)

    def _decrypt_json(self, row: dict[str, Any], column: str, kind: type[_J]) -> _J:
        """Decrypt a JSONB PHI column."""
        text = self._plain_text(row, column)
        try:
            value = json.loads(text)
        except ValueError:  # it holds the whole plaintext, so it is not chained
            value = None
        if not isinstance(value, kind):
            raise PHIDecryptError(f"malformed JSON for field {self.TABLE}.{column}")
        return value

    async def seal_clear_names(self, user_id: UUID) -> tuple[int, int]:
        """Seal the technique names that the user's rows hold in clear (WS-15.F4). The number of rows that are sealed now,
        and of those that could not be: they stay as they were.

        A row whose key id is not the active one is encrypted anew as a whole, because the id speaks for every column.
        This only updates, under the lock of the row: it brings no erased row back and loses no other change."""
        names = [column for column in THERAPY_PHI_FIELDS[self.TABLE] if column in _ONCE_CLEAR]
        clear = " OR ".join(f"jsonb_typeof({column}) = 'array'" for column in names)
        sealed = failed = 0
        async with self._acquire() as conn:
            found = await conn.fetch(f"SELECT id FROM {self._table} WHERE user_id = $1 AND ({clear})", user_id)
        for row_id in [row["id"] for row in found]:
            try:
                async with self._transaction() as conn:
                    row = await conn.fetchrow(
                        f"SELECT * FROM {self._table} WHERE id = $1 AND ({clear}) FOR UPDATE", row_id)
                    if row is None:  # erased, or written by the service meanwhile
                        continue
                    same_key = row["encryption_key_id"] == self._codec.active_key_id
                    await self._write_sealed(conn, dict(row), names if same_key else THERAPY_PHI_FIELDS[self.TABLE])
                sealed += 1
            except Exception as e:
                failed += 1
                logger.error("therapy_technique_names_not_sealed", table=self.TABLE, row_id=str(row_id),
                             error_type=type(e).__name__)
        return sealed, failed

    async def _write_sealed(self, conn: Any, row: dict[str, Any], columns: Iterable[str]) -> None:
        """Encrypt ``columns`` of a stored row with the active key."""
        values = {column: self._encrypt(column, self._plain_text(row, column), row["user_id"])
                  for column in columns if row[column] is not None}
        assignments = ", ".join(f"{column} = ${number}" for number, column in enumerate(values, 3))
        await conn.execute(f"UPDATE {self._table} SET encryption_key_id = $2, {assignments} WHERE id = $1",
                           row["id"], self._codec.active_key_id, *values.values())


# ---------------------------------------------------------------------------
# Treatment Plan Repository
# ---------------------------------------------------------------------------

class PostgresTreatmentPlanRepository(_PostgresRepository, Repository[TreatmentPlanEntity]):
    """PostgreSQL implementation of treatment plan repository."""

    TABLE = "treatment_plans"

    async def get(self, plan_id: UUID) -> TreatmentPlanEntity | None:
        """Get treatment plan by ID."""
        query = f"SELECT * FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, plan_id)
            if row is None:
                return None
            return self._row_to_entity(dict(row))

    async def save(self, plan: TreatmentPlanEntity) -> TreatmentPlanEntity:
        """Save or update treatment plan. Without an answer about an erasure it is saved: an erasure is not complete
        without Redis either, and without a plan the user could start no session during an outage."""
        async with self._transaction() as conn:
            await self._refuse_erased(
                conn, plan.plan_id, plan.user_id, datetime.now(timezone.utc), on_outage_go_on=True)
            await self._write(conn, plan)
        return plan

    async def add(self, plan: TreatmentPlanEntity) -> TreatmentPlanEntity:
        """Store a new plan and return it, or the plan that the user has under this id by now: that one is never
        replaced, so nothing that a simultaneous start has stored is lost. ``UniqueViolationError`` when the id is
        another user's. An erasure counts as in :meth:`save`."""
        async with self._transaction() as conn:
            await self._refuse_erased(
                conn, plan.plan_id, plan.user_id, datetime.now(timezone.utc), on_outage_go_on=True)
            if await self._write(conn, plan, replace_row=False):
                return plan
            row = await conn.fetchrow(
                f"SELECT * FROM {self._table} WHERE id = $1 AND user_id = $2", plan.plan_id, plan.user_id)
            if row is None:
                raise UniqueViolationError("the id of the plan is taken")
            return self._row_to_entity(dict(row))

    async def change(
        self, plan_id: UUID, change: Callable[[TreatmentPlanEntity], bool], *, ended_session: UUID | None = None
    ) -> TreatmentPlanEntity | None:
        """Let ``change`` alter the stored plan, and write it if that returns True; all of it under the lock of the row,
        so that no change of another worker is lost. Returns the plan as it is then, None without a row.

        With an ``ended_session`` it is called once for that session, whichever worker asks, and never without a record
        of it: the same transaction marks the record."""
        async with self._transaction() as conn:
            owner = await conn.fetchval(f"SELECT user_id FROM {self._table} WHERE id = $1", plan_id)
            if owner is None:
                return None
            await self._refuse_erased(conn, plan_id, owner, datetime.now(timezone.utc), on_outage_go_on=True)
            # NO KEY: the insert of a session record takes a lock of the key of its plan, and need not wait.
            row = await conn.fetchrow(f"SELECT * FROM {self._table} WHERE id = $1 FOR NO KEY UPDATE", plan_id)
            if row is None:
                return None
            plan = self._row_to_entity(dict(row))
            if (ended_session is None or await self._mark_counted(conn, ended_session, plan_id)) and change(plan):
                await self._write(conn, plan)
            return plan

    async def _mark_counted(self, conn: Any, session_id: UUID, plan_id: UUID) -> bool:
        """Mark the record of a session as counted on its plan. False when it was, or when there is no record. The
        mark is in a column that :meth:`PostgresTherapySessionRepository.save` leaves alone."""
        return await conn.fetchval(f"""
            UPDATE {self._schema}.therapy_sessions
            SET change_history = change_history || jsonb_build_object('{_COUNTED}', now())
            WHERE id = $1 AND treatment_plan_id = $2 AND NOT change_history ? '{_COUNTED}'
            RETURNING true
        """, session_id, plan_id) is True

    async def _write(self, conn: Any, plan: TreatmentPlanEntity, *, replace_row: bool = True) -> bool:
        """Insert the row of the plan, or replace what it holds. Without ``replace_row`` a row that is there stays as it
        is. Whether the plan was written."""
        on_conflict = """DO UPDATE SET
                primary_diagnosis = EXCLUDED.primary_diagnosis,
                secondary_diagnoses = EXCLUDED.secondary_diagnoses,
                severity = EXCLUDED.severity,
                stepped_care_level = EXCLUDED.stepped_care_level,
                primary_modality = EXCLUDED.primary_modality,
                adjunct_modalities = EXCLUDED.adjunct_modalities,
                current_phase = EXCLUDED.current_phase,
                phase_sessions_completed = EXCLUDED.phase_sessions_completed,
                total_sessions_completed = EXCLUDED.total_sessions_completed,
                session_frequency_per_week = EXCLUDED.session_frequency_per_week,
                response_status = EXCLUDED.response_status,
                treatment_goals = EXCLUDED.treatment_goals,
                skills_acquired = EXCLUDED.skills_acquired,
                skills_in_progress = EXCLUDED.skills_in_progress,
                contraindications = EXCLUDED.contraindications,
                baseline_phq9 = EXCLUDED.baseline_phq9,
                latest_phq9 = EXCLUDED.latest_phq9,
                baseline_gad7 = EXCLUDED.baseline_gad7,
                latest_gad7 = EXCLUDED.latest_gad7,
                updated_at = EXCLUDED.updated_at,
                target_completion = EXCLUDED.target_completion,
                review_date = EXCLUDED.review_date,
                is_active = EXCLUDED.is_active,
                termination_reason = EXCLUDED.termination_reason,
                version = EXCLUDED.version,
                encryption_key_id = EXCLUDED.encryption_key_id
            """ if replace_row else "DO NOTHING"
        query = f"""
            INSERT INTO {self._table} (
                id, user_id, primary_diagnosis, secondary_diagnoses,
                severity, stepped_care_level, primary_modality, adjunct_modalities,
                current_phase, phase_sessions_completed, total_sessions_completed,
                session_frequency_per_week, response_status, treatment_goals,
                skills_acquired, skills_in_progress, contraindications,
                baseline_phq9, latest_phq9, baseline_gad7, latest_gad7,
                created_at, updated_at, target_completion, review_date,
                is_active, termination_reason, version, encryption_key_id
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12,
                $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, $23,
                $24, $25, $26, $27, $28, $29
            )
            ON CONFLICT (id) {on_conflict}
            RETURNING id
        """
        written = await conn.fetchval(
            query,
            plan.plan_id,
            plan.user_id,
            self._encrypt("primary_diagnosis", plan.primary_diagnosis, plan.user_id),
            self._encrypt_json("secondary_diagnoses", plan.secondary_diagnoses, plan.user_id),
            plan.severity.value if plan.severity else _NO_SEVERITY,
            str(plan.stepped_care_level.value),
            plan.primary_modality.value,
            [m.value for m in plan.adjunct_modalities],
            plan.current_phase.value,
            plan.phase_sessions_completed,
            plan.total_sessions_completed,
            plan.session_frequency_per_week,
            plan.response_status.value,
            self._encrypt_json("treatment_goals", [self._goal_to_dict(g) for g in plan.goals], plan.user_id),
            self._encrypt_json("skills_acquired", plan.skills_acquired, plan.user_id),
            self._encrypt_json("skills_in_progress", plan.skills_in_progress, plan.user_id),
            self._encrypt_json("contraindications", plan.contraindications, plan.user_id),
            plan.baseline_phq9,
            plan.latest_phq9,
            plan.baseline_gad7,
            plan.latest_gad7,
            plan.created_at,
            plan.updated_at,
            plan.target_completion,
            plan.review_date,
            plan.is_active,
            self._encrypt("termination_reason", plan.termination_reason, plan.user_id),
            plan.version,
            self._codec.active_key_id,
        )
        if written is not None:
            logger.debug("treatment_plan_saved_postgres", plan_id=str(plan.plan_id))
        return written is not None

    async def delete(self, plan_id: UUID) -> bool:
        """Delete treatment plan."""
        query = f"DELETE FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            result = await conn.execute(query, plan_id)
            deleted = result.split()[-1] != "0"
            if deleted:
                logger.debug("treatment_plan_deleted_postgres", plan_id=str(plan_id))
            return deleted

    async def delete_user_data(self, user_id: UUID) -> int:
        """GDPR right-to-erasure (REV-17): delete ALL of a user's treatment plans.

        Removes every row for ``user_id`` (not a single ``plan_id``) and returns
        the number of rows deleted. Same ``WHERE user_id = $1`` predicate as get_by_user.
        """
        deleted = await self._delete_rows_of(user_id)
        logger.info(
            "treatment_plans_user_data_deleted_postgres",
            user_id=str(user_id), deleted=deleted,
        )
        return deleted

    async def get_by_user(self, user_id: UUID) -> list[TreatmentPlanEntity]:
        """Get all treatment plans for a user."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE user_id = $1 ORDER BY created_at DESC
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, user_id)
            return [self._row_to_entity(dict(row)) for row in rows]

    async def get_active_by_user(self, user_id: UUID) -> list[TreatmentPlanEntity]:
        """Get active treatment plans for a user."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE user_id = $1 AND is_active = true
            ORDER BY created_at DESC
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, user_id)
            return [self._row_to_entity(dict(row)) for row in rows]

    async def find_by_criteria(
        self,
        user_id: UUID | None = None,
        modality: str | None = None,
        is_active: bool | None = None,
        min_sessions: int | None = None,
    ) -> list[TreatmentPlanEntity]:
        """Find treatment plans by criteria."""
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if user_id is not None:
            conditions.append(f"user_id = ${idx}")
            params.append(user_id)
            idx += 1
        if modality is not None:
            conditions.append(f"primary_modality = ${idx}")
            params.append(modality)
            idx += 1
        if is_active is not None:
            conditions.append(f"is_active = ${idx}")
            params.append(is_active)
            idx += 1
        if min_sessions is not None:
            conditions.append(f"total_sessions_completed >= ${idx}")
            params.append(min_sessions)
            idx += 1

        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        query = f"SELECT * FROM {self._table}{where} ORDER BY created_at DESC"
        async with self._acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [self._row_to_entity(dict(row)) for row in rows]

    async def count(self) -> int:
        """Count total treatment plans."""
        query = f"SELECT COUNT(*) FROM {self._table}"
        async with self._acquire() as conn:
            return await conn.fetchval(query) or 0

    # -- Serialization helpers --

    @staticmethod
    def _goal_to_dict(goal: TreatmentGoalEntity) -> dict[str, Any]:
        return {
            "goal_id": str(goal.goal_id),
            "description": goal.description,
            "target_date": goal.target_date.isoformat() if goal.target_date else None,
            "status": goal.status.value,
            "progress_percentage": goal.progress_percentage,
            "milestones": goal.milestones,
            "completed_milestones": goal.completed_milestones,
            "notes": goal.notes,
            "created_at": goal.created_at.isoformat(),
            "updated_at": goal.updated_at.isoformat(),
            "version": goal.version,
        }

    @staticmethod
    def _dict_to_goal(data: dict[str, Any]) -> TreatmentGoalEntity:
        return TreatmentGoalEntity(
            goal_id=UUID(data["goal_id"]),
            description=data.get("description", ""),
            target_date=datetime.fromisoformat(data["target_date"]) if data.get("target_date") else None,
            status=GoalStatus(data.get("status", "not_started")),
            progress_percentage=data.get("progress_percentage", 0),
            milestones=data.get("milestones", []),
            completed_milestones=data.get("completed_milestones", []),
            notes=data.get("notes", []),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(timezone.utc),
            updated_at=datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else datetime.now(timezone.utc),
            version=data.get("version", 1),
        )

    def _row_to_entity(self, row: dict[str, Any]) -> TreatmentPlanEntity:
        return TreatmentPlanEntity(
            plan_id=row["id"],
            user_id=row["user_id"],
            primary_diagnosis=self._decrypt(row, "primary_diagnosis"),
            secondary_diagnoses=self._decrypt_json(row, "secondary_diagnoses", list),
            severity=None if row["severity"] == _NO_SEVERITY else SeverityLevel.from_string(row["severity"]),
            stepped_care_level=SteppedCareLevel(int(row["stepped_care_level"])),
            primary_modality=TherapyModality(row["primary_modality"]),
            adjunct_modalities=[TherapyModality(m) for m in row["adjunct_modalities"]],
            current_phase=TreatmentPhase(row["current_phase"]),
            phase_sessions_completed=row["phase_sessions_completed"],
            total_sessions_completed=row["total_sessions_completed"],
            session_frequency_per_week=row["session_frequency_per_week"],
            response_status=ResponseStatus(row["response_status"]),
            goals=[self._dict_to_goal(g) for g in self._decrypt_json(row, "treatment_goals", list)],
            skills_acquired=self._decrypt_json(row, "skills_acquired", list),
            skills_in_progress=self._decrypt_json(row, "skills_in_progress", list),
            contraindications=self._decrypt_json(row, "contraindications", list),
            baseline_phq9=row["baseline_phq9"],
            latest_phq9=row["latest_phq9"],
            baseline_gad7=row["baseline_gad7"],
            latest_gad7=row["latest_gad7"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            target_completion=row["target_completion"],
            review_date=row["review_date"],
            is_active=row["is_active"],
            termination_reason=self._decrypt(row, "termination_reason"),
            version=row["version"],
        )


# ---------------------------------------------------------------------------
# Therapy Session Repository
# ---------------------------------------------------------------------------

class PostgresTherapySessionRepository(_PostgresRepository, Repository[TherapySessionEntity]):
    """PostgreSQL implementation of therapy session repository."""

    TABLE = "therapy_sessions"

    async def get(self, session_id: UUID) -> TherapySessionEntity | None:
        """Get therapy session by ID."""
        query = f"SELECT * FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, session_id)
            if row is None:
                return None
            return self._row_to_entity(dict(row))

    async def save(self, session: TherapySessionEntity) -> TherapySessionEntity:
        """Save or update therapy session. An update never lowers the risk of the row, nor drops one of its safety
        flags: a write that was held up can land after one that knows more (MVP-196). Returns what is stored.

        Interventions and homework belong in ``therapy_interventions`` and ``homework_assignments``,
        which nothing writes yet: they are not stored, and read back as ``[]``.
        """
        if session.interventions or session.homework_assigned:
            logger.warning(
                "therapy_session_children_not_stored", session_id=str(session.session_id),
                interventions=len(session.interventions), homework=len(session.homework_assigned),
            )
        query = f"""
            INSERT INTO {self._table} (
                id, user_id, treatment_plan_id, session_number,
                current_phase, started_at, ended_at,
                mood_rating_start, mood_rating_end,
                agenda_items, topics_covered, skills_practiced, insights_gained,
                current_risk, safety_flags, session_rating, alliance_score,
                summary, next_session_focus, version,
                created_at, updated_at, encryption_key_id
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12,
                $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, $23
            )
            ON CONFLICT (id) DO UPDATE SET
                current_phase = EXCLUDED.current_phase,
                ended_at = EXCLUDED.ended_at,
                mood_rating_start = EXCLUDED.mood_rating_start,
                mood_rating_end = EXCLUDED.mood_rating_end,
                agenda_items = EXCLUDED.agenda_items,
                topics_covered = EXCLUDED.topics_covered,
                skills_practiced = EXCLUDED.skills_practiced,
                insights_gained = EXCLUDED.insights_gained,
                current_risk = EXCLUDED.current_risk,
                safety_flags = EXCLUDED.safety_flags,
                session_rating = EXCLUDED.session_rating,
                alliance_score = EXCLUDED.alliance_score,
                summary = EXCLUDED.summary,
                next_session_focus = EXCLUDED.next_session_focus,
                version = EXCLUDED.version,
                updated_at = EXCLUDED.updated_at,
                encryption_key_id = EXCLUDED.encryption_key_id
            RETURNING *
        """
        async with self._transaction() as conn:
            await self._refuse_erased(conn, session.session_id, session.user_id, session.started_at)
            await conn.execute(f"SELECT pg_advisory_xact_lock({_SESSION_LOCK})", str(session.session_id))
            stored = await conn.fetchrow(
                f"SELECT user_id, current_risk, safety_flags FROM {self._table} WHERE id = $1", session.session_id)
            if stored is not None:
                known = self._decrypt_json(dict(stored), "safety_flags", list)
                session = replace(
                    session, current_risk=max_risk(session.current_risk, stored["current_risk"]),
                    safety_flags=[*known, *(flag for flag in session.safety_flags if flag not in known)])
            await conn.fetchrow(
                query,
                session.session_id,
                session.user_id,
                session.treatment_plan_id,
                session.session_number,
                session.current_phase.value,
                session.started_at,
                session.ended_at,
                session.mood_rating_start,
                session.mood_rating_end,
                self._encrypt_json("agenda_items", session.agenda_items, session.user_id),
                self._encrypt_json("topics_covered", session.topics_covered, session.user_id),
                self._encrypt_json("skills_practiced", session.skills_practiced, session.user_id),
                self._encrypt_json("insights_gained", session.insights_gained, session.user_id),
                session.current_risk.value,
                self._encrypt_json("safety_flags", session.safety_flags, session.user_id),
                session.session_rating,
                session.alliance_score,
                self._encrypt("summary", session.summary, session.user_id),
                self._encrypt("next_session_focus", session.next_session_focus, session.user_id),
                session.version,
                session.started_at,  # the entity has no created_at
                datetime.now(timezone.utc),
                self._codec.active_key_id,
            )
            logger.debug("therapy_session_saved_postgres", session_id=str(session.session_id))
            return session

    async def raise_risk(self, session_id: UUID, risk: RiskLevel) -> None:
        """Raise the risk of a record whose encrypted columns nobody can read; they stay as they are. An erased record
        is refused as in :meth:`save`. Without a record it does nothing."""
        async with self._transaction() as conn:
            owner = await conn.fetchrow(f"SELECT user_id, started_at FROM {self._table} WHERE id = $1", session_id)
            if owner is None:
                return
            await self._refuse_erased(conn, session_id, owner["user_id"], owner["started_at"])
            await conn.execute(f"SELECT pg_advisory_xact_lock({_SESSION_LOCK})", str(session_id))
            stored = await conn.fetchrow(f"SELECT current_risk FROM {self._table} WHERE id = $1", session_id)
            if stored is not None:
                await conn.execute(
                    f"UPDATE {self._table} SET current_risk = $2, updated_at = $3 WHERE id = $1",
                    session_id, max_risk(risk, stored["current_risk"]).value, datetime.now(timezone.utc))

    async def leave_uncounted(self, session_id: UUID) -> None:
        """Mark the record of a deleted session, if it has one, so that no worker counts it on its plan any more."""
        async with self._acquire() as conn:
            await conn.execute(f"""
                UPDATE {self._table}
                SET change_history = change_history || jsonb_build_object('{_COUNTED}', now())
                WHERE id = $1 AND NOT change_history ? '{_COUNTED}'
            """, session_id)

    async def delete(self, session_id: UUID) -> bool:
        """Delete therapy session."""
        query = f"DELETE FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            result = await conn.execute(query, session_id)
            deleted = result.split()[-1] != "0"
            if deleted:
                logger.debug("therapy_session_deleted_postgres", session_id=str(session_id))
            return deleted

    async def delete_user_data(self, user_id: UUID) -> int:
        """GDPR right-to-erasure (REV-17): delete ALL of a user's therapy sessions.

        Removes every row for ``user_id`` (not a single ``session_id``) and
        returns the number of rows deleted. Same ``WHERE user_id = $1`` predicate as get_by_user.
        """
        deleted = await self._delete_rows_of(user_id)
        logger.info(
            "therapy_sessions_user_data_deleted_postgres",
            user_id=str(user_id), deleted=deleted,
        )
        return deleted

    async def get_by_user(
        self, user_id: UUID, limit: int = 100, offset: int = 0
    ) -> list[TherapySessionEntity]:
        """Get therapy sessions for a user."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE user_id = $1
            ORDER BY started_at DESC
            LIMIT $2 OFFSET $3
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, user_id, limit, offset)
            return [self._row_to_entity(dict(row)) for row in rows]

    async def get_by_plan(
        self, plan_id: UUID, limit: int = 100, offset: int = 0
    ) -> list[TherapySessionEntity]:
        """Get therapy sessions for a treatment plan."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE treatment_plan_id = $1
            ORDER BY session_number ASC
            LIMIT $2 OFFSET $3
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, plan_id, limit, offset)
            return [self._row_to_entity(dict(row)) for row in rows]

    async def get_active_by_user(self, user_id: UUID) -> TherapySessionEntity | None:
        """Get active therapy session for a user."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE user_id = $1 AND ended_at IS NULL
            ORDER BY started_at DESC
            LIMIT 1
        """
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, user_id)
            if row is None:
                return None
            return self._row_to_entity(dict(row))

    async def get_recent_sessions(
        self, user_id: UUID, days: int = 30
    ) -> list[TherapySessionEntity]:
        """Get recent therapy sessions."""
        cutoff = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        ) - timedelta(days=days)
        query = f"""
            SELECT * FROM {self._table}
            WHERE user_id = $1 AND started_at >= $2
            ORDER BY started_at DESC
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, user_id, cutoff)
            return [self._row_to_entity(dict(row)) for row in rows]

    async def next_session_number(self, user_id: UUID) -> int:
        """The number that follows the highest one in the user's records (MVP-318)."""
        query = f"SELECT COALESCE(MAX(session_number), 0) + 1 FROM {self._table} WHERE user_id = $1"
        async with self._acquire() as conn:
            return await conn.fetchval(query, user_id)

    async def count_by_plan(self, plan_id: UUID) -> int:
        """Count sessions for a treatment plan."""
        query = f"SELECT COUNT(*) FROM {self._table} WHERE treatment_plan_id = $1"
        async with self._acquire() as conn:
            return await conn.fetchval(query, plan_id) or 0

    async def count(self) -> int:
        """Count total therapy sessions."""
        query = f"SELECT COUNT(*) FROM {self._table}"
        async with self._acquire() as conn:
            return await conn.fetchval(query) or 0

    # -- Serialization helpers --

    @staticmethod
    def _intervention_to_dict(intervention: InterventionEntity) -> dict[str, Any]:
        return {
            "intervention_id": str(intervention.intervention_id),
            "session_id": str(intervention.session_id),
            "technique_id": str(intervention.technique_id),
            "technique_name": intervention.technique_name,
            "modality": intervention.modality.value,
            "phase": intervention.phase.value,
            "started_at": intervention.started_at.isoformat(),
            "completed_at": intervention.completed_at.isoformat() if intervention.completed_at else None,
            "messages_exchanged": intervention.messages_exchanged,
            "completed": intervention.completed,
            "engagement_score": str(intervention.engagement_score),
            "skills_practiced": intervention.skills_practiced,
            "insights_gained": intervention.insights_gained,
            "version": intervention.version,
        }

    @staticmethod
    def _dict_to_intervention(data: dict[str, Any]) -> InterventionEntity:
        return InterventionEntity(
            intervention_id=UUID(data["intervention_id"]),
            session_id=UUID(data["session_id"]),
            technique_id=UUID(data["technique_id"]),
            technique_name=data.get("technique_name", ""),
            modality=TherapyModality(data["modality"]) if data.get("modality") else TherapyModality.CBT,
            phase=SessionPhase(data["phase"]) if data.get("phase") else SessionPhase.WORKING,
            started_at=datetime.fromisoformat(data["started_at"]) if data.get("started_at") else datetime.now(timezone.utc),
            completed_at=datetime.fromisoformat(data["completed_at"]) if data.get("completed_at") else None,
            messages_exchanged=data.get("messages_exchanged", 0),
            completed=data.get("completed", False),
            engagement_score=Decimal(data.get("engagement_score", "0.5")),
            skills_practiced=data.get("skills_practiced", []),
            insights_gained=data.get("insights_gained", []),
            version=data.get("version", 1),
        )

    @staticmethod
    def _homework_to_dict(hw: HomeworkEntity) -> dict[str, Any]:
        return {
            "homework_id": str(hw.homework_id),
            "session_id": str(hw.session_id) if hw.session_id else None,
            "technique_id": str(hw.technique_id) if hw.technique_id else None,
            "title": hw.title,
            "description": hw.description,
            "status": hw.status.value,
            "assigned_at": hw.assigned_at.isoformat(),
            "due_date": hw.due_date.isoformat() if hw.due_date else None,
            "completed_at": hw.completed_at.isoformat() if hw.completed_at else None,
            "completion_notes": hw.completion_notes,
            "rating": hw.rating,
            "version": hw.version,
        }

    @staticmethod
    def _dict_to_homework(data: dict[str, Any]) -> HomeworkEntity:
        return HomeworkEntity(
            homework_id=UUID(data["homework_id"]),
            session_id=UUID(data["session_id"]) if data.get("session_id") else None,
            technique_id=UUID(data["technique_id"]) if data.get("technique_id") else None,
            title=data.get("title", ""),
            description=data.get("description", ""),
            status=HomeworkStatus(data.get("status", "assigned")),
            assigned_at=datetime.fromisoformat(data["assigned_at"]) if data.get("assigned_at") else datetime.now(timezone.utc),
            due_date=datetime.fromisoformat(data["due_date"]) if data.get("due_date") else None,
            completed_at=datetime.fromisoformat(data["completed_at"]) if data.get("completed_at") else None,
            completion_notes=data.get("completion_notes", ""),
            rating=data.get("rating"),
            version=data.get("version", 1),
        )

    def _row_to_entity(self, row: dict[str, Any]) -> TherapySessionEntity:
        return TherapySessionEntity(
            session_id=row["id"],
            user_id=row["user_id"],
            treatment_plan_id=row["treatment_plan_id"],
            session_number=row["session_number"],
            current_phase=SessionPhase(row["current_phase"]),
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            mood_rating_start=row["mood_rating_start"],
            mood_rating_end=row["mood_rating_end"],
            agenda_items=self._decrypt_json(row, "agenda_items", list),
            topics_covered=self._decrypt_json(row, "topics_covered", list),
            interventions=[],
            homework_assigned=[],
            skills_practiced=self._decrypt_json(row, "skills_practiced", list),
            insights_gained=self._decrypt_json(row, "insights_gained", list),
            current_risk=RiskLevel(row["current_risk"]),
            safety_flags=self._decrypt_json(row, "safety_flags", list),
            session_rating=row["session_rating"],
            alliance_score=row["alliance_score"],
            summary=self._decrypt(row, "summary") or "",
            next_session_focus=self._decrypt(row, "next_session_focus") or "",
            version=row["version"],
        )


# ---------------------------------------------------------------------------
# Technique Repository
# ---------------------------------------------------------------------------

class PostgresTechniqueRepository(_PostgresRepository):
    """PostgreSQL implementation of technique repository: reference data, no PHI, no owner.

    ``therapy_techniques`` has no column for category, instructions, duration, difficulty, delivery
    mode, homework, prerequisites, target symptoms or effectiveness. They are not stored: a technique
    read back carries the ``Technique`` defaults and COGNITIVE_RESTRUCTURING as its category.
    """

    TABLE = "therapy_techniques"

    async def get(self, technique_id: UUID) -> Technique | None:
        """Get technique by ID."""
        query = f"SELECT * FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, technique_id)
            if row is None:
                return None
            return self._row_to_value_object(dict(row))

    async def get_by_name(self, name: str) -> Technique | None:
        """Get technique by name (case-insensitive)."""
        query = f"SELECT * FROM {self._table} WHERE LOWER(name) = LOWER($1)"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, name)
            if row is None:
                return None
            return self._row_to_value_object(dict(row))

    async def save(self, technique: Technique) -> Technique:
        """Save or update technique. An update keeps ``technique_code``, the row's stable key."""
        query = f"""
            INSERT INTO {self._table} (
                id, technique_code, name, modality, description, contraindications, evidence_level
            ) VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (id) DO UPDATE SET
                name = EXCLUDED.name,
                modality = EXCLUDED.modality,
                description = EXCLUDED.description,
                contraindications = EXCLUDED.contraindications,
                evidence_level = EXCLUDED.evidence_level
            RETURNING *
        """
        async with self._acquire() as conn:
            await conn.fetchrow(
                query,
                technique.technique_id,
                self._technique_code(technique.name),
                technique.name,
                technique.modality.value,
                technique.description,
                list(technique.contraindications),
                technique.evidence_level,
            )
            logger.debug("technique_saved_postgres", technique_id=str(technique.technique_id))
            return technique

    async def delete(self, technique_id: UUID) -> bool:
        """Delete technique."""
        query = f"DELETE FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            result = await conn.execute(query, technique_id)
            deleted = result.split()[-1] != "0"
            if deleted:
                logger.debug("technique_deleted_postgres", technique_id=str(technique_id))
            return deleted

    async def get_by_modality(self, modality: str) -> list[Technique]:
        """Get techniques by modality."""
        query = f"SELECT * FROM {self._table} WHERE LOWER(modality) = LOWER($1)"
        async with self._acquire() as conn:
            rows = await conn.fetch(query, modality)
            return [self._row_to_value_object(dict(row)) for row in rows]

    async def search(
        self,
        modality: str | None = None,
        category: str | None = None,
        difficulty: str | None = None,
        max_duration: int | None = None,
    ) -> list[Technique]:
        """Search techniques by criteria.

        Raises:
            ValueError: for a category, difficulty or max_duration filter. The table has no such
                column, and leaving the filter out would return techniques the caller excluded.
        """
        filters = {"category": category, "difficulty": difficulty, "max_duration": max_duration}
        unsupported = [name for name, value in filters.items() if value is not None]
        if unsupported:
            raise ValueError(f"therapy_techniques has no column to filter by {', '.join(unsupported)}")
        params = [] if modality is None else [modality]
        where = " WHERE LOWER(modality) = LOWER($1)" if params else ""
        query = f"SELECT * FROM {self._table}{where} ORDER BY name ASC"
        async with self._acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [self._row_to_value_object(dict(row)) for row in rows]

    async def count(self) -> int:
        """Count total techniques."""
        query = f"SELECT COUNT(*) FROM {self._table}"
        async with self._acquire() as conn:
            return await conn.fetchval(query) or 0

    @staticmethod
    def _technique_code(name: str) -> str:
        """The name as an upper-case slug, as in the seed data. Unique in the table (VARCHAR(128))."""
        return re.sub(r"\W+", "_", name).strip("_").upper()[:128]

    def _row_to_value_object(self, row: dict[str, Any]) -> Technique:
        return Technique(
            technique_id=row["id"],
            name=row["name"],
            modality=TherapyModality(row["modality"].lower()),  # the seed data stores it in upper case
            category=TechniqueCategory.COGNITIVE_RESTRUCTURING,
            description=row["description"] or "",
            contraindications=tuple(row["contraindications"]),
            evidence_level=row["evidence_level"],
        )


# ---------------------------------------------------------------------------
# Outcome Measure Repository
# ---------------------------------------------------------------------------

class PostgresOutcomeMeasureRepository(_PostgresRepository):
    """PostgreSQL implementation of outcome measure repository."""

    TABLE = "outcome_measures"

    async def get(self, measure_id: UUID) -> OutcomeMeasure | None:
        """Get outcome measure by ID."""
        query = f"SELECT * FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, measure_id)
            if row is None:
                return None
            return self._row_to_value_object(dict(row))

    async def save(self, measure: OutcomeMeasure, user_id: UUID) -> OutcomeMeasure:
        """Save outcome measure."""
        query = f"""
            INSERT INTO {self._table} (
                id, user_id, instrument, raw_score,
                subscale_scores, recorded_at, session_id, notes, encryption_key_id
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            ON CONFLICT (id) DO UPDATE SET
                raw_score = EXCLUDED.raw_score,
                subscale_scores = EXCLUDED.subscale_scores,
                recorded_at = EXCLUDED.recorded_at,
                session_id = EXCLUDED.session_id,
                notes = EXCLUDED.notes,
                encryption_key_id = EXCLUDED.encryption_key_id,
                updated_at = now()
            RETURNING *
        """
        async with self._transaction() as conn:
            await self._refuse_erased(conn, measure.measure_id, user_id, measure.recorded_at)
            await conn.fetchrow(
                query,
                measure.measure_id,
                user_id,
                measure.instrument.value,
                measure.raw_score,
                self._encrypt_json("subscale_scores", dict(measure.subscale_scores), user_id),
                measure.recorded_at,
                measure.session_id,
                self._encrypt("notes", measure.notes, user_id),
                self._codec.active_key_id,
            )
            logger.debug("outcome_measure_saved_postgres", measure_id=str(measure.measure_id))
            return measure

    async def delete(self, measure_id: UUID) -> bool:
        """Delete outcome measure."""
        query = f"DELETE FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            result = await conn.execute(query, measure_id)
            deleted = result.split()[-1] != "0"
            if deleted:
                logger.debug("outcome_measure_deleted_postgres", measure_id=str(measure_id))
            return deleted

    async def delete_user_data(self, user_id: UUID) -> int:
        """GDPR right-to-erasure (REV-17): delete ALL of a user's outcome measures.

        Removes every row for ``user_id`` (not a single ``measure_id``) and
        returns the number of rows deleted. Same ``WHERE user_id = $1`` predicate as get_history.
        """
        deleted = await self._delete_rows_of(user_id)
        logger.info(
            "outcome_measures_user_data_deleted_postgres",
            user_id=str(user_id), deleted=deleted,
        )
        return deleted

    async def get_by_session(self, session_id: UUID) -> list[OutcomeMeasure]:
        """Get outcome measures for a session."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE session_id = $1 ORDER BY recorded_at ASC
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, session_id)
            return [self._row_to_value_object(dict(row)) for row in rows]

    async def get_history(
        self, user_id: UUID, instrument: str, limit: int = 50
    ) -> list[OutcomeMeasure]:
        """Get outcome measure history for user and instrument."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE user_id = $1 AND instrument = $2
            ORDER BY recorded_at DESC
            LIMIT $3
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, user_id, instrument, limit)
            return [self._row_to_value_object(dict(row)) for row in rows]

    async def get_latest(
        self, user_id: UUID, instrument: str
    ) -> OutcomeMeasure | None:
        """Get latest outcome measure for user and instrument."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE user_id = $1 AND instrument = $2
            ORDER BY recorded_at DESC
            LIMIT 1
        """
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, user_id, instrument)
            if row is None:
                return None
            return self._row_to_value_object(dict(row))

    async def count(self) -> int:
        """Count total outcome measures."""
        query = f"SELECT COUNT(*) FROM {self._table}"
        async with self._acquire() as conn:
            return await conn.fetchval(query) or 0

    def _row_to_value_object(self, row: dict[str, Any]) -> OutcomeMeasure:
        return OutcomeMeasure(
            measure_id=row["id"],
            instrument=OutcomeInstrument(row["instrument"]),
            raw_score=row["raw_score"],
            subscale_scores=tuple(self._decrypt_json(row, "subscale_scores", dict).items()),
            recorded_at=row["recorded_at"],
            session_id=row["session_id"],
            notes=self._decrypt(row, "notes") or "",
        )
