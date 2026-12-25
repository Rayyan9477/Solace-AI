"""
Solace-AI Diagnosis Service - PostgreSQL Repository Implementation.

PostgreSQL-backed repository for diagnosis session and record persistence, on the service's one
default pool (``solace_app``, FORCE row level security): outside ``acting_as_user`` reads return
nothing and writes are refused.

``DIAGNOSIS_PHI_FIELDS`` is encrypted at rest with the IF-13 codec, bound to ``table.column`` and the
row's ``user_id``. A JSONB column in it holds one JSON string: the encrypted ``json.dumps`` of its
value. A stored value that cannot be read raises ``PHIDecryptError``; it is never read as empty.

Architecture Layer: Infrastructure
Principles: Repository Pattern, Dependency Inversion
"""
from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import UUID

import structlog

from solace_infrastructure.database import ConnectionPoolManager
from solace_security.phi_codec import PHICodec, PHIDecryptError

from ..domain.entities import (
    DiagnosisRecordEntity,
    DiagnosisSessionEntity,
    HypothesisEntity,
    SymptomEntity,
)
from ..domain.models import SessionEndSuperseded, SessionErased
from ..schemas import (
    ConfidenceLevel,
    DiagnosisPhase,
    SeverityLevel,
    SymptomType,
)
from .repository import DiagnosisRepositoryPort

if TYPE_CHECKING:
    from solace_events.schemas import BaseEvent

logger = structlog.get_logger(__name__)
_J = TypeVar("_J", list, dict)

# Encrypted at rest. The phase, the severity, the confidence and the review fields stay readable.
DIAGNOSIS_PHI_FIELDS: dict[str, tuple[str, ...]] = {
    "diagnosis_sessions": ("messages", "safety_flags", "summary", "session_metadata", "recommendations"),
    "diagnosis_records": (
        "primary_diagnosis", "dsm5_code", "icd11_code", "symptom_summary", "supporting_evidence",
        "differential_diagnoses", "clinician_notes", "recommendations", "assessment_scores",
    ),
}
_SESSIONS, _RECORDS = DIAGNOSIS_PHI_FIELDS
# Keeps an end of a session and the erasure of its user apart, until the transaction is over. Ends share it.
_ERASURE_LOCK = "hashtext('diagnosis_erasure:' || $1::text)"


def _decimal_encoder(obj: Any) -> Any:
    """JSON encoder for Decimal types."""
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, UUID):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


class PostgresDiagnosisRepository(DiagnosisRepositoryPort):
    """PostgreSQL implementation of diagnosis repository."""

    POOL_NAME = "default"

    def __init__(self, codec: PHICodec, schema: str = "public") -> None:
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", schema):
            raise ValueError(f"Invalid schema name: {schema}")
        self._codec = codec
        # Table names from config, not user input
        self._sessions_table = f"{schema}.{_SESSIONS}"
        self._records_table = f"{schema}.{_RECORDS}"
        self._details_tables = (f"{schema}.diagnosis_hypotheses", f"{schema}.diagnosis_symptoms")
        self._stats = {"sessions_saved": 0, "records_saved": 0, "queries": 0, "deletes": 0}

    def _acquire(self):
        """Get a connection from the service's default pool; it carries the acting user for RLS."""
        return ConnectionPoolManager.acquire(self.POOL_NAME)

    def _transaction(self):
        """The same connection with an open transaction: every write of the block is kept, or none."""
        return ConnectionPoolManager.transaction(self.POOL_NAME)

    def _encrypt(self, field: str, value: str | None, owner_id: UUID) -> str | None:
        return self._codec.encrypt(value, field=field, owner_id=owner_id)

    def _encrypt_json(self, field: str, value: list | dict, owner_id: UUID) -> str | None:
        return self._encrypt(field, json.dumps(value, default=_decimal_encoder), owner_id)

    def _decrypt(self, row: dict[str, Any], table: str, column: str) -> str | None:
        return self._codec.decrypt(row[column], field=f"{table}.{column}", owner_id=row["user_id"])

    def _decrypt_json(self, row: dict[str, Any], table: str, column: str, kind: type[_J]) -> _J:
        """Decrypt a JSONB PHI column. Clear JSON goes through the codec too, which refuses it in strict."""
        stored = row[column]
        text = stored if isinstance(stored, str) else json.dumps(stored)
        text = self._decrypt({**row, column: text}, table, column)
        try:
            value = json.loads(text)
        except ValueError:  # it holds the whole plaintext, so it is not chained
            value = None
        if not isinstance(value, kind):
            raise PHIDecryptError(f"malformed JSON for field {table}.{column}")
        return value

    async def save_completed_session(
        self,
        session: DiagnosisSessionEntity,
        record: DiagnosisRecordEntity | None,
        *,
        event: BaseEvent | None = None,
        publish: Callable[..., Awaitable[UUID]] | None = None,
        is_erased: Callable[[UUID], Awaitable[bool]] | None = None,
    ) -> None:
        """Save an ended session, its record if it has one, and the outbox row of ``event``: all of them or none.

        ``publish`` is the event plane's: it writes the outbox row on the connection of this transaction. Its error,
        like any other, rolls everything back and is raised.

        An erasure cannot see rows that are not committed. So it waits for this transaction and deletes them then, or
        this one waits for the delete, and ``is_erased``, which is asked under the lock, knows of it: ``SessionErased``.
        """
        async with self._transaction() as conn:
            await conn.execute(f"SELECT pg_advisory_xact_lock_shared({_ERASURE_LOCK})", str(session.user_id))
            if is_erased is not None and await is_erased(session.user_id):
                raise SessionErased(session.id)
            await self._write_session(conn, session)
            if record is not None:
                await self._write_record(conn, record)
            if event is not None and publish is not None:
                await publish(event, conn=conn)
        self._stats["sessions_saved"] += 1
        self._stats["records_saved"] += record is not None
        logger.debug("completed_session_saved_postgres", session_id=str(session.id), record=record is not None)

    async def save_session(self, session: DiagnosisSessionEntity) -> None:
        """Save a diagnosis session to PostgreSQL."""
        async with self._transaction() as conn:
            await self._write_session(conn, session)
        self._stats["sessions_saved"] += 1
        logger.debug("session_saved_postgres", session_id=str(session.id))

    async def _write_session(self, conn: Any, session: DiagnosisSessionEntity) -> None:
        """Insert or update the row of the session on ``conn``. ``ended_at`` is the moment that the content is from: an
        older end does not replace a later one, whichever commits first (``SessionEndSuperseded``)."""
        session.touch()

        # JSON storage chosen for MVP simplicity. Relational tables
        # (diagnosis_symptoms, diagnosis_hypotheses) exist in migration for
        # future per-symptom/per-hypothesis querying. Migrate to relational
        # writes post-MVP for optimized clinical analytics queries.
        details = {
            "symptoms": [self._symptom_to_dict(s) for s in session.symptoms],
            "hypotheses": [self._hypothesis_to_dict(h) for h in session.hypotheses],
        }
        if session.metadata:
            details["metadata"] = session.metadata

        query = f"""
            INSERT INTO {self._sessions_table} (
                id, user_id, session_number, phase, primary_hypothesis_id,
                messages, safety_flags, started_at, ended_at, is_active,
                summary, recommendations, session_metadata,
                created_at, updated_at, version, encryption_key_id
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17
            )
            ON CONFLICT (id) DO UPDATE SET
                phase = EXCLUDED.phase,
                primary_hypothesis_id = EXCLUDED.primary_hypothesis_id,
                messages = EXCLUDED.messages,
                safety_flags = EXCLUDED.safety_flags,
                ended_at = EXCLUDED.ended_at,
                is_active = EXCLUDED.is_active,
                summary = EXCLUDED.summary,
                recommendations = EXCLUDED.recommendations,
                session_metadata = EXCLUDED.session_metadata,
                updated_at = EXCLUDED.updated_at,
                version = EXCLUDED.version,
                encryption_key_id = EXCLUDED.encryption_key_id
            WHERE ({self._sessions_table}.ended_at > EXCLUDED.ended_at) IS NOT TRUE
        """
        owner = session.user_id
        result = await conn.execute(
            query,
            session.id,
            owner,
            session.session_number,
            session.phase.value,
            session.primary_hypothesis_id,
            self._encrypt_json(f"{_SESSIONS}.messages", session.messages, owner),
            self._encrypt_json(f"{_SESSIONS}.safety_flags", session.safety_flags, owner),
            session.started_at,
            session.ended_at,
            session.is_active,
            self._encrypt(f"{_SESSIONS}.summary", session.summary, owner),
            self._encrypt_json(f"{_SESSIONS}.recommendations", session.recommendations, owner),
            self._encrypt_json(f"{_SESSIONS}.session_metadata", details, owner),
            session.created_at,
            session.updated_at,
            session.version,
            self._codec.active_key_id,
        )
        if result.split()[-1] == "0":
            raise SessionEndSuperseded(session.id)

    async def get_session(self, session_id: UUID) -> DiagnosisSessionEntity | None:
        """Get a session by ID from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"SELECT * FROM {self._sessions_table} WHERE id = $1"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, session_id)
            if row is None:
                return None
            return self._row_to_session(dict(row))

    async def get_session_end(self, session_id: UUID) -> datetime | None:
        """When the stored session ended. Reads no PHI."""
        self._stats["queries"] += 1
        async with self._acquire() as conn:
            return await conn.fetchval(f"SELECT ended_at FROM {self._sessions_table} WHERE id = $1", session_id)

    async def get_active_session(self, user_id: UUID) -> DiagnosisSessionEntity | None:
        """Get active session for user from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"""
            SELECT * FROM {self._sessions_table}
            WHERE user_id = $1 AND is_active = true
            ORDER BY created_at DESC
            LIMIT 1
        """
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, user_id)
            if row is None:
                return None
            return self._row_to_session(dict(row))

    async def list_user_sessions(
        self, user_id: UUID, limit: int = 10
    ) -> list[DiagnosisSessionEntity]:
        """List sessions for a user from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"""
            SELECT * FROM {self._sessions_table}
            WHERE user_id = $1
            ORDER BY created_at DESC
            LIMIT $2
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, user_id, limit)
            return [self._row_to_session(dict(row)) for row in rows]

    async def delete_session(self, session_id: UUID) -> bool:
        """Delete a session from PostgreSQL."""
        query = f"DELETE FROM {self._sessions_table} WHERE id = $1"
        async with self._transaction() as conn:
            result = await conn.execute(query, session_id)
        deleted = result.split()[-1] != "0"
        if deleted:
            self._stats["deletes"] += 1
            logger.debug("session_deleted_postgres", session_id=str(session_id))
        return deleted

    async def save_record(self, record: DiagnosisRecordEntity) -> None:
        """Save a diagnosis record to PostgreSQL."""
        async with self._transaction() as conn:
            await self._write_record(conn, record)
        self._stats["records_saved"] += 1
        logger.debug("record_saved_postgres", record_id=str(record.id))

    async def _write_record(self, conn: Any, record: DiagnosisRecordEntity) -> None:
        """Insert or update the row of the record on ``conn``."""
        record.touch()

        query = f"""
            INSERT INTO {self._records_table} (
                id, user_id, session_id, primary_diagnosis, dsm5_code, icd11_code,
                confidence, severity, symptom_summary, supporting_evidence,
                differential_diagnoses, recommendations, assessment_scores,
                clinician_notes, reviewed, reviewed_by, reviewed_at,
                requires_clinical_review, confidence_level,
                created_at, updated_at, version, encryption_key_id
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, $23
            )
            ON CONFLICT (id) DO UPDATE SET
                primary_diagnosis = EXCLUDED.primary_diagnosis,
                dsm5_code = EXCLUDED.dsm5_code,
                icd11_code = EXCLUDED.icd11_code,
                confidence = EXCLUDED.confidence,
                severity = EXCLUDED.severity,
                symptom_summary = EXCLUDED.symptom_summary,
                supporting_evidence = EXCLUDED.supporting_evidence,
                differential_diagnoses = EXCLUDED.differential_diagnoses,
                recommendations = EXCLUDED.recommendations,
                assessment_scores = EXCLUDED.assessment_scores,
                clinician_notes = EXCLUDED.clinician_notes,
                reviewed = EXCLUDED.reviewed,
                reviewed_by = EXCLUDED.reviewed_by,
                reviewed_at = EXCLUDED.reviewed_at,
                requires_clinical_review = EXCLUDED.requires_clinical_review,
                confidence_level = EXCLUDED.confidence_level,
                updated_at = EXCLUDED.updated_at,
                version = EXCLUDED.version,
                encryption_key_id = EXCLUDED.encryption_key_id
        """
        owner = record.user_id
        await conn.execute(
            query,
            record.id,
            owner,
            record.session_id,
            self._encrypt(f"{_RECORDS}.primary_diagnosis", record.primary_diagnosis, owner),
            self._encrypt(f"{_RECORDS}.dsm5_code", record.dsm5_code, owner),
            self._encrypt(f"{_RECORDS}.icd11_code", record.icd11_code, owner),
            float(record.confidence),
            record.severity.value,
            self._encrypt_json(f"{_RECORDS}.symptom_summary", record.symptom_summary, owner),
            self._encrypt_json(f"{_RECORDS}.supporting_evidence", record.supporting_evidence, owner),
            self._encrypt_json(f"{_RECORDS}.differential_diagnoses", record.differential_diagnoses, owner),
            self._encrypt_json(f"{_RECORDS}.recommendations", record.recommendations, owner),
            self._encrypt_json(f"{_RECORDS}.assessment_scores", record.assessment_scores, owner),
            self._encrypt(f"{_RECORDS}.clinician_notes", record.clinician_notes, owner),
            record.reviewed,
            record.reviewed_by,
            record.reviewed_at,
            # Never left to the default of the column, which says that no clinician has to look (WS-16.2).
            record.requires_clinical_review,
            record.confidence_level,
            record.created_at,
            record.updated_at,
            record.version,
            # REV-04: NOT NULL without a server default.
            self._codec.active_key_id,
        )

    async def get_record(self, record_id: UUID) -> DiagnosisRecordEntity | None:
        """Get a diagnosis record by ID from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"SELECT * FROM {self._records_table} WHERE id = $1"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, record_id)
            if row is None:
                return None
            return self._row_to_record(dict(row))

    async def list_user_records(
        self, user_id: UUID, limit: int = 10
    ) -> list[DiagnosisRecordEntity]:
        """List diagnosis records for a user from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"""
            SELECT * FROM {self._records_table}
            WHERE user_id = $1
            ORDER BY created_at DESC
            LIMIT $2
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, user_id, limit)
            return [self._row_to_record(dict(row)) for row in rows]

    async def delete_user_data(self, user_id: UUID) -> int:
        """Delete all data for a user (GDPR) from PostgreSQL."""
        deleted_count = 0

        async with self._transaction() as conn:
            await conn.execute(f"SELECT pg_advisory_xact_lock({_ERASURE_LOCK})", str(user_id))  # after every open end
            # The sessions come last: the other rows would go with them in a cascade that nobody counts.
            for table in (self._records_table, *self._details_tables, self._sessions_table):
                result = await conn.execute(f"DELETE FROM {table} WHERE user_id = $1", user_id)
                deleted_count += int(result.split()[-1])

        self._stats["deletes"] += deleted_count
        logger.info("user_data_deleted_postgres", user_id=str(user_id), deleted_count=deleted_count)
        return deleted_count

    async def get_symptom_history(
        self, user_id: UUID, symptom_name: str
    ) -> list[SymptomEntity]:
        """Get history of a specific symptom for user from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"""
            SELECT user_id, session_metadata FROM {self._sessions_table}
            WHERE user_id = $1
            ORDER BY created_at DESC
        """
        symptoms: list[SymptomEntity] = []
        async with self._acquire() as conn:
            rows = await conn.fetch(query, user_id)
            for row in rows:
                details = self._decrypt_json(dict(row), _SESSIONS, "session_metadata", dict)
                for s_data in details.get("symptoms", []):
                    if s_data.get("name", "").lower() == symptom_name.lower():
                        symptoms.append(self._dict_to_symptom(s_data))

        symptoms.sort(key=lambda s: s.created_at, reverse=True)
        return symptoms

    async def get_statistics(self) -> dict[str, Any]:
        """Get repository statistics from PostgreSQL."""
        sessions_query = f"SELECT COUNT(*) as total, SUM(CASE WHEN is_active THEN 1 ELSE 0 END) as active FROM {self._sessions_table}"
        records_query = f"SELECT COUNT(*) FROM {self._records_table}"
        users_query = f"SELECT COUNT(DISTINCT user_id) FROM {self._sessions_table}"

        async with self._acquire() as conn:
            sessions_row = await conn.fetchrow(sessions_query)
            records_count = await conn.fetchval(records_query)
            users_count = await conn.fetchval(users_query)

        return {
            **self._stats,
            "total_sessions": sessions_row["total"] if sessions_row else 0,
            "total_records": records_count or 0,
            "total_users": users_count or 0,
            "active_sessions": sessions_row["active"] if sessions_row else 0,
        }

    def _symptom_to_dict(self, symptom: SymptomEntity) -> dict[str, Any]:
        """Convert symptom entity to dictionary for JSON storage."""
        return {
            "id": str(symptom.id),
            "name": symptom.name,
            "description": symptom.description,
            "symptom_type": symptom.symptom_type.value,
            "severity": symptom.severity.value,
            "onset": symptom.onset,
            "duration": symptom.duration,
            "frequency": symptom.frequency,
            "triggers": symptom.triggers,
            "extracted_from": symptom.extracted_from,
            "confidence": str(symptom.confidence),
            "session_id": str(symptom.session_id) if symptom.session_id else None,
            "user_id": str(symptom.user_id) if symptom.user_id else None,
            "is_active": symptom.is_active,
            "validated": symptom.validated,
            "validation_source": symptom.validation_source,
            "created_at": symptom.created_at.isoformat(),
            "updated_at": symptom.updated_at.isoformat(),
            "version": symptom.version,
        }

    def _hypothesis_to_dict(self, hypothesis: HypothesisEntity) -> dict[str, Any]:
        """Convert hypothesis entity to dictionary for JSON storage."""
        return {
            "id": str(hypothesis.id),
            "name": hypothesis.name,
            "dsm5_code": hypothesis.dsm5_code,
            "icd11_code": hypothesis.icd11_code,
            "confidence": str(hypothesis.confidence),
            "confidence_level": hypothesis.confidence_level.value,
            "criteria_met": hypothesis.criteria_met,
            "criteria_missing": hypothesis.criteria_missing,
            "supporting_evidence": hypothesis.supporting_evidence,
            "contra_evidence": hypothesis.contra_evidence,
            "severity": hypothesis.severity.value,
            "hitop_dimensions": {k: str(v) for k, v in hypothesis.hitop_dimensions.items()},
            "session_id": str(hypothesis.session_id) if hypothesis.session_id else None,
            "challenged": hypothesis.challenged,
            "challenge_results": hypothesis.challenge_results,
            "calibrated": hypothesis.calibrated,
            "original_confidence": str(hypothesis.original_confidence) if hypothesis.original_confidence else None,
            "created_at": hypothesis.created_at.isoformat(),
            "updated_at": hypothesis.updated_at.isoformat(),
            "version": hypothesis.version,
        }

    def _dict_to_symptom(self, data: dict[str, Any]) -> SymptomEntity:
        """Convert dictionary to symptom entity."""
        try:
            severity = SeverityLevel.from_string(data.get("severity", "mild"))
        except ValueError:
            logger.warning("unknown_severity_level", fallback="MILD")
            severity = SeverityLevel.MILD
        return SymptomEntity(
            id=UUID(data["id"]),
            name=data.get("name", ""),
            description=data.get("description", ""),
            symptom_type=SymptomType(data.get("symptom_type", "emotional")),
            severity=severity,
            onset=data.get("onset"),
            duration=data.get("duration"),
            frequency=data.get("frequency"),
            triggers=data.get("triggers", []),
            extracted_from=data.get("extracted_from"),
            confidence=Decimal(data.get("confidence", "0.7")),
            session_id=UUID(data["session_id"]) if data.get("session_id") else None,
            user_id=UUID(data["user_id"]) if data.get("user_id") else None,
            is_active=data.get("is_active", True),
            validated=data.get("validated", False),
            validation_source=data.get("validation_source"),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(timezone.utc),
            updated_at=datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else datetime.now(timezone.utc),
            version=data.get("version", 1),
        )

    def _dict_to_hypothesis(self, data: dict[str, Any]) -> HypothesisEntity:
        """Convert dictionary to hypothesis entity."""
        hitop = {}
        if data.get("hitop_dimensions"):
            for k, v in data["hitop_dimensions"].items():
                hitop[k] = Decimal(v) if v else Decimal("0")

        try:
            severity = SeverityLevel.from_string(data.get("severity", "mild"))
        except ValueError:
            logger.warning("unknown_severity_level", fallback="MILD")
            severity = SeverityLevel.MILD

        return HypothesisEntity(
            id=UUID(data["id"]),
            name=data.get("name", ""),
            dsm5_code=data.get("dsm5_code"),
            icd11_code=data.get("icd11_code"),
            confidence=Decimal(data.get("confidence", "0.5")),
            confidence_level=ConfidenceLevel(data.get("confidence_level", "medium")),
            criteria_met=data.get("criteria_met", []),
            criteria_missing=data.get("criteria_missing", []),
            supporting_evidence=data.get("supporting_evidence", []),
            contra_evidence=data.get("contra_evidence", []),
            severity=severity,
            hitop_dimensions=hitop,
            session_id=UUID(data["session_id"]) if data.get("session_id") else None,
            challenged=data.get("challenged", False),
            challenge_results=data.get("challenge_results", []),
            calibrated=data.get("calibrated", False),
            original_confidence=Decimal(data["original_confidence"]) if data.get("original_confidence") else None,
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(timezone.utc),
            updated_at=datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else datetime.now(timezone.utc),
            version=data.get("version", 1),
        )

    def _row_to_session(self, row: dict[str, Any]) -> DiagnosisSessionEntity:
        """Convert a database row to a DiagnosisSessionEntity."""
        details = self._decrypt_json(row, _SESSIONS, "session_metadata", dict)

        return DiagnosisSessionEntity(
            id=row["id"],
            user_id=row["user_id"],
            session_number=row.get("session_number", 1),
            phase=DiagnosisPhase(row.get("phase", "rapport")),
            symptoms=[self._dict_to_symptom(s) for s in details.get("symptoms", [])],
            hypotheses=[self._dict_to_hypothesis(h) for h in details.get("hypotheses", [])],
            primary_hypothesis_id=row.get("primary_hypothesis_id"),
            messages=self._decrypt_json(row, _SESSIONS, "messages", list),
            safety_flags=self._decrypt_json(row, _SESSIONS, "safety_flags", list),
            started_at=row.get("started_at", datetime.now(timezone.utc)),
            ended_at=row.get("ended_at"),
            is_active=row.get("is_active", True),
            summary=self._decrypt(row, _SESSIONS, "summary"),
            recommendations=self._decrypt_json(row, _SESSIONS, "recommendations", list),
            metadata=details.get("metadata", {}),
            created_at=row.get("created_at", datetime.now(timezone.utc)),
            updated_at=row.get("updated_at", datetime.now(timezone.utc)),
            version=row.get("version", 1),
        )

    def _row_to_record(self, row: dict[str, Any]) -> DiagnosisRecordEntity:
        """Convert a database row to a DiagnosisRecordEntity."""
        return DiagnosisRecordEntity(
            id=row["id"],
            user_id=row["user_id"],
            session_id=row["session_id"],
            primary_diagnosis=self._decrypt(row, _RECORDS, "primary_diagnosis"),
            dsm5_code=self._decrypt(row, _RECORDS, "dsm5_code"),
            icd11_code=self._decrypt(row, _RECORDS, "icd11_code"),
            confidence=Decimal(str(row.get("confidence", "0.5"))),
            severity=SeverityLevel.from_string(row.get("severity", "mild")),
            symptom_summary=self._decrypt_json(row, _RECORDS, "symptom_summary", list),
            supporting_evidence=self._decrypt_json(row, _RECORDS, "supporting_evidence", list),
            differential_diagnoses=self._decrypt_json(row, _RECORDS, "differential_diagnoses", list),
            recommendations=self._decrypt_json(row, _RECORDS, "recommendations", list),
            assessment_scores=self._decrypt_json(row, _RECORDS, "assessment_scores", dict),
            clinician_notes=self._decrypt(row, _RECORDS, "clinician_notes"),
            reviewed=row.get("reviewed", False),
            reviewed_by=row.get("reviewed_by"),
            reviewed_at=row.get("reviewed_at"),
            requires_clinical_review=row["requires_clinical_review"],
            confidence_level=row["confidence_level"],
            created_at=row.get("created_at", datetime.now(timezone.utc)),
            updated_at=row.get("updated_at", datetime.now(timezone.utc)),
            version=row.get("version", 1),
        )
