"""
Solace-AI Personality Service - PostgreSQL Repository Implementation.

PostgreSQL-backed repository for personality profile persistence.
Runs on the service's default pool (``ConnectionPoolManager``), so row level security applies to
every query: the caller's request context names the user whose rows are visible.

The clinical columns (``PERSONALITY_PHI_FIELDS``) hold PHI codec envelopes bound to
``personality_profiles.<column>`` and the owner. ``trait_assessments`` and ``profile_snapshots`` are
not written in the MVP (D-01); the assessment history is part of the profile row.

Architecture Layer: Infrastructure
Principles: Repository Pattern, Dependency Inversion
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, NoReturn
from uuid import UUID

import structlog

from solace_infrastructure.database import ConnectionPoolManager
from solace_security.phi_codec import PHICodec

from ..domain.entities import PersonalityProfile, ProfileSnapshot, TraitAssessment
from ..domain.value_objects import AssessmentMetadata, CommunicationStyle, OceanScores
from ..schemas import AssessmentSource
from .repository import PersonalityRepositoryPort

logger = structlog.get_logger(__name__)

PERSONALITY_PHI_FIELDS = ("ocean_scores", "communication_style", "assessment_history")


def _decimal_encoder(obj: Any) -> Any:
    """JSON encoder for Decimal types."""
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, UUID):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


class PostgresPersonalityRepository(PersonalityRepositoryPort):
    """PostgreSQL implementation of personality repository."""

    _profiles_table = "public.personality_profiles"
    _assessments_table = "public.trait_assessments"
    _snapshots_table = "public.profile_snapshots"

    def __init__(self, *, codec: PHICodec, pool_name: str = "default") -> None:
        self._codec = codec
        self._pool_name = pool_name
        self._stats = {"profiles_saved": 0, "assessments_saved": 0, "snapshots_saved": 0, "queries": 0, "deletes": 0}

    def _encrypt(self, column: str, value: Any, owner_id: UUID) -> str:
        """The envelope for one PHI column; the pool's JSONB codec stores it as a JSON string."""
        plaintext = json.dumps(value, default=_decimal_encoder)
        return self._codec.encrypt(plaintext, field=f"personality_profiles.{column}", owner_id=owner_id)

    def _decrypt(self, column: str, row: dict[str, Any]) -> Any:
        """The value of one PHI column. A stored value that is not a string was never encrypted."""
        value = row[column]
        if not isinstance(value, str):
            raise ValueError("unencrypted personality column")
        return json.loads(
            self._codec.decrypt(value, field=f"personality_profiles.{column}", owner_id=row["user_id"])
        )

    async def save_profile(self, profile: PersonalityProfile) -> None:
        """Save the user's one personality profile, with its clinical columns encrypted.

        A second save for the user updates the stored row and keeps its first id and creation time, so
        the stored id can differ from ``profile.profile_id``: read a profile back by user.

        Saves for one user run one at a time, in every process. Two overlapping first saves share the
        profile id, and the one that loses would fail on the primary key, which ``ON CONFLICT (user_id)``
        does not cover.
        """
        profile.touch()
        owner_id = profile.user_id
        # The PHI columns are NOT NULL: a profile without scores or style stores an encrypted {}.
        scores = profile.ocean_scores.to_dict() if profile.ocean_scores else {}
        style = profile.communication_style.to_dict() if profile.communication_style else {}
        history = [a.to_dict() for a in profile.assessment_history]

        query = f"""
            INSERT INTO {self._profiles_table} (
                id, user_id, ocean_scores, communication_style,
                assessment_count, stability_score, assessment_history,
                created_at, updated_at, version, encryption_key_id
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11
            )
            ON CONFLICT (user_id) DO UPDATE SET
                ocean_scores = EXCLUDED.ocean_scores,
                communication_style = EXCLUDED.communication_style,
                assessment_count = EXCLUDED.assessment_count,
                stability_score = EXCLUDED.stability_score,
                assessment_history = EXCLUDED.assessment_history,
                updated_at = EXCLUDED.updated_at,
                version = EXCLUDED.version,
                encryption_key_id = EXCLUDED.encryption_key_id
        """
        async with ConnectionPoolManager.transaction(self._pool_name) as conn:
            await conn.fetchval(
                "SELECT pg_advisory_xact_lock(hashtext('personality_profiles:' || $1::text))", str(owner_id))
            await conn.execute(
                query,
                profile.profile_id,
                owner_id,
                self._encrypt("ocean_scores", scores, owner_id),
                self._encrypt("communication_style", style, owner_id),
                profile.assessment_count,
                float(profile.stability_score),
                self._encrypt("assessment_history", history, owner_id),
                profile.created_at,
                profile.updated_at,
                profile.version,
                self._codec.active_key_id,
            )
        self._stats["profiles_saved"] += 1
        logger.debug("profile_saved_postgres", profile_id=str(profile.profile_id))

    async def get_profile(self, profile_id: UUID) -> PersonalityProfile | None:
        """Get a profile by ID from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"SELECT * FROM {self._profiles_table} WHERE id = $1"
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            row = await conn.fetchrow(query, profile_id)
            if row is None:
                return None
            return self._row_to_profile(dict(row))

    async def get_profile_by_user(self, user_id: UUID) -> PersonalityProfile | None:
        """Get profile by user ID from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"SELECT * FROM {self._profiles_table} WHERE user_id = $1"
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            row = await conn.fetchrow(query, user_id)
            if row is None:
                return None
            return self._row_to_profile(dict(row))

    async def list_profiles(self, limit: int = 100, offset: int = 0) -> list[PersonalityProfile]:
        """List profiles with pagination from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"""
            SELECT * FROM {self._profiles_table}
            ORDER BY created_at DESC
            LIMIT $1 OFFSET $2
        """
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            rows = await conn.fetch(query, limit, offset)
            return [self._row_to_profile(dict(row)) for row in rows]

    async def delete_profile(self, profile_id: UUID) -> bool:
        """Delete a profile from PostgreSQL."""
        query = f"DELETE FROM {self._profiles_table} WHERE id = $1"
        async with ConnectionPoolManager.transaction(self._pool_name) as conn:
            result = await conn.execute(query, profile_id)
            deleted = result.split()[-1] != "0"
            if deleted:
                self._stats["deletes"] += 1
                logger.debug("profile_deleted_postgres", profile_id=str(profile_id))
            return deleted

    async def save_assessment(self, assessment: TraitAssessment) -> NoReturn:
        """Not written in the MVP (D-01): the profile's encrypted assessment_history holds it."""
        raise NotImplementedError("trait_assessments is not written: save the profile instead")

    async def get_assessment(self, assessment_id: UUID) -> TraitAssessment | None:
        """Get assessment by ID from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"SELECT * FROM {self._assessments_table} WHERE id = $1"
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            row = await conn.fetchrow(query, assessment_id)
            if row is None:
                return None
            return self._row_to_assessment(dict(row))

    async def list_user_assessments(self, user_id: UUID, limit: int = 10) -> list[TraitAssessment]:
        """List assessments for a user from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"""
            SELECT * FROM {self._assessments_table}
            WHERE user_id = $1
            ORDER BY created_at DESC
            LIMIT $2
        """
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            rows = await conn.fetch(query, user_id, limit)
            return [self._row_to_assessment(dict(row)) for row in rows]

    async def save_snapshot(self, snapshot: ProfileSnapshot) -> NoReturn:
        """Not written in the MVP (D-01)."""
        raise NotImplementedError("profile_snapshots is not written")

    async def get_snapshot(self, snapshot_id: UUID) -> ProfileSnapshot | None:
        """Get snapshot by ID from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"SELECT * FROM {self._snapshots_table} WHERE id = $1"
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            row = await conn.fetchrow(query, snapshot_id)
            if row is None:
                return None
            return self._row_to_snapshot(dict(row))

    async def list_snapshots(self, profile_id: UUID, limit: int = 10) -> list[ProfileSnapshot]:
        """List snapshots for a profile from PostgreSQL."""
        self._stats["queries"] += 1
        query = f"""
            SELECT * FROM {self._snapshots_table}
            WHERE profile_id = $1
            ORDER BY captured_at DESC
            LIMIT $2
        """
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            rows = await conn.fetch(query, profile_id, limit)
            return [self._row_to_snapshot(dict(row)) for row in rows]

    async def delete_user_data(self, user_id: UUID) -> int:
        """Delete all data for a user (GDPR) from PostgreSQL."""
        deleted_count = 0

        async with ConnectionPoolManager.transaction(self._pool_name) as conn:
            # Get profile ID first
            query = f"SELECT id FROM {self._profiles_table} WHERE user_id = $1"
            row = await conn.fetchrow(query, user_id)
            profile_id = row["id"] if row else None

            # Delete snapshots
            if profile_id:
                snapshots_query = f"DELETE FROM {self._snapshots_table} WHERE profile_id = $1"
                result = await conn.execute(snapshots_query, profile_id)
                deleted_count += int(result.split()[-1])

            # Delete assessments
            assessments_query = f"DELETE FROM {self._assessments_table} WHERE user_id = $1"
            result = await conn.execute(assessments_query, user_id)
            deleted_count += int(result.split()[-1])

            # Delete profile
            profiles_query = f"DELETE FROM {self._profiles_table} WHERE user_id = $1"
            result = await conn.execute(profiles_query, user_id)
            deleted_count += int(result.split()[-1])

        self._stats["deletes"] += deleted_count
        logger.info("user_data_deleted_postgres", user_id=str(user_id), deleted_count=deleted_count)
        return deleted_count

    async def get_statistics(self) -> dict[str, Any]:
        """Get repository statistics from PostgreSQL."""
        profiles_query = f"SELECT COUNT(*) FROM {self._profiles_table}"
        assessments_query = f"SELECT COUNT(*) FROM {self._assessments_table}"
        snapshots_query = f"SELECT COUNT(*) FROM {self._snapshots_table}"
        users_query = f"SELECT COUNT(DISTINCT user_id) FROM {self._profiles_table}"

        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            profiles_count = await conn.fetchval(profiles_query)
            assessments_count = await conn.fetchval(assessments_query)
            snapshots_count = await conn.fetchval(snapshots_query)
            users_count = await conn.fetchval(users_query)

        return {
            **self._stats,
            "total_profiles": profiles_count or 0,
            "total_assessments": assessments_count or 0,
            "total_snapshots": snapshots_count or 0,
            "total_users": users_count or 0,
        }

    def _row_to_profile(self, row: dict[str, Any]) -> PersonalityProfile:
        """Convert a database row to a PersonalityProfile entity."""
        scores, style, history = (self._decrypt(column, row) for column in PERSONALITY_PHI_FIELDS)

        return PersonalityProfile(
            profile_id=row["id"],
            user_id=row["user_id"],
            ocean_scores=OceanScores.from_dict(scores) if scores else None,
            communication_style=CommunicationStyle.from_dict(style) if style else None,
            assessment_count=row.get("assessment_count", 0),
            stability_score=Decimal(str(row.get("stability_score", "0.0"))),
            created_at=row.get("created_at", datetime.now(UTC)),
            updated_at=row.get("updated_at", datetime.now(UTC)),
            version=row.get("version", 1),
            assessment_history=[TraitAssessment.from_dict(a) for a in history],
        )

    def _row_to_assessment(self, row: dict[str, Any]) -> TraitAssessment:
        """Convert a database row to a TraitAssessment entity."""
        ocean_scores_data = row.get("ocean_scores")
        if isinstance(ocean_scores_data, str):
            ocean_scores_data = json.loads(ocean_scores_data)
        ocean_scores = OceanScores.from_dict(ocean_scores_data)

        metadata_data = row.get("metadata")
        if isinstance(metadata_data, str):
            metadata_data = json.loads(metadata_data)
        metadata = AssessmentMetadata.from_dict(metadata_data) if metadata_data else None

        return TraitAssessment(
            assessment_id=row["id"],
            user_id=row["user_id"],
            ocean_scores=ocean_scores,
            source=AssessmentSource(row.get("source", "text_analysis")),
            metadata=metadata,
            evidence=list(row.get("evidence", [])),
            created_at=row.get("created_at", datetime.now(UTC)),
            version=row.get("version", 1),
        )

    def _row_to_snapshot(self, row: dict[str, Any]) -> ProfileSnapshot:
        """Convert a database row to a ProfileSnapshot entity."""
        ocean_scores_data = row.get("ocean_scores")
        if isinstance(ocean_scores_data, str):
            ocean_scores_data = json.loads(ocean_scores_data)
        ocean_scores = OceanScores.from_dict(ocean_scores_data) if ocean_scores_data else OceanScores.neutral()

        comm_style_data = row.get("communication_style")
        if isinstance(comm_style_data, str):
            comm_style_data = json.loads(comm_style_data)
        communication_style = CommunicationStyle.from_dict(comm_style_data) if comm_style_data else None

        return ProfileSnapshot(
            snapshot_id=row["id"],
            profile_id=row["profile_id"],
            user_id=row.get("user_id", row["profile_id"]),
            ocean_scores=ocean_scores,
            communication_style=communication_style,
            stability_score=Decimal(str(row.get("stability_score", "0.0"))),
            assessment_count=row.get("assessment_count", 0),
            captured_at=row.get("captured_at", datetime.now(UTC)),
            reason=row.get("reason", ""),
        )
