"""
Solace-AI Personality Service - Domain Service Orchestration.
Orchestrates personality detection, profile management, and style adaptation.
"""
from __future__ import annotations
import asyncio
import copy
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, TYPE_CHECKING
from uuid import UUID, uuid4
from weakref import WeakValueDictionary
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from decimal import Decimal
from services.shared import ServiceBase

from solace_infrastructure.gdpr import ErasureReport, UserDataErasure

if TYPE_CHECKING:
    from services.shared.infrastructure import UnifiedLLMClient
    from ..infrastructure.repository import PersonalityRepositoryPort

from ..schemas import (
    PersonalityTrait, AssessmentSource, EmotionCategory, OceanScoresDTO, StyleParametersDTO,
    EmotionStateDTO, EmpathyComponentsDTO, ProfileSummaryDTO,
    DetectPersonalityRequest, DetectPersonalityResponse,
    GetStyleRequest, GetStyleResponse,
    AdaptResponseRequest, AdaptResponseResponse,
)
from .errors import ProfilePersistenceError
from .trait_detector import TraitDetector, TraitDetectorSettings
from .style_adapter import StyleAdapter, StyleAdapterSettings

logger = structlog.get_logger(__name__)


class PersonalityServiceSettings(BaseSettings):
    """Personality service configuration."""
    enable_profile_caching: bool = Field(default=True)
    profile_cache_ttl_seconds: int = Field(default=600)
    min_assessment_interval_seconds: int = Field(default=60)
    profile_update_threshold: float = Field(default=0.15)
    max_profile_history: int = Field(default=100)
    enable_llm_detection: bool = Field(default=True)
    model_config = SettingsConfigDict(env_prefix="PERSONALITY_SERVICE_", env_file=".env", extra="ignore")


@dataclass
class PersonalityProfile:
    """In-memory personality profile entity."""
    user_id: UUID
    profile_id: UUID = field(default_factory=uuid4)
    ocean_scores: OceanScoresDTO | None = None
    style_parameters: StyleParametersDTO | None = None
    assessment_count: int = 0
    stability_score: float = 0.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    version: int = 1
    assessment_history: list[OceanScoresDTO] = field(default_factory=list)


class ProfileStore:
    """In-memory profile cache.

    ``save`` and ``delete`` do not lock: the caller holds ``user_lock`` around the whole
    read, change, persist and cache sequence. The lock is not reentrant and covers this process only.
    """

    def __init__(self) -> None:
        self._profiles: dict[UUID, PersonalityProfile] = {}
        self._cache_timestamps: dict[UUID, float] = {}
        # Weak: a lock lives only while a call holds it or waits for it.
        self._locks: WeakValueDictionary[UUID, asyncio.Lock] = WeakValueDictionary()

    def user_lock(self, user_id: UUID) -> asyncio.Lock:
        """The user's lock: the one in use, or a new one if no call uses it."""
        lock = self._locks.get(user_id)
        if lock is None:
            lock = self._locks[user_id] = asyncio.Lock()
        return lock

    def get(self, user_id: UUID) -> PersonalityProfile | None:
        """Get profile by user ID."""
        return self._profiles.get(user_id)

    async def save(self, profile: PersonalityProfile) -> PersonalityProfile:
        """Save profile. The caller holds the user's lock."""
        self._profiles[profile.user_id] = profile
        self._cache_timestamps[profile.user_id] = time.time()
        return profile

    def exists(self, user_id: UUID) -> bool:
        """Check if profile exists."""
        return user_id in self._profiles

    async def delete(self, user_id: UUID) -> bool:
        """Delete profile. The caller holds the user's lock."""
        if user_id in self._profiles:
            del self._profiles[user_id]
            self._cache_timestamps.pop(user_id, None)
            return True
        return False

    def count(self) -> int:
        """Count total profiles."""
        return len(self._profiles)


def build_user_data_erasure(repository: "PersonalityRepositoryPort") -> UserDataErasure:
    """REV-17: assemble the GDPR right-to-erasure orchestrator for this service.

    The personality service owns a single persistent PHI store: the Postgres
    tables (``personality_profiles`` + ``trait_assessments`` + ``profile_snapshots``),
    all purged in one pass by ``PersonalityRepositoryPort.delete_user_data``. It is
    registered here under a stable name so the shared ``UserDataErasure`` core can
    drive it under the fail-loud contract (attempt all stores, collect per-store
    failures, raise ``ErasureIncomplete`` on any failure — never report a partial
    erasure as complete).

    The in-memory ``ProfileStore`` cache is purged directly by the orchestrator
    (it holds no independent source of truth), so it is not registered here.
    """

    async def _delete_postgres(user_id: str) -> int:
        # erase() passes the user_id as a str; the repository keys on UUID.
        return await repository.delete_user_data(UUID(user_id))

    erasure = UserDataErasure()
    erasure.register("personality_postgres", _delete_postgres)
    return erasure


class PersonalityOrchestrator(ServiceBase):
    """Main personality service orchestrator."""

    def __init__(
        self,
        settings: PersonalityServiceSettings | None = None,
        trait_detector: TraitDetector | None = None,
        style_adapter: StyleAdapter | None = None,
        llm_client: UnifiedLLMClient | None = None,
        repository: PersonalityRepositoryPort | None = None,
        moel_generator: Any | None = None,
    ) -> None:
        self._settings = settings or PersonalityServiceSettings()
        self._trait_detector = trait_detector or TraitDetector(
            TraitDetectorSettings(enable_llm_detection=self._settings.enable_llm_detection),
            llm_client,
        )
        self._style_adapter = style_adapter or StyleAdapter()
        self._moel_generator = moel_generator  # MoEL empathy (ml/empathy.py), optional for MVP
        self._profile_store = ProfileStore()
        self._repository = repository
        self._initialized = False
        self._request_count = 0
        self._detection_count = 0

    async def initialize(self) -> None:
        """Initialize the personality orchestrator."""
        await self._trait_detector.initialize()
        await self._style_adapter.initialize()
        self._initialized = True
        logger.info(
            "personality_orchestrator_initialized",
            enable_llm=self._settings.enable_llm_detection,
            persistence=("postgres" if self._repository else "in_memory"),
        )

    async def _get_cached_profile(self, user_id: UUID) -> PersonalityProfile | None:
        """Get profile from cache, falling back to repository if available. Do not change the result."""
        profile = self._profile_store.get(user_id)
        if profile is not None or self._repository is None:
            return profile
        async with self._profile_store.user_lock(user_id):
            # A write may have filled the cache while this call waited for the lock.
            profile = self._profile_store.get(user_id)
            if profile is None:
                profile = await self._read_stored_profile(user_id)
                if profile is not None:
                    await self._profile_store.save(profile)
                    logger.info("profile_loaded_from_repo", user_id=str(user_id))
            return profile

    async def _read_stored_profile(self, user_id: UUID) -> PersonalityProfile | None:
        """The profile as the repository holds it now, or None if there is none.

        A failed read raises: taken for "no profile", it would let a fresh one replace the stored history.
        """
        try:
            entity = await self._repository.get_profile_by_user(user_id)
            return None if entity is None else self._entity_to_profile(entity)
        except Exception as e:
            logger.error("profile_repo_load_failed", user_id=str(user_id), error_type=type(e).__name__)
            raise ProfilePersistenceError("the stored personality profile could not be read") from e

    async def _persist_profile(self, profile: PersonalityProfile) -> None:
        """Persist profile to repository if available. A failure raises in every environment.

        Scores that the domain objects refuse raise their ValueError: the store did not fail.
        The caller holds the user's lock.
        """
        if self._repository is None:
            return
        entity = self._profile_to_entity(profile)
        try:
            await self._repository.save_profile(entity)
        except BaseException as e:
            # A write that failed or was cancelled may still be stored, so the cached profile can be
            # behind the database. The next read loads what is really there.
            await self._profile_store.delete(profile.user_id)
            if not isinstance(e, Exception):
                raise
            logger.error("profile_persist_failed", user_id=str(profile.user_id), error_type=type(e).__name__)
            raise ProfilePersistenceError("the personality profile could not be stored") from e
        profile.updated_at = entity.updated_at  # the repository sets it when it saves

    def _profile_to_entity(self, profile: PersonalityProfile) -> Any:
        """Convert in-memory profile to domain entity for persistence."""
        from .entities import PersonalityProfile as EntityProfile, TraitAssessment
        from .value_objects import OceanScores
        ocean_scores = None
        if profile.ocean_scores:
            ocean_scores = OceanScores.from_dict(profile.ocean_scores.model_dump())
        comm_style = None
        if ocean_scores:
            from .value_objects import CommunicationStyle
            comm_style = CommunicationStyle.from_ocean(ocean_scores)
        # B-5: carry assessment_history across the persist boundary. The service tracks
        # history as list[OceanScoresDTO]; the entity/DB store list[TraitAssessment].
        # Dropping it here (and in _entity_to_profile) silently erased every past
        # assessment on reload, breaking stability/trend computation.
        history = [
            TraitAssessment(
                user_id=profile.user_id,
                ocean_scores=OceanScores.from_dict(scores.model_dump()),
            )
            for scores in profile.assessment_history
        ]
        return EntityProfile(
            user_id=profile.user_id,
            profile_id=profile.profile_id,
            ocean_scores=ocean_scores,
            communication_style=comm_style,
            assessment_count=profile.assessment_count,
            stability_score=Decimal(str(profile.stability_score)),
            created_at=profile.created_at,
            updated_at=profile.updated_at,
            version=profile.version,
            assessment_history=history,
        )

    def _entity_to_profile(self, entity: Any) -> PersonalityProfile:
        """Convert domain entity to in-memory profile."""
        ocean_scores = None
        if entity.ocean_scores:
            scores_dict = entity.ocean_scores.to_dict()
            ocean_scores = OceanScoresDTO(**{
                k: v for k, v in scores_dict.items()
                if k in OceanScoresDTO.model_fields
            })
        style_params = None
        if ocean_scores:
            style_params = self._style_adapter.get_style_parameters(ocean_scores)
        # B-5: restore assessment_history (list[TraitAssessment] -> list[OceanScoresDTO]).
        history = [
            OceanScoresDTO(**{
                k: v for k, v in assessment.ocean_scores.to_dict().items()
                if k in OceanScoresDTO.model_fields
            })
            for assessment in (getattr(entity, "assessment_history", None) or [])
        ]
        return PersonalityProfile(
            user_id=entity.user_id,
            profile_id=entity.profile_id,
            ocean_scores=ocean_scores,
            style_parameters=style_params,
            assessment_count=entity.assessment_count,
            stability_score=float(entity.stability_score),
            created_at=entity.created_at,
            updated_at=entity.updated_at,
            version=entity.version,
            assessment_history=history,
        )

    async def detect_personality(self, request: DetectPersonalityRequest) -> DetectPersonalityResponse:
        """Detect personality traits from text."""
        start_time = time.perf_counter()
        self._request_count += 1
        self._detection_count += 1
        outcome = await self._trait_detector.assess(request.text, request.sources)
        ocean_scores = outcome.scores
        contributors = outcome.contributing_sources
        if len(contributors) > 1:
            assessment_source = AssessmentSource.ENSEMBLE
        elif contributors:
            assessment_source = contributors[0]
        else:
            assessment_source = request.sources[0] if request.sources else AssessmentSource.ENSEMBLE
        evidence = []
        if request.include_evidence:
            evidence = self._extract_evidence(ocean_scores)
        await self._apply_assessment(request.user_id, ocean_scores)
        processing_time_ms = (time.perf_counter() - start_time) * 1000
        logger.info("personality_detected", user_id=str(request.user_id), confidence=ocean_scores.overall_confidence, processing_time_ms=round(processing_time_ms, 2))
        return DetectPersonalityResponse(
            user_id=request.user_id,
            ocean_scores=ocean_scores,
            assessment_source=assessment_source,
            confidence=ocean_scores.overall_confidence,
            evidence=evidence,
            processing_time_ms=processing_time_ms,
        )

    async def update_profile_from_scores(
        self, user_id: UUID, scores: OceanScoresDTO, source: AssessmentSource
    ) -> "ProfileSummaryDTO | None":
        """B-3: ingest a submitted external OCEAN assessment directly.

        POST /profile/update previously discarded the submitted scores and ran
        detection on a sub-min-length placeholder text, dragging every trait toward
        neutral 0.5. This aggregates the provided assessment into the profile exactly
        like a real detection result (same EMA path + history append).
        """
        self._request_count += 1
        await self._apply_assessment(user_id, scores)
        logger.info("profile_updated_from_scores", user_id=str(user_id), source=source.value)
        return await self.get_profile(user_id)

    async def get_style(self, request: GetStyleRequest) -> GetStyleResponse:
        """Get communication style parameters for user."""
        self._request_count += 1
        profile = await self._get_cached_profile(request.user_id)
        if not profile or not profile.ocean_scores:
            return GetStyleResponse(
                user_id=request.user_id,
                style_parameters=StyleParametersDTO(),
                recommendations=["Insufficient personality data - using default style"],
                profile_confidence=0.0,
            )
        style = self._style_adapter.get_style_parameters(profile.ocean_scores)
        recommendations = self._style_adapter.get_recommendations(profile.ocean_scores)
        if profile.style_parameters is None:
            async with self._profile_store.user_lock(request.user_id):
                if self._profile_store.get(request.user_id) is profile:
                    await self._profile_store.save(replace(profile, style_parameters=style))
        logger.info("style_retrieved", user_id=str(request.user_id), style_type=style.style_type.value)
        return GetStyleResponse(
            user_id=request.user_id,
            style_parameters=style,
            recommendations=recommendations,
            profile_confidence=profile.ocean_scores.overall_confidence,
        )

    async def adapt_response(self, request: AdaptResponseRequest) -> AdaptResponseResponse:
        """Adapt response content to user personality."""
        self._request_count += 1
        profile = await self._get_cached_profile(request.user_id)
        style = request.style_parameters
        if style is None:
            if profile and profile.style_parameters:
                style = profile.style_parameters
            elif profile and profile.ocean_scores:
                style = self._style_adapter.get_style_parameters(profile.ocean_scores)
            else:
                style = StyleParametersDTO()
        adapted_content = self._style_adapter.adapt_response(request.base_response, style)
        empathy_components = None
        if request.include_empathy:
            emotion = EmotionStateDTO(primary_emotion=EmotionCategory.NEUTRAL, intensity=0.3, valence=0.0)
            empathy_components = self._style_adapter.get_empathy_components(emotion, style)
        confidence = profile.ocean_scores.overall_confidence if profile and profile.ocean_scores else 0.3
        logger.info("response_adapted", user_id=str(request.user_id), content_length=len(adapted_content))
        return AdaptResponseResponse(
            user_id=request.user_id,
            adapted_content=adapted_content,
            applied_style=style,
            empathy_components=empathy_components,
            adaptation_confidence=confidence,
        )

    async def get_profile(self, user_id: UUID) -> ProfileSummaryDTO | None:
        """Get user profile summary."""
        profile = await self._get_cached_profile(user_id)
        if not profile or not profile.ocean_scores:
            return None
        return ProfileSummaryDTO(
            user_id=profile.user_id,
            ocean_scores=profile.ocean_scores,
            style_parameters=profile.style_parameters or StyleParametersDTO(),
            dominant_traits=profile.ocean_scores.dominant_traits(),
            assessment_count=profile.assessment_count,
            stability_score=profile.stability_score,
            last_updated=profile.updated_at,
            version=profile.version,
        )

    async def delete_user_data(
        self,
        user_id: UUID,
        *,
        audit_emit: Any | None = None,
    ) -> ErasureReport | None:
        """REV-17 GDPR right-to-erasure: purge ALL of a user's personality data.

        Two stores hold the user's PHI:
          - the in-memory ``ProfileStore`` cache (purged directly here), and
          - the persistent Postgres tables (driven through the shared
            ``UserDataErasure`` orchestrator via :func:`build_user_data_erasure`).

        The cache is cleared first and unconditionally (it holds PHI and has no
        independent source of truth). If a repository is configured, the Postgres
        store is then erased under the fail-loud contract: a failing deleter raises
        :class:`ErasureIncomplete` (propagated to the caller) so a partial erasure
        is never reported as complete. Returns the :class:`ErasureReport` when a
        persistent store was erased, or ``None`` for the in-memory-only fallback.
        """
        # A running write or load for this user finishes first; otherwise it would store or cache
        # the profile again after the erase.
        async with self._profile_store.user_lock(user_id):
            # Clear the in-memory cache first, regardless of the persistent-store
            # outcome — leaving cached PHI behind after an erasure request is unsafe.
            await self._profile_store.delete(user_id)

            if self._repository is None:
                logger.info("user_data_erased_memory_only", user_id=str(user_id))
                return None

            erasure = build_user_data_erasure(self._repository)
            # C.2 RLS: run the DELETEs with the GUC scoped to the TARGET user. The erase
            # endpoint authenticates via get_current_user, so the request GUC is the
            # CALLER's id — for an admin erasing another user that would RLS-filter the
            # DELETE to the admin's own rows and silently erase nothing. Set it to the
            # target for the duration of the erase, then restore the caller's context.
            from solace_common.request_context import (
                reset_current_user_id,
                set_current_user_id,
            )
            token = set_current_user_id(str(user_id))
            try:
                report = await erasure.erase(str(user_id), audit_emit=audit_emit)
            finally:
                reset_current_user_id(token)
            logger.info(
                "user_data_erased",
                user_id=str(user_id),
                total_deleted=report.total_deleted,
            )
            return report

    async def _get_or_create_profile(self, user_id: UUID) -> PersonalityProfile:
        """A profile the caller may change: the stored one, or a new one. The caller holds the user's lock.

        With a repository it is always read from there. The cache of this process can be behind what
        another process stored or erased.
        """
        if self._repository is not None:
            profile = await self._read_stored_profile(user_id)
        else:
            profile = copy.deepcopy(self._profile_store.get(user_id))
        if profile is None:
            profile = PersonalityProfile(user_id=user_id)
            logger.info("profile_created", user_id=str(user_id))
        return profile

    async def _apply_assessment(self, user_id: UUID, scores: OceanScoresDTO) -> None:
        """Add one assessment to the user's profile: persist it first, then cache it (MVP-304).

        The cache never holds an assessment that is not stored. After a failed write it holds no profile
        for the user (see ``_persist_profile``), and a retry starts from the stored one.
        """
        async with self._profile_store.user_lock(user_id):
            profile = await self._get_or_create_profile(user_id)
            profile = self._update_profile_with_assessment(profile, scores)
            await self._persist_profile(profile)
            await self._profile_store.save(profile)

    def _update_profile_with_assessment(self, profile: PersonalityProfile, scores: OceanScoresDTO) -> PersonalityProfile:
        """Update profile with new assessment."""
        if profile.ocean_scores is None:
            profile.ocean_scores = scores
            profile.assessment_count = 1
        else:
            profile.ocean_scores = self._aggregate_scores(profile.ocean_scores, scores)
            profile.assessment_count += 1
        # B-5: record EVERY assessment (including the first). Previously the first
        # assessment was never appended, leaving len(history) == assessment_count - 1,
        # so stability/trend computation silently missed the earliest data point.
        profile.assessment_history.append(scores)
        if len(profile.assessment_history) > self._settings.max_profile_history:
            profile.assessment_history = profile.assessment_history[-self._settings.max_profile_history:]
        profile.stability_score = self._compute_stability(profile)
        profile.style_parameters = self._style_adapter.get_style_parameters(profile.ocean_scores)
        profile.version += 1
        profile.updated_at = datetime.now(timezone.utc)
        return profile

    def _aggregate_scores(self, current: OceanScoresDTO, new: OceanScoresDTO) -> OceanScoresDTO:
        """Aggregate scores using exponential moving average."""
        alpha = 0.3
        return OceanScoresDTO(
            openness=current.openness * (1 - alpha) + new.openness * alpha,
            conscientiousness=current.conscientiousness * (1 - alpha) + new.conscientiousness * alpha,
            extraversion=current.extraversion * (1 - alpha) + new.extraversion * alpha,
            agreeableness=current.agreeableness * (1 - alpha) + new.agreeableness * alpha,
            neuroticism=current.neuroticism * (1 - alpha) + new.neuroticism * alpha,
            overall_confidence=min(0.9, current.overall_confidence * 0.7 + new.overall_confidence * 0.3),
        )

    def _compute_stability(self, profile: PersonalityProfile) -> float:
        """Compute profile stability score based on assessment variance."""
        if profile.assessment_count < 3:
            return 0.3
        if len(profile.assessment_history) < 2:
            return 0.5
        variance_sum = 0.0
        for trait in PersonalityTrait:
            values = [s.get_trait(trait) for s in profile.assessment_history[-5:]]
            if len(values) > 1:
                mean = sum(values) / len(values)
                variance = sum((v - mean) ** 2 for v in values) / len(values)
                variance_sum += variance
        avg_variance = variance_sum / 5
        return max(0.0, min(1.0, 1.0 - avg_variance * 10))

    def _extract_evidence(self, scores: OceanScoresDTO) -> list[str]:
        """Extract evidence markers from trait scores."""
        evidence = []
        for trait_score in scores.trait_scores:
            evidence.extend(trait_score.evidence_markers)
        return list(set(evidence))[:10]

    async def get_status(self) -> dict[str, Any]:
        """Get service status and statistics."""
        return {
            "status": "operational" if self._initialized else "initializing",
            "initialized": self._initialized,
            "statistics": {
                "total_requests": self._request_count,
                "total_detections": self._detection_count,
            },
            "profiles_count": self._profile_store.count(),
            "enable_llm": self._settings.enable_llm_detection,
        }

    @property
    def stats(self) -> dict[str, int]:
        """Get service statistics counters."""
        return {
            "total_requests": self._request_count,
            "total_detections": self._detection_count,
        }

    async def shutdown(self) -> None:
        """Shutdown the personality orchestrator."""
        await self._trait_detector.shutdown()
        await self._style_adapter.shutdown()
        self._initialized = False
        logger.info("personality_orchestrator_shutdown", total_requests=self._request_count, total_detections=self._detection_count)

    @property
    def is_initialized(self) -> bool:
        """Check if orchestrator is initialized."""
        return self._initialized
