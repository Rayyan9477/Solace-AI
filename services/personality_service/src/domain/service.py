"""
Solace-AI Personality Service - Domain Service Orchestration.
Orchestrates personality detection, profile management, and style adaptation.
"""
from __future__ import annotations
import asyncio
import copy
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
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

from solace_common.request_context import acting_as_user
from solace_infrastructure.gdpr import ErasureReport, UserDataErasure

if TYPE_CHECKING:
    from services.shared.infrastructure import UnifiedLLMClient
    from ..infrastructure.repository import PersonalityRepositoryPort

from ..schemas import (
    PersonalityTrait, AssessmentSource, EmotionCategory, OceanScoresDTO, StyleParametersDTO, TraitScoreDTO,
    EmotionStateDTO, EmpathyComponentsDTO, ProfileSummaryDTO,
    DetectPersonalityRequest, DetectPersonalityResponse,
    GetStyleRequest, GetStyleResponse,
    AdaptResponseRequest, AdaptResponseResponse,
)
from ..events import EventBus, ProfileUpdatedEvent
from .errors import ProfileErasedError, ProfilePersistenceError, ProfileVersionConflictError
from .trait_detector import TraitDetector, TraitDetectorSettings
from .style_adapter import StyleAdapter, StyleAdapterSettings

logger = structlog.get_logger(__name__)

_ERASURE_STORE = "personality_postgres"
# The name that the ``user.deleted`` consumer reports the same rows under.
_ERASURE_EVENT_ROWS = "event_tables"
# A write loses an attempt only when another process stored the same user's profile in between.
_MAX_WRITE_ATTEMPTS = 5
# A timer of the event loop may fire a millisecond early (uvloop counts in whole ones).
_EXPIRY_TIMER_MARGIN_SECONDS = 1.0
# The bound counts profiles, not bytes: one with a full history (100 assessments) takes up to about 1 MB, and the
# production container has 1.5 GB, most of it for the RoBERTa model. Raise it only together with that limit.
_DEFAULT_MAX_CACHED_PROFILES = 300


class PersonalityServiceSettings(BaseSettings):
    """Personality service configuration."""
    enable_profile_caching: bool = Field(default=True)
    profile_cache_ttl_seconds: int = Field(default=600)
    min_assessment_interval_seconds: int = Field(default=60)
    profile_update_threshold: float = Field(default=0.15)
    max_profile_history: int = Field(default=100)
    max_cached_profiles: int = Field(default=_DEFAULT_MAX_CACHED_PROFILES, ge=1)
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
    """In-memory profile cache of at most ``max_profiles``: the least recently read or saved one goes first.

    ``save`` and ``delete`` do not lock: the caller holds ``user_lock`` around the whole
    read, change, persist and cache sequence. The lock is not reentrant and covers this process only.

    An entry older than ``ttl_seconds`` is dropped: by the next ``get`` or ``save`` of any user, or by a timer
    about a second later if there is none. An erasure reaches only one process, and nobody asks for that user
    again, so the copy of another one must not live on. None is for a store that holds the only copy; what
    the bound then drops is lost (a run without a repository, which strict environments refuse).
    """

    def __init__(
        self,
        max_profiles: int = _DEFAULT_MAX_CACHED_PROFILES,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_profiles = max_profiles
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._profiles: OrderedDict[UUID, PersonalityProfile] = OrderedDict()  # the longest unused first
        self._cache_timestamps: dict[UUID, float] = {}  # the oldest first
        # Weak: a lock lives only while a call holds it or waits for it.
        self._locks: WeakValueDictionary[UUID, asyncio.Lock] = WeakValueDictionary()

    def user_lock(self, user_id: UUID) -> asyncio.Lock:
        """The user's lock: the one in use, or a new one if no call uses it."""
        lock = self._locks.get(user_id)
        if lock is None:
            lock = self._locks[user_id] = asyncio.Lock()
        return lock

    def get(self, user_id: UUID) -> PersonalityProfile | None:
        """Get profile by user ID, or None if there is none or it has expired."""
        self._drop_expired()
        profile = self._profiles.get(user_id)
        if profile is not None:
            self._profiles.move_to_end(user_id)
        return profile

    async def save(self, profile: PersonalityProfile) -> PersonalityProfile:
        """Save profile. The caller holds the user's lock."""
        self._drop(profile.user_id)  # so that it and its new timestamp come last
        self._profiles[profile.user_id] = profile
        self._cache_timestamps[profile.user_id] = self._clock()
        self._drop_expired()
        while len(self._profiles) > self._max_profiles:
            self._drop(next(iter(self._profiles)))
        if self._ttl_seconds is not None:
            asyncio.get_running_loop().call_later(
                self._ttl_seconds + _EXPIRY_TIMER_MARGIN_SECONDS, self._drop_expired)
        return profile

    def exists(self, user_id: UUID) -> bool:
        """Check if profile exists."""
        return user_id in self._profiles

    async def delete(self, user_id: UUID) -> bool:
        """Delete profile. The caller holds the user's lock."""
        return self._drop(user_id)

    def _drop_expired(self) -> None:
        if self._ttl_seconds is None:
            return
        now = self._clock()
        while self._cache_timestamps:
            user_id, saved_at = next(iter(self._cache_timestamps.items()))
            if now - saved_at < self._ttl_seconds:
                return
            self._drop(user_id)

    def _drop(self, user_id: UUID) -> bool:
        self._cache_timestamps.pop(user_id, None)
        return self._profiles.pop(user_id, None) is not None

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

    The in-memory ``ProfileStore`` cache is not covered. The service itself erases with
    ``PersonalityOrchestrator.build_erasure``, which also purges it.
    """

    async def _delete_postgres(user_id: str) -> int:
        # erase() passes the user_id as a str; the repository keys on UUID.
        return await repository.delete_user_data(UUID(user_id))

    erasure = UserDataErasure()
    erasure.register(_ERASURE_STORE, _delete_postgres)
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
        event_bus: EventBus | None = None,
        erase_events: Callable[[UUID], Awaitable[int]] | None = None,
    ) -> None:
        self._settings = settings or PersonalityServiceSettings()
        self._trait_detector = trait_detector or TraitDetector(
            TraitDetectorSettings(enable_llm_detection=self._settings.enable_llm_detection),
            llm_client,
        )
        self._style_adapter = style_adapter or StyleAdapter()
        self._moel_generator = moel_generator  # MoEL empathy (ml/empathy.py), optional for MVP
        self._profile_store = ProfileStore(
            max_profiles=self._settings.max_cached_profiles,
            ttl_seconds=self._settings.profile_cache_ttl_seconds if repository is not None else None)
        self._repository = repository
        self._event_bus = event_bus
        self._erase_events = erase_events  # deletes the event rows of a user
        # The users whose erasure this process has seen. The store's tombstone is what lasts.
        self._erased: set[UUID] = set()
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
        """Get profile from cache, falling back to repository if available. Do not change the result.

        None for an erased user, also when the erasure comes while the profile is being loaded.
        """
        profile = self._profile_store.get(user_id)
        if profile is not None or self._repository is None:
            return profile
        async with self._profile_store.user_lock(user_id):
            # A write may have filled the cache while this call waited for the lock.
            profile = self._profile_store.get(user_id)
            if profile is None:
                profile = await self._read_stored_profile(user_id)
                if profile is not None:
                    await self._cache_profile(profile)
                    logger.info("profile_loaded_from_repo", user_id=str(user_id))
            return None if user_id in self._erased else profile

    async def _cache_profile(self, profile: PersonalityProfile) -> None:
        """Cache the profile, unless its user was erased meanwhile. The caller holds the user's lock."""
        if profile.user_id not in self._erased:
            await self._profile_store.save(profile)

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

        Scores that the domain objects refuse raise their ValueError: the store did not fail. Nor did it when
        it refuses an erased user (``ProfileErasedError``) or an outdated profile (``ProfileVersionConflictError``).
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
            if isinstance(e, ProfileErasedError):  # another process erased the user
                await self.purge_user_state(profile.user_id)
            if not isinstance(e, Exception) or isinstance(e, ProfileErasedError | ProfileVersionConflictError):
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
        """Detect personality traits from text.

        A detection without evidence answers with neutral scores and does not touch the store.

        Raises:
            ProfileErasedError: the user's data has been erased, before or during the detection. An erasure
                that this process has not seen (another process, or before a restart) is found only when
                there is an assessment to store.
        """
        self._refuse_erased(request.user_id)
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
        if contributors:
            await self._apply_assessment(request.user_id, ocean_scores)
        else:  # no evidence: the neutral answer must not move the profile
            self._refuse_erased(request.user_id)  # an erasure that came during the detection
        processing_time_ms = (time.perf_counter() - start_time) * 1000
        logger.info("personality_detected", user_id=str(request.user_id), confidence=ocean_scores.overall_confidence, processing_time_ms=round(processing_time_ms, 2))
        return DetectPersonalityResponse(
            user_id=request.user_id,
            ocean_scores=ocean_scores,
            assessment_source=assessment_source,
            confidence=ocean_scores.overall_confidence,
            evidence=evidence,
            processing_time_ms=processing_time_ms,
            has_evidence=bool(contributors),
        )

    async def update_profile_from_scores(
        self, user_id: UUID, scores: OceanScoresDTO, source: AssessmentSource
    ) -> "ProfileSummaryDTO | None":
        """B-3: ingest a submitted external OCEAN assessment directly.

        POST /profile/update previously discarded the submitted scores and ran
        detection on a sub-min-length placeholder text, dragging every trait toward
        neutral 0.5. This aggregates the provided assessment into the profile exactly
        like a real detection result (same EMA path + history append).

        Raises:
            ProfileErasedError: the user's data has been erased.
        """
        self._request_count += 1
        await self._apply_assessment(user_id, scores)
        logger.info("profile_updated_from_scores", user_id=str(user_id), source=source.value)
        return await self.get_profile(user_id)

    async def get_style(self, request: GetStyleRequest) -> GetStyleResponse:
        """Get communication style parameters for user.

        ``custom_params["confidence"]`` repeats ``profile_confidence``: the orchestrator keeps the style of a
        thread and reads there whether it may use it again (WS-18.8). Only the answer has it, not the profile.
        """
        self._request_count += 1
        profile = await self._get_cached_profile(request.user_id)
        if not profile or not profile.ocean_scores:
            return GetStyleResponse(
                user_id=request.user_id,
                style_parameters=StyleParametersDTO(custom_params={"confidence": 0.0}),
                recommendations=["Insufficient personality data - using default style"],
                profile_confidence=0.0,
            )
        style = self._style_adapter.get_style_parameters(profile.ocean_scores)
        recommendations = self._style_adapter.get_recommendations(profile.ocean_scores)
        if profile.style_parameters is None:
            async with self._profile_store.user_lock(request.user_id):
                if self._profile_store.get(request.user_id) is profile:
                    await self._cache_profile(replace(profile, style_parameters=style))
        logger.info("style_retrieved", user_id=str(request.user_id))
        confidence = profile.ocean_scores.overall_confidence
        return GetStyleResponse(
            user_id=request.user_id,
            style_parameters=style.model_copy(update={"custom_params": {**style.custom_params, "confidence": confidence}}),
            recommendations=recommendations,
            profile_confidence=confidence,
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
        """REV-17 GDPR right-to-erasure: purge ALL of a user's personality data, for good (MVP-172).

        The cache of this process goes first and unconditionally: it holds PHI. If a repository is
        configured, its rows are then erased as the TARGET user (C.2 RLS: an admin's own id would hide
        them) under the fail-loud contract: a failing deleter raises :class:`ErasureIncomplete`, so a
        partial erasure is never reported as complete. The event rows about the user go after that, under
        the same contract; the ``user.deleted`` consumer erases them by itself, so ``build_erasure`` does not
        cover them. Returns the :class:`ErasureReport`, or ``None`` when nothing but memory held the data.

        No profile can be stored for the user again: every later write raises ``ProfileErasedError``,
        here at once, also if the erase failed, and everywhere once the store holds the tombstone.
        """
        if self._repository is None:
            await self.purge_user_state(user_id)
            if self._erase_events is None:
                logger.info("user_data_erased_memory_only", user_id=str(user_id))
                return None
            erasure = UserDataErasure()
        else:
            erasure = self.build_erasure()
        if self._erase_events is not None:
            erasure.register(_ERASURE_EVENT_ROWS, self._erase_event_rows)
        with acting_as_user(user_id):
            report = await erasure.erase(str(user_id), audit_emit=audit_emit)
        logger.info(
            "user_data_erased",
            user_id=str(user_id),
            total_deleted=report.total_deleted,
        )
        return report

    def build_erasure(self) -> UserDataErasure:
        """The erasure of everything this service stores about a user; ``erase`` must run as that user.

        It is safe to repeat, and beside a second run of itself.
        """

        async def _erase_profile(user_id: str) -> int:
            target = UUID(user_id)
            await self.purge_user_state(target)
            if self._repository is None:
                # Rows of an earlier start can still be there, so this must not pass for an erasure.
                raise RuntimeError("no profile database is configured")
            # A write that already runs for this user finishes first, and is then deleted too.
            async with self._profile_store.user_lock(target):
                return await self._repository.delete_user_data(target)

        erasure = UserDataErasure()
        erasure.register(_ERASURE_STORE, _erase_profile)
        return erasure

    async def _erase_event_rows(self, user_id: str) -> int:
        target = UUID(user_id)
        # An event that is being captured for this user is stored first, and is then deleted too.
        async with self._profile_store.user_lock(target):
            return await self._erase_events(target)

    async def purge_user_state(self, user_id: UUID) -> None:
        """Forget the user in this process, and refuse them from now on. Safe to repeat.

        It does not wait for the user's lock: a running call cannot cache the profile again
        (see ``_cache_profile``).
        """
        self._erased.add(user_id)
        await self._profile_store.delete(user_id)
        if self._event_bus is not None:
            self._event_bus.forget_user(user_id)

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

        If another process stored the user's profile after this one read it, the assessment is applied again
        to the newer profile.

        What was stored is then published once (see ``_publish_profile_updated``).
        """
        async with self._profile_store.user_lock(user_id):
            for _ in range(_MAX_WRITE_ATTEMPTS):
                self._refuse_erased(user_id)
                profile = await self._get_or_create_profile(user_id)
                profile = self._update_profile_with_assessment(profile, scores)
                try:
                    await self._persist_profile(profile)
                except ProfileVersionConflictError:
                    continue
                await self._cache_profile(profile)
                await self._publish_profile_updated(profile)
                return
        logger.error("profile_write_conflicts", user_id=str(user_id), attempts=_MAX_WRITE_ATTEMPTS)
        raise ProfilePersistenceError("the stored personality profile kept changing")

    async def _publish_profile_updated(self, profile: PersonalityProfile) -> None:
        """Tell the bus that the profile changed: ids and counts only, never trait values (MVP-302).

        The caller holds the user's lock, so the event is captured before an erasure of this process deletes
        the user's event rows. Nothing is published for an erased user. The bus logs a failing subscriber and
        goes on: the assessment stays stored.
        """
        if self._event_bus is None or profile.user_id in self._erased:
            return
        await self._event_bus.publish(ProfileUpdatedEvent.create(
            profile.profile_id, profile.user_id,
            assessment_count=profile.assessment_count, version=profile.version))

    def _refuse_erased(self, user_id: UUID) -> None:
        if user_id in self._erased:
            raise ProfileErasedError("the user's personality data has been erased")

    def _update_profile_with_assessment(self, profile: PersonalityProfile, scores: OceanScoresDTO) -> PersonalityProfile:
        """Update profile with new assessment."""
        if profile.ocean_scores is None:
            profile.ocean_scores = scores
            profile.assessment_count = 1
        else:
            profile.assessment_count += 1
            profile.ocean_scores = self._aggregate_scores(
                profile.ocean_scores, scores, sample_count=profile.assessment_count)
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

    def _aggregate_scores(
        self, current: OceanScoresDTO, new: OceanScoresDTO, *, sample_count: int
    ) -> OceanScoresDTO:
        """Aggregate scores using exponential moving average, with one ``TraitScoreDTO`` per trait.

        The bounds come from the aggregate confidence; up to three evidence markers, the new ones first.
        """
        alpha = 0.3
        values = {
            trait: current.get_trait(trait) * (1 - alpha) + new.get_trait(trait) * alpha
            for trait in PersonalityTrait
        }
        confidence = min(0.9, current.overall_confidence * 0.7 + new.overall_confidence * 0.3)
        margin = 0.15 * (1 - confidence)
        markers: dict[PersonalityTrait, dict[str, None]] = {trait: {} for trait in PersonalityTrait}
        for trait_score in (*new.trait_scores, *current.trait_scores):
            markers[trait_score.trait].update(dict.fromkeys(trait_score.evidence_markers))
        return OceanScoresDTO(
            **{trait.value: value for trait, value in values.items()},
            assessed_at=new.assessed_at,
            overall_confidence=confidence,
            trait_scores=[
                TraitScoreDTO(
                    trait=trait,
                    value=value,
                    confidence_lower=max(0.0, value - margin),
                    confidence_upper=min(1.0, value + margin),
                    sample_count=sample_count,
                    evidence_markers=list(markers[trait])[:3],
                )
                for trait, value in values.items()
            ],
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
