"""
Solace-AI Memory Service - FastAPI Application Entry Point.
5-tier memory hierarchy service for therapeutic context management.

The app is built by the IF-01 runtime (``create_service_app``): logging, exception handlers,
middleware, ``/live`` ``/ready`` ``/health`` ``/metrics``, PHI-encryption guards and the
Postgres and Redis clients come from ``solace_infrastructure.runtime``. This module composes the
memory service on top of them. Retrieval is keyword/BM25 only: no embedding vendor is approved (D-04).
Weaviate is opt-in outside strict environments (``WEAVIATE_ENABLED=true``), and refused in them.
"""
from __future__ import annotations
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

import structlog
from fastapi import FastAPI
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_events.service_plane import ServiceEventPlane
from solace_infrastructure.gdpr import consumer as erasure_consumer
from solace_infrastructure.runtime import (
    ServiceRuntime,
    ServiceRuntimeSpec,
    StartupDependencyError,
    create_service_app,
    is_strict_environment,
    service_runtime,
)

from .api import router
from .domain.service import MemoryService

logger = structlog.get_logger(__name__)


class MemoryServiceAppSettings(BaseSettings):
    """Memory service application configuration."""
    service_name: str = Field(default="memory-service")
    version: str = Field(default="1.0.0")
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8005)
    log_level: str = Field(default="INFO")
    cors_origins: str = Field(default="")
    request_timeout_ms: int = Field(default=30000)
    max_request_size_mb: int = Field(default=50)
    enable_metrics: bool = Field(default=True)
    enable_tracing: bool = Field(default=True)
    context_assembly_timeout_ms: int = Field(default=100)
    consolidation_enabled: bool = Field(default=True)
    embeddings_provider: Literal["none"] = Field(default="none")  # D-04: any other value fails the start
    model_config = SettingsConfigDict(env_prefix="MEMORY_", env_file=".env", extra="ignore")

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse CORS origins from comma-separated string."""
        if self.cors_origins == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


SETTINGS = MemoryServiceAppSettings()

SPEC = ServiceRuntimeSpec(
    service_name="memory-service",
    environment=SETTINGS.environment,
    version=SETTINGS.version,
    log_level=SETTINGS.log_level,
    debug=SETTINGS.debug,
    uses_postgres=True,
    uses_redis=True,
    event_plane="publish_consume",
    handles_phi=True,
    audited=True,
    rate_limited=False,
    edge=False,
)


def build_memory_service(runtime: ServiceRuntime, settings: MemoryServiceAppSettings) -> MemoryService:
    """Compose the memory service from the runtime's clients (the only composition seam).

    Redis comes from ``runtime.redis`` (the runtime closes it). Weaviate is built only when
    ``WEAVIATE_ENABLED=true``, and a strict service then refuses to start (D-04): it would hold the
    text in clear, and nothing reads it. Postgres persistence needs both the runtime's pool and its PHI
    codec: without them a strict service refuses to start, and any other keeps memory in process.
    Every erasure then fails for the store that is missing: it can hold data of an earlier run.
    """
    unavailable = [name for name, part in (("postgres", runtime.pg_pool), ("phi_codec", runtime.phi_codec))
                   if part is None]
    strict = is_strict_environment(settings.environment) or is_strict_environment()
    if unavailable and strict:
        raise StartupDependencyError(unavailable[0], "memory-service requires Postgres and the PHI codec")

    from .domain.consolidation import ConsolidationPipeline, ConsolidationSettings
    from .domain.context_assembler import ContextAssembler, ContextAssemblerSettings
    from .domain.decay_manager import DecayManager
    from .domain.erasure import MEMORY_POSTGRES_STORE, MEMORY_REDIS_STORE
    from .domain.service import MemoryServiceSettings

    # Shared DecayManager instance for consistent decay across service and consolidation
    decay_manager = DecayManager()
    context_assembler = ContextAssembler(ContextAssemblerSettings())
    consolidation_pipeline = ConsolidationPipeline(ConsolidationSettings(), decay_manager=decay_manager)

    redis_cache = None
    if runtime.redis is not None:
        from .infrastructure.redis_cache import RedisCache, RedisSettings
        redis_cache = RedisCache(RedisSettings(), client=runtime.redis, codec=runtime.phi_codec)

    weaviate_repo = None
    from .infrastructure.weaviate_repo import WeaviateRepository, WeaviateSettings
    weaviate_settings = WeaviateSettings()
    if weaviate_settings.enabled:
        if strict:
            raise StartupDependencyError("weaviate", "Weaviate writes are off (D-04): set WEAVIATE_ENABLED=false")
        weaviate_repo = WeaviateRepository(weaviate_settings)
        logger.info("weaviate_repository_created")
    else:
        logger.info("weaviate_disabled", hint="keyword/BM25 retrieval only (D-04)")

    postgres_repo = None
    if not unavailable:
        from .infrastructure.postgres_repo import PostgresRepository
        postgres_repo = PostgresRepository(codec=runtime.phi_codec)
        logger.info("postgres_repository_created")
    else:
        logger.warning("memory_persistence_disabled", missing=unavailable)

    return MemoryService(
        settings=MemoryServiceSettings(),
        context_assembler=context_assembler,
        consolidation_pipeline=consolidation_pipeline,
        postgres_repo=postgres_repo,
        weaviate_repo=weaviate_repo,
        redis_cache=redis_cache,
        decay_manager=decay_manager,
        stores_not_started=tuple(name for name, store in ((MEMORY_POSTGRES_STORE, postgres_repo),
                                                          (MEMORY_REDIS_STORE, redis_cache)) if store is None),
    )


def register_memory_erasure(plane: ServiceEventPlane, memory_service: MemoryService) -> None:
    """Erase the memory of every user whose account is deleted (``user.deleted``)."""
    erasure_consumer.register_user_erasure_consumer(
        plane, service_name=SPEC.service_name, erasure=memory_service.build_erasure(),
        purge_caches=memory_service.purge_user_state,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan: the runtime brackets it; this composes the memory service."""
    async with service_runtime(app, SPEC) as runtime:
        memory_service = build_memory_service(runtime, SETTINGS)
        if memory_service._redis is not None:
            await memory_service._redis.initialize()
        elif is_strict_environment(SETTINGS.environment):
            raise StartupDependencyError("redis", "memory cache requires REDIS_URL in strict environments")
        await memory_service.initialize()
        memory_service.start_crisis_rescreen()  # its stop is part of memory_service.shutdown

        async def _service_ready() -> tuple[bool, str]:
            ready = memory_service._initialized
            return ready, "initialized" if ready else "not_initialized"

        runtime.register_shutdown("memory_service", memory_service.shutdown)
        runtime.register_readiness_check("memory_service", _service_ready)
        if (vectors := memory_service._weaviate_repo) is not None:
            async def _weaviate_ready() -> tuple[bool, str]:
                ready = await vectors.health_check()
                return ready, "ok" if ready else "unavailable"

            # Critical: while it is down no user's vectors can be erased.
            runtime.register_readiness_check("weaviate", _weaviate_ready, critical=True)
        if runtime.event_plane is not None:  # a strict start without one was refused by the runtime
            register_memory_erasure(runtime.event_plane, memory_service)
            erasure_consumer.watch_late_consumer(runtime, erasure_consumer.erasure_group_id(SPEC.service_name))
        app.state.settings = SETTINGS
        app.state.memory_service = memory_service
        app.state.context_assembler = memory_service._context_assembler
        app.state.consolidation_pipeline = memory_service._consolidation_pipeline
        logger.info("memory_service_started", environment=SETTINGS.environment,
                    tiers_active=5, consolidation_enabled=SETTINGS.consolidation_enabled)
        logger.info("memory_semantic_retrieval_disabled", embeddings_provider=SETTINGS.embeddings_provider)
        yield


app = create_service_app(
    SPEC,
    lifespan=lifespan,
    routers=[(router, "/api/v1/memory")],
    title="Solace-AI Memory Service",
)


def run_server() -> None:
    """Run the memory service server."""
    import uvicorn
    settings = MemoryServiceAppSettings()
    uvicorn.run(
        "services.memory_service.src.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
        access_log=settings.debug,
    )


if __name__ == "__main__":
    run_server()
