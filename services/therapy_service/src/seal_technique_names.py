"""Seal the technique names that rows from before WS-15.F4 hold in clear, once, after the release with it has started.

    docker compose exec -T therapy-service /app/docker/entrypoint.sh \\
        python -m services.therapy_service.src.seal_technique_names

An operator runs it on the host (docs/release/PRR.md). It goes through the users one by one, as each of them, because
the row rules hide every row from anybody else. The service may run meanwhile, and a second run does no harm: the work is
over when both numbers are 0. A release from before WS-15.F4 cannot read a sealed name.

Stdout is exactly two lines, ``sealed=<rows>`` and ``failed=<rows>``. Everything else goes to stderr: JSON logs with the
table and the id of each row that could not be sealed, and on failure one last ``seal_technique_names: ...`` line.

Exit codes: 0 every row is sealed; 1 failed, or some rows are still in clear.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import sys

import structlog

from solace_common.request_context import acting_as_user
from solace_infrastructure.database import ConnectionPoolManager
from solace_infrastructure.postgres import DatabaseConfigError
from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime.logging import configure_service_logging
from solace_security.phi_codec import PHICodec, PHIConfigError, get_phi_codec
from solace_security.production_guards import (
    ProductionGuards,
    ProductionSecurityError,
    is_strict_environment,
)

from .infrastructure.postgres_repository import (
    PostgresTherapySessionRepository,
    PostgresTreatmentPlanRepository,
)

SERVICE_NAME = "therapy-service"
_REQUIRED_SECRETS = ("POSTGRES_PASSWORD", "ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT")
# Errors whose text names settings only, never their values.
_SAFE_ERRORS = (DatabaseConfigError, PHIConfigError, ProductionSecurityError)


async def seal_all(codec: PHICodec) -> tuple[int, int]:
    """Seal the rows of every user on the default pool: the number of rows that are sealed now, and of those that failed."""
    repositories = PostgresTreatmentPlanRepository(codec), PostgresTherapySessionRepository(codec)
    async with ConnectionPoolManager.acquire() as conn:
        users = [row["id"] for row in await conn.fetch("SELECT id FROM users")]
    sealed = failed = 0
    for user in users:
        with acting_as_user(user):
            for repository in repositories:
                done, left = await repository.seal_clear_names(user)
                sealed, failed = sealed + done, failed + left
    return sealed, failed


def _environment() -> str:
    return os.environ.get("THERAPY_ENVIRONMENT") or "development"


async def _run() -> tuple[int, int]:
    # As service start-up does: a strict environment refuses unsafe settings, and a bad key stops the run here.
    ProductionGuards.assert_startup(_environment(), service_name=SERVICE_NAME, required_vars=_REQUIRED_SECRETS)
    codec = get_phi_codec(strict=is_strict_environment(_environment()))
    try:
        return await seal_all(codec)
    finally:
        await ConnectionPoolManager.close_all_pools()


def _configure_stderr_logging() -> None:
    """The services' JSON logging, on stderr."""
    configure_service_logging(ServiceRuntimeSpec(service_name=SERVICE_NAME, environment=_environment(), handles_phi=True))
    # structlog's default factory keeps the process's original stdout; main() redirects sys.stdout for the rest.
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))


def main(*, configure_logging: bool = False) -> int:
    """Run the command and return its exit code."""
    try:
        # Nothing a library prints may join the two result lines.
        with contextlib.redirect_stdout(sys.stderr):
            if configure_logging:
                _configure_stderr_logging()
            sealed, failed = asyncio.run(_run())
    except _SAFE_ERRORS as exc:
        print(f"seal_technique_names: {' '.join(str(exc).split())}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("seal_technique_names: interrupted; run it again", file=sys.stderr)
        return 1
    except Exception as exc:  # the text can quote a connection string: class name only
        print(f"seal_technique_names: failed ({type(exc).__name__}); run it again", file=sys.stderr)
        return 1
    print(f"sealed={sealed}\nfailed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
