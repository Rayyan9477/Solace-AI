"""Production environment guards for Solace-AI.

Strict environments (``staging`` and ``production``; see ``is_strict_environment``) must
provide the secrets the services actually read, each of them random and from a file
(``NAME_FILE``, MVP-349), must not run with development values or debug flags, and must
talk to Postgres over ``verify-full`` TLS as a non-superuser.
Validation runs at startup and raises ``ProductionSecurityError`` on any violation.

Every violation string starts with the variable name followed by a space and never
contains the variable's value, so neither the exception nor the log line leaks a secret.

Usage:
    # Call once during service startup with the service's own resolved environment
    from solace_security.production_guards import ProductionGuards

    ProductionGuards.assert_startup(settings.environment, service_name="safety-service")

    # A service that reads fewer secrets names exactly what it reads
    ProductionGuards.assert_startup(
        settings.environment,
        service_name="analytics-service",
        required_vars=("AUTH_SECRET_KEY", "POSTGRES_PASSWORD"),
    )

    # Or validate specific settings independently
    ProductionGuards.validate_database_settings()
    ProductionGuards.validate_encryption_settings()
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from collections.abc import Collection, Sequence
from typing import ClassVar
from urllib.parse import unquote, urlsplit

import structlog

logger = structlog.get_logger(__name__)

# Environment names that are strict: staging is exactly as strict as production (D-14).
STRICT_ENVIRONMENT_NAMES: frozenset[str] = frozenset({"production", "staging"})

# The secrets the services read in a strict environment, used when a caller does not
# name its own set (MVP-031: the guard used to require SECRET_KEY/ENCRYPTION_KEY, which
# nothing reads or provides).
DEFAULT_REQUIRED_IN_STRICT: tuple[str, ...] = (
    "AUTH_SECRET_KEY",
    "ENCRYPTION_MASTER_KEY",
    "ENCRYPTION_SEARCH_HASH_SALT",
    "POSTGRES_PASSWORD",
)

# MVP-349: SHA-256 (value stripped, in lower case) of secret values this repository has published:
# - every dev default of deploy/env/env-contract.yaml. A test enforces it: whoever adds a dev default adds its digest;
# - earlier defaults and placeholders of .env.example and user-service;
# - the key, salt and password literals of CI, docs and tests that pass the entropy floors below, found by one search
#   on 2026-12-24 of the tree and the commits of a shallow clone. Nothing enforces this part: an older or later
#   literal is not here until someone adds it, and one that fails the floors is refused for the required names only.
KNOWN_DEV_VALUE_SHA256: frozenset[str] = frozenset({
    # docker-compose.yml: AUTH_SECRET_KEY; until WS-12.13 USER_SERVICE_FIELD_ENCRYPTION_KEY, FERNET_TOKEN_KEY, FERNET_FIELD_KEY
    "22c13f659f510f44cc0a2aef9c8f1228a0ec7893e95776658ad91b1cdaeec270",
    "96ee16d96756090c9648d5560c6dc5032fb43ad9d099c4ccffeba53ccdfc0254",
    "f087cee5e6ec2948f57f6da28e56266ae930378f8cb821d3d127030dd3b2c0e0",
    "ea9e953ff1c14cca69b9ba5e789a4b52c6a369aefebf78d00aa986a727a3af9c",
    # docker-compose.yml: WEAVIATE_API_KEY, the three Postgres roles, REDIS_PASSWORD
    "9713bd2e9f03bcffa812de593d3c299c4d5f7c031487d7ca8cea344b645389fb",
    "f6d42f259248cabbd296528f0e8ae481c150946a06f08b231f25c1cd716b72ec",
    "ca4c7020e6ed1519d558832a3c6d06699622e5b82d137f4afcf4e17705d18f9d",
    "6c75dc1ced7a8e3bec33c1e969eeca5f5038a58581c6188ad511a934151b4bc7",
    "e51fa654f9401fc1c39aea5852add276b82a5c3bf5aa6f9b3f26f20f7536f3e0",
    # docker-compose.yml: ENCRYPTION_MASTER_KEY (raw, as hex, as base64), ENCRYPTION_SEARCH_HASH_SALT, AUDIT_HMAC_KEY
    "5f0e57bc5a36fed1b562b28b250feb737ea86ad7f478700fe42f5adab42c2110",
    "4beb3f09112eae45f9238e523c3e2b520835fc1dcfe493267698cf076e64d8d8",
    "cb39ddef4e6c032e21fe3319f790ed837a56f8e3c0e0e3cfc7e9f1ebd3671e57",
    "a3e7c2e6c86c6a85af801cdd4bb5e093611d513e8efff36c8854465da1b9a04f",
    "0fa2ff77b24414d347e39791174e4cdcf7dfd3b6da8d999863b5cc08d097480b",
    # docker-compose.yml: BASIC_AUTH_HASH
    "8e0a712f72ed08aec3ffd3a909a8b4202553e0be6266ef423c151364138ef1e8",
    # earlier defaults and placeholders (.env.example, user-service)
    "4d01942fd7c3ca7c1c88368a8545fb1300f80530c3384b495544fed96450acb9",
    "a596f6eafe501e2fb101ffb777cb62949b80842651b5abb7e6ca732c96a29696",
    "c9358eb8ea4abd99f2a3dfda542cb463b68c9529034abb5fc8a9f0b0b44364bb",
    "3bc297e476e688746b265c3b00c7ce0ae4aa69bb8e3601dd1559eb8c20c5b929",
    "01832a4e0c926493bd93f8cea0c41faa2b95c8154f35b2d673f43f5d970371f1",
    "a5eb2745b556418efd38f786660d900f778d976a8fc1f116c01917efa188e553",
    # ci.yml of earlier commits
    "b7bbef7a36aff100cbbfc0a555f9488364da3a7cedabae3eb66e4d86c2f0092b",
    "6ef75fe173f35faf00a183b8007d088b4cabba717b3ebc045dfab50e7bb7d411",
    "2b0fc65ca98241e281ae800756d9eebae81b5c0c871b3eb461b5b1b4cc60f0a4",
    "cb0402fe07a1211a57066687fddf92daff354d3d7490620ba6fc8b30a91fd95c",
    "5562800c2b8c381ada09f6c5128d41efe1e1b33f69ef46ee747eee47ec39caf5",
    # documentation and plans, also of earlier commits
    "0d356ede0ba49981912e357d2b5ef4a870a721fd186a5b0881e7425f08b68e13",
    "cc1da9a397f7582c999a21df93926d40e237cf1f89915a70aba90ca7232f1ca9",
    "656ab269c634e55bd2d4b3556b21c38bce151265edc8ac9bf59b840f4f339867",
    "849eb2ea28f97f21327932a81d7caff148f01529ff5416fe385d59eb110b6505",
    "87d3fe40583a0f189b9a361adaddcd2b5076017643969bffb263703001774e21",
    "e5a0d59fc71781ea856d24a0ac76e28842964ec81bb5b423aad95eccfc2897e1",
    "8a5331552cb46acd7b0676fa643212433724875c969d828cab7a68445cfc0d6c",
    # keys, salts and passwords of the tests
    "49625b9779563e1f746480d1a50f08fc2d58c1ad6ca6d5f79474a77809e8e655",
    "a5a59476251ecb82164b86774998bac3f55f8207c75d655a23a9a5cd523c014f",
    "00f73ff123531cfd850f61b851563e5c1dbad90e1029f3760cded24b2029fa34",
    "645411fc78f78557a89c8416dc066fa2749f7b12117f8c887c47f5011da15bf6",
    "a7f2144b9d26113a511aa72f27df2fd1e2fedd79e2aa503bae020275a7a29071",
    "f211afbec3dcd8f24b9ecc0c81ef3b47d6b6a7e4b3a0cf700facd0cb16cf952f",
    "c0a60ba43f303e993bbde5b230e5b7cbd403104e0e3e41dfaa909d80d7d3debb",
    "0c062af71221c9101bb7fae22732bfb1ff84f2089098b6fd4d2448173d585b72",
    "aad892cad13e707264227e8750e5b8903fe817589b601cffeecca3ff764e1c20",
    "0838da50125d2e08878fde19fb63e8e07ae0828a22c202c7d093953f7527c9b0",
    "565e5aaccf3ae2c58d114075756ca5b18c783678c99d2b4a21a2794bd20ee2c1",
    "943636f4c16d52fd295ddeef5523b0efde78f30b9d58a61918263a97bd20a152",
    "6190695ec03e32d42d7059229ca9a06d4c69a697c79a583192d3ef7f15f2f872",
    "eeb7fe65d6070a2fd0e7af334fe4aedffda860de5b225646e426dcdb12963d92",
    "424ff1ca2c8cdc919d082752721f6c1c7f5d5d89b450c6ba0f9baa757b7ebbbb",
    "1573af9835f4a505b592d3b1ecb5c62fc1ea780b7bc8c383c7d098445383e5e5",
    "cab8dac8dfd0c4dcc47fdbba5f4bea02bcc6414fb9bfd1c57a3e363b303e511e",
    "77c130ac7cbcbd428843002ceb27fdf2ba8c331c855017c41bd648b3a131a922",
    "5e363e905f8dab9e4ea2eb5d21ff2f38f3937e73dc0d4fe47040333f0007981a",
    "3320163a99d592f4450eb92e61a9120fbadbefffa89de31cc417ec5c353593ec",
    "aaf1ce2e9347b355b70033dbb3ef29601f51194a002dc2843156b265f19a01e6",
    "36523df7699f3dc259390f254595610a4ec98d6535a699206c1d3e28a376e34b",
    "9c21749562990b1f4d90737c3b4c0c670cc028c923e4d7319de4b1b90582cf89",
    "995b51823a94eb707f5c010ed2320edac8b55e790ac07e0013f17f485e0856e8",
    "9ebe9a98722a72c6e4014259c4143e7ad453edba6175f2fa84afd172076f34f7",
    "9e68124d1d79dc8a5c0900cba82e37ffa29f5324f3cd81ccd704166688ff9896",
    "9fec152d1cd2ffa5e676224d1470f086e0670b315e4b2947151668be8073aca9",
    "a015d2d4bbf7b86992f3c6c63782c1474a7b058198dae85776010194d7219265",
    "3bd9bbe922840c9e984e3036be5ed00a93eb8b3c45decaa794602a5d7bb4cf3a",
    "77b00a6fdfc2fdf2aa4fda06dbbdf67e952f7aadebc9f134b5062d7d2d0929ec",
    "b36cfee520c3c18bd4ff5ba184530a6945afd7762e6cd5d7747aa05839c288d3",
    "bb188f60158d62319752b9badaaf2769ae78dd5619e845398b89513f488ca787",
    "4efcbf962da2c3f11eba2dd8bc87d94ad6b6f7585da12afddc9903187bf18add",
    "438201405858b814ab11246680e43bfbe96f85eb2cc7cfc0879abff9a85e41b4",
    "6de0133ac4b2d510b5107aac47575fc12aace475cb2b9614537187d9f3b70223",
    # generated FERNET_* and field-encryption keys of an earlier ci.yml and conftest.py
    "60500c292ae140aed01e4fc1af4258c42044274ffccbe834fbb4b5f02ede8d04",
    "8024687890fe5a3df5276bd87518a90f76ab986a3e1156506fbf190fb550a310",
    "97558a95d61ddef6866d5ad2aba302c05a6f16d7283614af448a9ad81e71096c",
    "a00a155e5ad0a392056a5fcbdc1c3b3d1778c97ce97403bd718784ba0eff4867",
    "c49a2c9d7311ff573d7c078b333212c481a4d33fe4ecbb0f8f642f2c514f01eb",
})

# Floors for a required secret, on the Shannon entropy measured in the value itself. That estimate
# undercounts a short random text: token_urlsafe(24), 192 random bits, measures 146 bits on average and
# less than 128 once in about 6000 values, so a floor of 128 would now and then refuse a good password at
# a deploy. 112 stays clear of every generated format and still refuses a random text of 22 characters.
MIN_SECRET_ENTROPY_BITS_PER_CHAR = 3.0
MIN_SECRET_BITS = 112


def is_strict_environment(env: str | None = None) -> bool:
    """Return True iff ``env`` names a strict environment (staging or production).

    When ``env`` is None the bare ``ENVIRONMENT`` variable is read, defaulting to
    ``development``. Surrounding whitespace and case are ignored.
    """
    if env is None:
        env = os.environ.get("ENVIRONMENT", "development")
    return env.strip().lower() in STRICT_ENVIRONMENT_NAMES


class ProductionSecurityError(Exception):
    """Raised when production environment fails security validation."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        message = (
            "Production environment security validation FAILED.\n"
            "The following violations were detected:\n"
            + "\n".join(f"  - {v}" for v in violations)
            + "\n\nFix these issues before deploying to production."
        )
        super().__init__(message)


class ProductionGuards:
    """Validates environment configuration for strict (staging/production) safety.

    Checks for:
    - Missing required secrets (the caller's set, else ``DEFAULT_REQUIRED_IN_STRICT``)
    - Known development/default values for those secrets
    - Where those secrets come from (``NAME_FILE``) and their entropy, and a published development
      value in any variable that arrives by file
    - Debug/test flags enabled
    - Postgres not on ``verify-full`` TLS, or connecting as a superuser
    - An encryption master key that does not parse as exactly 32 bytes (``parse_master_key(strict=True)``)
    """

    # Values a required secret must NOT have in a strict environment (compared after
    # stripping whitespace, case-insensitively). Only names in the required set are checked.
    # Includes the repo's own dev defaults (docker-compose.yml, encryption.py) and the
    # .env.example placeholders, so a copied example or dev default never passes as strict.
    FORBIDDEN_VALUES: ClassVar[dict[str, list[str]]] = {
        "AUTH_SECRET_KEY": [
            "dev", "development", "test", "secret", "changeme", "default",
            "dev-jwt-secret-key-minimum-32-chars",
            "your-secure-auth-secret-key-32-chars",
            "dev-only-insecure-key-32-bytes!!",
        ],
        "ENCRYPTION_MASTER_KEY": [
            "dev", "development", "test", "secret", "changeme", "default",
            "dev-only-insecure-key-32-bytes!!",
            "your-secure-encryption-key-32-chars",
        ],
        "ENCRYPTION_SEARCH_HASH_SALT": [
            "dev", "development", "test", "salt", "changeme", "default",
            "dev-only-insecure-search-hash-salt",  # docker-compose.yml dev default (WS-04.8)
        ],
        "AUDIT_HMAC_KEY": [
            "dev", "development", "test", "secret", "changeme", "default",
            "dev-only-insecure-audit-chain-hmac-key",  # docker-compose.yml dev default (WS-04.10)
        ],
        "POSTGRES_PASSWORD": [
            "postgres", "password", "dev", "test", "changeme",
            "solace_dev_password",
            "your-secure-database-password",
            # docker-compose.yml dev defaults of the three platform roles (WS-03.2)
            "solace_app_dev_only", "solace_migrator_dev_only", "solace_superuser_dev_only",
        ],
    }

    # Variables that MUST be set in a strict environment when the caller names none.
    REQUIRED_IN_PRODUCTION: ClassVar[tuple[str, ...]] = DEFAULT_REQUIRED_IN_STRICT

    # Settings that must NOT be enabled in a strict environment
    FORBIDDEN_FLAGS: ClassVar[dict[str, list[str]]] = {
        "DEBUG": ["true", "1", "yes"],
        "TESTING": ["true", "1", "yes"],
        "MOCK_SERVICES": ["true", "1", "yes"],
        "USE_IN_MEMORY_DB": ["true", "1", "yes"],
    }

    # Strict Postgres clients verify the server certificate and host name (D-15).
    REQUIRED_POSTGRES_SSL_MODE: ClassVar[str] = "verify-full"

    # Role names that are superusers or default administrative accounts.
    SUPERUSER_NAMES: ClassVar[frozenset[str]] = frozenset({"postgres", "admin", "root"})


    @classmethod
    def assert_environment_consistency(
        cls, service_environment: str | None, *, service_name: str | None = None
    ) -> None:
        """Fail loud when a service's own resolved environment disagrees with bare ENVIRONMENT.

        REV-32 (code half): each service resolves ``settings.environment`` from its OWN
        prefixed var (e.g. ``SAFETY_ENVIRONMENT`` / ``MEMORY_ENVIRONMENT``). If the prefixed
        var is unset/misnamed the field falls back to its ``development`` default while the
        deployment's bare ``ENVIRONMENT`` says ``production`` — the production fail-loud guards
        (PHI encryption, log sanitizer, SSL floor) then silently no-op. This reconciles the two.

        Behavior:
        - Either side unset => no-op (dev convenience; nothing to reconcile).
        - Case-insensitive match => no-op.
        - Mismatch where EITHER side is strict (``is_strict_environment``) => raise
          ``ProductionSecurityError``.
        - Any other mismatch (e.g. test vs development) => warn only, never crash startup.

        Args:
            service_environment: The environment the service resolved (``settings.environment``).
            service_name: Optional service label for clearer diagnostics.

        Raises:
            ProductionSecurityError: On a production/staging-relevant mismatch.
        """
        bare = os.getenv("ENVIRONMENT")
        if not bare or not service_environment:
            return

        bare_norm = bare.strip().lower()
        svc_norm = service_environment.strip().lower()
        if bare_norm == svc_norm:
            return

        message = (
            f"Environment mismatch: service resolved environment '{service_environment}' "
            f"but the deployment's bare ENVIRONMENT is '{bare}'"
            + (f" (service: {service_name})" if service_name else "")
            + ". The service reads its own prefixed *_ENVIRONMENT var; a misnamed/unset value "
            "silently pins it to the development default, disabling the production guards. "
            "Set the service's prefixed ENVIRONMENT var to match the bare ENVIRONMENT."
        )

        if is_strict_environment(bare) or is_strict_environment(service_environment):
            logger.critical(
                "environment_consistency_violation",
                bare_environment=bare,
                service_environment=service_environment,
                service_name=service_name,
            )
            raise ProductionSecurityError([message])

        logger.warning(
            "environment_consistency_mismatch",
            bare_environment=bare,
            service_environment=service_environment,
            service_name=service_name,
        )

    @classmethod
    def assert_startup(
        cls,
        service_environment: str | None,
        *,
        service_name: str | None = None,
        required_vars: Collection[str] | None = None,
    ) -> None:
        """One-call startup guard for a FastAPI service (REV-32 wiring).

        Call this ONCE during each service's startup (FastAPI lifespan) with the service's
        own resolved environment (``settings.environment`` / ``settings.service.env``). It
        runs, in order:

        1. ``assert_environment_consistency`` — fail loud when the service's resolved
           environment disagrees with the deployment's bare ``ENVIRONMENT`` and either side
           is strict. This is the REV-32 gap: a misnamed/unset prefixed ``*_ENVIRONMENT``
           var silently pins the service to its ``development`` default, so the OTHER
           fail-loud guards (PHI encryption, log sanitizer, SSL floor) never engage.
        2. ``validate_environment(required_vars=...)`` — the strict-secret guard. It
           self-skips outside staging/production, so it is inert in dev/test.

        Before both, a service that resolved a strict environment must also see a non-blank
        bare ``ENVIRONMENT``: the consistency check is a no-op when the bare side is unset and
        ``validate_environment`` keys on the bare side, so without this a strict service with
        no bare ``ENVIRONMENT`` would skip every check.

        All steps no-op / self-skip in dev/test, so this call is safe to run unconditionally
        at every service startup.

        Args:
            service_environment: The environment the service resolved for itself.
            service_name: Optional service label for clearer diagnostics.
            required_vars: The secret names this service reads. None means
                ``DEFAULT_REQUIRED_IN_STRICT``.

        Raises:
            ProductionSecurityError: When a strict service has no bare ``ENVIRONMENT``, on a
                strict-relevant env mismatch, or when the strict-secret validation finds
                violations.
        """
        bare = os.getenv("ENVIRONMENT", "")
        if is_strict_environment(bare) and not (service_environment or "").strip():
            # The mirror case: the consistency check returns early on a blank service side, so a
            # blank prefixed *_ENVIRONMENT under a strict deployment would turn off every
            # service-owned strict-only guard while the runtime itself runs strict (WS121F1-CLO-1).
            logger.critical(
                "environment_consistency_violation",
                bare_environment=bare,
                service_environment=service_environment,
                service_name=service_name,
            )
            raise ProductionSecurityError(
                [
                    "The service's own environment is blank while the bare ENVIRONMENT is strict. "
                    "Set the service's prefixed ENVIRONMENT var to match the bare ENVIRONMENT."
                ]
            )
        if is_strict_environment(service_environment or "") and not bare.strip():
            logger.critical(
                "environment_consistency_violation",
                bare_environment=bare,
                service_environment=service_environment,
                service_name=service_name,
            )
            raise ProductionSecurityError(
                [
                    "ENVIRONMENT is not set. A service that resolves a strict environment "
                    "requires the bare ENVIRONMENT to match it."
                ]
            )
        cls.assert_environment_consistency(service_environment, service_name=service_name)
        cls.validate_environment(required_vars=required_vars)

    @classmethod
    def validate_environment(cls, *, required_vars: Collection[str] | None = None) -> None:
        """Run all strict-environment validations; a no-op outside staging/production.

        Args:
            required_vars: The secret names that must be set. None means
                ``DEFAULT_REQUIRED_IN_STRICT``. Forbidden-value, entropy and file checks run
                only for these names (the known development values also for every other
                variable that arrives by file), and the Postgres checks run only when
                ``POSTGRES_PASSWORD`` is one of them.

        Raises:
            ProductionSecurityError: If any violations are detected in a strict environment.
        """
        environment = os.getenv("ENVIRONMENT", "development")
        if not is_strict_environment(environment):
            logger.debug(
                "production_guards_skipped",
                environment=environment,
                reason="Not a production/staging environment",
            )
            return

        required = cls._resolve_required(required_vars)
        checks: list[str] = ["required_variables", "forbidden_values", "secret_sources", "forbidden_flags"]
        violations: list[str] = []

        violations.extend(cls._check_required_variables(required))
        violations.extend(cls._check_forbidden_values(required))
        violations.extend(cls._check_redis_url(required))
        violations.extend(cls._check_secret_sources(required))
        violations.extend(cls._check_forbidden_flags())
        if "POSTGRES_PASSWORD" in required:
            checks.append("database_security")
            violations.extend(cls._check_database_security())
        if "ENCRYPTION_MASTER_KEY" in required:
            checks.append("encryption_settings")
            violations.extend(cls._check_encryption_settings())

        if violations:
            logger.critical(
                "production_security_validation_failed",
                environment=environment,
                violation_count=len(violations),
                violations=violations,
            )
            raise ProductionSecurityError(violations)

        logger.info(
            "production_security_validation_passed",
            environment=environment,
            checks_passed=checks,
            required_vars=list(required),
        )

    @staticmethod
    def _resolve_required(required_vars: Collection[str] | None) -> tuple[str, ...]:
        """Return the required names: the caller's (de-duplicated, in order) or the default."""
        if required_vars is None:
            return DEFAULT_REQUIRED_IN_STRICT
        if isinstance(required_vars, str):
            raise TypeError(
                "required_vars must be a collection of variable names, not a single string"
            )
        return tuple(dict.fromkeys(required_vars))

    @staticmethod
    def _is_set(name: str) -> bool:
        return bool(os.getenv(name, "").strip())

    @classmethod
    def _check_required_variables(cls, required: Collection[str]) -> list[str]:
        """Check that every required variable is set to a non-blank value."""
        return [
            f"{name} is not set. Strict environments (staging, production) require it."
            for name in required
            if not cls._is_set(name)
        ]

    @classmethod
    def _check_forbidden_values(cls, required: Collection[str]) -> list[str]:
        """Check required variables for known development/default values (never echoed)."""
        violations = []
        for name in required:
            forbidden = cls.FORBIDDEN_VALUES.get(name)
            if not forbidden or not cls._is_set(name):
                continue
            value = os.getenv(name, "").strip().lower()
            if value in {v.lower() for v in forbidden}:
                violations.append(
                    f"{name} is set to a known development/default value. "
                    "Use a strong, unique value in strict environments."
                )
        return violations

    # Redis passwords a strict REDIS_URL must not carry: the compose dev default (WS-03.3) and
    # common placeholders. Compared after unquoting and stripping, case-insensitively.
    FORBIDDEN_REDIS_PASSWORDS: ClassVar[frozenset[str]] = frozenset({
        "solace_redis_dev_only", "redis", "password", "changeme", "dev", "test", "default",
    })
    MIN_REDIS_PASSWORD_LENGTH: ClassVar[int] = 16
    _REDIS_PASSWORD_FORMAT: ClassVar[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_-]{16,}")

    @classmethod
    def _check_redis_url(cls, required: Collection[str]) -> list[str]:
        """A required REDIS_URL must carry a real password in strict (value never echoed)."""
        if "REDIS_URL" not in required or not cls._is_set("REDIS_URL"):
            return []
        invalid = ["REDIS_URL is not a valid URL. Use redis://:<password>@<host>:<port>/<db>."]
        try:
            parts = urlsplit(os.getenv("REDIS_URL", "").strip())
            raw, host = parts.password, parts.hostname
        except ValueError:
            return invalid
        if not host:
            return invalid
        password = unquote(raw or "").strip()
        if not password:
            return ["REDIS_URL has no password. Strict environments require Redis authentication."]
        if password.lower() in cls.FORBIDDEN_REDIS_PASSWORDS:
            return [
                "REDIS_URL uses a known development/default password. "
                "Use a strong, unique value in strict environments."
            ]
        # The registry format is urlsafe24; redis.conf and every client URL take the value raw.
        if raw != password or not cls._REDIS_PASSWORD_FORMAT.fullmatch(password):
            return [
                "REDIS_URL password must be URL-safe ([A-Za-z0-9_-]) and at least "
                f"{cls.MIN_REDIS_PASSWORD_LENGTH} characters."
            ]
        return []

    @classmethod
    def _check_secret_sources(cls, required: Sequence[str]) -> list[str]:
        """Check known values, entropy and provenance (MVP-349; values never echoed).

        Entropy and provenance: the required names. Known development values: also every other
        variable with a ``NAME_FILE`` beside it, which docker/entrypoint.sh leaves set. A blank value
        is the required-variables check's business; an optional secret may be blank.
        """
        by_file = sorted(n.removesuffix("_FILE") for n in os.environ if n.endswith("_FILE"))
        violations = [
            f"{name} matches a known development value"
            for name in dict.fromkeys((*required, *by_file))
            if cls._is_known_dev_value(os.getenv(name, ""))
        ]
        for name in required:
            value = os.getenv(name, "").strip()
            if name == "REDIS_URL":
                # The fixed text of the URL would lift any password over the floor.
                password = cls._url_password(value)
                if password and not cls._has_enough_entropy(password):
                    violations.append(
                        "REDIS_URL has insufficient entropy in its password. "
                        "Use a generated value of 32 characters or more."
                    )
            elif value and not cls._has_enough_entropy(value):
                violations.append(f"{name} has insufficient entropy")
        violations.extend(
            f"{name} must be supplied through {name}_FILE in strict environments"
            for name in required
            if not cls._is_set(f"{name}_FILE")
        )
        return violations

    @classmethod
    def _is_known_dev_value(cls, value: str) -> bool:
        """True for a published value, alone or as the password of a URL."""
        # surrogatepass: a value that is not UTF-8 must not raise an error that quotes it
        return any(
            hashlib.sha256(text.strip().lower().encode("utf-8", "surrogatepass")).hexdigest()
            in KNOWN_DEV_VALUE_SHA256
            for text in (value, cls._url_password(value))
        )

    @staticmethod
    def _url_password(value: str) -> str:
        """The unquoted password of a URL; "" when there is none or the value does not parse."""
        try:
            return unquote(urlsplit(value.strip()).password or "").strip()
        except ValueError:
            return ""

    @staticmethod
    def _has_enough_entropy(value: str) -> bool:
        """True when the value reaches both floors, per character and in total."""
        size = len(value)
        per_char = -sum(n / size * math.log2(n / size) for n in Counter(value).values())
        return per_char >= MIN_SECRET_ENTROPY_BITS_PER_CHAR and per_char * size >= MIN_SECRET_BITS

    @classmethod
    def _check_forbidden_flags(cls) -> list[str]:
        """Check that debug/test flags are not enabled (values never echoed)."""
        violations = []
        for name, enabled_values in cls.FORBIDDEN_FLAGS.items():
            value = os.getenv(name, "").strip().lower()
            if value in {v.lower() for v in enabled_values}:
                violations.append(
                    f"{name} is enabled. Debug/test flags must be disabled in strict environments."
                )
        return violations

    @classmethod
    def _check_database_security(cls) -> list[str]:
        """Check Postgres TLS mode and role (values never echoed)."""
        violations = []

        if os.getenv("POSTGRES_SSL_MODE", "prefer") != cls.REQUIRED_POSTGRES_SSL_MODE:
            violations.append(
                f"POSTGRES_SSL_MODE is not {cls.REQUIRED_POSTGRES_SSL_MODE}. Strict environments "
                "require TLS with server certificate and host-name verification."
            )

        if os.getenv("POSTGRES_USER", "").strip().lower() in cls.SUPERUSER_NAMES:
            violations.append(
                "POSTGRES_USER is a superuser or default administrative account. "
                "Use a dedicated non-superuser service account."
            )

        return violations

    @classmethod
    def _check_encryption_settings(cls) -> list[str]:
        """Check the master key parses exactly as EncryptionSettings will (CR-2; value never echoed)."""
        raw = os.getenv("ENCRYPTION_MASTER_KEY", "")
        if not raw.strip():
            return []  # absence is reported by the required-variables check
        from solace_security.encryption import parse_master_key

        try:
            # The raw value, unstripped: EncryptionSettings parses it unstripped too, so a key
            # with stray whitespace fails here at startup instead of later at PHI setup.
            parse_master_key(raw, strict=True)
        except ValueError:
            return [
                "ENCRYPTION_MASTER_KEY is not a valid 32-byte key. Use 64 hex characters "
                "(secrets.token_hex(32)) or 'base64:' followed by 32 base64-encoded bytes."
            ]
        return []

    @classmethod
    def validate_database_settings(cls) -> bool:
        """Validate database-specific settings (can be called independently).

        Returns:
            True if all checks pass
        """
        violations = cls._check_database_security()
        if violations:
            for v in violations:
                logger.warning("database_security_issue", issue=v)
            return False
        return True

    @classmethod
    def validate_encryption_settings(cls) -> bool:
        """Validate encryption-specific settings (can be called independently).

        Returns:
            True if all checks pass
        """
        violations = cls._check_encryption_settings()
        if violations:
            for v in violations:
                logger.warning("encryption_security_issue", issue=v)
            return False
        return True


# Export public API
__all__ = [
    "DEFAULT_REQUIRED_IN_STRICT",
    "KNOWN_DEV_VALUE_SHA256",
    "MIN_SECRET_BITS",
    "MIN_SECRET_ENTROPY_BITS_PER_CHAR",
    "STRICT_ENVIRONMENT_NAMES",
    "ProductionGuards",
    "ProductionSecurityError",
    "is_strict_environment",
]
