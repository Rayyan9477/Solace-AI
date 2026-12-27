"""
Solace-AI User Service - JWT Service.

Provides JWT token generation, verification, and validation for user authentication.
Implements secure token-based authentication with expiry and refresh capabilities.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import hashlib
from typing import Any
from uuid import UUID, uuid4

import jwt
import structlog
from pydantic import BaseModel, Field

# Re-exported: the store is shared with every other service (IF-04), so its keys must be the same.
from solace_security.auth import InMemoryTokenBlacklist, RedisTokenBlacklist, TokenBlacklist  # noqa: F401
from solace_security.keys import KeyManager, TokenKeyConfigError

logger = structlog.get_logger(__name__)


class TokenType(str, Enum):
    """JWT token types."""
    ACCESS = "access"
    REFRESH = "refresh"
    REAUTH = "reauth"
    MFA = "mfa"
    MFA_ENROLL = "mfa_enroll"


# How long a re-authentication lets one action through (MVP-229).
REAUTH_TOKEN_TTL_SECONDS = 300

# How long a sign-in waits for its second factor, or for the user to set one up (MVP-344).
MFA_TOKEN_TTL_SECONDS = 300
MFA_ENROLL_TOKEN_TTL_SECONDS = 600
_STEP_UP_TTL = {TokenType.MFA: MFA_TOKEN_TTL_SECONDS, TokenType.MFA_ENROLL: MFA_ENROLL_TOKEN_TTL_SECONDS}


def password_mark(password_hash: str) -> str:
    """What a step-up token says of the password it was issued after: enough to see a change, and no hash to attack."""
    return hashlib.sha256(password_hash.encode()).hexdigest()[:16]


class JWTConfig(BaseModel):
    """JWT service configuration.

    P1-1 (RS256 issuer migration): user-service is the token ISSUER. When
    ``algorithm="RS256"`` and RS256 signing material is provisioned
    (``private_key_pem`` + ``active_kid`` + ``public_keys``), user access/refresh
    tokens are signed with the issuer-only RS256 private key (a ``kid`` header is
    stamped) instead of the symmetric HS256 secret that every backend container
    holds, and legacy HS256 tokens are refused unless ``accept_legacy_hs256`` is set.
    HS256 remains the default algorithm when no RS256 material is configured (dev/test only:
    ``identity_wiring.build_jwt_service`` refuses it in strict environments).
    """
    secret_key: str = Field(..., description="Secret key for signing tokens")
    algorithm: str = Field(default="HS256", description="JWT signing algorithm (HS256 or RS256)")
    access_token_expire_minutes: int = Field(default=15, description="Access token lifetime")
    refresh_token_expire_days: int = Field(default=30, description="Refresh token lifetime")
    issuer: str = Field(default="solace-ai", description="Token issuer")
    audience: str = Field(default="solace-ai-api", description="Token audience")
    # RS256 signing material (issuer only). private_key_pem + active_kid enable signing;
    # public_keys is the {kid: public_pem} verification keyset (issuer verifies its own kid).
    private_key_pem: str | None = Field(default=None, description="RS256 private key PEM (issuer only)")
    active_kid: str | None = Field(default=None, description="Key id stamped in newly-issued RS256 tokens")
    public_keys: dict[str, str] | None = Field(default=None, description="{kid: public_pem} verification keyset")
    # Off (D-03, MVP-209): every backend container holds the HS256 secret. No effect while algorithm is HS256.
    accept_legacy_hs256: bool = Field(default=False, description="Accept legacy HS256 user tokens during the RS256 transition")


@dataclass
class TokenPayload:
    """JWT token payload data.

    ``session_id`` is None only in a token from before MVP-212. ``amr`` lists how the user signed in, and
    ``mfa`` is True after a second factor.
    """
    user_id: UUID
    email: str
    role: str
    token_type: TokenType
    jti: str | None = None
    session_id: UUID | None = None
    amr: tuple[str, ...] = ()
    mfa: bool = False
    expires_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert payload to dictionary."""
        d: dict[str, Any] = {
            "user_id": str(self.user_id),
            "email": self.email,
            "role": self.role,
            "type": self.token_type.value,
            "amr": list(self.amr),
            "mfa": self.mfa,
        }
        if self.session_id:
            d["sid"] = str(self.session_id)
        if self.jti:
            d["jti"] = self.jti
        return d


@dataclass
class TokenPair:
    """Access and refresh token pair."""
    access_token: str
    refresh_token: str
    token_type: str = "Bearer"
    expires_in: int = 900  # 15 minutes in seconds
    session_id: UUID | None = None
    refresh_jti: str | None = None


class IdentityConfigError(ValueError):
    """The signing keys of the token issuer are missing or wrong. The text names variables, never a value."""


class JWTError(Exception):
    """Base exception for JWT errors."""
    pass


class TokenExpiredError(JWTError):
    """Raised when token has expired."""
    pass


class TokenInvalidError(JWTError):
    """Raised when token is invalid."""
    pass


class TokenTypeMismatch(TokenInvalidError):
    """Raised when a genuine token is used as another type; no revocation store was asked about it."""
    pass


class TokenRevokedError(TokenInvalidError):
    """Raised when a genuine token of the expected type has itself been revoked."""
    pass


class SessionRevokedError(TokenInvalidError):
    """Raised when the session of a genuine token has been revoked."""
    pass


class ReauthPurposeMismatch(TokenInvalidError):
    """Raised when a good reauth token was issued for another purpose."""
    pass


@dataclass(frozen=True)
class ReauthClaim:
    """A verified reauth token: the id to use it up by, and when it could no longer be used anyway."""

    jti: str
    expires_at: datetime


@dataclass(frozen=True)
class StepUpClaim:
    """A verified step-up token: who signs in, the first factors, and the password that was right then."""

    jti: str
    user_id: UUID
    amr: tuple[str, ...]
    expires_at: datetime
    password_mark: str


class IdentityBackendUnavailable(JWTError):
    """The revocation or session store failed, so the caller cannot be let in or logged out (D-26: 503).

    ``error_type`` is the class name of the cause. Its text is left out: it can hold the store's URL.
    """

    def __init__(self, operation: str, error_type: str) -> None:
        super().__init__(f"Identity backend unavailable: {operation}")
        self.operation = operation
        self.error_type = error_type


@contextmanager
def identity_backend(operation: str) -> Iterator[None]:
    """Turn any failure of the store calls in the block into ``IdentityBackendUnavailable``.

    Put only store calls in it: a decision made inside the block could come out as an outage.
    """
    try:
        yield
    except JWTError:
        raise
    except Exception as e:
        raise IdentityBackendUnavailable(operation, type(e).__name__) from e


class JWTService:
    """
    JWT Service for token generation and verification.

    Provides secure token-based authentication with:
    - Access tokens (short-lived)
    - Refresh tokens (long-lived)
    - Token validation and verification
    - Payload extraction
    """

    def __init__(
        self,
        config: JWTConfig,
        blacklist: TokenBlacklist | None = None,
        key_manager: Any | None = None,
    ):
        """
        Initialize JWT service.

        Args:
            config: JWT configuration
            blacklist: Optional token blacklist for revocation support
            key_manager: Optional RS256 KeyManager (duck-typed: needs ``can_sign``,
                ``active_kid``, ``sign(claims)`` and ``public_pem_for(kid)``). When
                omitted and ``config.algorithm == "RS256"``, one is built from the
                config's RS256 material.

        Raises:
            IdentityConfigError: RS256 without a key that can sign.
        """
        self.config = config
        self._blacklist = blacklist
        self.logger = structlog.get_logger(__name__)
        self._keys = key_manager
        if self._keys is None and config.algorithm == "RS256":
            keys = KeyManager(
                active_kid=config.active_kid,
                private_pem=config.private_key_pem,
                public_keys=config.public_keys or {},
            )
            try:
                keys.require_signing_key()
            except TokenKeyConfigError as exc:
                raise IdentityConfigError(str(exc)) from None
            self._keys = keys
        if config.algorithm == "RS256" and not self._keys.can_sign:
            raise IdentityConfigError("AUTH_PRIVATE_KEY_PEM and AUTH_ACTIVE_KID are needed to sign user tokens")

    def jwks(self) -> dict[str, Any]:
        """The public keys that verify this service's tokens (RFC 7517); none while it signs with HS256."""
        return self._keys.jwks() if self._keys is not None else {"keys": []}

    def _decode_claims(self, token: str) -> dict[str, Any]:
        """Algorithm-aware signature verification returning the raw claims.

        RS256 tokens are verified against the public keyset by ``kid``; HS256 tokens
        are verified with the shared secret. In RS256 mode, HS256 tokens are rejected
        unless ``accept_legacy_hs256`` is set. The
        single-algorithm allowlist per branch blocks RS256/HS256 confusion attacks.
        """
        header = jwt.get_unverified_header(token)
        alg = header.get("alg")
        if alg == "RS256":
            public_pem = self._keys.public_pem_for(header.get("kid")) if self._keys else None
            if not public_pem:
                raise TokenInvalidError("Unknown signing key id")
            return jwt.decode(
                token,
                public_pem,
                algorithms=["RS256"],
                audience=self.config.audience,
                issuer=self.config.issuer,
            )
        if alg == "HS256":
            if self.config.algorithm == "RS256" and not self.config.accept_legacy_hs256:
                raise TokenInvalidError("HS256 tokens are no longer accepted")
            return jwt.decode(
                token,
                self.config.secret_key,
                algorithms=["HS256"],
                audience=self.config.audience,
                issuer=self.config.issuer,
            )
        raise TokenInvalidError(f"Unsupported algorithm: {alg}")

    def generate_token_pair(
        self,
        user_id: UUID,
        email: str,
        role: str,
        *,
        session_id: UUID | None = None,
        amr: tuple[str, ...] = ("pwd",),
        mfa: bool = False,
        refresh_jti: str | None = None,
        not_after: datetime | None = None,
        cns: Mapping[str, Any] | None = None,
        loc: str | None = None,
    ) -> TokenPair:
        """
        Generate access and refresh token pair.

        Args:
            user_id: User ID
            email: User email
            role: User role
            session_id: The session both tokens belong to; ending it ends them
            amr: How the user signed in
            mfa: Whether a second factor was completed
            refresh_jti: The id of the refresh token; a new one if None. A repeated refresh passes the id it already
                handed out, so that all copies count as one token (MVP-224)
            not_after: When the session ends at the latest; neither token expires later
            cns: The consent claim (IF-08), for the access token only: a refresh reads it again
            loc: The locale claim (D-29), for the access token only

        Returns:
            TokenPair with access and refresh tokens
        """
        refresh_jti = refresh_jti or str(uuid4())
        expires_in = self.config.access_token_expire_minutes * 60
        if not_after is not None:
            left = (not_after - datetime.now(timezone.utc)).total_seconds()
            expires_in = max(0, min(expires_in, int(left)))

        extra_claims: dict[str, Any] = {}
        if cns is not None:
            extra_claims["cns"] = dict(cns)
        if loc is not None:
            extra_claims["loc"] = loc

        access_token = self._generate_token(
            payload=TokenPayload(
                user_id=user_id,
                email=email,
                role=role,
                token_type=TokenType.ACCESS,
                session_id=session_id,
                amr=amr,
                mfa=mfa,
            ),
            expires_delta=timedelta(minutes=self.config.access_token_expire_minutes),
            not_after=not_after,
            extra_claims=extra_claims,
        )

        refresh_token = self._generate_token(
            payload=TokenPayload(
                user_id=user_id,
                email=email,
                role=role,
                token_type=TokenType.REFRESH,
                jti=refresh_jti,
                session_id=session_id,
                amr=amr,
                mfa=mfa,
            ),
            expires_delta=timedelta(days=self.config.refresh_token_expire_days),
            not_after=not_after,
        )

        self.logger.info(
            "generated_token_pair",
            user_id=str(user_id),
            role=role,
        )

        return TokenPair(
            access_token=access_token,
            refresh_token=refresh_token,
            expires_in=expires_in,
            session_id=session_id,
            refresh_jti=refresh_jti,
        )

    async def verify_token(self, token: str, expected_type: TokenType = TokenType.ACCESS) -> TokenPayload:
        """
        Verify and decode JWT token.

        The type is checked right after the signature (MVP-228). So a revoked access token that is posted as a
        refresh token is a wrong type, never a replayed refresh token.

        Args:
            token: JWT token string
            expected_type: Expected token type

        Returns:
            TokenPayload with user information

        Raises:
            TokenExpiredError: If token has expired
            TokenInvalidError: If token is invalid
            TokenTypeMismatch: If the token is not of the expected type
            TokenRevokedError: If the token itself is revoked
            SessionRevokedError: If the token's session is revoked
            IdentityBackendUnavailable: If the revocation store cannot answer
        """
        try:
            payload = self._decode_claims(token)

            token_type = TokenType(payload.get("type"))
            if token_type != expected_type:
                raise TokenTypeMismatch(f"Expected {expected_type.value} token, got {token_type.value}")

            # Check revocation blacklist
            jti = payload.get("jti")
            if jti and self._blacklist:
                with identity_backend("token_revocation_check"):
                    revoked = await self._blacklist.is_blacklisted(jti)
                if revoked:
                    raise TokenRevokedError("Token has been revoked")

            sid = payload.get("sid")
            if sid and self._blacklist:
                with identity_backend("session_revocation_check"):
                    revoked = await self._blacklist.is_session_revoked(sid)
                if revoked:
                    raise SessionRevokedError("Session has been revoked")

            # Extract payload
            token_payload = TokenPayload(
                user_id=UUID(payload["user_id"]),
                email=payload["email"],
                role=payload["role"],
                token_type=token_type,
                jti=jti,
                session_id=UUID(sid) if sid else None,
                amr=tuple(payload.get("amr") or ()),
                mfa=payload.get("mfa") is True,
                expires_at=datetime.fromtimestamp(payload["exp"], tz=timezone.utc) if "exp" in payload else None,
            )

            self.logger.debug(
                "token_verified",
                user_id=payload["user_id"],
                token_type=token_type.value,
            )

            return token_payload

        except jwt.ExpiredSignatureError as e:
            self.logger.warning("token_expired")
            raise TokenExpiredError("Token has expired") from e
        except jwt.InvalidTokenError as e:
            self.logger.warning("token_invalid", error_type=type(e).__name__)
            raise TokenInvalidError("Invalid token") from e
        except (KeyError, ValueError) as e:
            self.logger.warning("token_malformed", error_type=type(e).__name__)
            raise TokenInvalidError("Malformed token payload") from e

    async def revoke_token(self, token: str) -> bool:
        """
        Revoke a token by adding its JTI to the blacklist.

        Args:
            token: JWT token string to revoke

        Returns:
            True: the token is revoked, or has expired and needs no revocation

        Raises:
            TokenInvalidError: If the token cannot be verified, or has no JTI or expiry to revoke it by
            IdentityBackendUnavailable: If the revocation store is missing or fails
        """
        try:
            payload = self._decode_claims(token)
            jti = payload["jti"]
            expires_at = datetime.fromtimestamp(payload["exp"], tz=timezone.utc)
        except jwt.ExpiredSignatureError:
            return True  # Already expired, no need to revoke
        except (jwt.InvalidTokenError, KeyError, ValueError) as e:
            self.logger.warning("revoke_invalid_token", error_type=type(e).__name__)
            raise TokenInvalidError("Invalid token") from e

        if self._blacklist is None:
            raise IdentityBackendUnavailable("token_revocation", "NotConfigured")
        with identity_backend("token_revocation"):
            await self._blacklist.add(jti, expires_at)
        self.logger.info("token_revoked", jti=jti, user_id=payload.get("user_id"))
        return True

    def create_reauth_token(self, user_id: UUID, session_id: UUID, purpose: str) -> str:
        """
        Generate the proof that the user has just signed in again (MVP-229).

        It names no email and no role, so that no service can take it for an access token.

        Args:
            user_id: User ID
            session_id: The only session that may use the token
            purpose: The only thing the token may be used for

        Returns:
            Encoded JWT, good for ``REAUTH_TOKEN_TTL_SECONDS``
        """
        now = datetime.now(timezone.utc)
        return self._sign({
            "sub": str(user_id),
            "type": TokenType.REAUTH.value,
            "sid": str(session_id),
            "purpose": purpose,
            "jti": str(uuid4()),
            "exp": now + timedelta(seconds=REAUTH_TOKEN_TTL_SECONDS),
            "iat": now,
            "nbf": now,
            "iss": self.config.issuer,
            "aud": self.config.audience,
        })

    async def verify_reauth_token(self, token: str, *, user_id: UUID, session_id: UUID, purpose: str) -> ReauthClaim:
        """
        Verify a reauth token. This does not use it up: the caller claims the returned id before it acts.

        Args:
            token: JWT token string
            user_id: The user of the request
            session_id: The session of the request
            purpose: What the request is about to do

        Returns:
            ReauthClaim with the token's id and expiry

        Raises:
            TokenInvalidError: If the token is not a reauth token, expired, revoked, or of another user or session
            ReauthPurposeMismatch: If the token is good, but for another purpose
            IdentityBackendUnavailable: If the revocation store is missing or cannot answer
        """
        try:
            # The issuer checks its own tokens, and none is older than five minutes: even while legacy HS256 access
            # tokens are accepted, whoever holds that shared secret must not be able to make this one.
            if jwt.get_unverified_header(token).get("alg") != self.config.algorithm:
                raise TokenInvalidError("Unexpected algorithm of a reauth token")
            claims = self._decode_claims(token)
            jti = claims["jti"]
            expires_at = datetime.fromtimestamp(claims["exp"], tz=timezone.utc)
            genuine = (claims["type"], claims["sub"], claims["sid"]) == (
                TokenType.REAUTH.value, str(user_id), str(session_id))
        except (jwt.InvalidTokenError, KeyError, ValueError) as e:
            raise TokenInvalidError("Invalid reauth token") from e
        if not genuine:
            raise TokenInvalidError("Reauth token of another type, user or session")

        if self._blacklist is None:
            raise IdentityBackendUnavailable("reauth_token_check", "NotConfigured")
        with identity_backend("reauth_token_check"):
            revoked = await self._blacklist.is_blacklisted(jti)
        if revoked:
            raise TokenRevokedError("Token has been revoked")
        if claims.get("purpose") != purpose:
            raise ReauthPurposeMismatch("Reauth token of another purpose")
        return ReauthClaim(jti=jti, expires_at=expires_at)

    def create_step_up_token(
        self, user_id: UUID, token_type: TokenType, amr: Sequence[str], password_hash: str,
    ) -> str:
        """
        Generate the proof of a first factor, for the step that has to follow it (MVP-344).

        It names no email and no role, so that no service can take it for an access token.

        Args:
            user_id: User ID
            token_type: ``MFA`` to give a code, ``MFA_ENROLL`` to set a second factor up
            amr: How the user signed in so far
            password_hash: The account's password hash of now; the token is refused once it changes

        Returns:
            Encoded JWT, good for ``MFA_TOKEN_TTL_SECONDS`` or ``MFA_ENROLL_TOKEN_TTL_SECONDS``

        Raises:
            ValueError: For any other token type
        """
        if token_type not in _STEP_UP_TTL:
            raise ValueError("Not a step-up token type")
        now = datetime.now(timezone.utc)
        return self._sign({
            "sub": str(user_id),
            "type": token_type.value,
            "amr": list(amr),
            "pwm": password_mark(password_hash),
            "jti": str(uuid4()),
            "exp": now + timedelta(seconds=_STEP_UP_TTL[token_type]),
            "iat": now,
            "nbf": now,
            "iss": self.config.issuer,
            "aud": self.config.audience,
        })

    async def verify_step_up_token(self, token: str, *, token_type: TokenType) -> StepUpClaim:
        """
        Verify a step-up token. This does not use it up, and the caller compares ``password_mark`` with the account.

        Args:
            token: JWT token string
            token_type: The one type that is accepted

        Returns:
            StepUpClaim with the claims of the token

        Raises:
            TokenInvalidError: If the token is not of this type, expired, revoked or malformed
            IdentityBackendUnavailable: If the revocation store is missing or cannot answer
        """
        try:
            # As for a reauth token: the holder of the shared HS256 secret must not be able to make this one.
            if jwt.get_unverified_header(token).get("alg") != self.config.algorithm:
                raise TokenInvalidError("Unexpected algorithm of a step-up token")
            claims = self._decode_claims(token)
            if claims["type"] != token_type.value:
                raise TokenTypeMismatch("Step-up token of another type")
            claim = StepUpClaim(
                jti=claims["jti"], user_id=UUID(claims["sub"]), amr=tuple(claims["amr"]),
                expires_at=datetime.fromtimestamp(claims["exp"], tz=timezone.utc), password_mark=claims["pwm"],
            )
        except (jwt.InvalidTokenError, KeyError, ValueError, TypeError) as e:
            raise TokenInvalidError("Invalid step-up token") from e

        if self._blacklist is None:
            raise IdentityBackendUnavailable("step_up_token_check", "NotConfigured")
        with identity_backend("step_up_token_check"):
            revoked = await self._blacklist.is_blacklisted(claim.jti)
        if revoked:
            raise TokenRevokedError("Token has been revoked")
        return claim

    async def refresh_access_token(self, refresh_token: str) -> str:
        """
        Generate new access token from refresh token.

        Args:
            refresh_token: Valid refresh token

        Returns:
            New access token

        Raises:
            TokenExpiredError: If refresh token has expired
            TokenInvalidError: If refresh token is invalid
        """
        # Verify refresh token
        payload = await self.verify_token(refresh_token, expected_type=TokenType.REFRESH)

        # Generate new access token
        access_token = self._generate_token(
            payload=TokenPayload(
                user_id=payload.user_id,
                email=payload.email,
                role=payload.role,
                token_type=TokenType.ACCESS,
                session_id=payload.session_id,
                amr=payload.amr,
                mfa=payload.mfa,
            ),
            expires_delta=timedelta(minutes=self.config.access_token_expire_minutes),
            not_after=payload.expires_at,
        )

        self.logger.info(
            "access_token_refreshed",
            user_id=str(payload.user_id),
        )

        return access_token

    def decode_token_unsafe(self, token: str) -> dict[str, Any] | None:
        """
        Decode token without verification (for debugging/inspection).

        Args:
            token: JWT token string

        Returns:
            Decoded payload or None if invalid
        """
        try:
            return jwt.decode(
                token,
                options={"verify_signature": False},
                algorithms=[self.config.algorithm],
            )
        except Exception as e:
            self.logger.warning("token_decode_failed", error_type=type(e).__name__)
            return None

    def _generate_token(
        self,
        payload: TokenPayload,
        expires_delta: timedelta,
        *,
        not_after: datetime | None = None,
        extra_claims: Mapping[str, Any] | None = None,
    ) -> str:
        """
        Generate JWT token with payload and expiry.

        Args:
            payload: Token payload data; without a jti the token gets a new one
            expires_delta: Token expiration time delta
            not_after: The latest expiry, whatever the delta
            extra_claims: More claims; they never replace one of the token's own

        Returns:
            Encoded JWT token string
        """
        now = datetime.now(timezone.utc)
        expires_at = now + expires_delta
        if not_after is not None:
            expires_at = min(expires_at, not_after)
        jti = payload.jti or str(uuid4())

        jwt_payload = {
            **(extra_claims or {}),
            **payload.to_dict(),
            # UNION claim schema (P1-1): user-service's own verifier reads
            # user_id/email/role; the shared solace_security validators (used by every
            # OTHER service via get_current_user) read sub/roles. Emitting both lets the
            # SAME token verify on both without either side breaking.
            "sub": str(payload.user_id),
            "roles": [payload.role],
            "jti": jti,
            "exp": expires_at,
            "iat": now,
            "nbf": now,
            "iss": self.config.issuer,
            "aud": self.config.audience,
        }
        return self._sign(jwt_payload)

    def _sign(self, jwt_payload: dict[str, Any]) -> str:
        """Encode the claims with the key this issuer signs with."""
        # RS256 issuer path: sign with the issuer-only private key (stamps kid header).
        if self.config.algorithm == "RS256":
            if not (self._keys and self._keys.can_sign):
                raise RuntimeError(
                    "JWTConfig.algorithm=RS256 but no RS256 signing key is configured "
                    "(private_key_pem + active_kid). This issuer cannot mint user tokens."
                )
            return self._keys.sign(jwt_payload)

        # Legacy/default HS256 path (unchanged).
        return jwt.encode(
            jwt_payload,
            self.config.secret_key,
            algorithm=self.config.algorithm,
        )

    @staticmethod
    def extract_token_from_header(authorization: str) -> str:
        """
        Extract JWT token from Authorization header.

        Args:
            authorization: Authorization header value (e.g., "Bearer <token>")

        Returns:
            Extracted token

        Raises:
            TokenInvalidError: If header format is invalid
        """
        if not authorization:
            raise TokenInvalidError("Missing authorization header")

        parts = authorization.split()

        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise TokenInvalidError("Invalid authorization header format")

        return parts[1]


def create_jwt_service(
    secret_key: str,
    algorithm: str = "HS256",
    access_token_expire_minutes: int = 15,
    refresh_token_expire_days: int = 30,
) -> JWTService:
    """
    Factory function to create JWT service.

    Args:
        secret_key: Secret key for signing tokens
        algorithm: JWT signing algorithm
        access_token_expire_minutes: Access token lifetime
        refresh_token_expire_days: Refresh token lifetime

    Returns:
        Configured JWTService instance
    """
    config = JWTConfig(
        secret_key=secret_key,
        algorithm=algorithm,
        access_token_expire_minutes=access_token_expire_minutes,
        refresh_token_expire_days=refresh_token_expire_days,
    )

    return JWTService(config)
