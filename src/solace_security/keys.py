"""RS256 signing keys + JWKS helpers (C.3).

Splits key management out of auth.py: the KeyManager holds the issuer's RS256 signing key
and the verification keyset (kid -> public PEM), supports kid-based rotation, and converts
PEM public keys into a JWKS document for the /.well-known/jwks.json endpoint.

The ServiceKeyring holds the keys of the service tokens (MVP-209, IF-04): one key per service,
its ``kid`` is the service name. The two keysets never share a ``kid`` or a key.
"""
from __future__ import annotations

import json
from typing import Any

import jwt
import structlog
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from .production_guards import is_strict_environment

logger = structlog.get_logger(__name__)

MIN_RSA_BITS = 2048

_USER_PRIVATE = "AUTH_PRIVATE_KEY_PEM"
_USER_PUBLIC = "AUTH_PUBLIC_KEYS_JSON"
_SERVICE_PRIVATE = "SERVICE_TOKEN_PRIVATE_KEY_PEM"
_SERVICE_PUBLIC = "SERVICE_TOKEN_PUBLIC_KEYS_JSON"


class TokenKeyConfigError(ValueError):
    """Token settings or signing keys that are missing or wrong. The text names variables, never a value."""


def token_key_config_reason(exc: BaseException) -> str | None:
    """The text of the ``TokenKeyConfigError`` that ``exc`` is or that a settings class wrapped in it, else None."""
    if isinstance(exc, ValidationError):
        for error in exc.errors(include_url=False, include_input=False):
            cause = error.get("ctx", {}).get("error")
            if isinstance(cause, TokenKeyConfigError):
                return str(cause)
        return None
    return str(exc) if isinstance(exc, TokenKeyConfigError) else None


def _normalize_pem(pem: str) -> str:
    """Restore real newlines in a PEM that was single-lined for an env file (``\\n`` escapes).

    A real PEM (with actual newlines) is unaffected. This lets AUTH_PRIVATE_KEY_PEM /
    AUTH_PUBLIC_KEYS_JSON live on one line in .env files.
    """
    return pem.replace("\\n", "\n") if "\\n" in pem else pem


def _service_names() -> frozenset[str]:
    from .service_auth import ServiceIdentity  # that module imports auth, which imports this one

    return frozenset(service.value for service in ServiceIdentity)


def _load_public_keyset(variable: str, raw: Any) -> dict[str, str]:
    """The ``{kid: public PEM}`` map in ``raw``: at least one entry, each an RSA public key of its own.

    Raises:
        TokenKeyConfigError: anything else. It names ``variable``, never a value.
    """
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
        keyset = {kid: _normalize_pem(pem) for kid, pem in parsed.items() if kid.strip()}
        keys = [serialization.load_pem_public_key(pem.encode()) for pem in keyset.values()]
    except (ValueError, TypeError, AttributeError, UnsupportedAlgorithm):
        raise TokenKeyConfigError(f"{variable} must be a JSON object of public keys in PEM form") from None
    if not keyset or len(keyset) != len(parsed):
        raise TokenKeyConfigError(f"{variable} must hold at least one key, each under its key id")
    if not all(isinstance(key, rsa.RSAPublicKey) and key.key_size >= MIN_RSA_BITS for key in keys):
        raise TokenKeyConfigError(f"{variable} may hold only RSA keys of at least {MIN_RSA_BITS} bits")
    if len({key.public_numbers().n for key in keys}) != len(keys):
        raise TokenKeyConfigError(f"{variable} holds one key under two key ids")
    return keyset


def _load_private_key(variable: str, pem: str) -> rsa.RSAPrivateKey:
    """The RSA private key in ``pem``, else a TokenKeyConfigError that names ``variable``."""
    try:
        key = serialization.load_pem_private_key(_normalize_pem(pem).encode(), password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise TokenKeyConfigError(f"{variable} holds no private key in PEM form without a passphrase") from None
    if not isinstance(key, rsa.RSAPrivateKey) or key.key_size < MIN_RSA_BITS:
        raise TokenKeyConfigError(f"{variable} must hold an RSA key of at least {MIN_RSA_BITS} bits")
    return key


def _modulus(public_pem: str) -> int:
    """What makes an RSA key the same key. ``public_pem`` comes from ``_load_public_keyset``."""
    return serialization.load_pem_public_key(public_pem.encode()).public_numbers().n


def generate_rsa_keypair(kid: str, key_size: int = 2048) -> tuple[str, str, str]:
    """Generate a fresh RSA keypair. Returns (private_pem, public_pem, kid)."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=key_size)
    private_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public_pem = (
        key.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode()
    )
    return private_pem, public_pem, kid


def build_jwks(public_keys: dict[str, str]) -> dict[str, Any]:
    """Convert a {kid: public_pem} map into a JWKS document (RFC 7517)."""
    keys: list[dict[str, Any]] = []
    for kid, pem in public_keys.items():
        pub = serialization.load_pem_public_key(pem.encode())
        jwk = json.loads(RSAAlgorithm.to_jwk(pub))
        keys.append(
            {
                "kty": jwk["kty"],
                "use": "sig",
                "alg": "RS256",
                "kid": kid,
                "n": jwk["n"],
                "e": jwk["e"],
            }
        )
    return {"keys": keys}


class KeyManager:
    """Holds the RS256 signing key (issuer only) and the verification keyset.

    - Signing: the issuer sets ``active_kid`` + ``private_pem`` and calls ``sign`` (stamps
      the ``kid`` header). Verifier-only services leave ``private_pem`` None (``can_sign`` False).
    - Verifying: ``public_keys`` maps ``kid -> public_pem`` and may hold several keys so a
      token signed by a prior kid still verifies during rotation.
    """

    def __init__(
        self,
        *,
        active_kid: str | None = None,
        private_pem: str | None = None,
        public_keys: dict[str, str] | None = None,
    ) -> None:
        self._active_kid = active_kid
        self._private_pem = private_pem
        self._private_key: rsa.RSAPrivateKey | None = None
        self._public_keys: dict[str, str] = dict(public_keys or {})

    @property
    def active_kid(self) -> str | None:
        return self._active_kid

    @property
    def can_sign(self) -> bool:
        return bool(self._private_pem and self._active_kid)

    def kids(self) -> list[str]:
        return list(self._public_keys.keys())

    def public_keys(self) -> dict[str, str]:
        return dict(self._public_keys)

    def public_pem_for(self, kid: str | None) -> str | None:
        if not kid:
            return None
        return self._public_keys.get(kid)

    def sign(self, claims: dict[str, Any]) -> str:
        """RS256-sign claims, stamping the active kid in the header."""
        if not self.can_sign:
            raise RuntimeError("KeyManager has no private key / active kid to sign with")
        if self._private_key is None:  # kept: every load runs OpenSSL's slow check of the key
            self._private_key = _load_private_key(_USER_PRIVATE, self._private_pem)
        return jwt.encode(
            claims, self._private_key, algorithm="RS256", headers={"kid": self._active_kid}
        )

    def require_signing_key(self) -> None:
        """Check that this issuer can sign, and that every verifier of its keyset accepts what it signs.

        Raises:
            TokenKeyConfigError: names the variable that is missing or wrong, never a value.
        """
        if not (self._private_pem or "").strip():
            raise TokenKeyConfigError(f"{_USER_PRIVATE} is not set: this issuer cannot sign user tokens")
        if not (self._active_kid or "").strip():
            raise TokenKeyConfigError("AUTH_ACTIVE_KID is not set: this issuer cannot sign user tokens")
        active_public = self._public_keys.get(self._active_kid)
        if active_public is None:
            raise TokenKeyConfigError(f"{_USER_PUBLIC} holds no key under the id in AUTH_ACTIVE_KID")
        private_key = _load_private_key(_USER_PRIVATE, self._private_pem)
        if private_key.public_key().public_numbers().n != _modulus(active_public):
            raise TokenKeyConfigError(
                f"{_USER_PRIVATE} does not belong to the key that {_USER_PUBLIC} holds under AUTH_ACTIVE_KID"
            )
        self._private_key = private_key

    def jwks(self) -> dict[str, Any]:
        return build_jwks(self._public_keys)

    @classmethod
    def from_settings(cls, settings: Any) -> "KeyManager":
        """Build a KeyManager from AuthSettings. Empty (HS256 mode) unless AUTH_ALGORITHM=RS256.

        Outside strict environments, if RS256 is requested with NO keyset provisioned, an ephemeral
        keypair is generated so dev/tests work without provisioning. A verifier-only service
        (public keyset present, no private key) is a valid production config.

        Raises:
            RuntimeError: in a strict environment without a keyset.
            TokenKeyConfigError: a malformed keyset, or a key id that is the name of a service.
        """
        if getattr(settings, "algorithm", "HS256") != "RS256":
            return cls()

        private_pem = None
        raw_priv = getattr(settings, "private_key_pem", None)
        if raw_priv is not None:
            private_pem = (
                raw_priv.get_secret_value() if hasattr(raw_priv, "get_secret_value") else str(raw_priv)
            )
            private_pem = _normalize_pem(private_pem)
        active_kid = getattr(settings, "active_kid", None)

        public_keys: dict[str, str] = {}
        raw_public = getattr(settings, "public_keys_json", None)
        if raw_public and not (isinstance(raw_public, str) and not raw_public.strip()):
            public_keys = _load_public_keyset(_USER_PUBLIC, raw_public)
            if _service_names() & public_keys.keys():
                raise TokenKeyConfigError(f"{_USER_PUBLIC}: a key id of a user key may not be the name of a service")

        if not public_keys:
            if is_strict_environment():
                raise RuntimeError(
                    "AUTH_ALGORITHM=RS256 requires AUTH_PUBLIC_KEYS_JSON (and, for the issuer, "
                    "AUTH_PRIVATE_KEY_PEM + AUTH_ACTIVE_KID) in staging and production."
                )
            priv, pub, kid = generate_rsa_keypair("dev-ephemeral")
            logger.warning("rs256_dev_ephemeral_keys_generated", kid=kid)
            private_pem, active_kid, public_keys = priv, kid, {kid: pub}

        return cls(active_kid=active_kid, private_pem=private_pem, public_keys=public_keys)


class ServiceKeySettings(BaseSettings):
    """The keys of the service tokens, from ``SERVICE_TOKEN_*`` (IF-22)."""

    private_key_pem: SecretStr | None = Field(default=None, description="RS256 private key PEM of this service")
    public_keys_json: str | None = Field(default=None, description="JSON {service name: public_pem}, all services")
    model_config = SettingsConfigDict(
        env_prefix="SERVICE_TOKEN_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )


class ServiceKeyring:
    """The RS256 keys of the service tokens: this service's own private key, and the public key of every service.

    A ``kid`` is the name of the service whose key it is, so a service can sign only its own identity. Empty
    (``configured`` False) when neither variable is set: plain development, where service tokens stay HS256.
    """

    def __init__(
        self,
        *,
        service_name: str | None = None,
        private_key: rsa.RSAPrivateKey | None = None,
        public_keys: dict[str, str] | None = None,
    ) -> None:
        self._service_name = service_name
        # The loaded key and not its PEM: every load runs OpenSSL's slow check of the key.
        self._private_key = private_key
        self._public_keys: dict[str, str] = dict(public_keys or {})

    @classmethod
    def from_env(cls, service_name: str | None) -> ServiceKeyring:
        """Load the keyring of ``service_name``. Without a name it only verifies.

        A blank variable is one that is not set. A keyring in part is refused in every environment: it must
        never read as "no keys", which would bring the shared secret back.

        Raises:
            TokenKeyConfigError: only one of the two variables is set, a value is malformed, a key id is not a
                known service, or the private key is not the one published for ``service_name``.
        """
        settings = ServiceKeySettings()
        private_pem = (settings.private_key_pem.get_secret_value() if settings.private_key_pem else "").strip()
        raw_public = (settings.public_keys_json or "").strip()
        if not private_pem and not raw_public:
            return cls(service_name=service_name)
        if not private_pem or not raw_public:
            missing, present = (
                (_SERVICE_PUBLIC, _SERVICE_PRIVATE) if private_pem else (_SERVICE_PRIVATE, _SERVICE_PUBLIC)
            )
            raise TokenKeyConfigError(f"{missing} is not set, but {present} is: service tokens need both")

        public_keys = _load_public_keyset(_SERVICE_PUBLIC, raw_public)
        if not public_keys.keys() <= _service_names():
            raise TokenKeyConfigError(f"{_SERVICE_PUBLIC} names a service that does not exist")
        private_key = _load_private_key(_SERVICE_PRIVATE, private_pem)
        if service_name is not None and service_name not in public_keys:
            raise TokenKeyConfigError(f"{_SERVICE_PUBLIC} holds no key of {service_name}")
        own = public_keys.values() if service_name is None else (public_keys[service_name],)
        if private_key.public_key().public_numbers().n not in {_modulus(pem) for pem in own}:
            raise TokenKeyConfigError(
                f"{_SERVICE_PRIVATE} does not belong to the key that {_SERVICE_PUBLIC} holds of "
                f"{service_name or 'any service'}"
            )
        return cls(service_name=service_name, private_key=private_key, public_keys=public_keys)

    @property
    def configured(self) -> bool:
        """Whether service tokens are RS256 here. An HS256 one is then refused."""
        return bool(self._public_keys)

    @property
    def can_sign(self) -> bool:
        return self._private_key is not None and self._service_name is not None

    def public_pem_for(self, kid: str | None) -> str | None:
        return self._public_keys.get(kid) if kid else None

    def refuse_shared_keys(self, user_keys: dict[str, str]) -> None:
        """Raise TokenKeyConfigError when a user key is a service key too: its holder could sign both."""
        if {_modulus(pem) for pem in user_keys.values()} & {_modulus(pem) for pem in self._public_keys.values()}:
            raise TokenKeyConfigError(f"{_USER_PUBLIC} and {_SERVICE_PUBLIC} hold the same key")

    def sign(self, claims: dict[str, Any]) -> str:
        """RS256-sign the claims of a service token of this service, stamping its name as the ``kid``.

        Raises:
            ValueError: this process has no service name or key, or the claims name another service.
        """
        if self._private_key is None or self._service_name is None:
            raise ValueError("this process has no service name or key of its own, so it can sign no service token")
        if claims.get("type") != "service" or claims.get("sub") != f"service:{self._service_name}":
            raise ValueError(f"{self._service_name} may sign only its own service tokens")
        return jwt.encode(claims, self._private_key, algorithm="RS256", headers={"kid": self._service_name})
