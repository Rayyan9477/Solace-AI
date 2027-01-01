"""
Solace-AI User Service - Infrastructure Layer.

Infrastructure implementations for external dependencies:
- JWTService: JWT token generation and verification
- PasswordService: Password hashing with argon2/bcrypt dual support
"""
from __future__ import annotations

from .jwt_service import (
    JWTService,
    JWTConfig,
    TokenType,
    TokenPayload,
    TokenPair,
    JWTError,
    TokenExpiredError,
    TokenInvalidError,
    create_jwt_service,
)
from .password_service import (
    PasswordService,
    PasswordConfig,
    HashAlgorithm,
    PasswordVerificationResult,
    create_password_service,
)

__all__ = [
    # JWT Service
    "JWTService",
    "JWTConfig",
    "TokenType",
    "TokenPayload",
    "TokenPair",
    "JWTError",
    "TokenExpiredError",
    "TokenInvalidError",
    "create_jwt_service",
    # Password Service
    "PasswordService",
    "PasswordConfig",
    "HashAlgorithm",
    "PasswordVerificationResult",
    "create_password_service",
]
