"""
Solace-AI Personality Service - Domain Errors.
"""
from __future__ import annotations


class ProfilePersistenceError(RuntimeError):
    """The durable profile store could not be read or written, so nothing was changed.

    The message never holds profile data or the store's own error text; that error is the cause.
    """


class ProfileErasedError(RuntimeError):
    """The user's data has been erased, so no profile may be stored for them again. Never retried."""


class ProfileVersionConflictError(RuntimeError):
    """The stored profile is not the version that this change was made from: read it and apply the change again."""
