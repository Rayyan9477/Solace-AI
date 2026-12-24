"""
Solace-AI Personality Service - Domain Errors.
"""
from __future__ import annotations


class ProfilePersistenceError(RuntimeError):
    """The durable profile store could not be read or written, so nothing was changed.

    The message never holds profile data or the store's own error text; that error is the cause.
    """
