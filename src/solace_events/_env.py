"""Whether this process must run the event plane strictly (D-14: staging is as strict as production)."""
from __future__ import annotations

import os

_STRICT_ENVIRONMENTS = frozenset({"staging", "production"})


def is_strict_env(env: str | None = None) -> bool:
    """True when ``env``, or else the ``ENVIRONMENT`` variable, names staging or production.

    The rule of ``solace_infrastructure.runtime.is_strict_environment``, which this package cannot import: case and
    surrounding whitespace are ignored, and an unset variable means development.
    """
    if env is None:
        env = os.environ.get("ENVIRONMENT", "development")
    return env.strip().lower() in _STRICT_ENVIRONMENTS
