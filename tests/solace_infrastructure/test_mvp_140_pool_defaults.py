"""MVP-140: default pool sizes fit a stock Postgres; the pool's strictness rule matches the runtime's."""
from __future__ import annotations

import pytest

from solace_infrastructure.postgres import PostgresSettings


def test_mvp_140_default_pool_sizes(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in ("POSTGRES_MIN_POOL_SIZE", "POSTGRES_MAX_POOL_SIZE"):
        monkeypatch.delenv(key, raising=False)
    s = PostgresSettings(password="synthetic-pw")
    assert (s.min_pool_size, s.max_pool_size) == (1, 8)


@pytest.mark.parametrize("env", ["development", "test", "staging", "production", "Production", "STAGING", ""])
def test_mvp_140_pool_strictness_matches_runtime(env: str) -> None:
    from solace_infrastructure.postgres import _is_strict_environment
    from solace_infrastructure.runtime import is_strict_environment

    assert _is_strict_environment(env) == is_strict_environment(env)
