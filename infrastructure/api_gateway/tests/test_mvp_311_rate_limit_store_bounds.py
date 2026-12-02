"""MVP-311: the in-memory rate-limit store must not grow without bound."""
from __future__ import annotations

import infrastructure.api_gateway.rate_limiting as rl


def _policy(limit: int = 5) -> rl.RateLimitPolicy:
    return rl.RateLimitPolicy(name="bounded", limit=limit, window=rl.RateLimitWindow.MINUTE)


def test_expired_counters_are_swept_during_normal_increments(monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr(rl.time, "time", lambda: clock["t"])
    store = rl.RateLimitStore(sweep_every=100)
    for i in range(5000):
        store.increment(_policy(), f"ip:{i}")
    clock["t"] += 3 * 60
    for i in range(100):
        store.increment(_policy(), f"fresh:{i}")
    assert len(store._counters) <= 100


def test_store_is_bounded_and_keeps_the_most_recent_keys():
    store = rl.RateLimitStore(max_entries=100)
    for i in range(500):
        store.increment(_policy(), f"ip:{i}")
    assert len(store._counters) <= 100
    assert store.get_count(_policy(), "ip:499") == 1
    assert store.get_count(_policy(), "ip:0") == 0


def test_a_hot_key_survives_eviction_pressure():
    store = rl.RateLimitStore(max_entries=50)
    for i in range(300):
        store.increment(_policy(limit=1000), "attacker")
        store.increment(_policy(limit=1000), f"noise:{i}")
    assert store.get_count(_policy(limit=1000), "attacker") == 300


def test_redis_store_sync_fallback_is_bounded():
    assert rl.RedisRateLimitStore(object())._sync_fallback._max_entries == rl.RateLimitStore.DEFAULT_MAX_ENTRIES
