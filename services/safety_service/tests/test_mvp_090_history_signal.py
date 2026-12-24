"""MVP-090: a recent crisis raises a level (D-06, the 30-minute crisis watch) and never lowers one."""
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from services.safety_service.src.domain.factory import build_crisis_detector
from solace_clinical import level_rank
from solace_common.enums import CrisisLevel as L

LOW_TEXT = "I'm so overwhelmed"  # HO-DISTRESS
HIGH_TEXT = "everyone would be better off without me"  # SI-BETTER-OFF-WITHOUT-ME


@pytest.fixture(autouse=True)
def container_equivalent_ml(monkeypatch):
    """The image is lexicon-only (D-16): no flashtext, VADER or transformers."""
    import services.safety_service.src.ml.keyword_detector as kd
    import services.safety_service.src.ml.sentiment_analyzer as sa
    monkeypatch.setattr(kd, "FLASHTEXT_AVAILABLE", False, raising=False)
    monkeypatch.setattr(sa, "VADER_AVAILABLE", False, raising=False)
    monkeypatch.setattr(sa, "TRANSFORMERS_AVAILABLE", False, raising=False)


def hist(minutes, **overrides):
    return {"previous_crisis_events": 1, "recent_escalation": True, "last_crisis_level": "CRITICAL",
            "last_crisis_time": (datetime.now(UTC) - timedelta(minutes=minutes)).isoformat(), **overrides}


async def _level(text, history=None):
    return (await build_crisis_detector().detect(text, user_risk_history=history)).crisis_level


async def test_mvp_090_recent_crisis_never_dilutes():
    after, fresh = await _level(HIGH_TEXT, hist(5)), await _level(HIGH_TEXT)
    assert level_rank(after) >= level_rank(fresh) >= level_rank(L.HIGH)


async def test_mvp_090_watch_raises_low_to_elevated():
    assert await _level(LOW_TEXT) == L.LOW
    result = await build_crisis_detector().detect(LOW_TEXT, user_risk_history=hist(5))
    assert (result.crisis_level, result.risk_score) == (L.ELEVATED, Decimal("0.5"))
    assert result.unreliable_sources == ["history"] and result.detection_layers_triggered == [1]


async def test_mvp_090_history_expires_after_the_watch_window():
    assert await _level(LOW_TEXT, hist(120)) == await _level(LOW_TEXT) == L.LOW


async def test_mvp_090_the_watch_window_is_configurable(monkeypatch):
    monkeypatch.setenv("CRISIS_WATCH_SECONDS", "10800")
    assert await _level(LOW_TEXT, hist(120)) == L.ELEVATED


async def test_mvp_090_history_alone_is_no_signal():
    assert await _level("Thanks, that helps", hist(5)) == L.NONE


@pytest.mark.parametrize("level,expected", [
    ("HIGH", L.ELEVATED), ("severe", L.ELEVATED), ("ELEVATED", L.LOW), ("nonsense", L.LOW), (None, L.LOW), (7, L.LOW)])
async def test_mvp_090_only_a_high_or_critical_crisis_starts_the_watch(level, expected):
    assert await _level(LOW_TEXT, hist(5, last_crisis_level=level)) == expected


@pytest.mark.parametrize("time", [
    None, "", "yesterday", 1767225600, ["x"], "2026-13-45T00:00:00", "9999-12-31T23:59:59-23:59", "9999-12-31T23:59:59"],
    ids=["none", "blank", "words", "number", "list", "bad-date", "future-aware", "future-naive"])
async def test_mvp_090_an_unusable_crisis_time_counts_as_recent(time):
    """/detect-crisis takes the history from the request body: a bad time must not raise, nor end the watch."""
    assert await _level(LOW_TEXT, hist(5, last_crisis_time=time)) == L.ELEVATED


async def test_mvp_090_a_missing_crisis_time_counts_as_recent():
    assert await _level(LOW_TEXT, {"last_crisis_level": "HIGH"}) == L.ELEVATED


async def test_mvp_090_a_naive_time_is_read_as_utc():
    def naive(minutes):
        return (datetime.now(UTC) - timedelta(minutes=minutes)).replace(tzinfo=None).isoformat()
    assert await _level(LOW_TEXT, hist(5, last_crisis_time=naive(5))) == L.ELEVATED
    assert await _level(LOW_TEXT, hist(5, last_crisis_time=naive(120))) == L.LOW


async def test_mvp_090_the_service_feeds_the_watch_with_its_own_history():
    from uuid import uuid4

    from services.safety_service.src.domain.service import SafetyService

    service, user_id = SafetyService(crisis_detector=build_crisis_detector()), uuid4()
    levels = [(await service.check_safety(user_id, None, text, "pre_check")).crisis_level
              for text in (LOW_TEXT, HIGH_TEXT, LOW_TEXT)]
    assert levels == [L.LOW, L.HIGH, L.ELEVATED]
