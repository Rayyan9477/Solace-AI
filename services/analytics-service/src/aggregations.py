"""
Solace-AI Analytics Service - Metrics Aggregation.

Time-series aggregation engine for real-time and historical analytics.
Supports multiple aggregation windows and metric types.

Architecture Layer: Domain
Principles: Strategy Pattern, Immutable Data, Thread-Safe Aggregations
"""
from __future__ import annotations

import asyncio
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Generic, TypeVar
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict
import structlog

logger = structlog.get_logger(__name__)

T = TypeVar("T")

# A producer clock this far ahead is ordinary skew; further ahead is counted as clamped.
_MAX_CLOCK_SKEW = timedelta(minutes=5)

# Every label of a record whose label set came after the limit of its metric.
_OTHER_LABEL = "other"


def as_utc(dt: datetime) -> datetime:
    """Read a naive datetime as UTC and convert an aware one to UTC."""
    if dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    try:
        return dt.astimezone(timezone.utc)
    except OverflowError:
        # Only the first and last day of the calendar can leave it by conversion.
        bound = datetime.min if dt.year == 1 else datetime.max
        return bound.replace(tzinfo=timezone.utc)


class AggregationWindow(str, Enum):
    """Time windows for metric aggregation."""
    MINUTE = "minute"
    HOUR = "hour"
    DAY = "day"
    WEEK = "week"
    MONTH = "month"


# Coarseness ordering: a query at a coarser window can roll up finer stored buckets,
# but a coarse stored bucket cannot be split into finer query windows.
_GRANULARITY_RANK: dict["AggregationWindow", int] = {
    AggregationWindow.MINUTE: 0,
    AggregationWindow.HOUR: 1,
    AggregationWindow.DAY: 2,
    AggregationWindow.WEEK: 3,
    AggregationWindow.MONTH: 4,
}


class MetricType(str, Enum):
    """Types of metrics tracked."""
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    RATE = "rate"


@dataclass(frozen=True)
class TimeWindow:
    """Immutable time window for aggregation."""
    start: datetime
    end: datetime
    window_type: AggregationWindow

    @classmethod
    def for_minute(cls, dt: datetime) -> TimeWindow:
        """Create minute window containing given datetime."""
        start = dt.replace(second=0, microsecond=0)
        return cls(start=start, end=start + timedelta(minutes=1), window_type=AggregationWindow.MINUTE)

    @classmethod
    def for_hour(cls, dt: datetime) -> TimeWindow:
        """Create hour window containing given datetime."""
        start = dt.replace(minute=0, second=0, microsecond=0)
        return cls(start=start, end=start + timedelta(hours=1), window_type=AggregationWindow.HOUR)

    @classmethod
    def for_day(cls, dt: datetime) -> TimeWindow:
        """Create day window containing given datetime."""
        start = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        return cls(start=start, end=start + timedelta(days=1), window_type=AggregationWindow.DAY)

    def contains(self, dt: datetime) -> bool:
        """Check if datetime falls within this window."""
        return self.start <= dt < self.end

    def to_key(self) -> str:
        """Generate unique key for this window."""
        return f"{self.window_type.value}:{self.start.isoformat()}"


class MetricValue(BaseModel):
    """Value container for a single metric data point."""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    value: Decimal
    labels: dict[str, str] = Field(default_factory=dict)
    model_config = ConfigDict(frozen=True)


class AggregatedMetric(BaseModel):
    """Aggregated metric over a time window."""
    metric_name: str
    window: AggregationWindow
    window_start: datetime
    window_end: datetime
    count: int = Field(ge=0)
    sum_value: Decimal = Field(default=Decimal("0"))
    min_value: Decimal | None = None
    max_value: Decimal | None = None
    avg_value: Decimal | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    model_config = ConfigDict(frozen=True)

    @property
    def computed_avg(self) -> Decimal | None:
        """Compute average from sum and count."""
        if self.count == 0:
            return None
        return self.sum_value / Decimal(self.count)


@dataclass
class MetricBucket:
    """Mutable bucket for collecting metrics within a window."""
    metric_name: str
    window: TimeWindow
    labels: dict[str, str] = field(default_factory=dict)
    count: int = 0
    sum_value: Decimal = field(default_factory=lambda: Decimal("0"))
    min_value: Decimal | None = None
    max_value: Decimal | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    async def add(self, value: Decimal) -> None:
        """Add a value to the bucket."""
        async with self._lock:
            self.count += 1
            self.sum_value += value
            self.min_value = value if self.min_value is None else min(self.min_value, value)
            self.max_value = value if self.max_value is None else max(self.max_value, value)

    def merge(self, other: MetricBucket) -> None:
        """Fold the values of a finer bucket with the same labels into this one."""
        self.count += other.count
        self.sum_value += other.sum_value
        if other.min_value is not None:
            self.min_value = other.min_value if self.min_value is None else min(self.min_value, other.min_value)
        if other.max_value is not None:
            self.max_value = other.max_value if self.max_value is None else max(self.max_value, other.max_value)

    def to_aggregated(self) -> AggregatedMetric:
        """Convert bucket to immutable aggregated metric."""
        return AggregatedMetric(
            metric_name=self.metric_name,
            window=self.window.window_type,
            window_start=self.window.start,
            window_end=self.window.end,
            count=self.count,
            sum_value=self.sum_value,
            min_value=self.min_value,
            max_value=self.max_value,
            avg_value=self.sum_value / Decimal(self.count) if self.count > 0 else None,
            labels=self.labels,
        )


@dataclass
class _RollupAccumulator:
    """Accumulates finer-grained buckets into a single coarser query window.

    Used by MetricsStore.get_aggregated to answer HOUR/DAY queries from MINUTE
    buckets while preserving per-label-set breakdowns.
    """
    window: TimeWindow
    labels: dict[str, str]
    count: int = 0
    sum_value: Decimal = field(default_factory=lambda: Decimal("0"))
    min_value: Decimal | None = None
    max_value: Decimal | None = None

    def merge(self, bucket: MetricBucket) -> None:
        """Fold one finer-grained bucket into this accumulator."""
        self.count += bucket.count
        self.sum_value += bucket.sum_value
        if bucket.min_value is not None:
            self.min_value = (
                bucket.min_value if self.min_value is None
                else min(self.min_value, bucket.min_value)
            )
        if bucket.max_value is not None:
            self.max_value = (
                bucket.max_value if self.max_value is None
                else max(self.max_value, bucket.max_value)
            )

    def to_aggregated(self, metric_name: str, window_type: AggregationWindow) -> AggregatedMetric:
        """Materialize the rolled-up window as an immutable AggregatedMetric."""
        return AggregatedMetric(
            metric_name=metric_name,
            window=window_type,
            window_start=self.window.start,
            window_end=self.window.end,
            count=self.count,
            sum_value=self.sum_value,
            min_value=self.min_value,
            max_value=self.max_value,
            avg_value=self.sum_value / Decimal(self.count) if self.count > 0 else None,
            labels=self.labels,
        )


class MetricAggregator(ABC, Generic[T]):
    """Abstract base for metric aggregation strategies."""

    @abstractmethod
    async def aggregate(self, values: list[T]) -> Decimal:
        """Aggregate values into a single metric."""


class CountAggregator(MetricAggregator[Any]):
    """Count the number of values."""

    async def aggregate(self, values: list[Any]) -> Decimal:
        return Decimal(len(values))


class SumAggregator(MetricAggregator[Decimal]):
    """Sum all values."""

    async def aggregate(self, values: list[Decimal]) -> Decimal:
        return sum(values, Decimal("0"))


class AverageAggregator(MetricAggregator[Decimal]):
    """Calculate average of values."""

    async def aggregate(self, values: list[Decimal]) -> Decimal:
        if not values:
            return Decimal("0")
        return sum(values, Decimal("0")) / Decimal(len(values))


class PercentileAggregator(MetricAggregator[Decimal]):
    """Calculate percentile of values."""

    def __init__(self, percentile: int = 95) -> None:
        self.percentile = percentile

    async def aggregate(self, values: list[Decimal]) -> Decimal:
        if not values:
            return Decimal("0")
        sorted_values = sorted(values)
        # Nearest-rank percentile: ceil(P/100 * N) clamped to valid range
        index = min(math.ceil(self.percentile / 100 * len(sorted_values)), len(sorted_values)) - 1
        return sorted_values[max(index, 0)]


class MetricsStore:
    """In-memory metrics store with time-based windowing.

    Records are kept for `retention_hours`. Minute buckets older than `minute_resolution_hours`
    are folded into hour buckets, so each value lives in exactly one bucket and MINUTE queries
    cover the recent hours only. Both limits are rounded down to a whole hour, so an hour is
    kept, folded or removed as one piece. The window cap applies to each label set of a metric;
    records of label sets over `max_label_sets_per_metric` are counted together as "other".
    """

    def __init__(
        self,
        max_windows_per_metric: int = 1000,
        retention_hours: int = 168,
        minute_resolution_hours: int = 2,
        max_label_sets_per_metric: int = 100,
    ) -> None:
        self.started_at = datetime.now(timezone.utc)
        self.retention_hours = retention_hours
        self._minute_resolution_hours = minute_resolution_hours
        # End of the newest window that the cap removed: coverage cannot start before it.
        self._capped_until = self.started_at
        self._compacted_at: dict[str, datetime] = {}
        self._buckets: dict[str, dict[str, MetricBucket]] = defaultdict(dict)
        # Bucket keys by metric and label set, so a new window does not walk the whole metric.
        self._label_sets: dict[str, dict[str, set[str]]] = defaultdict(dict)
        self._max_windows = max_windows_per_metric
        self._max_label_sets = max_label_sets_per_metric
        self._lock = asyncio.Lock()
        self._stats = {
            "total_records": 0,
            "metrics_tracked": 0,
            "records_dropped": 0,
            "records_evicted": 0,
            "records_clamped": 0,
            "records_relabelled": 0,
        }
        logger.info("metrics_store_initialized", max_windows=max_windows_per_metric)

    async def record(
        self,
        metric_name: str,
        value: Decimal,
        timestamp: datetime | None = None,
        labels: dict[str, str] | None = None,
        window_type: AggregationWindow = AggregationWindow.MINUTE,
    ) -> None:
        """Record a metric value at the time it happened (naive means UTC).

        A time in the future is read as now: its window would be hidden from queries that
        end now, and would push real windows out of the store. A record older than the
        retention, or than every kept window of a full label set, is dropped and counted.
        """
        now = datetime.now(timezone.utc)
        ts = as_utc(timestamp) if timestamp else now
        if ts > now:
            if ts - now > _MAX_CLOCK_SKEW:
                self._stats["records_clamped"] += 1
                logger.warning("metric_time_in_future", metric_name=metric_name)
            ts = now
        labels = dict(labels or {})
        if ts < self._retained_from(now):
            self._drop(metric_name)
            return

        window = self._create_window(ts, window_type)
        if window.window_type == AggregationWindow.MINUTE and ts < self._minutes_from(now):
            window = TimeWindow.for_hour(ts)

        async with self._lock:
            if metric_name not in self._buckets:
                self._buckets[metric_name] = {}
                self._stats["metrics_tracked"] += 1
            self._compact(metric_name, now)

            labels = self._admit_labels(metric_name, labels)
            bucket_key = self._open_bucket(metric_name, window, labels)
            self._prune_old_windows(metric_name, self._labels_key(labels))

            bucket = self._buckets[metric_name].get(bucket_key)
            if bucket is None:
                self._drop(metric_name)
                return
            # Inside the store lock: a compaction must not remove the bucket before the add.
            await bucket.add(value)
            self._stats["total_records"] += 1

    async def record_counter(
        self, metric_name: str, labels: dict[str, str] | None = None, timestamp: datetime | None = None
    ) -> None:
        """Increment a counter metric."""
        await self.record(metric_name, Decimal("1"), timestamp=timestamp, labels=labels)

    async def record_gauge(
        self,
        metric_name: str,
        value: Decimal,
        labels: dict[str, str] | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """Record a gauge metric value."""
        await self.record(metric_name, value, timestamp=timestamp, labels=labels)

    async def record_timing(
        self,
        metric_name: str,
        duration_ms: int,
        labels: dict[str, str] | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """Record a timing metric in milliseconds."""
        await self.record(metric_name, Decimal(duration_ms), timestamp=timestamp, labels=labels)

    async def get_aggregated(
        self,
        metric_name: str,
        window_type: AggregationWindow = AggregationWindow.HOUR,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        labels: dict[str, str] | None = None,
    ) -> list[AggregatedMetric]:
        """Get aggregated metrics for a time range.

        Metrics are recorded into MINUTE buckets by default, but reports query at
        HOUR/DAY granularity. Rather than drop everything (which previously made all
        reports read zero), roll finer-grained stored buckets up into the requested
        window, grouped by (window, labels) so per-label breakdowns survive. Buckets
        stored coarser than the requested window cannot be split and are skipped, so
        MINUTE queries cover the last `minute_resolution_hours` only. A bucket that
        overlaps the range is counted whole: `counted_period` gives the period.
        """
        if metric_name not in self._buckets:
            return []
        self._compact(metric_name, datetime.now(timezone.utc))

        end_time = as_utc(end_time) if end_time else datetime.now(timezone.utc)
        start_time = as_utc(start_time) if start_time else end_time - timedelta(hours=24)
        requested_rank = _GRANULARITY_RANK[window_type]

        rollups: dict[tuple[datetime, str], _RollupAccumulator] = {}
        for bucket in self._buckets[metric_name].values():
            if bucket.window.end <= start_time or bucket.window.start >= end_time:
                continue
            if labels and not self._labels_match(bucket.labels, labels):
                continue
            if _GRANULARITY_RANK[bucket.window.window_type] > requested_rank:
                continue

            target = self._create_window(bucket.window.start, window_type)
            key = (target.start, self._labels_key(bucket.labels))
            acc = rollups.get(key)
            if acc is None:
                acc = _RollupAccumulator(window=target, labels=dict(bucket.labels))
                rollups[key] = acc
            acc.merge(bucket)

        return sorted(
            (acc.to_aggregated(metric_name, window_type) for acc in rollups.values()),
            key=lambda m: m.window_start,
        )

    async def get_latest(
        self, metric_name: str, labels: dict[str, str] | None = None
    ) -> AggregatedMetric | None:
        """Get the most recent aggregated metric."""
        metrics = await self.get_aggregated(metric_name, labels=labels)
        return metrics[-1] if metrics else None

    async def get_metric_names(self) -> list[str]:
        """Get all tracked metric names."""
        return list(self._buckets.keys())

    async def get_statistics(self) -> dict[str, Any]:
        """Get store statistics."""
        now = datetime.now(timezone.utc)
        for metric_name in self._buckets:
            self._compact(metric_name, now)
        return {
            **self._stats,
            "buckets_by_metric": {k: len(v) for k, v in self._buckets.items()},
        }

    def _create_window(self, dt: datetime, window_type: AggregationWindow) -> TimeWindow:
        """Create appropriate time window for datetime."""
        if window_type == AggregationWindow.MINUTE:
            return TimeWindow.for_minute(dt)
        elif window_type == AggregationWindow.HOUR:
            return TimeWindow.for_hour(dt)
        else:
            return TimeWindow.for_day(dt)

    def _labels_key(self, labels: dict[str, str]) -> str:
        """Generate key from labels dict."""
        if not labels:
            return ""
        return "|".join(f"{k}={v}" for k, v in sorted(labels.items()))

    def _labels_match(self, bucket_labels: dict[str, str], filter_labels: dict[str, str]) -> bool:
        """Check if bucket labels match filter."""
        return all(bucket_labels.get(k) == v for k, v in filter_labels.items())

    def coverage_start(self, window_type: AggregationWindow = AggregationWindow.HOUR) -> datetime:
        """The earliest time from which a query at this window still finds what the store was given.

        The later of the process start, the retention limit and the last window the cap removed.
        A MINUTE query also misses everything that is kept as hours.
        """
        now = datetime.now(timezone.utc)
        return max(self.started_at, self._readable_from(window_type, now), self._capped_until)

    def counted_period(
        self, start: datetime, end: datetime, window_type: AggregationWindow = AggregationWindow.HOUR
    ) -> tuple[datetime, datetime]:
        """The part of the asked range that a query at this window reads, rounded out to the stored windows.

        Stored windows are always counted whole: an edge is exact to the minute where minutes are
        kept, and to the hour before that. A range that reads nothing gives an empty period.
        """
        now = datetime.now(timezone.utc)
        readable_from = self._readable_from(window_type, now)
        start, end = (max(as_utc(edge), readable_from) for edge in (start, end))
        if start >= self._stored_window(now, now).end:
            return now, now
        first, last = (self._stored_window(min(edge, now), now) for edge in (start, end))
        counted_to = min(last.start if last.start == end else last.end, now)
        return first.start, max(first.start, counted_to)

    def _readable_from(self, window_type: AggregationWindow, now: datetime) -> datetime:
        """The oldest time that a query at this window can read; a MINUTE query skips the hour windows."""
        retained_from = self._retained_from(now)
        return max(retained_from, self._minutes_from(now)) if window_type == AggregationWindow.MINUTE else retained_from

    def _stored_window(self, dt: datetime, now: datetime) -> TimeWindow:
        """The window that keeps the records of this time."""
        return TimeWindow.for_minute(dt) if dt >= self._minutes_from(now) else TimeWindow.for_hour(dt)

    def _drop(self, metric_name: str) -> None:
        """Count a record the store refuses."""
        self._stats["records_dropped"] += 1
        logger.warning("metric_record_dropped", metric_name=metric_name)

    def _retained_from(self, now: datetime) -> datetime:
        """Records before this time are refused, and windows that end by it are removed."""
        return TimeWindow.for_hour(now).start - timedelta(hours=self.retention_hours)

    def _minutes_from(self, now: datetime) -> datetime:
        """Records before this time are kept as hours."""
        return TimeWindow.for_hour(now).start - timedelta(hours=self._minute_resolution_hours)

    def _admit_labels(self, metric_name: str, labels: dict[str, str]) -> dict[str, str]:
        """The labels to store: a new set over the limit is counted with the others, not lost.

        Some labels are free strings of a producer, and each set holds its own windows.
        """
        label_sets = self._label_sets[metric_name]
        if len(label_sets) < self._max_label_sets or self._labels_key(labels) in label_sets:
            return labels
        self._stats["records_relabelled"] += 1
        other = dict.fromkeys(labels, _OTHER_LABEL)
        if self._labels_key(other) not in label_sets:
            logger.warning("metric_label_sets_full", metric_name=metric_name, limit=self._max_label_sets)
        return other

    def _open_bucket(self, metric_name: str, window: TimeWindow, labels: dict[str, str]) -> str:
        """Create the bucket of a window and label set if it is missing, and return its key."""
        labels_key = self._labels_key(labels)
        key = f"{metric_name}:{window.to_key()}:{labels_key}"
        if key not in self._buckets[metric_name]:
            self._buckets[metric_name][key] = MetricBucket(metric_name=metric_name, window=window, labels=labels)
            self._label_sets[metric_name].setdefault(labels_key, set()).add(key)
        return key

    def _remove_bucket(self, metric_name: str, key: str) -> MetricBucket:
        """Take a bucket out; a label set without buckets gives its place back."""
        bucket = self._buckets[metric_name].pop(key)
        labels_key = self._labels_key(bucket.labels)
        keys = self._label_sets[metric_name][labels_key]
        keys.discard(key)
        if not keys:
            del self._label_sets[metric_name][labels_key]
        return bucket

    def stored_labels(self, metric_name: str, labels: dict[str, str]) -> dict[str, str]:
        """The labels that a record just made with ``labels`` is counted under: its own, or "other" for all of them."""
        own = self._labels_key(labels) in self._label_sets.get(metric_name, {})
        return labels if own else dict.fromkeys(labels, _OTHER_LABEL)

    def find_bucket(self, metric_name: str, labels: dict[str, str], at: datetime) -> str | None:
        """The key of the bucket that counts the records of this time under these stored labels, minute or hour."""
        keys = self._label_sets.get(metric_name, {}).get(self._labels_key(labels), ())
        return next((key for key in keys if self._buckets[metric_name][key].window.contains(at)), None)

    def remove_count(self, metric_name: str, labels: dict[str, str], at: datetime) -> None:
        """Take one count of a counter out again. Nothing happens when its window has already left the store."""
        key = self.find_bucket(metric_name, labels, at)
        if key is None:
            return
        bucket = self._buckets[metric_name][key]
        bucket.count -= 1
        bucket.sum_value -= 1  # every value of a counter is 1
        if not bucket.count:
            self._remove_bucket(metric_name, key)
        self._stats["records_evicted"] += 1  # it stays total_records minus what the store holds

    def _compact(self, metric_name: str, now: datetime) -> None:
        """Expire windows past retention and fold old minute windows into hour windows.

        Both limits move on the whole hour, so one pass per metric per hour is enough.
        """
        hour = TimeWindow.for_hour(now).start
        if self._compacted_at.get(metric_name) == hour:
            return
        self._compacted_at[metric_name] = hour
        retained_from, minutes_from = self._retained_from(now), self._minutes_from(now)
        buckets = self._buckets[metric_name]
        for key, bucket in list(buckets.items()):
            if bucket.window.end <= retained_from:
                self._stats["records_evicted"] += self._remove_bucket(metric_name, key).count
            elif bucket.window.window_type == AggregationWindow.MINUTE and bucket.window.end <= minutes_from:
                hour_key = self._open_bucket(metric_name, TimeWindow.for_hour(bucket.window.start), bucket.labels)
                buckets[hour_key].merge(self._remove_bucket(metric_name, key))

    def _prune_old_windows(self, metric_name: str, labels_key: str) -> None:
        """Remove the oldest windows of a label set over the cap, and count their records.

        `total_records` minus `records_evicted` is what the store still holds.
        """
        buckets = self._buckets[metric_name]
        keys = self._label_sets[metric_name][labels_key]
        while len(keys) > self._max_windows:
            removed = self._remove_bucket(metric_name, min(keys, key=lambda k: buckets[k].window.start))
            self._stats["records_evicted"] += removed.count
            # An empty one is the window of a late record that is now refused.
            self._capped_until = max(self._capped_until, removed.window.end)


class AnalyticsAggregator:
    """High-level analytics aggregation service."""

    def __init__(self, store: MetricsStore | None = None) -> None:
        self._store = store or MetricsStore()
        self._event_counts: dict[str, int] = defaultdict(int)
        self._lock = asyncio.Lock()
        logger.info("analytics_aggregator_initialized")

    @property
    def store(self) -> MetricsStore:
        """Get underlying metrics store."""
        return self._store

    async def track_session_event(
        self,
        event_type: str,
        user_id: UUID,
        session_id: UUID | None,
        metadata: dict[str, Any],
        timestamp: datetime | None = None,
    ) -> None:
        """Track a session-related event."""
        labels = {"event_type": event_type}
        await self._store.record_counter(f"events.{event_type}", labels=labels, timestamp=timestamp)

        async with self._lock:
            self._event_counts[event_type] += 1

        if "duration_seconds" in metadata:
            await self._store.record_timing(
                "session.duration_ms",
                int(metadata["duration_seconds"] * 1000),
                labels={"event_type": event_type},
                timestamp=timestamp,
            )

        if "generation_time_ms" in metadata:
            await self._store.record_timing(
                "response.generation_time_ms",
                metadata["generation_time_ms"],
                labels={"model": metadata.get("model_used", "unknown")},
                timestamp=timestamp,
            )

        logger.debug("session_event_tracked", event_type=event_type, user_id=str(user_id))

    async def track_safety_assessment(
        self, risk_level: str, detection_layer: int, timestamp: datetime | None = None
    ) -> None:
        """Count one completed safety assessment (canonical: safety.assessment.completed).

        Each metric is counted from its OWN canonical event so a single incident — which
        emits BOTH an assessment.completed and a crisis.detected — is not double-counted.
        """
        labels = {"risk_level": risk_level, "detection_layer": str(detection_layer)}
        await self._store.record_counter("safety.assessments", labels=labels, timestamp=timestamp)
        logger.info("safety_assessment_tracked", risk_level=risk_level, detection_layer=detection_layer)

    async def track_crisis_event(
        self, crisis_level: str, detection_layer: int, timestamp: datetime | None = None
    ) -> None:
        """Count one detected crisis (canonical: safety.crisis.detected)."""
        labels = {"risk_level": crisis_level, "detection_layer": str(detection_layer)}
        await self._store.record_counter("safety.crisis_events", labels=labels, timestamp=timestamp)
        logger.info("crisis_event_tracked", crisis_level=crisis_level, detection_layer=detection_layer)

    async def track_escalation(
        self, priority: str = "unknown", crisis_level: str | None = None, timestamp: datetime | None = None
    ) -> None:
        """Count one triggered escalation (canonical: safety.escalation.triggered).

        This is the AUTHORITATIVE "an escalation was actually triggered" signal — emitted
        by both auto-escalation (_trigger_auto_escalation -> escalate) and the /escalate
        endpoint — so the compliance report's escalation_rate reflects real clinician
        alerts, NOT the crisis event's requires_escalation *recommendation* (which would
        both under-count direct escalations and over-count when auto-escalation is off).

        The escalation event has no crisis level, so ``risk_level`` is a label only when one is given.
        """
        labels = {"priority": priority}
        if crisis_level is not None:
            labels["risk_level"] = crisis_level
        await self._store.record_counter("safety.escalations", labels=labels, timestamp=timestamp)
        logger.info("escalation_tracked", priority=priority, crisis_level=crisis_level)

    async def track_therapy_session_started(self, timestamp: datetime | None = None) -> None:
        """Count one started therapy session (canonical: therapy.session.started)."""
        await self._store.record_counter("therapy.sessions_started", timestamp=timestamp)

    async def track_therapy_event(
        self,
        modality: str,
        technique: str,
        engagement_score: Decimal | None,
        timestamp: datetime | None = None,
    ) -> None:
        """Count one delivered intervention (canonical: therapy.intervention.delivered)."""
        labels = {"modality": modality, "technique": technique}
        await self._store.record_counter("therapy.interventions", labels=labels, timestamp=timestamp)

        if engagement_score is not None:
            await self._store.record_gauge(
                "therapy.engagement_score", engagement_score, labels=labels, timestamp=timestamp
            )

    async def track_diagnosis_event(
        self,
        assessment_type: str,
        severity: str,
        stepped_care_level: int,
        timestamp: datetime | None = None,
    ) -> None:
        """Track a diagnosis-related event."""
        labels = {"assessment_type": assessment_type, "severity": severity}
        await self._store.record_counter("diagnosis.assessments", labels=labels, timestamp=timestamp)
        await self._store.record_gauge(
            "diagnosis.stepped_care_level",
            Decimal(stepped_care_level),
            labels={"assessment_type": assessment_type},
            timestamp=timestamp,
        )

    async def get_event_summary(self) -> dict[str, int]:
        """Session, memory and personality events by type, by arrival since the process started: no period."""
        async with self._lock:
            return dict(self._event_counts)

    async def get_dashboard_metrics(self) -> dict[str, Any]:
        """Get metrics for analytics dashboard."""
        now = datetime.now(timezone.utc)
        hour_ago = now - timedelta(hours=1)
        day_ago = now - timedelta(days=1)

        session_metrics = await self._store.get_aggregated(
            "events.session.started", start_time=hour_ago
        )
        safety_metrics = await self._store.get_aggregated(
            "safety.assessments", start_time=hour_ago
        )
        crisis_metrics = await self._store.get_aggregated(
            "safety.crisis_events", start_time=day_ago
        )

        return {
            "sessions_last_hour": sum(m.count for m in session_metrics),
            "safety_checks_last_hour": sum(m.count for m in safety_metrics),
            "crisis_events_last_24h": sum(m.count for m in crisis_metrics),
            "event_totals": await self.get_event_summary(),
            "coverage_start": self._store.coverage_start().isoformat(),
            # The first hour of the day is counted whole, so the figure can cover up to 59 minutes more.
            "crisis_events_counted_from": self._store.counted_period(day_ago, now)[0].isoformat(),
            "generated_at": now.isoformat(),
        }
