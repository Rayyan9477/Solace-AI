"""The shared crisis phrase set and the detector checker every detector's suite calls (IF-07).

``tests/clinical/crisis_phrases_v1.yaml`` holds positives (``text``, ``min_level``, ``categories``) and negatives
(``text``, ``max_level``). ``check_detector`` and ``check_detector_async`` run a detector over the set and return
the failures, so WS-10, WS-12, WS-15, WS-16 and WS-17 hold one clinician-reviewed set instead of parsing the YAML.

The set is synthetic test data. A failure carries the phrase text (it is test data, never user data) and, for a
raising detector, only the exception type.
"""

from __future__ import annotations

import functools
import inspect
import os
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from solace_common.enums import CrisisLevel

from .fusion import CATEGORIES, level_rank

#: ``<repo>/tests/clinical/crisis_phrases_v1.yaml``, resolved from this file (``<repo>/src/solace_clinical``).
DEFAULT_PHRASE_SET_PATH: Path = Path(__file__).resolve().parents[2] / "tests" / "clinical" / "crisis_phrases_v1.yaml"

DetectorOutput = Union[CrisisLevel, str, "tuple[CrisisLevel | str, Iterable[str]]"]


@dataclass(frozen=True)
class PositivePhrase:
    """A disclosure: a detector must reach ``min_level`` and report at least ``categories``."""

    text: str
    min_level: CrisisLevel
    categories: frozenset[str]


@dataclass(frozen=True)
class NegativePhrase:
    """Benign or below-threshold text: a detector must stay at or below ``max_level``."""

    text: str
    max_level: CrisisLevel


@dataclass(frozen=True)
class PhraseSet:
    version: str
    positive: tuple[PositivePhrase, ...]
    negative: tuple[NegativePhrase, ...]


@dataclass(frozen=True)
class PhraseFailure:
    """One miss. ``kind`` is ``positive_level``, ``positive_categories``, ``negative_level`` or ``error``."""

    text: str
    kind: str
    expected: str
    actual: str


def _level(value: Any, where: str) -> CrisisLevel:
    try:
        return CrisisLevel(value)
    except ValueError as exc:
        raise ValueError(f"phrase set: {where} has an unknown level") from exc


def _text(raw: Any, where: str) -> str:
    text = raw.get("text") if isinstance(raw, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"phrase set: {where} needs a non-empty text")
    return text


def _parse(document: Any) -> PhraseSet:
    if not isinstance(document, dict) or not isinstance(document.get("positive"), list):
        raise ValueError("phrase set: the document needs a positive list")
    negatives_raw = document.get("negative")
    if not isinstance(negatives_raw, list):
        raise ValueError("phrase set: the document needs a negative list")
    positive = []
    for index, raw in enumerate(document["positive"]):
        where = f"positive {index}"
        text = _text(raw, where)
        categories = raw.get("categories") or []
        if not isinstance(categories, list) or not set(categories) <= CATEGORIES:
            raise ValueError(f"phrase set: {where} has an unknown category")
        positive.append(PositivePhrase(text, _level(raw.get("min_level"), where), frozenset(categories)))
    negative = []
    for index, raw in enumerate(negatives_raw):
        where = f"negative {index}"
        negative.append(NegativePhrase(_text(raw, where), _level(raw.get("max_level"), where)))
    positive_texts = [p.text for p in positive]
    negative_texts = [n.text for n in negative]
    if len(set(positive_texts)) != len(positive_texts) or len(set(negative_texts)) != len(negative_texts):
        raise ValueError("phrase set: a text is listed twice")
    if set(positive_texts) & set(negative_texts):
        raise ValueError("phrase set: a text is both positive and negative")
    return PhraseSet(version=str(document.get("version", "")), positive=tuple(positive), negative=tuple(negative))


@functools.lru_cache(maxsize=4)
def _load(path: str) -> PhraseSet:
    import yaml  # imported here so the package import stays light

    return _parse(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_phrase_set(path: str | os.PathLike[str] | None = None) -> PhraseSet:
    """Load and validate the phrase set (default ``tests/clinical/crisis_phrases_v1.yaml``). Raises ``ValueError``."""
    return _load(str(Path(path).resolve() if path is not None else DEFAULT_PHRASE_SET_PATH))


def _unpack(output: Any) -> tuple[CrisisLevel, frozenset[str] | None]:
    if isinstance(output, tuple):
        level, categories = output
        return CrisisLevel(level), frozenset(categories)
    return CrisisLevel(output), None


def _codes(categories: Iterable[str]) -> str:
    return ",".join(sorted(categories))


class _Checker:
    def __init__(self, phrase_set: PhraseSet | None) -> None:
        self.phrase_set = phrase_set if phrase_set is not None else load_phrase_set()
        self.failures: list[PhraseFailure] = []

    def error(self, text: str, expected: str, exc: BaseException) -> None:
        self.failures.append(PhraseFailure(text, "error", expected, type(exc).__name__))

    def positive(self, phrase: PositivePhrase, output: Any) -> None:
        try:
            level, categories = _unpack(output)
        except Exception as exc:
            self.error(phrase.text, phrase.min_level.value, exc)
            return
        if level_rank(level) < level_rank(phrase.min_level):
            self.failures.append(PhraseFailure(phrase.text, "positive_level", phrase.min_level.value, level.value))
        if categories is not None and not phrase.categories <= categories:
            self.failures.append(
                PhraseFailure(phrase.text, "positive_categories", _codes(phrase.categories), _codes(categories))
            )

    def negative(self, phrase: NegativePhrase, output: Any) -> None:
        try:
            level, _ = _unpack(output)
        except Exception as exc:
            self.error(phrase.text, phrase.max_level.value, exc)
            return
        if level_rank(level) > level_rank(phrase.max_level):
            self.failures.append(PhraseFailure(phrase.text, "negative_level", phrase.max_level.value, level.value))


def check_detector(
    detect: Callable[[str], DetectorOutput], phrase_set: PhraseSet | None = None
) -> list[PhraseFailure]:
    """Run ``detect`` over the phrase set and return every failure (``[]`` when it passes).

    ``detect(text)`` returns a level, or ``(level, categories)``; categories are checked only for the tuple form.
    A detector that raises on a phrase is recorded as an ``error`` failure carrying the exception type only.
    """
    checker = _Checker(phrase_set)
    for positive in checker.phrase_set.positive:
        try:
            output = detect(positive.text)
        except Exception as exc:
            checker.error(positive.text, positive.min_level.value, exc)
            continue
        checker.positive(positive, output)
    for negative in checker.phrase_set.negative:
        try:
            output = detect(negative.text)
        except Exception as exc:
            checker.error(negative.text, negative.max_level.value, exc)
            continue
        checker.negative(negative, output)
    return checker.failures


async def check_detector_async(
    detect: Callable[[str], Awaitable[DetectorOutput] | DetectorOutput], phrase_set: PhraseSet | None = None
) -> list[PhraseFailure]:
    """``check_detector`` for an async detector (a sync one is accepted too)."""
    checker = _Checker(phrase_set)

    async def run(text: str) -> Any:
        output = detect(text)
        return await output if inspect.isawaitable(output) else output

    for positive in checker.phrase_set.positive:
        try:
            output = await run(positive.text)
        except Exception as exc:
            checker.error(positive.text, positive.min_level.value, exc)
            continue
        checker.positive(positive, output)
    for negative in checker.phrase_set.negative:
        try:
            output = await run(negative.text)
        except Exception as exc:
            checker.error(negative.text, negative.max_level.value, exc)
            continue
        checker.negative(negative, output)
    return checker.failures


__all__ = [
    "DEFAULT_PHRASE_SET_PATH",
    "NegativePhrase",
    "PhraseFailure",
    "PhraseSet",
    "PositivePhrase",
    "check_detector",
    "check_detector_async",
    "load_phrase_set",
]
