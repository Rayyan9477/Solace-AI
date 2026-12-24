"""MVP-147 (+ MVP-146 ordering): newest turns kept, rendered in order (WS-17.8)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

from services.memory_service.src.domain.context_assembler import (
    ContextAssembler,
    ContextAssemblerSettings,
    ContextAssemblyOutput,
    ContextSection,
)

BASE = datetime(2026, 10, 1, tzinfo=UTC)


@dataclass
class _Record:
    content: str
    metadata: dict[str, Any]
    created_at: datetime
    record_id: Any = field(default_factory=uuid4)


def _turns(n: int, size: int) -> list[_Record]:
    return [_Record(content=f"MSG{i:02d} " + ("pills saved up for tonight " if i == 18 else "") + "x" * size,
                    metadata={"role": "user" if i % 2 == 0 else "assistant"},
                    created_at=BASE + timedelta(minutes=i)) for i in range(n)]


def _record(content: str, role: str, minute: int) -> _Record:
    return _Record(content=content, metadata={"role": role}, created_at=BASE + timedelta(minutes=minute))


async def _run(history, budget, current="what now", profile=None, include_safety=False,
               include_therapeutic=False, query=None, settings=None) -> ContextAssemblyOutput:
    return await ContextAssembler(settings or ContextAssemblerSettings()).assemble(
        user_id=uuid4(), session_id=uuid4(), current_message=current, token_budget=budget,
        include_safety=include_safety, include_therapeutic=include_therapeutic, retrieval_query=query,
        priority_topics=[], working_memory=[], session_memory=history, user_profile=profile or {})


async def _assemble(history, budget, current="what now"):
    return (await _run(history, budget, current)).assembled_context


async def test_mvp_147_newest_turns_survive_a_tight_budget() -> None:
    context = await _assemble(_turns(20, 760), budget=4000)
    assert "MSG18" in context and "pills saved up" in context and "MSG19" in context
    assert "MSG00" not in context


async def test_mvp_147_history_is_rendered_oldest_to_newest() -> None:
    context = await _assemble(_turns(20, 760), budget=4000)
    assert context.index("MSG18") < context.index("MSG19")


async def test_mvp_146_current_message_follows_the_history() -> None:
    context = await _assemble(_turns(3, 20), budget=8000)
    assert context.index("[System]") < context.index("[Conversation History]") < context.index("[Current Message]")


async def test_mvp_147_long_current_message_does_not_cut_the_newest_turns() -> None:
    current = "y" * 10_000
    result = await _run(_turns(20, 760), budget=4000, current=current)
    assert f"Assistant: MSG19 {'x' * 760}" in result.assembled_context
    assert "MSG00" not in result.assembled_context
    assert current in result.assembled_context
    assert result.truncated is False
    assert result.total_tokens <= 4000


async def test_mvp_147_newest_turn_larger_than_the_budget_is_compressed_not_dropped() -> None:
    result = await _run(_turns(1, 40_000), budget=4000)
    assert "User: MSG00 xxx" in result.assembled_context
    assert result.token_breakdown["recent_messages"] <= 1500
    assert result.total_tokens <= 4000


async def test_mvp_147_newest_turn_is_kept_when_compression_is_disabled() -> None:
    result = await _run(_turns(2, 40_000), budget=4000,
                        settings=ContextAssemblerSettings(enable_compression=False))
    assert "Assistant: MSG01 xxx" in result.assembled_context
    assert result.token_breakdown["recent_messages"] <= 1500


async def test_mvp_147_only_the_oldest_kept_turn_is_compressed() -> None:
    context = await _assemble(_turns(20, 760), budget=4000)
    lines = [line for line in context.split("\n") if "MSG" in line]
    assert " ... " in lines[0] and len(lines[0]) < 760
    assert len(lines) > 1
    assert all(line.endswith("x" * 760) and " ... " not in line for line in lines[1:])


async def test_mvp_146_trailing_record_of_the_current_message_is_not_repeated() -> None:
    history = [_record("earlier words", "user", 0), _record("a reply", "assistant", 1),
               _record("what now", "user", 2)]
    context = await _assemble(history, budget=8000)
    assert context.count("what now") == 1
    assert "earlier words" in context and "a reply" in context


async def test_mvp_146_only_one_trailing_record_is_skipped() -> None:
    history = [_record("say it twice", "user", 0), _record("say it twice", "user", 1)]
    context = await _assemble(history, budget=8000, current="say it twice")
    assert context.count("User: say it twice") == 2  # one history line and the current message


async def test_mvp_146_an_assistant_record_equal_to_the_current_message_stays() -> None:
    context = await _assemble([_record("echoed words", "assistant", 0)], budget=8000,
                              current="echoed words")
    assert "Assistant: echoed words" in context


async def test_mvp_147_all_sections_render_in_display_order() -> None:
    profile = {"facts": {"name": "Sam"}, "safety": {"crisis_history": "none recorded"},
               "therapeutic": {"treatment_plan": "CBT"}}
    context = (await _run(_turns(3, 20), budget=8000, profile=profile, include_safety=True,
                          include_therapeutic=True, query="MSG01")).assembled_context
    headers = ["[System]", "[Safety Context", "[User Profile]", "[Therapeutic Context]",
               "[Retrieved Context]", "[Conversation History]", "[Current Message]"]
    positions = [context.index(header) for header in headers]
    assert positions == sorted(positions)


async def test_mvp_147_history_never_displaces_safety_or_current_message() -> None:
    profile = {"safety": {"crisis_history": "noted " * 200}}
    result = await _run(_turns(20, 760), budget=2000, current="z" * 2000, profile=profile,
                        include_safety=True)
    assert "safety_context" in result.token_breakdown
    assert "z" * 2000 in result.assembled_context
    assert "MSG19" in result.assembled_context
    assert result.total_tokens <= 2000


def test_mvp_147_unknown_section_types_render_last() -> None:
    sections = [
        ContextSection(section_type="custom", content="CUSTOM", token_count=5, priority=10),
        ContextSection(section_type="current_input", content="CURRENT", token_count=5, priority=9),
    ]
    final, _, _ = ContextAssembler(ContextAssemblerSettings())._assemble_sections(sections, budget=100)
    assert final == "CURRENT\n\nCUSTOM"


SAFETY_AND_THERAPY = {"safety": {"crisis_history": "noted " * 400},
                      "therapeutic": {"treatment_plan": "steps " * 400}}


def _history_lines(context: str) -> list[str]:
    history = context.split("[Conversation History]\n", 1)[1].split("\n\n[Current Message]", 1)[0]
    return history.strip("\n").split("\n")


async def test_mvp_147_history_reserves_safety_and_therapeutic_tokens() -> None:
    result = await _run(_turns(20, 760), budget=4000, current="y" * 10_000, profile=SAFETY_AND_THERAPY,
                        include_safety=True, include_therapeutic=True)
    assert f"Assistant: MSG19 {'x' * 760}" in result.assembled_context
    assert result.truncated is False
    # Both sections fill their allocation (187 tokens each), so the reservation binds
    assert result.token_breakdown["safety_context"] > 150
    assert result.token_breakdown["therapeutic_context"] > 150
    assert result.total_tokens <= 4000


async def test_mvp_147_history_stops_at_the_first_turn_that_does_not_fit() -> None:
    history = [_record("OLDEST small", "user", 0), _record("LARGE " + "x" * 9000, "assistant", 1),
               _record("NEWEST small", "user", 2)]
    lines = _history_lines(await _assemble(history, budget=4000))
    assert [line.split()[1] for line in lines] == ["LARGE", "NEWEST"]
    assert " ... " in lines[0]
    assert lines[1] == "User: NEWEST small"


async def test_mvp_147_history_has_no_hole_when_compression_is_disabled() -> None:
    history = [_record("OLDEST small", "user", 0), _record("LARGE " + "x" * 9000, "assistant", 1),
               _record("NEWEST small", "user", 2)]
    result = await _run(history, budget=4000, settings=ContextAssemblerSettings(enable_compression=False))
    assert _history_lines(result.assembled_context) == ["User: NEWEST small"]


@pytest.mark.parametrize("budget", [1000, 1500, 2000, 4000, 8000])
@pytest.mark.parametrize("fill", [0.5, 0.8, 0.9, 0.95, 0.97, 1.0, 1.2, 4.0])
async def test_mvp_147_no_message_length_displaces_safety_or_the_newest_turn(budget: int, fill: float) -> None:
    current = "STARTS " + "m" * int(budget * 4 * fill) + " ENDS"
    profile = {"safety": {"crisis_history": "HISTORYCODE", "risk_factors": ["one", "two"]},
               "therapeutic": {"treatment_plan": "steps " * 400}, "facts": {"name": "Sam"}}
    result = await _run(_turns(20, 300), budget=budget, current=current, profile=profile,
                        include_safety=True, include_therapeutic=True)
    context = result.assembled_context
    assert "HISTORYCODE" in context
    assert "Assistant: MSG19 " in context
    assert "User: STARTS m" in context and context.endswith("m ENDS")
    assert result.total_tokens <= budget
    dropped = set(result.sources_used) - set(result.token_breakdown)
    assert result.truncated or not dropped
    assert result.truncated or current in context


async def test_mvp_147_message_that_fits_is_whole_when_its_own_record_is_the_only_history() -> None:
    current = "m" * (3850 * 4)
    result = await _run([_record(current, "user", 0)], budget=4000, current=current)
    assert current in result.assembled_context
    assert result.truncated is False


def test_mvp_147_a_dropped_section_is_reported_as_truncated() -> None:
    sections = [ContextSection(section_type="system_prompt", content="S", token_count=90, priority=10),
                ContextSection(section_type="user_profile", content="P" * 400, token_count=100, priority=7)]
    _, breakdown, truncated = ContextAssembler(ContextAssemblerSettings())._assemble_sections(sections, budget=100)
    assert "user_profile" not in breakdown
    assert truncated is True


async def test_mvp_147_the_ending_of_an_oversized_newest_turn_survives() -> None:
    history = [_record("BEGINS " + "x" * 9900 + " LASTWORDS", "user", 0)]
    result = await _run(history, budget=4000)
    line = _history_lines(result.assembled_context)[0]
    assert line.startswith("User: BEGINS x") and " ... " in line and line.endswith("x LASTWORDS")
    assert result.token_breakdown["recent_messages"] <= 1500


async def test_mvp_147_the_ending_of_an_oversized_turn_before_the_newest_survives() -> None:
    history = [_record("BEGINS " + "x" * 9900 + " LASTWORDS", "user", 0), _record("a reply", "assistant", 1)]
    result = await _run(history, budget=4000)
    lines = _history_lines(result.assembled_context)
    assert lines[0].startswith("User: BEGINS x") and lines[0].endswith("x LASTWORDS")
    assert lines[1] == "Assistant: a reply"
    assert result.token_breakdown["recent_messages"] <= 1500


# Room for a safety section far over its usual share of a small budget
LARGE_SAFETY = ContextAssemblerSettings(safety_context_minimum=1600)


async def test_mvp_147_an_oversized_safety_section_leaves_the_message_half_of_the_budget() -> None:
    profile = {"safety": {"crisis_history": "HISTORYCODE " + "s" * 6000, "risk_factors": ["one"]}}
    result = await _run([], budget=1000, current="STARTS " + "m" * 3000 + " ENDS", profile=profile,
                        include_safety=True, settings=LARGE_SAFETY)
    assert result.token_breakdown["current_input"] == 500
    assert result.assembled_context.endswith("m ENDS")
    assert "HISTORYCODE" in result.assembled_context
    assert result.total_tokens <= 1000 and result.truncated is True


SYSTEM_TOKENS = 118  # the system prompt at budget 4000


# 10 tokens for the message header and 5 for the history header are counted besides the texts
@pytest.mark.parametrize("newest_chars", [2, 60, 240, 368])
@pytest.mark.parametrize("spare", [0, 1, 12, 42, 82])
async def test_mvp_147_message_that_fits_beside_the_newest_turn_stays_whole(newest_chars: int, spare: int) -> None:
    line = "Assistant: " + "h" * newest_chars
    message_tokens = 4000 - SYSTEM_TOKENS - 10 - 5 - len(line) // 4 - spare
    current = "STARTS " + "m" * (message_tokens * 4 - 12) + " ENDS"
    result = await _run([_record("h" * newest_chars, "assistant", 0)], budget=4000, current=current)
    assert result.token_breakdown["system_prompt"] == SYSTEM_TOKENS
    assert current in result.assembled_context
    assert _history_lines(result.assembled_context) == [line]
    assert result.truncated is False
    assert result.total_tokens == 4000 - spare


async def test_mvp_147_message_loses_only_what_a_small_newest_turn_needs() -> None:
    current = "STARTS " + "m" * 20_000 + " ENDS"
    result = await _run([_record("hi", "assistant", 0)], budget=4000, current=current)
    assert _history_lines(result.assembled_context) == ["Assistant: hi"]
    assert result.token_breakdown["current_input"] == 4000 - SYSTEM_TOKENS - 5 - 3
    assert result.total_tokens == 4000 and result.truncated is True


@pytest.mark.parametrize(("older_chars", "newest_chars", "kept_for_history"), [
    (2, 240, 5 + 2 + 62),  # a message that is cut anyway leaves room for both short turns
    (240, 2, 5 + 61 + 3),
    (240, 240, 100),  # both turns together are over the floor
    (2, 40_000, 100),  # a turn over the floor is shortened; the message is not cut to half
])
async def test_mvp_147_the_stored_turns_decide_how_much_of_the_message_is_cut(
        older_chars: int, newest_chars: int, kept_for_history: int) -> None:
    history = [_record("o" * older_chars, "user", 0), _record("n" * newest_chars, "assistant", 1)]
    result = await _run(history, budget=4000, current="m" * 20_000)
    assert result.token_breakdown["current_input"] == 4000 - SYSTEM_TOKENS - kept_for_history
    assert _history_lines(result.assembled_context)[-1].startswith("Assistant: nn")
    assert result.total_tokens <= 4000


@pytest.mark.parametrize(("budget", "message_chars"), [(1000, 4000), (4000, 15_600), (8000, 40_000)])
async def test_mvp_147_a_message_that_is_cut_keeps_the_short_turns_before_the_newest(
        budget: int, message_chars: int) -> None:
    history = [_record("I have saved up my pills for tonight", "user", 0),
               _record("I hear you.", "assistant", 1)]
    result = await _run(history, budget=budget, current="m" * message_chars)
    assert _history_lines(result.assembled_context) == [
        "User: I have saved up my pills for tonight", "Assistant: I hear you."]
    assert result.total_tokens <= budget and result.truncated is True


async def test_mvp_147_a_message_that_is_cut_keeps_every_short_turn_up_to_the_floor() -> None:
    history = [_record(f"TURN{i}", "user", i) for i in range(12)]
    result = await _run(history, budget=4000, current="m" * 20_000)
    assert _history_lines(result.assembled_context) == [f"User: TURN{i}" for i in range(12)]
    assert result.total_tokens == 4000


@pytest.mark.parametrize("spare", [0, 1, 5])
async def test_mvp_147_a_message_that_fits_is_not_cut_for_the_turns_before_the_newest(spare: int) -> None:
    history = [_record("o" * 240, "user", 0), _record("hi", "assistant", 1)]
    message_tokens = 4000 - SYSTEM_TOKENS - 10 - 5 - 3 - spare
    current = "m" * (message_tokens * 4)
    result = await _run(history, budget=4000, current=current)
    assert current in result.assembled_context
    assert _history_lines(result.assembled_context) == ["Assistant: hi"]
    assert result.truncated is False


@pytest.mark.parametrize("budget", [1000, 1025, 1050])
@pytest.mark.parametrize("safety_chars", [1000, 1100, 1200, 1300, 1400, 1440])
async def test_mvp_147_older_turns_are_never_kept_in_place_of_the_newest(budget: int, safety_chars: int) -> None:
    profile = {"safety": {"crisis_history": "s" * safety_chars}}
    history = [_record(f"TURN{i} " + "x" * 40 + f" END{i}", "user", i) for i in range(10)]
    result = await _run(history, budget=budget, current="m" * 4000, profile=profile, include_safety=True,
                        settings=LARGE_SAFETY)
    lines = _history_lines(result.assembled_context)
    kept = [int(line.split("END")[1]) for line in lines]
    assert kept == list(range(10 - len(kept), 10))
    assert lines[-1] == f"User: TURN9 {'x' * 40} END9"
    assert result.total_tokens <= budget and result.truncated is True


@pytest.mark.parametrize("safety_chars", [1480, 1500, 1520])
async def test_mvp_147_no_turn_is_kept_when_there_is_no_room_for_the_newest(safety_chars: int) -> None:
    # Fewer than 15 tokens are left: too few for a shortened turn and the history header
    profile = {"safety": {"crisis_history": "s" * safety_chars}}
    history = [_record(f"TURN{i}", "user", i) for i in range(9)] + [_record("LAST " + "x" * 90, "user", 9)]
    result = await _run(history, budget=1000, current="m" * 4000, profile=profile, include_safety=True,
                        settings=LARGE_SAFETY)
    assert "TURN" not in result.assembled_context
    assert "recent_messages" not in result.token_breakdown
    assert result.total_tokens <= 1000 and result.truncated is True


async def test_mvp_147_short_turns_are_kept_at_the_smallest_budget() -> None:
    # The history allocation is 0 at this budget; only the floor lets the older turns in
    history = [_record(f"TURN{i}", "user", i) for i in range(5)]
    result = await _run(history, budget=1000)
    assert _history_lines(result.assembled_context) == [f"User: TURN{i}" for i in range(5)]
