"""The phrase recall suite runs on a stack of its own (MVP-039, WS-05.22).

Its crisis episodes, re-pages included, never reach the roster and the mailboxes of the main lane's suites.
``e2e_stack`` has module scope, not session scope: a run of all of tests/e2e collects this directory first, so this
stack is gone before the main one starts. The machine carries one full stack at a time.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import pytest

from solace_testing.e2e import Stack, StackConfig, require_docker, start_stack, stop_stack


@pytest.fixture(scope="module")
def e2e_stack() -> Iterator[Stack]:
    """The stack of lane ``<lane>p``. A lane has at most 16 characters, so SOLACE_E2E_LANE has at most 15 here."""
    require_docker()
    config = StackConfig.from_env()
    lane = config.lane + "p"
    project = f"solace-e2e-{lane}"
    stack = start_stack(dataclasses.replace(config, lane=lane, project=project,
                                            run_dir=config.run_dir.with_name(project)))
    try:
        yield stack
    finally:
        stop_stack(stack)
