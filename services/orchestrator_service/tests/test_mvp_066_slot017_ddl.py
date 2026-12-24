"""MVP-066: the slot's embedded DDL equals the locked library's migrations (drift guard)."""
from __future__ import annotations

import ast
import importlib.util
import pathlib

from langgraph.checkpoint.postgres.base import BasePostgresSaver

SLOT = pathlib.Path(__file__).resolve().parents[3] / "migrations/versions/017_orchestrator_checkpoints.py"


def test_mvp_066_slot017_embeds_the_library_migrations() -> None:
    """Red after a langgraph bump: add a new revision with the new statements once a database is deployed, never edit 017."""
    spec = importlib.util.spec_from_file_location("slot017", SLOT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.CHECKPOINT_MIGRATIONS == list(BasePostgresSaver.MIGRATIONS)


def test_mvp_066_slot017_does_not_import_the_library() -> None:
    """The migrate job must run without langgraph, and a bump must never change what an old revision does."""
    tree = ast.parse(SLOT.read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported == {"__future__", "alembic"}
