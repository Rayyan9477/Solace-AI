"""MVP-257: the instrument and coding modules are documented as library-only and nothing in the service imports them."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
UNWIRED = ("severity", "value_objects", "clinical_codes", "evidence")
LABEL = ("Library only (MVP-257): not reachable from any diagnosis route or the assessment chain in the MVP; hypothesis "
         "severity comes from criteria counts and DiagnosisRecordEntity.assessment_scores stays empty.")


def _unwired_imports(source: str) -> list[str]:
    """The unwired modules that the source imports, in whatever way it spells the import."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[-1] in UNWIRED]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.split(".")[-1] in UNWIRED:
                found.append(module)
            elif not module or module.split(".")[-1] == "domain":  # the module may be one of the names
                found += [a.name for a in node.names if a.name in UNWIRED]
    return found


@pytest.mark.parametrize("name", UNWIRED)
def test_mvp_257_the_unwired_modules_are_labelled(name) -> None:
    doc = ast.get_docstring(ast.parse((SRC / "domain" / f"{name}.py").read_text(encoding="utf-8"))) or ""
    assert " ".join(doc.split()).startswith(LABEL)


def test_mvp_257_nothing_in_the_service_imports_the_unwired_modules() -> None:
    """Whoever wires one of them takes its label away and updates the documents."""
    sources = [path for path in SRC.rglob("*.py") if path.stem not in UNWIRED]
    assert len(sources) > 10
    assert {path.name: found for path in sources if (found := _unwired_imports(path.read_text(encoding="utf-8")))} == {}


@pytest.mark.parametrize("source", [
    "from .severity import x", "from . import severity", "from ..domain import evidence as e", "from ..domain.evidence import x",
    "import services.diagnosis_service.src.domain.clinical_codes", "def f():\n    from .value_objects import x"])
def test_mvp_257_the_scan_sees_every_way_to_import_one(source) -> None:
    assert len(_unwired_imports(source)) == 1
    assert _unwired_imports("from .service import evidence\nfrom . import risk") == []
