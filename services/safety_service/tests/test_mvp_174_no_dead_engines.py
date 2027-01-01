"""MVP-174 (WS-12.13): the engines that nothing ran, their data and their database code are gone, and nothing names them."""
import ast
import importlib
from pathlib import Path

SERVICE = Path(__file__).resolve().parents[1]
REMOVED = ["src/ml/contraindication.py", "src/ml/keyword_detector.py", "src/ml/pattern_matcher.py",
           "src/ml/sentiment_analyzer.py", "src/db", "src/observability", "src/infrastructure/database.py",
           "db", "config"]
DEAD = ("contraindication", "keyword_detector", "pattern_matcher", "sentiment_analyzer", "contraindication_db")
DEAD_PACKAGES = ("services.safety_service.src.db", "services.safety_service.src.observability",
                 "services.safety_service.src.infrastructure.database")


def _files(path):
    """The files at ``path``. Python's own cache of a deleted module can outlive it in a working tree."""
    found = [path] if path.is_file() else path.rglob("*")
    return [file for file in found if file.is_file() and "__pycache__" not in file.parts]


def test_mvp_174_dead_engines_are_gone():
    assert [p for p in REMOVED if _files(SERVICE / p)] == []


def test_mvp_174_nothing_imports_them():
    offenders, scanned = [], 0
    for py in (SERVICE / "src").rglob("*.py"):
        scanned += 1
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(alias.name for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            if any(d in name for d in DEAD for name in names) or set(DEAD_PACKAGES) & set(names) \
                    or (isinstance(node, ast.ImportFrom) and node.level and node.module == "database"):
                offenders.append(f"{py.relative_to(SERVICE).as_posix()}:{node.lineno}")
    assert scanned > 10
    assert offenders == []


def test_mvp_174_the_packages_export_only_what_runs():
    ml = importlib.import_module("services.safety_service.src.ml")
    infrastructure = importlib.import_module("services.safety_service.src.infrastructure")
    assert sorted(ml.__all__) == ["LLMAssessor", "LLMAssessorConfig", "RiskAssessment"]
    assert [name for name in infrastructure.__all__ if "ontraindication" in name or name.startswith("Database")] == []
    for package in (ml, infrastructure):
        assert [name for name in package.__all__ if not hasattr(package, name)] == []


def test_mvp_174_readme_stops_claiming_the_engine():
    readme = (SERVICE / "README.md").read_text(encoding="utf-8")
    assert [name for name in ("ContraindicationChecker", *DEAD) if name in readme] == []
