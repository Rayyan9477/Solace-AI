"""WS-09.F5: the short reference of a crisis alert stays readable in a log line, and nothing else does with it."""
from __future__ import annotations

import ast
import itertools
import json
import logging
import random
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import structlog

from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime import logging as runtime_logging
from solace_security import phi_protection
from solace_security.phi_protection import mask_phi, phi_sanitizer_processor

_REPO = Path(__file__).resolve().parents[2]
_HIDDEN = "b6907068"  # reads like a licence number: a letter and seven digits
_MASKED = "********"


def _log(**fields: Any) -> dict[str, Any]:
    return phi_sanitizer_processor(None, "info", {"event": "e", **fields})


def _refs(n: int) -> list[str]:
    rng = random.Random(95)  # noqa: S311 - reproducible test ids, not a secret
    return [str(uuid.UUID(int=rng.getrandbits(128), version=4))[:8] for _ in range(n)]


# ------------------------------------------------------------------ what the patterns do to such a reference
def test_ws09_f5_one_shape_of_eight_hex_characters_reads_like_phi():
    """Every order of letters and digits, eight fillings of each: only "a letter and seven digits" is masked."""
    rng = random.Random(5)  # noqa: S311
    hidden = set()
    for shape in itertools.product(("abcdef", "0123456789"), repeat=8):
        for _ in range(8):
            value = "".join(rng.choice(chars) for chars in shape)
            if mask_phi(value) != value:
                hidden.add(re.sub(r"\d", "9", re.sub("[a-f]", "a", value)))
    assert hidden == {"a9999999"}


def test_ws09_f5_the_patterns_are_not_loosened():
    """About 1.4 % of random references (6/16 * (10/16)^7) are still masked as plain text."""
    refs = _refs(20000)
    hidden = [ref for ref in refs if mask_phi(ref) != ref]
    assert 0.010 < len(hidden) / len(refs) < 0.019
    assert all(re.fullmatch(r"[a-f]\d{7}", ref) for ref in hidden)


# -------------------------------------------------------------------------------------- the exemption
def test_ws09_f5_20000_random_references_survive_the_log_processor():
    assert [ref for ref in _refs(20000) if _log(alert_ref=ref)["alert_ref"] != ref] == []


@pytest.mark.parametrize("letter", "abcdef")
def test_ws09_f5_a_reference_that_reads_like_a_licence_number_stays(letter):
    ref = f"{letter}6907068"
    line = _log(alert_ref=ref, error_type="ConnectionError")
    assert line == {"event": "e", "alert_ref": ref, "error_type": "ConnectionError"}
    assert _log(**line) == line


def test_ws09_f5_a_reference_stays_in_an_event_logged_while_another_is_sanitized():
    token = phi_protection._phi_sanitizing.set(True)
    try:
        assert _log(alert_ref=_HIDDEN, other=_HIDDEN) == {"event": "e", "alert_ref": _HIDDEN, "other": _MASKED}
    finally:
        phi_protection._phi_sanitizing.reset(token)


# ------------------------------------------------------------------------------ everything else is filtered
@pytest.mark.parametrize(
    "key",
    ["ref", "alert_id", "alertRef", "alert-ref", "alert.ref", "ALERT_REF", "Alert_Ref", "alert_ref_", "_alert_ref",
     "alert_refs", "patient_alert_ref", "alert_ref_email", "alert_ref ", "request_id", "turn_id", "user_id", "note",
     "error", "message", "exception"],
)  # fmt: skip
def test_ws09_f5_another_key_is_filtered(key):
    assert _HIDDEN not in repr(_log(**{key: _HIDDEN}))


@pytest.mark.parametrize(
    "value",
    [
        "B6907068",  # upper case
        "b69070681",  # nine characters: also a licence number
        "g6907068",  # not a hex letter
        " b6907068", "b6907068 ", "b6907068\n", "\tb6907068", "b6907068\0",
        "b690706\u0668", "\uff426907068",  # digits and letters of other scripts
        "licence b6907068", "b6907068, b6907069", "b6907068-b6907068", "'b6907068'",
        "555-867-5309", "078-05-1120", "078051120", "jane.doe@example.com", "10.1.2.3", "1990-04-17",
        "the patient said she wants to die soon", "Key (display_name)=(Jane Roe) already exists.",
        "b690706", "b690706-", "", "cafe", str(uuid.UUID(int=7)),  # what no pattern masks is as it was
    ],
)  # fmt: skip
def test_ws09_f5_another_value_gets_what_any_key_without_a_rule_gets(value):
    assert _log(alert_ref=value)["alert_ref"] == _log(some_ref=value)["some_ref"]


@pytest.mark.parametrize("value", ["B6907068", "b69070681", " b6907068", "b6907068\n", "x b6907068", "b6907068@example.com"])
def test_ws09_f5_a_licence_number_that_is_no_reference_is_masked(value):
    assert value.strip() not in _log(alert_ref=value)["alert_ref"]


@pytest.mark.parametrize(
    "value",
    [[_HIDDEN], (_HIDDEN,), {_HIDDEN}, {"alert_ref": _HIDDEN}, {_HIDDEN: 1}, [{"alert_ref": _HIDDEN}],
     _HIDDEN.encode(), ValueError(_HIDDEN)],
    ids=["list", "tuple", "set", "dict", "dict key", "list of dicts", "bytes", "exception"],
)  # fmt: skip
@pytest.mark.parametrize("key", ["alert_ref", "alert", "detail", "errors", "contact_email"])
def test_ws09_f5_a_container_is_filtered(key, value):
    assert _HIDDEN not in repr(_log(**{key: value}))


def test_ws09_f5_the_same_text_in_the_message_is_filtered():
    line = phi_sanitizer_processor(None, "info", {"event": f"page {_HIDDEN} failed", "alert_ref": _HIDDEN})
    assert line == {"event": f"page {_MASKED} failed", "alert_ref": _HIDDEN}


# ------------------------------------------------------------------------------------ the whole log chain
@pytest.fixture
def restored_logging() -> Iterator[None]:
    """Put structlog and stdlib logging back after a test that configures the service chain."""
    saved = structlog.get_config()
    names = ("", "uvicorn", "uvicorn.error", "uvicorn.access", "aiokafka", "asyncpg", "httpx",
             "httpcore", "py.warnings", "solace_security.phi_protection")  # fmt: skip
    loggers = {
        name: (list(lg.handlers), lg.level, lg.propagate, lg.disabled, list(lg.filters))
        for name in names
        for lg in [logging.getLogger(name)]
    }
    yield
    structlog.configure(**saved)
    logging.captureWarnings(False)
    for name, (handlers, level, propagate, disabled, filters) in loggers.items():
        lg = logging.getLogger(name)
        lg.handlers[:], lg.filters[:] = handlers, filters
        lg.setLevel(level)
        lg.propagate, lg.disabled = propagate, disabled


@pytest.mark.parametrize("environment", ["test", "production"])
def test_ws09_f5_the_line_of_a_failed_page_names_its_alert(capsys, restored_logging, environment):
    runtime_logging.configure_service_logging(
        ServiceRuntimeSpec(service_name="notification-service", environment=environment)
    )
    capsys.readouterr()
    structlog.get_logger("t").error("crisis_page_pending", alert_ref=_HIDDEN, licence=_HIDDEN)
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (line["event"], line["alert_ref"], line["licence"]) == ("crisis_page_pending", _HIDDEN, _MASKED)


# ------------------------------------------------------- the key only ever holds the start of a random id
# The exemption is safe only while no code puts anything else under the key. A new place that logs it has to use one of
# three forms, or it fails here: ``<episode>.ref``, ``str(alert_id)[:8]`` of a UUID parameter, or a parameter
# ``alert_ref`` of a private function that is given one of these at every call. A name counts by what it is bound to.
# Two things stay unseen: a key built at run time (``**fields``), and a container that does not hold what its
# declaration in the function says.
_KEY = "alert_ref"
_FUNCTION = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda


def _product_modules() -> Iterator[tuple[Path, ast.Module]]:
    for root in ("src", "services", "scripts"):
        for path in sorted((_REPO / root).rglob("*.py")):
            if "tests" in path.relative_to(_REPO).parts:
                continue
            text = path.read_text(encoding="utf-8")
            if _KEY in text or path.name == "episodes.py":
                yield path, ast.parse(text)


class _Places:
    """The places of one module that put something under the key."""

    def __init__(self, module: ast.Module) -> None:
        self.nodes = list(ast.walk(module))
        self.parent = {child: node for node in self.nodes for child in ast.iter_child_nodes(node)}
        self.imported = {alias.name for n in self.nodes if isinstance(n, ast.ImportFrom)
                         and (n.module or "").split(".")[-1] == "episodes" for alias in n.names if not alias.asname}  # fmt: skip
        self.with_episode = {n.name for n in self.nodes if isinstance(n, ast.ClassDef) for field in n.body
                             if isinstance(field, ast.AnnAssign) and ast.unparse(field) == "episode: CrisisEpisode"}  # fmt: skip

    def wrong(self) -> tuple[int, list[str]]:
        """How often something is put under the key, and each time where that is not proven to be a reference."""
        values, wrong = [], []
        for node in self.nodes:
            if isinstance(node, ast.keyword) and node.arg == _KEY:
                values.append(node.value)
            elif isinstance(node, ast.Dict):
                values += [v for k, v in zip(node.keys, node.values, strict=True)
                           if isinstance(k, ast.Constant) and k.value == _KEY]  # fmt: skip
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and repr(_KEY) in ast.unparse(node):
                wrong.append(f"{node.lineno} assigned by key")
            elif isinstance(node, ast.Call) and any(isinstance(a, ast.Constant) and a.value == _KEY for a in node.args):
                wrong.append(f"{node.lineno} key as an argument")
        return len(values), wrong + [f"{v.lineno} {ast.unparse(v)}" for v in values if not self._is_ref(v)]

    def _bindings(self, name: ast.Name) -> tuple[ast.AST | None, list[ast.AST]]:
        """The innermost function around ``name`` that binds it, and every node there that does."""
        scope = self.parent.get(name)
        while scope is not None:
            if isinstance(scope, _FUNCTION):
                found = [n for n in ast.walk(scope) if name.id == (
                    n.arg if isinstance(n, ast.arg) else n.id if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                    else (n.asname or n.name) if isinstance(n, ast.alias)
                    else getattr(n, "name", None) or getattr(n, "rest", None))]  # fmt: skip
                if found:
                    return scope, found
            scope = self.parent.get(scope)
        return None, []

    def _parameter(self, name: ast.Name) -> tuple[ast.AST | None, str | None]:
        """The function and the annotation when ``name`` is one of its parameters and never bound again."""
        scope, found = self._bindings(name)
        if len(found) == 1 and isinstance(found[0], ast.arg) and isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef):
            if found[0] in (*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs):
                return scope, ast.unparse(found[0].annotation) if found[0].annotation else None
        return None, None

    def _is_ref(self, value: ast.AST) -> bool:
        if isinstance(value, ast.Attribute) and value.attr == "ref":
            return self._is_episode(value.value)
        if isinstance(value, ast.Name):
            function, _ = self._parameter(value)
            return value.id == _KEY and function is not None and self._always_given_a_ref(function)
        if ast.unparse(value) != "str(alert_id)[:8]":
            return False
        (alert_id,) = (n for n in ast.walk(value) if isinstance(n, ast.Name) and n.id == "alert_id")
        return self._parameter(alert_id)[1] == "UUID"

    def _always_given_a_ref(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        names = [a.arg for a in function.args.args if a.arg not in ("self", "cls")]
        used = [n for n in self.nodes if function.name in (getattr(n, "attr", None), getattr(n, "id", None))]
        if not function.name.startswith("_") or function.args.defaults or _KEY not in names or not used:
            return False
        for node in used:
            call = self.parent[node]
            if not isinstance(call, ast.Call) or call.func is not node:  # handed on as a function: its calls are unseen
                return False
            given = dict(zip(names, call.args, strict=False)) | {k.arg: k.value for k in call.keywords}
            if any(isinstance(a, ast.Starred) for a in call.args) or _KEY not in given or not self._is_ref(given[_KEY]):
                return False
        return True

    def _is_episode(self, value: ast.AST) -> bool:
        if isinstance(value, ast.Name):
            _, found = self._bindings(value)
            return bool(found) and all(self._binds_an_episode(n) for n in found)
        if isinstance(value, ast.Subscript):
            return self._holds_episodes(value.value, r"dict\[(?:\w+|tuple\[[\w, ]+\]), CrisisEpisode\]")
        return (isinstance(value, ast.Attribute) and value.attr == "episode" and isinstance(value.value, ast.Name)
                and "CrisisEpisode" in self.imported and self._parameter(value.value)[1] in self.with_episode)

    def _holds_episodes(self, container: ast.AST, annotation: str) -> bool:
        if not isinstance(container, ast.Name) or "CrisisEpisode" not in self.imported:
            return False
        declared = [ast.unparse(self.parent[n].annotation) for n in self._bindings(container)[1]
                    if isinstance(self.parent[n], ast.AnnAssign)]  # fmt: skip
        return len(declared) == 1 and re.fullmatch(annotation, declared[0]) is not None

    def _binds_an_episode(self, node: ast.AST) -> bool:
        parent = self.parent[node]
        if isinstance(node, ast.arg):
            return (node.annotation is not None and ast.unparse(node.annotation) == "CrisisEpisode"
                    and "CrisisEpisode" in self.imported)
        if isinstance(parent, ast.comprehension) and parent.target is node:
            return self._holds_episodes(parent.iter, r"list\[CrisisEpisode\]")
        statement = self.parent.get(parent)
        if not (isinstance(parent, ast.Tuple) and isinstance(statement, ast.Assign) and parent in statement.targets):
            return False
        at, value = parent.elts.index(node), statement.value
        if isinstance(value, ast.Tuple) and len(value.elts) == len(parent.elts):
            return isinstance(value.elts[at], ast.Attribute) and self._is_episode(value.elts[at])
        return (isinstance(value, ast.Call) and ast.unparse(value.func) == "decide_episode" and at == 1
                and "decide_episode" in self.imported)


def test_ws09_f5_every_place_that_logs_an_alert_reference_takes_it_from_the_alert_id():
    found = [(path.name, *_Places(module).wrong()) for path, module in _product_modules()]
    assert [f"{name}:{place}" for name, _, wrong in found for place in wrong] == []
    assert sum(logged for _, logged, _ in found) >= 9


_SAFE_PLACES = """
from .episodes import CrisisEpisode, decide_episode

class _Mail:
    episode: CrisisEpisode
    result: Result

class Pager:
    async def handle(self, signal, result):
        action, episode = decide_episode(signal)
        logger.info("handled", alert_ref=episode.ref)

    async def sweep(self, results):
        waiting: dict[tuple[UUID, int], CrisisEpisode] = {}
        for key in results:
            self._retry(waiting[key].ref)

    async def repage(self, results):
        due: list[CrisisEpisode] = []
        due = await self._episodes.due_for_repage()
        await gather(*(self._retry(e.ref) for e in due))

    async def _retry(self, alert_ref: str):
        self._log_error(alert_ref, 1)

    @staticmethod
    def _log_error(alert_ref: str, error):
        logger.error("failed", alert_ref=alert_ref)

    async def deliver(self, episode: CrisisEpisode, result):
        logger.error("undelivered", alert_ref=episode.ref)

    async def send(self, mail: _Mail):
        episode, is_page = mail.episode, True
        logger.info("attempt", alert_ref=episode.ref)

def content(episode: CrisisEpisode, result):
    return {"alert_ref": episode.ref}

def acknowledged(alert_id: UUID, result):
    logger.info("acknowledged", alert_ref=str(alert_id)[:8])
"""


def test_ws09_f5_the_check_of_the_places_accepts_the_safe_forms():
    assert _Places(ast.parse(_SAFE_PLACES)).wrong() == (6, [])


@pytest.mark.parametrize(
    ("safe", "unsafe"),
    [
        # the reference of something that is no episode
        ('"undelivered", alert_ref=episode.ref', '"undelivered", alert_ref=result.ref'),
        ('{"alert_ref": episode.ref}', '{"alert_ref": result.ref}'),
        ('"attempt", alert_ref=episode.ref', '"attempt", alert_ref=mail.ref'),
        ("self._retry(waiting[key].ref)", "self._retry(results[key].ref)"),
        ("self._retry(waiting[key].ref)", "self._retry(key.ref)"),
        # the name of an episode, bound to something else
        ("self, episode: CrisisEpisode, result", "self, episode: Request, result"),
        ("self, episode: CrisisEpisode, result", "self, episode, result"),
        ('logger.error("undelivered"', 'episode = result\n        logger.error("undelivered"'),
        ('logger.error("undelivered"', 'if (episode := result):\n            logger.error("undelivered"'),
        ('logger.error("undelivered"', 'for episode in result:\n            logger.error("undelivered"'),
        ('logger.error("undelivered"', 'with result as episode:\n            logger.error("undelivered"'),
        ('logger.error("undelivered"',
         'try:\n            pass\n        except E as episode:\n            logger.error("undelivered"'),
        ('logger.error("undelivered", alert_ref=episode.ref)', '(lambda episode: log(alert_ref=episode.ref))(result)'),
        ("action, episode = decide_episode", "episode, action = decide_episode"),
        ("decide_episode(signal)", "result.decide_episode(signal)"),
        ("= mail.episode, True", "= mail.result, True"),
        ("= mail.episode, True", "= True, mail.episode"),
        ("mail: _Mail", "mail: Other"),
        ("episode: CrisisEpisode\n    result", "episode: Request\n    result"),
        ("for e in due", "for e in results"),
        ("due: list[CrisisEpisode]", "due: list[Result]"),
        ("int], CrisisEpisode]", "int], Result]"),
        ("dict[tuple[UUID, int], CrisisEpisode]", "dict[CrisisEpisode, Result]"),
        ("from .episodes import", "from .provider import"),
        # what is handed on
        ('logger.error("failed"', 'alert_ref = error.ref\n        logger.error("failed"'),
        ("self._log_error(alert_ref, 1)", "alert_ref = other\n        self._log_error(alert_ref, 1)"),
        ("self._log_error(alert_ref, 1)", "self._log_error(error=1, alert_ref=other.ref)"),
        ("self._log_error(alert_ref, 1)", "self._log_error(*other)"),
        ("self._log_error(alert_ref, 1)", "self._log_error(alert_ref, 1)\n        map(self._log_error, other)"),
        ("_retry(self, alert_ref: str)", "_retry(self, alert_ref=other)"),
        ("_log_error", "log_error"),  # another module can call it
        # the id
        ("alert_id: UUID", "alert_id: str"),
        ('logger.info("acknowledged"', 'alert_id = result\n    logger.info("acknowledged"'),
        ("str(alert_id)[:8]", "str(result)[:8]"),
        # outside a function, and by key
        ("class Pager:", "logger.info(alert_ref=episode.ref)\n\nclass Pager:"),
        ('return {"alert_ref"', 'fields["alert_ref"] = result\n    return {"alert_ref"'),
        ('return {"alert_ref"', 'fields.setdefault("alert_ref", result)\n    return {"alert_ref"'),
    ],
)  # fmt: skip
def test_ws09_f5_the_check_of_the_places_refuses_everything_else(safe, unsafe):
    assert safe in _SAFE_PLACES
    assert _Places(ast.parse(_SAFE_PLACES.replace(safe, unsafe))).wrong()[1] != []


def test_ws09_f5_the_reference_of_an_episode_is_the_start_of_a_random_uuid():
    path = _REPO / "services/notification-service/src/domain/episodes.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    (ref,) = (n for n in ast.walk(module) if isinstance(n, ast.FunctionDef) and n.name == "ref")
    assert ast.unparse(ref.body[-1]) == "return str(self.alert_id)[:8]"
    made = [ast.unparse(k.value) for n in ast.walk(module) if isinstance(n, ast.Call)
            and getattr(n.func, "id", None) == "CrisisEpisode" for k in n.keywords if k.arg == "alert_id"]  # fmt: skip
    assert made == ["uuid4()"]
