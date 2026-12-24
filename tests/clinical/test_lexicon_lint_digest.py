"""The checked-in lint digest of crisis lexicon v1 (WS-12.3-E, item E3).

The lint takes most of the load time, so ``load_lexicon`` leaves it out when the digest beside the YAML says that this
exact lexicon passed this exact lint. These tests hold the two sides of that: a matching digest skips the lint and nothing
else, and anything else than a matching digest runs it in full and says so. The unit tests use a small lexicon.
"""
import gc
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from structlog.testing import capture_logs

from solace_clinical import lexicon as loader
from solace_clinical.lexicon import LEXICON_PATH, LexiconError, load_lexicon

pytestmark = pytest.mark.clinical
_ROOT = Path(__file__).resolve().parents[2]
_WARNING = "crisis_lexicon_linted_in_full"
_CHECKS = ("_lint", "_holds_an_open_exclusion", "_holds_a_break_word")
_NESTED = "\\bzorp(?: (?:very ){0,4}much){0,4} blip\\b"  # it compiles, and the lint refuses it


def _rule(rule_id="T-ONE", patterns=("\\bzorp (?:the|a) blip\\b", "\\bblip$"), **changes):
    return {"id": rule_id, "category": "self_harm", "level": "HIGH", "patterns": list(patterns),
            "requires_first_person": False, "negation_policy": "clause"} | changes


def _document(*rules):
    rules = list(rules or (_rule(), _rule("T-TWO", ["\\bplugh\\b"], level="ELEVATED")))
    return {"metadata": {"version": loader.LEXICON_VERSION, "approved_by": "nobody", "approved_at": "never",
                         "jurisdiction": "test"},
            "rules": rules, "totals": {"rules": len(rules), "patterns": sum(len(rule["patterns"]) for rule in rules)}}


def _write(path, document):
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def small(tmp_path):
    """A small lexicon file; the cache of the loader holds nothing of it before or after."""
    kept = load_lexicon.__globals__["_load"]
    kept.cache_clear()
    yield _write(tmp_path / "small.yaml", _document())
    kept.cache_clear()


@pytest.fixture
def linted(monkeypatch):
    """(check, pattern) of every call that ``_lint_lexicon`` makes of the three checks; what they call themselves is left out."""
    calls, inside = [], []
    for name in _CHECKS:
        def noted(items, *rest, _name=name, _real=getattr(loader, name)):
            if not inside:
                calls.append((_name, items.state.str))
            inside.append(_name)
            try:
                return _real(items, *rest)
            finally:
                inside.pop()
        monkeypatch.setattr(loader, name, noted)
    return calls


def _load_again(path):
    """(lexicon, warnings) of a load that finds nothing in the cache."""
    loader._load.cache_clear()
    with capture_logs() as logs:
        found = load_lexicon(path)
    return found, [entry for entry in logs if entry["log_level"] == "warning"]


def _whole_lint(calls, lexicon):
    """Whether each check was given every pattern of the lexicon, in its order (the open exclusions: of each rule that pages)."""
    every = [(rule, compiled.pattern) for rule in lexicon.rules for compiled in rule.compiled]
    paging = [text for rule, text in every if rule.level.value in ("HIGH", "CRITICAL")]
    given = {name: [text for check, text in calls if check == name] for name in _CHECKS}
    texts = [text for _, text in every]
    return given == {"_lint": texts, "_holds_an_open_exclusion": paging, "_holds_a_break_word": texts}


# --- a matching digest skips the lint, and only the lint --------------------------------------------------------------

def test_a_matching_digest_skips_the_lint_and_changes_nothing_else(small, linted):
    whole, _ = _load_again(small)
    assert _whole_lint(linted, whole) and len(linted) == 3 + 2 + 3
    loader.renew_lint_digest(small)
    linted.clear()
    quick, warnings = _load_again(small)
    assert linted == [] and warnings == []
    assert quick == whole
    for rule in quick.rules:
        for text, compiled in zip(rule.patterns, rule.compiled, strict=True):
            assert compiled == re.compile(loader.expand_clause_end(text), re.MULTILINE)
            assert compiled.pattern == loader.expand_clause_end(text)


@pytest.mark.parametrize("state", ["missing", "wrong", "of another file", "empty", "not text", "a folder", "cut", "in upper case"])
def test_any_other_digest_runs_the_whole_lint_and_says_so_once(small, linted, state):
    own = loader.renew_lint_digest(small)
    file = loader.lint_digest_path(small)
    if state in ("missing", "a folder"):
        file.unlink()
    if state == "a folder":
        file.mkdir()
    elif state != "missing":
        file.write_bytes({"wrong": b"0" * 64, "of another file": loader.lint_digest_path(LEXICON_PATH).read_bytes(), "empty": b"",
                          "not text": b"\xff\x00", "cut": own[:-1].encode(), "in upper case": own.upper().encode()}[state])
    linted.clear()
    found, warnings = _load_again(small)
    assert _whole_lint(linted, found)
    assert [entry["event"] for entry in warnings] == [_WARNING]
    assert loader.RENEW_LINT_DIGEST in warnings[0]["renew"]
    linted.clear()
    load_lexicon(small)
    assert linted == []  # one load for each process, as before


_OPEN = "\\bzorp(?! to my \\w+\\Z)"  # an exclusion that takes any word; refused in a rule that pages
_BREAK = "\\bzorp but blip\\b"  # it holds a clause-break word
_PLACES = {  # where the refused pattern stands: first and only, second of its rule, last of the last rule
    "alone": lambda bad: _document(_rule(patterns=[bad])),
    "second pattern": lambda bad: _document(_rule(patterns=["\\bplugh\\b", bad, "\\bblip\\b"]), _rule("T-TWO", ["\\bplugh\\b"])),
    "last rule": lambda bad: _document(_rule("T-TWO"), _rule("T-THREE"), _rule(patterns=["\\bplugh\\b", bad])),
}


@pytest.mark.parametrize("place", _PLACES)
@pytest.mark.parametrize(("bad", "why"), [(_NESTED, "repeats a group"), (_OPEN, "takes any word"), (_BREAK, "clause-break word")],
                         ids=["nested", "open", "break"])
def test_a_pattern_that_the_lint_refuses_is_found_wherever_it_stands(small, place, bad, why):
    refused = pytest.raises(LexiconError, match=f"T-ONE.*{why}")
    loader.renew_lint_digest(small)
    file = loader.lint_digest_path(small)
    before = file.read_bytes()
    document = _PLACES[place](bad)
    with refused:
        loader.parse_lexicon(document)
    _write(small, document)
    with refused:
        loader.renew_lint_digest(small)
    assert file.read_bytes() == before
    with refused:  # the digest of the lexicon before it does not let it in
        _load_again(small)
    file.unlink()
    with refused:
        _load_again(small)
    with refused:
        loader.renew_lint_digest(small)
    assert not file.exists()


def test_an_error_inside_the_lint_is_a_lexicon_error_and_tells_nothing(small, monkeypatch):
    def broken(*_):
        raise RecursionError("a pattern line")
    monkeypatch.setattr(loader, "_lint", broken)
    with pytest.raises(LexiconError) as failure:
        _load_again(small)
    assert "a pattern line" not in str(failure.value) and failure.value.__cause__ is None


@pytest.mark.parametrize("place", [0, 1, 2])
@pytest.mark.parametrize("difference", ["flags", "text", "names", "groups"])
def test_the_lint_refuses_a_pattern_that_was_compiled_another_way(difference, place):
    """``_compile_parsed`` uses private parts of ``re``. ``==`` of two patterns says nothing of their names and groups."""
    found = loader.parse_lexicon(_document(_rule(patterns=["\\bplugh\\b", "\\bblip\\b"]), _rule("T-TWO", ["\\bzorp\\b"])))
    text = "\\b(?P<q>zorp|plugh) (blip)\\b"
    right = re.compile(text, re.MULTILINE)
    names, by_index = {"q": 1}, (None, "q", None)
    code = re._compiler._code(re._parser.parse(text, re.MULTILINE), int(re.MULTILINE))

    def built(text=text, flags=right.flags, groups=2, names=names):
        return re._compiler._sre.compile(text, flags, code, groups, names, by_index)

    def lint(compiled):
        rule, own = (0, place) if place < 2 else (1, 0)
        rules = list(found.rules)
        all_of_it = list(rules[rule].compiled)
        all_of_it[own] = compiled
        rules[rule] = replace(rules[rule], compiled=tuple(all_of_it))
        loader._lint_lexicon(replace(found, rules=tuple(rules)))

    lint(right)
    lint(built())
    wrong = {"flags": lambda: re.compile(text), "text": lambda: built(text="\\b(?P<q>zorp|blip) (blip)\\b"), "names": lambda: built(names={}),
             "groups": lambda: built(groups=5)}[difference]()
    if difference in ("names", "groups"):
        assert wrong == right  # why the lint has to compare them itself
    with pytest.raises(LexiconError, match="in two ways"):
        lint(wrong)


def test_a_lexicon_that_the_loader_compiled_another_way_gets_no_digest(small, monkeypatch):
    monkeypatch.setattr(loader, "_compile_parsed", lambda text, parsed: re.compile(text))
    for reads in (loader.renew_lint_digest, _load_again):
        with pytest.raises(LexiconError, match="in two ways"):
            reads(small)
    assert not loader.lint_digest_path(small).exists()


@pytest.mark.parametrize("text", ["\\b(?P<q>zorp|plugh) (blip)\\b", "(a)(?P<q>b)|(?P<r>c)(d)?", "\\bzorp\\b", "(?i:z)orp$"])
def test_a_pattern_compiled_from_its_tree_is_the_one_that_re_compiles(text):
    """A pattern of the lexicon cannot name a group (``P`` is upper case), so the names are tested here."""
    ours, right = loader._compile_parsed(text, re._parser.parse(text, re.MULTILINE)), re.compile(text, re.MULTILINE)
    assert (ours, ours.pattern, ours.flags, ours.groups, dict(ours.groupindex)) == (
        right, right.pattern, right.flags, right.groups, dict(right.groupindex))
    for said in ("zorp blip", "plugh blip", "ab", "c", "cd", "zorp", "Zorp"):
        one, two = ours.search(said), right.search(said)
        assert (one is None) == (two is None)
        if one and two:
            assert (one.regs, one.lastgroup, one.groupdict()) == (two.regs, two.lastgroup, two.groupdict())


_BROKEN = {  # every check that stays on each load, one case each
    "no metadata": lambda d: d.pop("metadata"),
    "another version": lambda d: d["metadata"].update(version="0.0.1"),
    "no rules": lambda d: d.update(rules=[]),
    "a lost rule": lambda d: d["rules"].pop(),
    "a lost pattern": lambda d: d["rules"][0]["patterns"].pop(),
    "totals not last": lambda d: d.update(more=d.pop("totals")),
    "an unknown key": lambda d: d["rules"][0].update(note="x"),
    "an unknown category": lambda d: d["rules"][0].update(category="x"),
    "an unknown level": lambda d: d["rules"][0].update(level="x"),
    "a critical rule that can be negated": lambda d: d["rules"][0].update(level="CRITICAL"),
    "an id twice": lambda d: d["rules"][1].update(id="T-ONE"),
    "an unknown fragment": lambda d: d["rules"][0]["patterns"].__setitem__(0, "\\bzorp {{none}}"),
    "an unused fragment": lambda d: (totals := d.pop("totals")) and d.update(fragments={"a": ["b"]}, totals=totals),
    "upper case": lambda d: d["rules"][0]["patterns"].__setitem__(0, "Zorp"),
    "a pattern that crosses clauses": lambda d: d["rules"][0]["patterns"].__setitem__(0, "zorp\\sblip"),
    "a pattern that does not parse": lambda d: d["rules"][0]["patterns"].__setitem__(0, "zorp(blip"),
    "a pattern that parses and does not compile": lambda d: d["rules"][0]["patterns"].__setitem__(0, "(?<=zorp|a) blip"),
}


@pytest.mark.parametrize("name", sorted(_BROKEN))
def test_every_other_error_stops_the_load_whatever_the_digest_says(small, monkeypatch, linted, name):
    monkeypatch.setattr(loader, "_lint_is_proven", lambda *_: True)  # stronger than any file: the digest always matches
    assert _load_again(small)[0].rules and linted == []
    document = _document()
    _BROKEN[name](document)
    _write(small, document)
    with pytest.raises(LexiconError):
        _load_again(small)


# --- what makes the lint run again ------------------------------------------------------------------------------------

@pytest.mark.parametrize("change", [lambda b: b + b"\n", lambda b: b"# x\n" + b, lambda b: b.replace(b"plugh", b"plugs"),
                                    lambda b: b.replace(b"nobody", b"nobodz"), lambda b: b.replace(b": ", b":  ", 1)])
def test_a_changed_byte_of_the_yaml_runs_the_lint_again(small, linted, change):
    loader.renew_lint_digest(small)
    before = small.read_bytes()
    small.write_bytes(change(before))
    assert small.read_bytes() != before
    linted.clear()
    found, warnings = _load_again(small)
    assert _whole_lint(linted, found) and len(warnings) == 1


def _assert_linted_in_full(path, linted):
    linted.clear()
    found, warnings = _load_again(path)
    assert _whole_lint(linted, found) and len(warnings) == 1


def _code_names():
    return [path.parent.name + "/" + path.name for path in loader._lint_code()]


@pytest.mark.parametrize("index", range(7))
def test_a_changed_byte_of_the_code_that_the_lint_needs_runs_it_again(small, linted, monkeypatch, tmp_path, index):
    code = loader._lint_code()
    assert len(code) == 7, _code_names()
    loader.renew_lint_digest(small)
    copy = tmp_path / code[index].name
    copy.write_bytes(code[index].read_bytes())
    monkeypatch.setattr(loader, "_lint_code", lambda: (*code[:index], copy, *code[index + 1:]))
    linted.clear()
    assert _load_again(small)[1] == [] and linted == []  # the same bytes in another place are the same code
    copy.write_bytes(copy.read_bytes() + b"#")
    _assert_linted_in_full(small, linted)
    copy.unlink()
    _assert_linted_in_full(small, linted)  # code that cannot be read proves nothing


@pytest.mark.parametrize("index", range(7))
@pytest.mark.parametrize("had_one", [True, False])
def test_code_that_changes_while_the_lint_runs_gets_no_digest(small, monkeypatch, tmp_path, index, had_one):
    """The lint runs for minutes on a busy machine: a digest written then would stand for code that judged nothing."""
    file = loader.lint_digest_path(small)
    if had_one:
        file.write_bytes(b"the digest before")
    copies = []
    for path in loader._lint_code():
        copies.append(tmp_path / path.name)
        copies[-1].write_bytes(path.read_bytes())
    real = loader._lint_lexicon

    def saved_meanwhile(lexicon):
        real(lexicon)
        copies[index].write_bytes(copies[index].read_bytes() + b"#")

    monkeypatch.setattr(loader, "_lint_code", lambda: tuple(copies))
    monkeypatch.setattr(loader, "_lint_lexicon", saved_meanwhile)
    with pytest.raises(LexiconError, match="changed") as refused:
        loader.renew_lint_digest(small)
    assert loader.RENEW_LINT_DIGEST in str(refused.value)
    assert file.read_bytes() == b"the digest before" if had_one else not file.exists()
    monkeypatch.setattr(loader, "_lint_lexicon", real)
    loader.renew_lint_digest(small)  # the next one has nothing to say against it
    assert _load_again(small)[1] == []


def test_another_python_runs_the_lint_again(small, linted, monkeypatch):
    loader.renew_lint_digest(small)
    monkeypatch.setattr(sys.implementation, "cache_tag", "cpython-399")
    _assert_linted_in_full(small, linted)


@pytest.mark.parametrize("what", ["the reader of the file", "the levels that page"])
def test_a_lexicon_that_is_read_another_way_runs_the_lint_again(small, linted, monkeypatch, what):
    """The YAML library and the level names decide what the lint is given, so the digest holds what it was given."""
    loader.renew_lint_digest(small)
    real = loader._read_document

    def read(text):
        document = real(text)
        if what == "the reader of the file":
            document["rules"][1]["patterns"][0] = "\\bplugs\\b"
        else:
            document["rules"][1]["level"] = "HIGH"
        return document

    monkeypatch.setattr(loader, "_read_document", read)
    _assert_linted_in_full(small, linted)


def test_the_digest_covers_every_module_that_the_lint_runs():
    """Read from a real lint of the shipped rules, not from a list: every file of Python code that runs in it."""
    ran = set()

    def note(frame, event, _):
        if event == "call":
            ran.add(frame.f_code.co_filename)

    document = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))
    plain = loader._parse_fragments(document["fragments"], document["rules"])
    short = sorted((loader._expand_fragments(pattern, plain, "x") for rule in document["rules"] for pattern in rule["patterns"]), key=len)
    found = loader._build_lexicon(_document(_rule(patterns=[*short[:200], "\\bzorp [a-f]+ (?:blip|by){1,3}\\b(?! to my [a-c]\\Z)"])))
    for cache in (loader._SINGLE_SAMPLES, loader._NEWLINE_SINGLES):
        cache.clear()
    re.purge()
    sys.setprofile(note)
    try:
        loader._lint_lexicon(found)
    finally:
        sys.setprofile(None)
    covered = {str(path) for path in loader._lint_code()}
    assert {Path(loader.__file__).name, "_parser.py", "_compiler.py"} <= {Path(name).name for name in ran}
    # The rest is the interpreter's own (``enum``, ``importlib``), which the Python tag stands for.
    other = {Path(name).name if not name.startswith("<") else name for name in ran - covered}
    assert other <= {"enum.py", "__init__.py", "functools.py", "types.py"} | {n for n in other if n.startswith("<")}
    assert not any("solace" in name or "site-packages" in name for name in ran - covered)


def test_line_ends_of_another_system_are_no_change(small, linted, monkeypatch, tmp_path):
    """Git and the Python installer for Windows write CR LF; the YAML reader and Python read both the same way."""
    loader.renew_lint_digest(small)
    linted.clear()
    small.write_bytes(small.read_bytes().replace(b"\n", b"\r\n"))
    code = []
    for path in loader._lint_code():
        code.append(tmp_path / path.name)
        code[-1].write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    monkeypatch.setattr(loader, "_lint_code", lambda: tuple(code))
    assert _load_again(small)[1] == [] and linted == []
    small.write_bytes(small.read_bytes().replace(b"\r\n", b"\r", 1))
    assert len(_load_again(small)[1]) == 1


# --- what makes a load quick, held without a clock: one parse of each pattern, and no collector meanwhile ----------------

@pytest.mark.parametrize("was_on", [True, False])
def test_the_garbage_collector_is_off_while_the_lexicon_is_read_compiled_and_linted(small, monkeypatch, was_on):
    seen = []
    for name in ("_read_document", "_build_lexicon", "_lint_lexicon"):
        def noted(given, _name=name, _real=getattr(loader, name)):
            seen.append((_name, gc.isenabled()))
            found = _real(given)
            seen.append((_name, gc.isenabled()))
            return found
        monkeypatch.setattr(loader, name, noted)
    try:
        (gc.enable if was_on else gc.disable)()
        _load_again(small)
    finally:
        gc.enable()
    assert seen == [(name, False) for name in ("_read_document", "_build_lexicon", "_lint_lexicon") for _ in range(2)]


def test_a_load_with_a_matching_digest_parses_and_compiles_each_pattern_once(small, monkeypatch):
    loader.renew_lint_digest(small)
    calls = {"parse": [], "_code": []}
    for module, name in ((re._parser, "parse"), (re._compiler, "_code")):
        def noted(given, *rest, _name=name, _real=getattr(module, name), **more):
            calls[_name].append(given if isinstance(given, str) else given.state.str)
            return _real(given, *rest, **more)
        monkeypatch.setattr(module, name, noted)
    re.purge()  # ``re.compile`` must not find a pattern of an earlier load
    found, warnings = _load_again(small)
    texts = [compiled.pattern for rule in found.rules for compiled in rule.compiled]
    assert warnings == [] and len(texts) == 3
    assert {name: [text for text in given if text in texts] for name, given in calls.items()} == {"parse": texts, "_code": texts}


@pytest.mark.parametrize("was_on", [True, False])
@pytest.mark.parametrize("whole", [True, False])
def test_the_garbage_collector_is_as_it_was_after_a_load(small, was_on, whole):
    if not whole:
        small.write_text("rules: [", encoding="utf-8")
    try:
        (gc.enable if was_on else gc.disable)()
        loader._load.cache_clear()
        if whole:
            load_lexicon(small)
        else:
            with pytest.raises(LexiconError):
                load_lexicon(small)
        assert gc.isenabled() is was_on
    finally:
        gc.enable()


# --- the shipped lexicon ----------------------------------------------------------------------------------------------

def test_the_shipped_digest_is_up_to_date():
    data = LEXICON_PATH.read_bytes()
    expected = loader._lint_digest(data, load_lexicon())
    file = loader.lint_digest_path(LEXICON_PATH)
    assert file.is_file() and file.read_text(encoding="utf-8").strip() == expected, (
        f"{file.name} is out of date, so every service runs the whole lint at its start. "
        f"Renew it from the repository root with: {loader.RENEW_LINT_DIGEST}")


def test_the_shipped_lexicon_passes_the_whole_lint_whatever_the_digest_says(linted):
    shipped = load_lexicon()
    linted.clear()
    loader._lint_lexicon(shipped)
    assert _whole_lint(linted, shipped)


def test_the_digest_goes_where_the_lexicon_goes():
    """Every image copies ``src/`` whole and nothing keeps the digest out of the build context or out of git."""
    file = loader.lint_digest_path(LEXICON_PATH)
    assert file.parent == LEXICON_PATH.parent and file.name.startswith(LEXICON_PATH.stem)
    name = file.relative_to(_ROOT).as_posix()
    from fnmatch import fnmatchcase
    for ignore in (".dockerignore", ".gitignore"):
        lines = [line.strip() for line in (_ROOT / ignore).read_text(encoding="utf-8").splitlines()]
        for line in lines:
            if line and not line.startswith(("#", "!")):
                rule = line.strip("/").removeprefix("**/")
                assert not fnmatchcase(name, rule) and not fnmatchcase(file.name, rule), (ignore, line)


@pytest.fixture
def copied(tmp_path):
    """(the folder of the package, its digest file, a function that runs code) in a copy with a small lexicon."""
    for package in ("solace_clinical", "solace_common"):
        shutil.copytree(_ROOT / "src" / package, tmp_path / "src" / package, ignore=shutil.ignore_patterns("__pycache__"))
    home = tmp_path / "src" / "solace_clinical"
    digest = loader.lint_digest_path(_write(home / LEXICON_PATH.name, _document()))
    digest.unlink(missing_ok=True)
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

    def run(code, fails=False):
        done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        assert (done.returncode != 0) is fails, done.stderr[-800:]
        return done.stdout + done.stderr

    return home, digest, run


def _renewal():
    command = re.fullmatch(r'PYTHONPATH=src \.venv/bin/python -c "(.+)"', loader.RENEW_LINT_DIGEST)
    assert command
    return command[1]


def test_the_renewal_command_renews_and_a_change_of_the_code_asks_for_it_again(copied):
    """The command as it is written, in a copy of the packages with a small lexicon, then a real change of each module."""
    home, digest, run = copied
    load = "from solace_clinical import lexicon as x; x.load_lexicon(); print(x.__file__)"
    assert _WARNING in run(load)
    run(_renewal())
    assert digest.is_file() and str(home) in run(load) and _WARNING not in run(load)
    for module in ("lexicon.py", "normalize.py"):
        source = (home / module).read_bytes()
        (home / module).write_bytes(source + b"\n# a change\n")
        assert _WARNING in run(load), module
        (home / module).write_bytes(source)
        assert _WARNING not in run(load), module


@pytest.mark.parametrize("when", ["while it is imported", "before the lint", "while the lint runs"])
def test_the_renewal_command_writes_nothing_when_the_lint_is_saved_meanwhile(copied, when):
    """The code that ran is the code before the save, so its answer is none for the file that the next load finds."""
    home, digest, run = copied
    save = (f"from pathlib import Path; p = Path({str(home / 'lexicon.py')!r}); "
            "save = lambda: p.write_text(p.read_text().replace('MAX_GROUP_REPEAT: int = 8', 'MAX_GROUP_REPEAT: int = 2')); ")
    start = {
        # The module body imports structlog after its own source was read.
        "while it is imported": "import builtins; real = builtins.__import__\n"
                                "def noted(name, *rest, **more):\n"
                                "    if name == 'structlog' and rest and rest[0] and rest[0].get('__name__') == 'solace_clinical.lexicon': save()\n"
                                "    return real(name, *rest, **more)\n"
                                "builtins.__import__ = noted\n",
        "before the lint": "import solace_clinical.lexicon; save()\n",
        "while the lint runs": "import solace_clinical.lexicon as x; real = x._lint_lexicon\n"
                               "x._lint_lexicon = lambda lexicon: (real(lexicon), save())\n",
    }[when]
    before = (home / "lexicon.py").read_bytes()
    said = run(save + start + _renewal(), fails=True)
    assert (home / "lexicon.py").read_bytes() != before
    assert "LexiconError" in said and "changed" in said and not digest.exists()
    assert "at most 2" in run(_renewal(), fails=True)  # the saved lint refuses what the lint before it let through
    assert not digest.exists()


# --- the cheap win that gives the budget with line breaks its margin (item E5) -------------------------------------------

def test_the_quotes_pattern_reads_as_the_one_that_looks_behind_first():
    """The two readings of a message with line breaks cost a fifth less since each alternative starts at a sign."""
    import itertools
    import random

    from solace_clinical.normalize import _OWNERS, _QUOTING

    plain = re.compile(r"[\"_()\[\]{}~<>|*#\x01]+|(?<!\w)'|"
                       + "".join(f"(?<! {word}(?=' [a-z]))" for word in _OWNERS) + r"'(?!\w)")
    parts = ["'", " ", "a", "_", "(", "\u00e9", "\n", " kids", "son"]
    dice = random.Random(12)
    many = ["'", "'", " ", " ", "a", "1", "_", "\"", "\x01", ".", *(f" {word}" for word in _OWNERS)]
    texts = ["".join(some) for size in range(1, 6) for some in itertools.product(parts, repeat=size)]
    texts += ["".join(dice.choices(many, k=dice.randint(4, 14))) for _ in range(30_000)]
    assert [text for text in texts if [m.span() for m in plain.finditer(text)] != [m.span() for m in _QUOTING.finditer(text)]] == []
