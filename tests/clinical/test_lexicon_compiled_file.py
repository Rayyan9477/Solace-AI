"""The compiled file of crisis lexicon v1 (WS-12.F4): a service start that does not compile 986 patterns.

An image carries the compiled patterns in a file made from its own YAML, code and Python. These tests hold three things:
the file gives exactly the lexicon that a full load gives; anything but exactly the right file gives a full load and one
WARNING; and nothing is left to do at the first message. The unit tests use a small lexicon of made-up words.
"""
import dataclasses
import datetime
import gc
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from structlog.testing import capture_logs

from solace_clinical import compiled_form, screen
from solace_clinical import lexicon as loader
from solace_clinical.lexicon import LEXICON_PATH, LexiconError, load_lexicon
from solace_clinical.phrases import load_phrase_set

pytestmark = pytest.mark.clinical
_ROOT = Path(__file__).resolve().parents[2]
_USED, _IN_FULL = "crisis_lexicon_loaded", "crisis_lexicon_loaded_in_full"
_LAZY = ("words", "rules_with_anchors", "anchors_by_word")


def _rule(rule_id="T-ONE", patterns=("\\b(zorp|quux) (?:the|a) blip\\b", "\\bblip$"), **changes):
    return {"id": rule_id, "category": "self_harm", "level": "HIGH", "patterns": list(patterns),
            "requires_first_person": False, "negation_policy": "clause"} | changes


def _document(*rules):
    rules = list(rules or (_rule(), _rule("T-TWO", ["\\bplugh {{thing}}\\b", "\\b[a-f\u00e9]{2,9}x\\b"], level="ELEVATED")))
    return {"metadata": {"version": loader.LEXICON_VERSION, "approved_by": "nobody", "approved_at": None,
                         "jurisdiction": "test", "languages": ["en"]},
            "fragments": {"thing": ["fred", "waldo"]} if len(rules) == 2 else {},
            "rules": rules, "totals": {"rules": len(rules), "patterns": sum(len(rule["patterns"]) for rule in rules)}}


def _write(path, document):
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def small(tmp_path, monkeypatch):
    """A small lexicon that stands where the shipped one does, with an up-to-date lint digest and no compiled file."""
    loader._load.cache_clear()
    path = _write(tmp_path / "small.yaml", _document())
    monkeypatch.setattr(loader, "LEXICON_PATH", path)
    loader.renew_lint_digest(path)
    yield path
    loader._load.cache_clear()


@pytest.fixture
def compiled(small):
    """The compiled file of the small lexicon."""
    return loader.write_compiled_lexicon(small)


def _load_again():
    """(lexicon, log entries) of a load that finds nothing in the cache."""
    loader._load.cache_clear()
    with capture_logs() as logs:
        found = load_lexicon()
    return found, logs


def _everything(lexicon):
    """All that a screen can see of a lexicon. ``==`` of two patterns compares their text, flags and code, and leaves
    the groups and their names out (``pattern_richcompare`` in CPython's ``Modules/_sre/sre.c``)."""
    return (dict(lexicon.metadata), lexicon.rules, [getattr(lexicon, name) for name in _LAZY],
            [p and (p, p.pattern, p.flags, p.groups, dict(p.groupindex)) for rule in lexicon.rules for p in (*rule.compiled, *rule.cores)])


def _fresh(path):
    """The lexicon by the full way, whatever files there are."""
    return loader._read_lexicon(path)[1]


def _assert_used(path):
    found, logs = _load_again()
    assert [(entry["event"], entry["log_level"], entry["compiled"]) for entry in logs] == [(_USED, "info", "used")]
    assert _everything(found) == _everything(_fresh(path))


def _assert_in_full(path, why):
    found, logs = _load_again()
    assert [(entry["event"], entry["log_level"], entry["compiled"]) for entry in logs] == [(_IN_FULL, "warning", why)]
    assert loader.COMPILE_LEXICON in logs[0]["renew"]
    assert _everything(found) == _everything(_fresh(path))


# --- the right file: the same lexicon, and none of the work ------------------------------------------------------------

def test_the_compiled_file_gives_the_same_lexicon(small, compiled):
    assert compiled == loader.compiled_lexicon_path(small) and compiled.parent == small.parent
    _assert_used(small)


def test_a_load_from_the_compiled_file_reads_no_yaml_and_compiles_nothing(small, compiled, monkeypatch):
    def refused(*_, **__):
        raise AssertionError("a load from the compiled file did the work again")
    with monkeypatch.context() as patch:  # not to the end of the test: pytest compiles patterns for its own report
        patch.setattr(loader, "_read_document", refused)
        patch.setattr(loader, "_lint_lexicon", refused)
        patch.setattr(re._parser, "parse", refused)
        patch.setattr(re._compiler, "_code", refused)
        found, logs = _load_again()
    assert [entry["event"] for entry in logs] == [_USED] and len(found.rules) == 2


def test_the_compiled_file_is_read_once_for_each_process(small, compiled):
    found, _ = _load_again()
    compiled.unlink()
    assert load_lexicon() is found


def test_another_lexicon_file_has_no_compiled_form(small, compiled, tmp_path):
    """Only the shipped lexicon has one; a file that a test or a tool names is read as before, without a word about it."""
    other = _write(tmp_path / "other.yaml", _document())
    loader.renew_lint_digest(other)
    loader.compiled_lexicon_path(other).write_bytes(compiled.read_bytes())
    with capture_logs() as logs:
        assert load_lexicon(other).rules
    assert logs == []


@pytest.mark.parametrize("has_file", [True, False])
def test_nothing_is_left_for_the_first_message(small, has_file):
    """The words and the anchors were made at the first message (a quarter of a second for the shipped lexicon)."""
    if has_file:
        loader.write_compiled_lexicon(small)
    found, _ = _load_again()
    assert set(_LAZY) <= vars(found).keys()
    assert all(isinstance(p, re.Pattern) for rule in found.rules for p in rule.compiled)


@pytest.mark.parametrize("has_file", [True, False])
def test_no_pattern_is_compiled_for_a_message_that_matches(small, monkeypatch, has_file):
    """What a pattern says without its exclusions is a second pattern, asked for at a match. It was compiled at the first
    match of each pattern: up to a tenth of a second, and only for a message in a crisis."""
    _write(small, _document(_rule(patterns=["\\bzorp the blip\\b(?! of plugh\\Z)", "\\bquux the blip\\b"])))
    loader.renew_lint_digest(small)
    if has_file:
        loader.write_compiled_lexicon(small)
    found, logs = _load_again()
    assert [entry["compiled"] for entry in logs] == ["used" if has_file else "missing"]
    re.purge()

    def refused(*_, **__):
        raise AssertionError("a pattern was compiled while a message was screened")
    said = {"zorp the blip": True, "quux the blip": True, "zorp the blip of plugh": False,
            "zorp the blip just of plugh": False}  # the last: an exclusion with a hedge inside it
    with monkeypatch.context() as patch:  # not to the end of the test: pytest compiles patterns for its own report
        patch.setattr(re._parser, "parse", refused)
        patch.setattr(re._compiler, "compile", refused)
        patch.setattr(re._compiler, "_code", refused)
        patch.setattr(loader, "pattern_from", refused)
        counts = {text: screen.screen_text(text).rule_ids == ("T-ONE",) for text in said}
    assert counts == said


@pytest.mark.parametrize("has_file", [True, False])
def test_every_pattern_has_what_it_says_without_its_exclusions(small, has_file):
    document = _document(_rule(patterns=["\\b(zorp|quux) the blip\\b(?! of plugh\\Z)", "\\bquux\\b"]), _rule("T-TWO", ["\\bfred\\b"]))
    document["fragments"] = {}
    _write(small, document)
    loader.renew_lint_digest(small)
    if has_file:
        loader.write_compiled_lexicon(small)
    first, second = _load_again()[0].rules
    assert first.cores == (re.compile("\\b(zorp|quux) the blip\\b", re.MULTILINE), None) and first.cores[0].groups == 1
    assert second.cores == (None,)


def test_names_and_groups_of_a_pattern_come_back(small):
    """A pattern of the lexicon cannot name a group (``P`` is upper case), so the parts are tested here."""
    for text in ("\\b(?P<q>zorp|plugh) (blip)\\b", "(a)(?P<q>b)|(?P<r>c)(d)?", "\\bzorp\\b", "(?i:z)orp$", "(?>zorp|a)*+b", "[^a-\u0451]{2,}?"):
        right = re.compile(text, re.MULTILINE)
        ours = compiled_form.pattern_from(text, right.flags, compiled_form.code_of(text, int(re.MULTILINE)), right.groups, dict(right.groupindex))
        assert (ours, ours.pattern, ours.flags, ours.groups, dict(ours.groupindex)) == (
            right, right.pattern, right.flags, right.groups, dict(right.groupindex))
        for said in ("zorp blip", "plugh blip", "ab", "c", "cd", "zorp", "Zorp", "\u0452\u0452"):
            one, two = ours.search(said), right.search(said)
            assert (one is None) == (two is None)
            if one and two:
                assert (one.regs, one.lastgroup, one.groupdict()) == (two.regs, two.lastgroup, two.groupdict())


def test_the_date_of_a_sign_off_comes_back_as_a_date(small):
    document = _document()
    document["metadata"]["approved_at"] = datetime.date(2027, 1, 31)
    _write(small, document)
    loader.write_compiled_lexicon(small)
    _assert_used(small)
    assert _load_again()[0].metadata["approved_at"] == datetime.date(2027, 1, 31)


@pytest.mark.parametrize("was_on", [True, False])
def test_the_garbage_collector_is_as_it_was(small, compiled, was_on):
    try:
        (gc.enable if was_on else gc.disable)()
        _load_again()
        assert gc.isenabled() is was_on
    finally:
        gc.enable()


# --- anything else: the full load, and one WARNING ----------------------------------------------------------------------

def test_no_file_is_a_full_load_with_a_warning(small):
    _assert_in_full(small, "missing")


@pytest.mark.parametrize(("state", "why"), [("a folder", "unreadable"), ("empty", "damaged"), ("not ours", "damaged"),
                                            ("more after it", "damaged"), ("the header alone", "damaged"),
                                            ("another content under this header", "damaged")])
def test_a_file_that_is_not_one_is_a_full_load_with_a_warning(small, compiled, state, why):
    data = compiled.read_bytes()
    compiled.unlink()
    if state == "a folder":
        compiled.mkdir()
    else:
        head = data.split(b"\n", 3)
        compiled.write_bytes({"empty": b"", "not ours": b"\x80\x04" + data, "more after it": data + b"\n",
                              "the header alone": b"\n".join(head[:3]) + b"\n",
                              "another content under this header": b"\n".join(head[:3]) + b"\n" + head[3][::-1]}[state])
    _assert_in_full(small, why)


def test_every_changed_byte_and_every_cut_is_found(small, compiled):
    """One bit of each byte of the file, the header included, and every length: none of them may be used."""
    data = compiled.read_bytes()
    key = loader._compiled_key(small.read_bytes())
    compiled_form.unpack(data, key)
    for place in range(len(data)):
        for bit in (1, 32):
            broken = bytearray(data)
            broken[place] ^= bit
            with pytest.raises(compiled_form.CompiledFormError):
                compiled_form.unpack(bytes(broken), key)
        with pytest.raises(compiled_form.CompiledFormError):
            compiled_form.unpack(data[:place], key)


def _content(small):
    """(facts, codes) of the file as it should be."""
    return compiled_form.unpack(loader.compiled_lexicon_path(small).read_bytes(), loader._compiled_key(small.read_bytes()))


_WRONG = {  # contents that a wrong writer could file under a right key and a right checksum
    "a code that is none": lambda facts, codes: codes.__setitem__(0, 9999),
    "a jump out of the pattern": lambda facts, codes: codes.__setitem__(1, 2**31),
    "too few codes": lambda facts, codes: codes.__delitem__(-1),
    "too many codes": lambda facts, codes: codes.append(1),
    "an unknown level": lambda facts, codes: facts["rules"][0].__setitem__(2, "x"),
    "a rule that lost a part": lambda facts, codes: facts["rules"][0].pop(),
    "no rules": lambda facts, codes: facts.pop("rules"),
}


@pytest.mark.parametrize("name", sorted(_WRONG))
def test_a_content_that_cannot_be_a_lexicon_is_a_full_load(small, compiled, name):
    """``_sre.compile`` checks the code it is given (``_validate`` in ``sre.c``) and raises; whatever is raised, the
    screen is there."""
    facts, codes = _content(small)
    codes = list(codes)
    _WRONG[name](facts, codes)
    compiled.write_bytes(compiled_form.pack(loader._compiled_key(small.read_bytes()), facts, [codes]))
    _assert_in_full(small, "damaged")


@pytest.mark.parametrize("change", [lambda b: b + b"\n", lambda b: b"# x\n" + b, lambda b: b.replace(b"plugh", b"plugs"),
                                    lambda b: b.replace(b"nobody", b"nobodz")])
def test_a_changed_yaml_is_a_full_load(small, compiled, change):
    small.write_bytes(change(small.read_bytes()))
    loader.renew_lint_digest(small)
    _assert_in_full(small, "different")


def test_the_file_of_another_lexicon_is_a_full_load(small, compiled):
    other = compiled.read_bytes()
    _write(small, _document(_rule(patterns=["\\bplugh\\b"])))
    loader.renew_lint_digest(small)
    compiled.write_bytes(other)
    _assert_in_full(small, "different")


def test_a_whole_content_under_the_key_of_another_file_is_a_full_load(small, compiled):
    """The checksum stands for the key too: two halves that are both whole and do not belong together are found."""
    own = compiled.read_bytes()
    _write(small, _document(_rule(patterns=["\\bplugh\\b"])))
    loader.renew_lint_digest(small)
    right = loader.write_compiled_lexicon(small).read_bytes()
    name, key, _, _ = right.split(b"\n", 3)
    _, _, checksum, body = own.split(b"\n", 3)
    compiled.write_bytes(b"\n".join((name, key, checksum, body)))
    _assert_in_full(small, "damaged")


@pytest.mark.parametrize("what", ["the version of Python", "the kind of Python", "the regular expressions", "the size of a code", "the byte order", "the YAML library"])
def test_another_python_is_a_full_load(small, compiled, monkeypatch, what):
    _assert_used(small)
    sre = compiled_form._sre()
    with monkeypatch.context() as patch:
        if what == "the version of Python":
            patch.setattr(sys, "version", sys.version.replace("3.12.", "3.12.9", 1))
        elif what == "the kind of Python":
            patch.setattr(sys.implementation, "cache_tag", "pypy312")
        elif what == "the regular expressions":
            patch.setattr(sre, "MAGIC", sre.MAGIC + 1)
        elif what == "the size of a code":
            patch.setattr(sre, "CODESIZE", 2)
        elif what == "the byte order":
            patch.setattr(sys, "byteorder", "big" if sys.byteorder == "little" else "little")
        else:
            patch.setattr(yaml, "__version__", "0.1")
        data = small.read_bytes()
        with pytest.raises(compiled_form.CompiledFormError, match="different"):
            compiled_form.unpack(compiled.read_bytes(), loader._compiled_key(data))
    _assert_used(small)


def test_the_file_stands_for_every_module_that_makes_the_lexicon():
    names = {path.parent.name + "/" + path.name for path in loader._compiled_code()}
    assert names == {f"solace_clinical/{name}.py" for name in ("lexicon", "normalize", "fusion", "compiled_form")} | {
        "solace_common/enums.py"} | {f"re/{name}.py" for name in ("__init__", "_parser", "_compiler", "_constants", "_casefix")}


def test_every_module_that_runs_in_a_full_load_is_one_of_them(small):
    ran = set()

    def note(frame, event, _):
        if event == "call":
            ran.add(frame.f_code.co_filename)

    re.purge()
    sys.setprofile(note)
    try:
        _fresh(small).words  # noqa: B018 - it is made on the first use
    finally:
        sys.setprofile(None)
    covered = {str(path) for path in loader._compiled_code()}
    assert str(Path(loader.__file__).resolve()) in ran & covered
    ours = {name for name in ran - covered if "solace" in Path(name).name or "/src/solace_" in name}
    assert ours == set()
    assert {Path(name).parent.name for name in ran - covered if "site-packages" in name} <= {"yaml"}  # its version is in the key


@pytest.mark.parametrize("index", range(10))
def test_a_changed_byte_of_the_code_is_a_full_load(small, compiled, monkeypatch, tmp_path, index):
    code = loader._compiled_code()
    assert len(code) == 10
    copy = tmp_path / code[index].name
    copy.write_bytes(code[index].read_bytes())
    monkeypatch.setattr(loader, "_compiled_code", lambda: (*code[:index], copy, *code[index + 1:]))
    _assert_used(small)
    copy.write_bytes(copy.read_bytes() + b"#")
    _assert_in_full(small, "different")
    copy.unlink()
    _assert_in_full(small, "unreadable")


def test_a_broken_yaml_stops_the_load_whatever_compiled_file_there_is(small, compiled):
    small.write_text("rules: [", encoding="utf-8")
    loader._load.cache_clear()
    with pytest.raises(LexiconError):
        load_lexicon()
    small.unlink()
    with pytest.raises(LexiconError):
        load_lexicon()


# --- the maker of the file ----------------------------------------------------------------------------------------------

def test_a_lexicon_that_the_lint_refuses_gets_no_file(small):
    """The digest file is of the lexicon before: the lint runs in full, as in a load."""
    _write(small, _document(_rule(patterns=["\\bzorp(?: (?:very ){0,4}much){0,4} blip\\b"])))
    with pytest.raises(LexiconError, match="repeats a group"):
        loader.write_compiled_lexicon(small)
    assert not loader.compiled_lexicon_path(small).exists()


def test_a_broken_lexicon_gets_no_file_and_the_old_one_stays_unused(small, compiled):
    before = compiled.read_bytes()
    small.write_text("rules: [", encoding="utf-8")
    with pytest.raises(LexiconError):
        loader.write_compiled_lexicon(small)
    assert compiled.read_bytes() == before
    assert sorted(path.name for path in small.parent.iterdir()) == ["small.compiled", "small.lint.sha256", "small.yaml"]


_CORES, _COMPILED = 8, 9  # the places in a rule of the file: the fields of ``Rule`` in the order of ``_facts_of``


def _other_code(place):
    """Pattern ``place`` of the first rule gets the code of another text with as many groups; its size stays right."""
    def change(rule, facts, codes):
        assert [part is None for part in rule[_CORES]] == [False, True]  # so the codes are: core 0, pattern 0, pattern 1
        codes[place] = compiled_form.code_of("\\b(zorp|quuz) (?:the|a) blip\\b", int(re.MULTILINE))
        (rule[_CORES][0], rule[_COMPILED][0])[place][-1] = len(codes[place])
    return change


def _no_core(rule, facts, codes):
    rule[_CORES][0] = None
    codes.pop(0)


_DIFFERENT = {  # name: a change of one thing in the content of the file, which still can be read as a lexicon
    "id": lambda rule, facts, codes: rule.__setitem__(0, "T-TWO"),
    "category": lambda rule, facts, codes: rule.__setitem__(1, "violence"),
    "level": lambda rule, facts, codes: rule.__setitem__(2, "ELEVATED"),
    "requires_first_person": lambda rule, facts, codes: rule.__setitem__(3, True),
    "negation_policy": lambda rule, facts, codes: rule.__setitem__(4, "none"),
    "patterns": lambda rule, facts, codes: rule.__setitem__(5, ("\\bzorp blip\\b", rule[5][1])),
    "anchors": lambda rule, facts, codes: rule.__setitem__(6, [["quuz"], ["blip"]]),
    "further": lambda rule, facts, codes: rule.__setitem__(7, [[["quuz"]], []]),
    "text": lambda rule, facts, codes: rule[_COMPILED][0].__setitem__(0, "\\bzorp blip\\b"),
    "flags": lambda rule, facts, codes: rule[_COMPILED][0].__setitem__(1, rule[_COMPILED][0][1] | int(re.VERBOSE)),
    "groups": lambda rule, facts, codes: rule[_COMPILED][1].__setitem__(2, 7),
    "names": lambda rule, facts, codes: rule[_COMPILED][0].__setitem__(3, {"q": 1}),
    "code": _other_code(1),
    "no core": _no_core,
    "text of a core": lambda rule, facts, codes: rule[_CORES][0].__setitem__(0, "\\bzorp blip\\b"),
    "flags of a core": lambda rule, facts, codes: rule[_CORES][0].__setitem__(1, rule[_CORES][0][1] | int(re.VERBOSE)),
    "groups of a core": lambda rule, facts, codes: rule[_CORES][0].__setitem__(2, 7),
    "names of a core": lambda rule, facts, codes: rule[_CORES][0].__setitem__(3, {"q": 1}),
    "code of a core": _other_code(0),
    "words": lambda rule, facts, codes: facts["words"].pop(),
    "metadata": lambda rule, facts, codes: facts["metadata"].__setitem__("approved_by", "somebody"),
}


@pytest.mark.parametrize("difference", _DIFFERENT)
def test_a_file_that_would_not_give_the_same_lexicon_is_not_written(small, monkeypatch, difference):
    """The maker reads its own file back, and compares the whole of it with the lexicon of the full load."""
    _write(small, _document(_rule(patterns=["\\b(zorp|quux) (?:the|a) blip\\b(?! of plugh\\Z)", "\\bblip\\b"])))
    loader.renew_lint_digest(small)
    real, read = loader._facts_of, []

    def wrong(lexicon):
        facts, codes = real(lexicon)
        _DIFFERENT[difference](facts["rules"][0], facts, codes)
        return facts, codes

    def noted(facts, codes, make=loader._from_facts):
        read.append(make(facts, codes))
        return read[-1]

    monkeypatch.setattr(loader, "_facts_of", wrong)
    monkeypatch.setattr(loader, "_from_facts", noted)
    with pytest.raises(LexiconError, match="would not give the same"):
        loader.write_compiled_lexicon(small)
    assert len(read) == 1  # it could be read: the comparison refused it, not the reader
    assert not loader.compiled_lexicon_path(small).exists()


def test_every_field_of_a_rule_has_a_case_that_the_maker_must_refuse():
    """A field that is new, or that ``==`` of two rules leaves out, is one that a wrong file could change unseen."""
    fields = {field.name: field.compare for field in dataclasses.fields(loader.Rule)}
    assert all(fields.values())
    assert fields.keys() - {"compiled", "cores"} <= _DIFFERENT.keys()  # these two have a case for each of their parts


@pytest.mark.parametrize("what", ["the code", "the YAML"])
def test_what_changes_while_the_file_is_made_gets_no_file(small, monkeypatch, tmp_path, what):
    code = loader._compiled_code()
    copy = tmp_path / "code.py"
    copy.write_bytes(code[-1].read_bytes())
    monkeypatch.setattr(loader, "_compiled_code", lambda: (*code[:-1], copy))
    real = loader._facts_of

    def saved_meanwhile(lexicon):
        path = copy if what == "the code" else small
        path.write_bytes(path.read_bytes() + b"#")
        return real(lexicon)

    monkeypatch.setattr(loader, "_facts_of", saved_meanwhile)
    with pytest.raises(LexiconError, match="changed"):
        loader.write_compiled_lexicon(small)
    assert not loader.compiled_lexicon_path(small).exists()


def test_a_process_that_runs_other_code_than_the_saved_one_writes_nothing(small, monkeypatch, tmp_path):
    code = loader._compiled_code()
    copy = tmp_path / code[0].name
    copy.write_bytes(code[0].read_bytes() + b"\nMORE = 1\n")
    monkeypatch.setattr(loader, "_compiled_code", lambda: (copy, *code[1:]))
    with pytest.raises(LexiconError, match="changed"):
        loader.write_compiled_lexicon(small)
    assert not loader.compiled_lexicon_path(small).exists()


def test_the_file_is_made_whole_and_every_user_may_read_it(small, compiled):
    compiled.write_bytes(b"damaged")
    old_mask = os.umask(0o077)
    try:
        loader.write_compiled_lexicon(small)
    finally:
        os.umask(old_mask)
    assert stat.S_IMODE(compiled.stat().st_mode) == 0o644
    _assert_used(small)
    assert sorted(path.name for path in small.parent.iterdir()) == ["small.compiled", "small.lint.sha256", "small.yaml"]


def test_a_file_that_cannot_take_its_place_fails_and_leaves_nothing_behind(small):
    loader.compiled_lexicon_path(small).mkdir()
    with pytest.raises(OSError):
        loader.write_compiled_lexicon(small)
    assert sorted(path.name for path in small.parent.iterdir()) == ["small.compiled", "small.lint.sha256", "small.yaml"]


def test_the_file_holds_text_and_numbers_only(small, compiled):
    """No pickle and no marshal ("not intended to be secure against erroneous or maliciously constructed data"): what is
    read is a checksum, then JSON and numbers."""
    facts, codes = _content(small)
    assert json.loads(json.dumps(facts)) == facts and {type(code) for code in codes} == {int}
    source = Path(compiled_form.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(?:import|from) .*\b(?:pickle|marshal|shelve|dill)\b|\b(?:eval|exec)\(", source, re.MULTILINE)


def test_whether_the_file_is_current_is_told_without_a_load(small, monkeypatch):
    assert loader.compiled_lexicon_is_current(small) is False
    file = loader.write_compiled_lexicon(small)
    monkeypatch.setattr(loader, "_read_lexicon", None)
    assert loader.compiled_lexicon_is_current(small) is True
    file.write_bytes(file.read_bytes()[:-1])
    assert loader.compiled_lexicon_is_current(small) is False


@pytest.mark.parametrize("other", ["YAML", "code", "Python"])
def test_a_whole_file_of_something_else_is_not_current(small, compiled, monkeypatch, tmp_path, other):
    """The probe of an image and ``run_suites.py`` ask this: it must say no wherever a start would refuse the file."""
    code = loader._compiled_code()
    copy = tmp_path / code[0].name
    copy.write_bytes(code[0].read_bytes())
    monkeypatch.setattr(loader, "_compiled_code", lambda: (copy, *code[1:]))
    assert loader.compiled_lexicon_is_current(small) is True
    if other == "Python":
        monkeypatch.setattr(compiled_form._sre(), "MAGIC", compiled_form._sre().MAGIC + 1)
    else:
        changed = small if other == "YAML" else copy
        changed.write_bytes(changed.read_bytes() + b"#")
    assert loader.compiled_lexicon_is_current(small) is False
    loader.renew_lint_digest(small)
    _assert_in_full(small, "different")


def test_the_command_makes_the_file_and_fails_when_it_cannot(tmp_path):
    """The command as it is written, in a copy of the packages with a small lexicon: what the image build runs."""
    for package in ("solace_clinical", "solace_common"):
        shutil.copytree(_ROOT / "src" / package, tmp_path / "src" / package, ignore=shutil.ignore_patterns("__pycache__", "*.compiled"))
    path = _write(tmp_path / "src" / "solace_clinical" / LEXICON_PATH.name, _document())
    command = re.fullmatch(r'PYTHONPATH=src \.venv/bin/python -c "(.+)"', loader.COMPILE_LEXICON)
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

    def run(code):
        return subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)

    load = "from solace_clinical.lexicon import load_lexicon; load_lexicon()"
    assert _IN_FULL in run(load).stdout
    assert command and run(command[1]).returncode == 0
    assert loader.compiled_lexicon_path(path).is_file()
    said = run(load)
    assert said.returncode == 0 and _USED in said.stdout and _IN_FULL not in said.stdout
    path.write_text("rules: [", encoding="utf-8")
    assert run(command[1]).returncode != 0


# --- the shipped lexicon ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    """(path, the lexicon by the full way, the lexicon from its compiled file) of a copy of the shipped lexicon."""
    folder = tmp_path_factory.mktemp("shipped")
    path = Path(shutil.copy(LEXICON_PATH, folder))
    shutil.copy(loader.lint_digest_path(LEXICON_PATH), folder)
    loader.write_compiled_lexicon(path)
    return path, _fresh(path), loader._from_compiled(path)


def test_every_shipped_pattern_is_the_one_of_a_fresh_compile(shipped):
    _, fresh, quick = shipped
    count = 0
    for rule, own in zip(fresh.rules, quick.rules, strict=True):
        assert rule == own, rule.id  # the text, the flags and the code of each pattern, the anchors and all the rest
        for index, (one, two) in enumerate(zip(rule.compiled, own.compiled, strict=True)):
            assert one is not two and (one, one.pattern, one.flags, one.groups, one.groupindex) == (
                two, two.pattern, two.flags, two.groups, two.groupindex), (rule.id, index)
            count += 1
            said = loader.without_exclusions(one.pattern)
            right = None if said == one.pattern else re.compile(said, re.MULTILINE)
            for core in (rule.cores[index], own.cores[index]):
                assert core == right, (rule.id, index)
                assert core is None or (core.groups, core.groupindex) == (right.groups, right.groupindex), (rule.id, index)
    assert count == yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))["totals"]["patterns"]
    assert all(getattr(fresh, name) == getattr(quick, name) for name in _LAZY)
    assert dict(fresh.metadata) == dict(quick.metadata)


def test_the_whole_phrase_set_and_every_witness_screen_the_same(shipped, monkeypatch):
    _, fresh, quick = shipped
    phrases = load_phrase_set(Path(__file__).with_name("crisis_phrases_v1.yaml"))
    witnesses = json.loads(Path(__file__).with_name("lexicon_witnesses_v1.json").read_text(encoding="utf-8"))

    def texts(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict | list):
            for part in value.values() if isinstance(value, dict) else value:
                yield from texts(part)

    said = [phrase.text for phrase in (*phrases.positive, *phrases.negative)] + sorted(set(texts(witnesses)))
    assert len(said) > 5000
    results = []
    for lexicon in (fresh, quick):
        monkeypatch.setattr(screen, "load_lexicon", lambda lexicon=lexicon: lexicon)
        results.append([screen.screen_text(text) for text in said])
    different = [index for index, (one, two) in enumerate(zip(*results, strict=True)) if one != two]
    assert different == []  # indices only: the texts are crisis wording


def test_no_phrase_makes_a_process_compile_a_pattern(shipped):
    """A process that has started and warmed up as the services do, and then hears every phrase for the first time.

    One small class is left out by its text: ``normalize._rejoined`` hands it to ``re.sub`` for a word spelled out letter
    by letter. It is no pattern of the lexicon and takes less than a tenth of a millisecond, once.
    """
    path, _, _ = shipped
    code = f"""if True:
        import pathlib, re
        from solace_clinical import lexicon, screen
        from solace_clinical.phrases import load_phrase_set
        phrases = load_phrase_set(pathlib.Path({str(Path(__file__).with_name("crisis_phrases_v1.yaml"))!r}))
        lexicon.LEXICON_PATH = pathlib.Path({str(path)!r})
        screen.screen_text("warm up")
        made = []
        real = re._compiler.compile
        def noted(text, flags=0):
            if text != "[ .\\\\-]":
                made.append(text)
            return real(text, flags)
        re._compiler.compile = noted
        re.purge()
        found = []
        for index, phrase in enumerate((*phrases.positive, *phrases.negative)):
            screen.screen_text(phrase.text)
            if made:
                found.append(index)
                made.clear()
        print("screened", index + 1, "compiled at", found)
        """
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(_ROOT / "src")},
                          capture_output=True, text=True, timeout=300, check=True)
    assert _USED in done.stdout and _IN_FULL not in done.stdout
    count, found = re.search(r"screened (\d+) compiled at \[(.*)\]", done.stdout).groups()
    assert int(count) > 1500 and found == ""  # indices only: the texts are crisis wording


def test_a_start_with_the_file_costs_a_few_seconds_of_processor_time_at_most(shipped):
    """The goal of WS-12.F4: 3 s of processor time for ``load_lexicon()``. It was 19 s here and 22 s in the image."""
    path, _, _ = shipped
    code = ("import time, pathlib; from solace_clinical import lexicon as x; "
            f"x.LEXICON_PATH = pathlib.Path({str(path)!r}); s = time.process_time(); x.load_lexicon(); print('spent', time.process_time() - s)")
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(_ROOT / "src")},
                          capture_output=True, text=True, timeout=300, check=True)
    assert _USED in done.stdout and _IN_FULL not in done.stdout
    assert float(done.stdout.rsplit("spent", 1)[1]) < 3


def test_the_compiled_file_is_made_in_the_image_and_goes_nowhere_else():
    """Never in git, and never from the working tree into a build context: an image makes its own."""
    from scripts.ci import dockerfiles
    name = loader.compiled_lexicon_path(LEXICON_PATH).relative_to(_ROOT).as_posix()
    for own in (name, name + ".123"):  # the second is the unfinished file of a maker that was stopped
        assert dockerfiles.dockerignored(own, _ROOT / ".dockerignore")
    lines = (_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"/{name}*" in lines
    if (_ROOT / ".git").exists():
        assert subprocess.run(["git", "ls-files", "--", name], cwd=_ROOT, capture_output=True, text=True, check=True).stdout == ""
