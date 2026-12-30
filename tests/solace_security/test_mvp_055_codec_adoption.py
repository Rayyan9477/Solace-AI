"""MVP-055 closure: every wired PHI repository uses the IF-13 codec; nothing uses the ORM-only listeners.

Three stores would write PHI in clear, and a case here holds each of them where it is until it uses the codec:

- the safety service's Postgres repositories for assessments, plans, incidents and risk profiles
  (``SAFETY_REPOSITORY``): nothing builds them;
- the memory service's Weaviate vectors (``WEAVIATE_REPOSITORY``), which hold the text of memories and crisis events:
  off by default, and a strict service refuses to start with them (D-04);
- the analytics service's ClickHouse tables (``CLICKHOUSE_REPOSITORY``), which hold whole event payloads: out of scope
  (D-18), and nothing configures them.

This is a source lock (AST, so comments and docstrings do not count). It does not show that every column is
ciphertext: the per-service real-infrastructure suites that read raw SQL do that. ADOPTERS is the contract of
CR-10; it and CLEAR_STORES are amended only by a ledger Ruling.
"""
from __future__ import annotations

import ast
import pathlib
import re
from collections.abc import Iterator

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
CODEC_MODULE = "solace_security.phi_codec"
SEALS_AND_OPENS = ("encrypt", "decrypt")
ADOPTERS = {
    "services/user-service/src/infrastructure/postgres_repository.py": ("WS-14", SEALS_AND_OPENS),
    "services/user-service/src/mfa.py": ("WS-08", SEALS_AND_OPENS),
    "services/safety_service/src/domain/escalation.py": ("WS-12", SEALS_AND_OPENS),
    "services/diagnosis_service/src/infrastructure/postgres_repository.py": ("WS-16", SEALS_AND_OPENS),
    "services/diagnosis_service/src/infrastructure/redis_session_repository.py": ("WS-16", SEALS_AND_OPENS),
    "services/therapy_service/src/infrastructure/postgres_repository.py": ("WS-15", SEALS_AND_OPENS),
    "services/therapy_service/src/infrastructure/redis_session_repository.py": ("WS-15.16", SEALS_AND_OPENS),
    "services/memory_service/src/infrastructure/postgres_repo.py": ("WS-17", SEALS_AND_OPENS),
    "services/memory_service/src/infrastructure/redis_cache.py": ("WS-17", SEALS_AND_OPENS),
    "services/personality_service/src/infrastructure/postgres_repository.py": ("WS-18", SEALS_AND_OPENS),
    "services/orchestrator_service/src/langgraph/checkpointer.py": ("WS-10", SEALS_AND_OPENS),
    # Stores no encrypted text: it keeps crisis records past an erasure under the codec's pseudonym (D-24). See
    # test_mvp_055_notification_keeps_crisis_records_under_the_codecs_pseudonym.
    "services/notification-service/src/main.py": ("WS-13", ()),
}
# The stores that only take sealed text: the adopter that seals it, and the one method that takes it. See
# test_mvp_055_a_store_of_sealed_text_gets_nothing_else.
SEALED_STORES = {
    "services/user-service/src/infrastructure/mfa_repository.py": (
        "services/user-service/src/mfa.py", "upsert_pending_factor"),
}
SAFETY_REPOSITORY = "services/safety_service/src/infrastructure/repository.py"
WEAVIATE_REPOSITORY = "services/memory_service/src/infrastructure/weaviate_repo.py"
CLICKHOUSE_REPOSITORY = "services/analytics-service/src/repository.py"
# The other modules that insert rows, and why they do not use the codec.
CLEAR_STORES = {
    SAFETY_REPOSITORY: "PHI in clear, never built: see test_mvp_055_the_clear_safety_repositories_stay_unwired",
    WEAVIATE_REPOSITORY: "PHI in clear, refused in strict: see test_mvp_055_only_the_guarded_branch_builds_weaviate",
    CLICKHOUSE_REPOSITORY: "PHI in clear, never configured: see test_mvp_055_nothing_configures_clickhouse",
    "services/safety_service/src/infrastructure/database.py": "the catalogue of contraindication rules, no user data",
    "services/safety_service/src/db/contraindication_db.py": "the catalogue of contraindication rules, no user data",
    "services/safety_service/src/infrastructure/risk_state_repository.py": "crisis levels, a time and a count; never a text",
    "services/notification-service/src/infrastructure/crisis_alert_repository.py": "ids, codes, hashes and times",
    "services/notification-service/src/infrastructure/delivery_repository.py": "ids, codes and hashes; no caller gives a title",
    "services/orchestrator_service/src/infrastructure/thread_registry.py": "ids and the channel",
    "services/user-service/src/infrastructure/admission_repository.py": "the blind index of an address, who admitted it and when",
    "services/user-service/src/infrastructure/oauth_account_repository.py": "ids; the email column is always NULL",
    "services/user-service/src/password_reset.py": "the user's id, the hash of a one-time token, and times",
}
# Per adopter with the column ``encryption_key_id``: the places that write it, and the uses of the codec's key id.
# Safety's two helpers read it, and its insert and its raise pass that value on as ``key_id``.
KEY_ID_WRITES_AND_STAMPS = {
    "services/user-service/src/infrastructure/postgres_repository.py": (3, 3),
    "services/safety_service/src/domain/escalation.py": (3, 4),
    "services/diagnosis_service/src/infrastructure/postgres_repository.py": (2, 2),
    # Three inserts. The upsert part of the plan's one is a text of its own (WS-15.18): it takes the stamp of the insert.
    # And the update that seals the technique names of the rows from before (WS-15.F4).
    "services/therapy_service/src/infrastructure/postgres_repository.py": (5, 4),
    "services/memory_service/src/infrastructure/postgres_repo.py": (1, 1),
    "services/personality_service/src/infrastructure/postgres_repository.py": (1, 1),
}
INSERT = re.compile(r"\binsert\s+into\b", re.IGNORECASE)
# The writes that take no SQL text: asyncpg, the batches of Weaviate and of the shared client around it, and the ORM.
CLIENT_INSERTS = {"copy_records_to_table", "copy_records", "add_object", "insert_many", "insert_batch", "batch_insert",
                  "bulk_save_objects", "bulk_insert_mappings"}
SESSION_INSERTS = {"add", "add_all", "merge"}
# A module that imports one of these can write through it under any name, so the import counts.
STORE_MODULES = ("sqlalchemy.orm", "sqlalchemy.ext.asyncio", "solace_infrastructure.database.entities",
                 "solace_infrastructure.weaviate")
LEGACY = {"configure_phi_encryption", "get_phi_encryptor", "FieldEncryptor", "create_field_encryptor"}


def _tree(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8", errors="ignore"))


def _imports_codec(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == CODEC_MODULE:
                return True
            if node.module == "solace_security" and any(alias.name == "phi_codec" for alias in node.names):
                return True
        elif isinstance(node, ast.Import) and any(alias.name == CODEC_MODULE for alias in node.names):
            return True
    return False


def _from_codec(tree: ast.Module, names: tuple[str, ...]) -> set[str]:
    """The local names under which the module imports ``names`` from the codec's module."""
    return {alias.asname or alias.name for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == CODEC_MODULE
            for alias in node.names if alias.name in names}


def _seals(tree: ast.Module, name: str) -> list[ast.expr]:
    """Every use of the codec's ``name`` or ``name``_fields, called or handed on as a function.

    A Fernet cipher has ``encrypt`` and ``decrypt`` too, so these two count only on something called a codec, or with
    the codec's own argument ``owner_id``.
    """
    imported = _from_codec(tree, (f"{name}_fields",))
    owned = {id(part) for node in ast.walk(tree) if isinstance(node, ast.Call)
             and any(keyword.arg == "owner_id" for keyword in node.keywords) for part in (node.func, *node.args)}
    return [node for node in ast.walk(tree)
            if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in imported)
            or (isinstance(node, ast.Attribute) and (node.attr == f"{name}_fields" or (
                node.attr == name and (id(node) in owned or "codec" in ast.unparse(node.value).lower()))))]


def _calls(tree: ast.Module, name: str) -> bool:
    called = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    if name in SEALS_AND_OPENS:
        return bool({id(func) for func in called} & {id(node) for node in _seals(tree, name)})
    return any((getattr(func, "id", None) or getattr(func, "attr", None)) == name for func in called)


def _texts(tree: ast.Module) -> list[str]:
    """Every string of the code without the docstrings. An f-string is one text, with ``?`` for its values."""
    texts, seen = [], set()
    for node in ast.walk(tree):  # a parent comes before its children
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            seen.add(id(node.value))
        elif isinstance(node, ast.JoinedStr):
            seen |= {id(part) for part in node.values}
            texts.append("".join(str(part.value) if isinstance(part, ast.Constant) else "?" for part in node.values))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in seen:
            texts.append(node.value)
    return texts


def _key_id_writes(tree: ast.Module) -> int:
    """The places that write ``encryption_key_id``: SQL statements, dict entries, item assignments and keywords."""
    count = sum(bool(re.search(r"\binsert\s+into\b[^;]*encryption_key_id|encryption_key_id\s*=", text, re.IGNORECASE))
                for text in _texts(tree))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            count += sum(getattr(key, "value", None) == "encryption_key_id" for key in node.keys)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            count += getattr(node.slice, "value", None) == "encryption_key_id"
        elif isinstance(node, ast.keyword):
            count += node.arg == "encryption_key_id"
    return count


def _key_id_stamps(tree: ast.Module) -> int:
    """The uses of the codec's ``active_key_id``, or of a ``key_id`` taken from it. A comparison writes nothing."""
    compared = {id(n) for node in ast.walk(tree) if isinstance(node, ast.Compare) for n in (node.left, *node.comparators)}
    return sum(isinstance(n.ctx, ast.Load) and id(n) not in compared for n in ast.walk(tree)
               if (isinstance(n, ast.Attribute) and n.attr == "active_key_id")
               or (isinstance(n, ast.Name) and n.id == "key_id"))


def _imported_modules(tree: ast.Module) -> set[str]:
    """The dotted names that the module imports. ``from a import b`` gives ``a`` and ``a.b``."""
    names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
    return names


def _inserts(tree: ast.Module) -> bool:
    """SQL text with an INSERT in any spelling, SQLAlchemy's ``insert``, the ORM, or a write of a database client.

    It does not see a write to Redis, an UPDATE alone, or a write behind a method with another name.
    """
    if any(INSERT.search(text) for text in _texts(tree)):
        return True
    imported = _imported_modules(tree)
    if any(name == store or name.startswith(f"{store}.") for name in imported for store in STORE_MODULES):
        return True
    if any(name.startswith("sqlalchemy.") and name.endswith(".insert") for name in imported):
        return True
    called = {id(node.func): node for node in ast.walk(tree) if isinstance(node, ast.Call)}
    awaited = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Await)}
    handed_on = {id(part) for call in called.values() for part in call.args}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        receiver = ast.unparse(node.value).lower()
        if node.attr == "insert":
            # ``list.insert`` is called with a position and one value, never awaited and never handed on.
            call = called.get(id(node))
            if id(node) in handed_on or receiver.endswith(("client", ".data", "weaviate")):
                return True
            if call and (id(call) in awaited or call.keywords or len(call.args) != 2
                         or isinstance(getattr(call.args[0], "value", None), str)):
                return True
        elif node.attr in CLIENT_INSERTS:
            return True
        elif node.attr in SESSION_INSERTS and receiver.endswith(("session", "session()")):
            return True
    return False


def _uses(node: ast.AST, names: set[str]) -> list[ast.expr]:
    """Every place under ``node`` that uses one of ``names`` when it runs, also under an alias. A type hint does not."""
    names = names | {alias.asname for n in ast.walk(node) if isinstance(n, ast.ImportFrom)
                     for alias in n.names if alias.name in names and alias.asname}
    hints = [getattr(n, field, None) for n in ast.walk(node) for field in ("annotation", "returns")]
    hinted = {id(part) for hint in hints if hint for part in ast.walk(hint)}
    return [n for n in ast.walk(node) if isinstance(n, ast.Name | ast.Attribute) and isinstance(n.ctx, ast.Load)
            and id(n) not in hinted and (n.id if isinstance(n, ast.Name) else n.attr) in names]


def _bindings(node: ast.AST, name: str) -> list[str]:
    """What ``node`` binds ``name`` to, in the order of the source. ``?`` is any form but a plain assignment."""
    values = {id(target): ast.unparse(n.value) for n in ast.walk(node)
              if isinstance(n, ast.Assign | ast.AnnAssign) and n.value
              for target in (n.targets if isinstance(n, ast.Assign) else [n.target])}
    bound = [n for n in ast.walk(node) if name in (getattr(n, "id", None), getattr(n, "attr", None))
             and not isinstance(n.ctx, ast.Load)]
    return [values.get(id(n), "?") for n in sorted(bound, key=lambda n: n.lineno)]


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    (found,) = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    return found


def _users(names: set[str], *but: str) -> list[str]:
    """The service modules, without ``but``, that import or name one of ``names``, a type hint included."""
    users = []
    for relative, tree in _service_modules():
        used = {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(tree)}
        used |= {alias.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for alias in n.names}
        users += [f"{relative}: {name}" for name in sorted(names & used) if relative not in but]
    return users


def _service_modules() -> Iterator[tuple[str, ast.Module]]:
    """The path and the tree of every service module. ``config_service`` is frozen (D-19)."""
    for path in (REPO / "services").rglob("*.py"):
        relative = path.relative_to(REPO)
        if not {"tests", "__pycache__", "config_service"} & set(relative.parts):
            yield relative.as_posix(), _tree(path)


def _adopter_tree(relative: str) -> ast.Module:
    path = REPO / relative
    return _tree(path) if path.is_file() else ast.Module(body=[], type_ignores=[])


def test_mvp_055_every_phi_repository_imports_the_codec():
    missing = [f"{relative} ({owner})" for relative, (owner, _) in ADOPTERS.items()
               if not _imports_codec(_adopter_tree(relative))]
    assert missing == []


def test_mvp_055_every_phi_repository_calls_the_codec():
    """An import proves nothing: a type hint is enough for one."""
    missing = []
    for relative, (owner, required) in ADOPTERS.items():
        tree = _adopter_tree(relative)
        missing += [f"{relative}: {name} ({owner})" for name in required if not _calls(tree, name)]
    assert missing == []


def test_mvp_055_notification_keeps_crisis_records_under_the_codecs_pseudonym():
    """The erasure gets the codec's own function, not one that only has its name or that returns the real id."""
    tree = _adopter_tree("services/notification-service/src/main.py")
    built = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and getattr(node.func, "id", None) == "build_notification_erasure"]
    given = [ast.unparse(keyword.value) for call in built for keyword in call.keywords if keyword.arg == "pseudonym"]
    assert given == ["crisis_pseudonym"]
    # Nothing else in the module binds the name.
    assert _from_codec(tree, ("crisis_pseudonym",)) == {"crisis_pseudonym"}
    imports = {(node.module, alias.name) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for alias in node.names if "crisis_pseudonym" in (alias.name, alias.asname)}
    assert imports == {(CODEC_MODULE, "crisis_pseudonym")}
    rebound = [node.lineno for node in ast.walk(tree)
               if (isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) and node.id == "crisis_pseudonym")
               or (isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == "crisis_pseudonym")
               or (isinstance(node, ast.arg) and node.arg == "crisis_pseudonym")]
    assert rebound == []


def test_mvp_055_every_key_id_column_is_stamped_from_the_codec():
    """A row's ``encryption_key_id`` names the key that sealed it, never a constant such as 'primary'.

    The counts are exact: a stamp that turns into a constant, and a new write of the column, both need a look here.
    """
    trees = {relative: _adopter_tree(relative) for relative in ADOPTERS}
    counts = {relative: (_key_id_writes(tree), _key_id_stamps(tree)) for relative, tree in trees.items()}
    assert {relative: found for relative, found in counts.items() if found[0]} == KEY_ID_WRITES_AND_STAMPS
    assert [relative for relative, tree in trees.items() if _holds_the_constant_key_id(tree)] == []


def test_mvp_055_therapy_seals_and_opens_every_listed_column():
    """A name in ``THERAPY_PHI_FIELDS`` proves nothing: each column goes through the codec in both directions. The names
    of the techniques that a person practised are among them (WS-15.F4)."""
    tree = _adopter_tree("services/therapy_service/src/infrastructure/postgres_repository.py")
    fields, = (ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.AnnAssign)
               and getattr(node.target, "id", None) == "THERAPY_PHI_FIELDS")
    assert {"skills_acquired", "skills_in_progress"} <= set(fields["treatment_plans"])
    assert "skills_practiced" in fields["therapy_sessions"]
    repositories = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            tables = [ast.literal_eval(part.value) for part in node.body if isinstance(part, ast.Assign)
                      and [ast.unparse(target) for target in part.targets] == ["TABLE"]]
            repositories |= dict.fromkeys(tables, node)
    for table, columns in fields.items():
        found = {"encrypt": set(), "decrypt": set()}
        for call in ast.walk(repositories[table]):
            name = getattr(getattr(call, "func", None), "attr", "").removesuffix("_json").removeprefix("_")
            if isinstance(call, ast.Call) and name in found:
                found[name] |= {arg.value for arg in call.args if isinstance(arg, ast.Constant)}
        assert found == {"encrypt": set(columns), "decrypt": set(columns)}, table


def _holds_the_constant_key_id(tree: ast.Module) -> bool:
    """Whether 'primary' stands anywhere as a value or in SQL. As the name of a dict entry it is a word of its own, such as
    the primary hypothesis of a diagnosis: nothing is stamped with it."""
    names = sum(getattr(key, "value", None) == "primary" for node in ast.walk(tree) if isinstance(node, ast.Dict)
                for key in node.keys)
    texts = list(_texts(tree))
    return texts.count("primary") > names or any("'primary'" in text for text in texts)


@pytest.mark.parametrize("source, found", [
    ("row = {'encryption_key_id': 'primary'}", True),
    ("store(key_id='primary')", True),
    ("KEY = 'primary'", True),
    ("sql = \"INSERT INTO t (encryption_key_id) VALUES ('primary')\"", True),
    ("shown = {'primary': 'primary'}", True),
    ("shown = {'primary': first}", False),
])
def test_mvp_055_the_constant_key_id_is_told_from_the_name_of_an_entry(source, found):
    assert _holds_the_constant_key_id(ast.parse(source)) is found


def test_mvp_055_every_module_that_seals_or_inserts_is_listed():
    """The list is not closed: a new store is an adopter, or CLEAR_STORES says why its rows need no codec.

    ``_inserts`` names the writes that it does not see.
    """
    sealing, inserting = set(), set()
    for relative, tree in _service_modules():
        if any(_seals(tree, name) for name in SEALS_AND_OPENS) or _key_id_writes(tree):
            sealing.add(relative)
        if _inserts(tree):
            inserting.add(relative)
    assert sealing - set(ADOPTERS) == set(SEALED_STORES)
    assert inserting - set(ADOPTERS) - set(SEALED_STORES) == set(CLEAR_STORES)


@pytest.mark.parametrize("store", SEALED_STORES)
def test_mvp_055_a_store_of_sealed_text_gets_nothing_else(store):
    """The text comes straight from the codec, with the id of the key that sealed it, and only its adopter gives it."""
    adopter, method = SEALED_STORES[store]
    assert adopter in ADOPTERS and _key_id_writes(_tree(REPO / store)) == 1
    users = {relative for relative, tree in _service_modules() if any(
        getattr(node, "attr", None) == method or getattr(node, "value", None) == method for node in ast.walk(tree))}
    assert users == {adopter}
    given = []
    for function in ast.walk(_adopter_tree(adopter)):
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            for call in ast.walk(function):
                if isinstance(call, ast.Call) and getattr(call.func, "attr", None) == method:
                    _, text, key_id = call.args
                    sources = [ast.unparse(node.value.func) for node in ast.walk(function)
                               if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                               and [ast.unparse(target) for target in node.targets] == [ast.unparse(text)]]
                    bound = [node for node in ast.walk(function) if isinstance(node, ast.Name)
                             and isinstance(node.ctx, ast.Store) and node.id == ast.unparse(text)]
                    given.append((sources, len(bound), ast.unparse(key_id)))
    assert given == [(["self._codec.encrypt"], 1, "self._codec.active_key_id")]


@pytest.mark.parametrize("source", [
    "codec.encrypt(a)",
    "get_phi_codec().encrypt_fields(row, ())",
    "self._phi.encrypt(a, field=f, owner_id=o)",
    "asyncio.to_thread(self._phi.encrypt, a, field=f, owner_id=o)",
    "seal = self._codec.encrypt",
    "phi_codec.encrypt_fields(row, (), owner_id=o)",
    "from solace_security.phi_codec import encrypt_fields\nencrypt_fields(row, (), owner_id=o)",
    "from solace_security.phi_codec import encrypt_fields as seal\nseal(row, (), owner_id=o)",
])
def test_mvp_055_the_scan_sees_each_listed_form_of_sealing(source):
    assert _seals(ast.parse(source), "encrypt")
    assert _seals(ast.parse(source.replace("encrypt", "decrypt")), "decrypt")


@pytest.mark.parametrize("source", [
    "self.cipher.encrypt(a)", "def encrypt(self, a, *, owner_id): ...", "'codec.encrypt(a)'",
])
def test_mvp_055_the_scan_does_not_take_another_cipher_for_the_codec(source):
    assert _seals(ast.parse(source), "encrypt") == []


@pytest.mark.parametrize("source", [
    "q = 'INSERT INTO t (a) VALUES ($1)'",
    "q = 'insert into t (a) values ($1)'",
    "q = 'INSERT  INTO t (a) VALUES ($1)'",
    "q = f'Insert\\n      into {table} (a)'",
    "from sqlalchemy.dialects.postgresql import insert as pg_insert",
    "sa.insert(table).values(a=1)",
    "table.insert().values(a=1)",
    "asyncio.to_thread(coll.data.insert, properties=p)",
    "self._client.insert('t', rows)",
    "conn.copy_records_to_table('t', records=rows)",
    "batch.add_object(properties=p)",
    "coll.data.insert_many(rows)",
    # The shared Weaviate client (solace_infrastructure.weaviate), and a store under any name
    "from solace_infrastructure.weaviate import WeaviateClient",
    "from solace_infrastructure import weaviate",
    "import solace_infrastructure.weaviate as vectors",
    "self._client.insert_batch('MemoryRecord', objects)",
    "vectors.batch_insert('MemoryRecord', objects)",
    "weaviate.insert('MemoryRecord', properties)",
    "vectors.insert('MemoryRecord', properties)",
    "vectors.insert(COLLECTION, properties, vector)",
    "vectors.insert(COLLECTION, properties=properties)",
    "async def f(): await vectors.insert(COLLECTION, properties)",
    "asyncio.to_thread(vectors.insert, COLLECTION, properties)",
    # The ORM
    "from solace_infrastructure.database.entities import TherapySession",
    "from solace_infrastructure.database import entities",
    "from sqlalchemy.orm import Session",
    "from sqlalchemy.ext.asyncio import AsyncSession",
    "session.add(TherapyNote(text=note))",
    "self._session.add_all(notes)",
    "async def f(): await db_session.merge(note)",
    "Session().add(note)",
    "db.bulk_save_objects(notes)",
    "db.bulk_insert_mappings(TherapyNote, rows)",
])
def test_mvp_055_the_scan_sees_each_listed_form_of_insert(source):
    assert _inserts(ast.parse(source))


@pytest.mark.parametrize("source", [
    "items.insert(0, a)", "items.insert(middle, a)", "'INSERT INTO t'", "q = 'reinsert into'",
    "seen.add(a)", "active_sessions.add(session_id)", "session.messages.add(a)", "left.merge(right)",
    "from sqlalchemy import select", "from solace_infrastructure.database import ConnectionPoolManager",
])
def test_mvp_055_the_scan_takes_nothing_else_for_an_insert(source):
    assert not _inserts(ast.parse(source))


def test_mvp_055_only_the_guarded_branch_builds_weaviate():
    """Its vectors hold the text in clear. Seal it before strict may turn Weaviate on, or anything else builds it."""
    main = "services/memory_service/src/main.py"
    type_hint = "services/memory_service/src/domain/service.py"  # the import is for the type checker only
    names = {"WeaviateRepository"}
    users = _users(names, WEAVIATE_REPOSITORY)
    assert sorted(users) == [f"{type_hint}: WeaviateRepository", f"{main}: WeaviateRepository"]
    # The class's own module has no factory for it, and the module with the type hint does not use it.
    assert _uses(_adopter_tree(WEAVIATE_REPOSITORY), names) == []
    assert _uses(_adopter_tree(type_hint), names) == []
    # One build in main.py, whatever it is called there, and it is in the guarded branch.
    tree = _adopter_tree(main)
    guards = [node for node in ast.walk(tree) if isinstance(node, ast.If)
              and ast.unparse(node.test) == "weaviate_settings.enabled"]
    guarded = [use for guard in guards for part in guard.body for use in _uses(part, names)]
    assert [ast.unparse(use) for use in _uses(tree, names)] == ["WeaviateRepository"]
    assert len(guarded) == 1
    refusal = guards[0].body[0]
    assert isinstance(refusal, ast.If) and ast.unparse(refusal.test) == "strict"
    assert isinstance(refusal.body[0], ast.Raise)


def test_mvp_055_nothing_configures_clickhouse():
    """Its events table holds whole event payloads in clear. Not configured, the service keeps them in process."""
    tree = _adopter_tree(CLICKHOUSE_REPOSITORY)
    names = {"ClickHouseRepository", "configure_repository", "create_repository"}
    assert names <= {getattr(node, "name", None) for node in ast.walk(tree)}
    switches = {"_repository_config", "_repository_instance"}
    assert _users(names, CLICKHOUSE_REPOSITORY) == []
    assert [user for user in _users(switches, CLICKHOUSE_REPOSITORY) if "analytics-service" in user] == []
    # The module itself makes no configuration, and calls neither of the two functions that take one.
    assert _uses(tree, {"ClickHouseConfig", "configure_repository", "create_repository"}) == []
    # So these two builds need a configuration from a caller, and the switch is off until it gets one.
    builds = {name: [ast.unparse(node) for node in ast.walk(_function(tree, name)) if isinstance(node, ast.Call)
                     and _uses(node.func, {"ClickHouseRepository"})] for name in ("create_repository", "get_repository")}
    assert builds == {"create_repository": ["ClickHouseRepository(config)"],
                      "get_repository": ["ClickHouseRepository(_repository_config)"]}
    assert len(_uses(tree, {"ClickHouseRepository"})) == 2
    assert _bindings(tree, "_repository_config") == ["None", "config", "None"]
    for name in ("configure_repository", "create_repository"):
        function = _function(tree, name)
        assert [ast.unparse(default) for default in function.args.defaults] == ["None"]
        assert _bindings(function, "config") == []


def test_mvp_055_the_clear_safety_repositories_stay_unwired():
    """They bind crisis text, safety plans and contacts as they are. Make them use the codec before anything builds one."""
    tree = _adopter_tree(SAFETY_REPOSITORY)
    names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef | ast.FunctionDef)
             and (node.name.startswith("Postgres") or node.name.lower().endswith("factory"))}
    assert {"get_repository_factory", "PostgresSafetyRepositoryFactory", "PostgresSafetyPlanRepository"} <= names
    package = SAFETY_REPOSITORY.replace("repository.py", "__init__.py")  # only exports them
    users = [user for user in _users(names, SAFETY_REPOSITORY, package) if user.startswith("services/safety_service/")]
    # Nor does a function or a value with another name hand one out, in the module or in the package.
    hidden = [ast.unparse(use) for part in tree.body if getattr(part, "name", None) not in names
              for use in _uses(part, names)]
    hidden += [ast.unparse(use) for use in _uses(_adopter_tree(package), names)]
    hidden += [alias.asname for node in ast.walk(_adopter_tree(package)) if isinstance(node, ast.ImportFrom)
               for alias in node.names if alias.name in names and alias.asname]
    assert SAFETY_REPOSITORY in ADOPTERS or users + hidden == []


def test_mvp_055_no_service_uses_the_retired_orm_listener_path():
    offenders, scanned = [], 0
    for relative, tree in _service_modules():
        scanned += 1
        names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
        names |= {getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                  for node in ast.walk(tree) if isinstance(node, ast.Call)}
        if names & LEGACY:
            offenders.append(relative)
    assert scanned > 0
    assert offenders == []


def test_mvp_055_bootstrap_warms_the_codec():
    bootstrap = REPO / "src" / "solace_infrastructure" / "runtime" / "bootstrap.py"
    assert _calls(_tree(bootstrap), "get_phi_codec")
