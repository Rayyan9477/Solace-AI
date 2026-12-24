"""MVP-080: the profile upsert matches the migrated schema and encrypts PHI (WS-18.4)."""
from __future__ import annotations

import ast
import inspect
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import structlog

from services.personality_service.src import main as personality_main
from services.personality_service.src.domain.entities import PersonalityProfile as EntityProfile
from services.personality_service.src.domain.entities import TraitAssessment
from services.personality_service.src.domain.value_objects import CommunicationStyle, OceanScores
from services.personality_service.src.infrastructure.postgres_repository import (
    PostgresPersonalityRepository,
)
from services.personality_service.src.infrastructure.repository import RepositoryFactory
from solace_common.request_context import acting_as_user
from solace_infrastructure.runtime import StartupDependencyError

PHI_COLUMNS = ("ocean_scores", "communication_style", "assessment_history")


def _insert_values(sql: str, args: tuple) -> dict:
    columns = [c.strip() for c in sql.split("(", 1)[1].split(")", 1)[0].split(",")]
    return dict(zip(columns, args, strict=True))


def _scores(openness: str) -> OceanScores:
    return OceanScores(openness=Decimal(openness), conscientiousness=Decimal("0.6"), extraversion=Decimal("0.5"),
                       agreeableness=Decimal("0.8"), neuroticism=Decimal("0.4"))


def _history(user_id: UUID) -> list[TraitAssessment]:
    """Three different assessments, in no order of score, so that a lost, moved or repeated one shows."""
    return [TraitAssessment(user_id=user_id, ocean_scores=_scores(openness), evidence=[marker])
            for openness, marker in (("0.45", "synthetic-1"), ("0.9", "synthetic-2"), ("0.7125", "synthetic-3"))]


def _profile(**overrides) -> EntityProfile:
    user_id = uuid4()
    scores = _scores("0.7125")
    values = {
        "user_id": user_id, "ocean_scores": scores, "communication_style": CommunicationStyle.from_ocean(scores),
        "assessment_count": 3, "stability_score": Decimal("0.3"), "version": 2,
        "assessment_history": _history(user_id),
    }
    return EntityProfile(**(values | overrides))


async def _saved_row(recording_cpm, repo: PostgresPersonalityRepository, profile: EntityProfile) -> dict:
    await repo.save_profile(profile)
    return _insert_values(*recording_cpm.connection.executed[-1])


async def test_mvp_080_upsert_writes_encryption_key_id_and_ciphertext(recording_cpm, fake_codec) -> None:
    user_id = uuid4()
    entity = EntityProfile(user_id=user_id, ocean_scores=OceanScores.neutral(), assessment_count=1)
    await PostgresPersonalityRepository(codec=fake_codec).save_profile(entity)
    sql, args = recording_cpm.connection.executed[0]
    values = _insert_values(sql, args)
    assert recording_cpm.pool_names == ["default"]
    assert "ON CONFLICT (user_id)" in sql
    assert values["encryption_key_id"] == "fake-k1"
    for column in ("ocean_scores", "communication_style", "assessment_history"):
        assert values[column].startswith("enc:v1:fake-k1:"), column
    plain = fake_codec.decrypt(values["ocean_scores"], field="personality_profiles.ocean_scores", owner_id=user_id)
    assert '"openness": 0.5' in plain


async def test_mvp_080_upsert_keeps_id_owner_and_creation_time_and_updates_the_rest(recording_cpm, fake_codec) -> None:
    await PostgresPersonalityRepository(codec=fake_codec).save_profile(_profile())
    sql, args = recording_cpm.connection.executed[0]
    insert, update = sql.split("DO UPDATE SET")
    updated = {part.split("=")[0].strip() for part in update.split(",")}
    columns = set(_insert_values(insert, args))
    assert len(columns) == len(args)
    assert updated == columns - {"id", "user_id", "created_at"}
    assert all(f"{column} = EXCLUDED.{column}" in update for column in updated)


async def test_mvp_080_save_locks_the_user_before_the_upsert_in_the_same_transaction(recording_cpm, fake_codec) -> None:
    """Two first saves of one profile share its id, which ON CONFLICT (user_id) does not cover."""
    repo = PostgresPersonalityRepository(codec=fake_codec)
    profiles = [_profile(), _profile()]
    for profile in profiles:
        await repo.save_profile(profile)
    statements = recording_cpm.connection.statements
    assert recording_cpm.modes == ["transaction", "transaction"]
    assert [sql.split()[0] for sql, _ in statements] == ["SELECT", "INSERT"] * 2
    locks = statements[::2]
    assert all("pg_advisory_xact_lock(" in sql and "'personality_profiles:'" in sql for sql, _ in locks)
    assert [args for _, args in locks] == [(str(profile.user_id),) for profile in profiles]


async def test_mvp_080_phi_columns_round_trip_and_are_bound_to_column_and_owner(recording_cpm, fake_codec) -> None:
    from services.personality_service.src.infrastructure.postgres_repository import (
        PERSONALITY_PHI_FIELDS,
    )

    assert PERSONALITY_PHI_FIELDS == PHI_COLUMNS
    repo = PostgresPersonalityRepository(codec=fake_codec)
    profile = _profile()
    row = await _saved_row(recording_cpm, repo, profile)
    for column in PHI_COLUMNS:
        fake_codec.decrypt(row[column], field=f"personality_profiles.{column}", owner_id=profile.user_id)
    recording_cpm.connection.rows = [row]
    assert await repo.get_profile_by_user(profile.user_id) == profile
    recording_cpm.connection.rows = [row | {"user_id": uuid4()}]
    with pytest.raises(ValueError, match="AAD mismatch"):
        await repo.get_profile_by_user(profile.user_id)


async def test_mvp_080_a_profile_without_scores_stores_encrypted_empty_values(recording_cpm, fake_codec) -> None:
    repo = PostgresPersonalityRepository(codec=fake_codec)
    profile = EntityProfile(user_id=uuid4())
    row = await _saved_row(recording_cpm, repo, profile)
    plain = {c: fake_codec.decrypt(row[c], field=f"personality_profiles.{c}", owner_id=profile.user_id)
             for c in PHI_COLUMNS}
    assert plain == {"ocean_scores": "{}", "communication_style": "{}", "assessment_history": "[]"}
    recording_cpm.connection.rows = [row]
    assert await repo.get_profile_by_user(profile.user_id) == profile


@pytest.mark.parametrize("column", PHI_COLUMNS)
@pytest.mark.parametrize("stored", [{"openness": 0.91}, {}, [], None])
async def test_mvp_080_an_unencrypted_column_is_refused_without_its_value(
        recording_cpm, fake_codec, column, stored) -> None:
    repo = PostgresPersonalityRepository(codec=fake_codec)
    profile = _profile()
    recording_cpm.connection.rows = [await _saved_row(recording_cpm, repo, profile) | {column: stored}]
    with pytest.raises(ValueError) as excinfo:
        await repo.get_profile_by_user(profile.user_id)
    assert str(excinfo.value) == "unencrypted personality column"


async def test_mvp_080_writes_use_one_transaction_and_reads_do_not(recording_cpm, fake_codec) -> None:
    repo = PostgresPersonalityRepository(codec=fake_codec, pool_name="other")
    user_id = uuid4()

    async def _modes(call) -> list[str]:
        recording_cpm.modes.clear()
        await call
        return list(recording_cpm.modes)

    recording_cpm.connection.status = "DELETE 1"
    assert await _modes(repo.save_profile(_profile())) == ["transaction"]
    assert await _modes(repo.delete_profile(uuid4())) == ["transaction"]
    with acting_as_user(user_id):
        assert await _modes(repo.delete_user_data(user_id)) == ["transaction"]
    for read in (repo.get_profile(uuid4()), repo.get_profile_by_user(user_id), repo.list_profiles(),
                 repo.get_assessment(uuid4()), repo.list_user_assessments(user_id), repo.get_snapshot(uuid4()),
                 repo.list_snapshots(uuid4()), repo.get_statistics()):
        assert await _modes(read) == ["acquire"]
    assert set(recording_cpm.pool_names) == {"other"}


async def test_mvp_080_nothing_clinical_is_logged(recording_cpm, fake_codec) -> None:
    repo = PostgresPersonalityRepository(codec=fake_codec)
    profile = _profile()
    with structlog.testing.capture_logs() as logs:
        recording_cpm.connection.rows = [await _saved_row(recording_cpm, repo, profile)]
        await repo.get_profile_by_user(profile.user_id)
        recording_cpm.connection.status = "DELETE 1"
        with acting_as_user(profile.user_id):
            await repo.delete_user_data(profile.user_id)
    assert logs
    allowed = {"event", "log_level", "profile_id", "user_id", "deleted_count"}
    assert set().union(*logs) <= allowed


async def test_mvp_080_dead_assessment_and_snapshot_writers_fail_without_sql(recording_cpm, fake_codec) -> None:
    repo = PostgresPersonalityRepository(codec=fake_codec)
    with pytest.raises(NotImplementedError):
        await repo.save_assessment(object())
    with pytest.raises(NotImplementedError):
        await repo.save_snapshot(object())
    assert recording_cpm.connection.executed == []
    assert recording_cpm.pool_names == []


LEGACY = {"configure_phi_encryption", "get_phi_encryptor", "FieldEncryptor", "create_field_encryptor"}


def test_cr10_repository_adopts_the_if13_codec_and_no_legacy_encryptor() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    repo_tree = ast.parse((src / "infrastructure" / "postgres_repository.py").read_text(encoding="utf-8"))
    assert "solace_security.phi_codec" in {n.module for n in ast.walk(repo_tree) if isinstance(n, ast.ImportFrom)}
    offenders = []
    for path in src.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        names |= {getattr(n.func, "id", None) or getattr(n.func, "attr", None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        if names & LEGACY:
            offenders.append(path.name)
    assert offenders == []


def test_mvp_080_the_repository_has_one_way_to_get_a_connection() -> None:
    assert list(inspect.signature(PostgresPersonalityRepository).parameters) == ["codec", "pool_name"]
    assert not hasattr(PostgresPersonalityRepository, "POOL_NAME")
    source = inspect.getsource(inspect.getmodule(PostgresPersonalityRepository))
    assert "FeatureFlags" not in source and "except ImportError" not in source


def test_mvp_080_the_factory_holds_no_state_and_needs_its_inputs() -> None:
    for name in ("configure", "get_default", "reset", "_instance", "_postgres_client", "_use_postgres", "_schema"):
        assert not hasattr(RepositoryFactory, name), name
    with pytest.raises(TypeError):
        RepositoryFactory.create_unit_of_work()


def _build(environment: str = "development", *, pg_pool: object | None = None, phi_codec: object | None = None):
    runtime = SimpleNamespace(pg_pool=pg_pool, phi_codec=phi_codec, redis=None, event_plane=None)
    settings = personality_main.SETTINGS.model_copy(update={"environment": environment})
    return personality_main.build_personality_orchestrator(runtime, settings, llm_client=None)


def test_mvp_080_strict_build_without_the_codec_fails_instead_of_dropping_durability() -> None:
    runtime = SimpleNamespace(pg_pool=object(), phi_codec=None, redis=None, event_plane=None)
    settings = personality_main.SETTINGS.model_copy(update={"environment": "staging"})
    with pytest.raises(StartupDependencyError):
        personality_main.build_personality_orchestrator(runtime, settings, llm_client=None)


@pytest.mark.parametrize(("service_env", "bare_env"), [
    ("staging", "test"), ("production", "test"), ("development", "staging"), ("development", "production")])
@pytest.mark.parametrize("missing", ["postgres", "phi_codec"])
def test_mvp_080_strict_by_either_environment_names_the_missing_dependency(
        monkeypatch, fake_codec, service_env, bare_env, missing) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare_env)
    present = {"pg_pool": object(), "phi_codec": fake_codec}
    present["pg_pool" if missing == "postgres" else missing] = None
    with pytest.raises(StartupDependencyError) as excinfo:
        _build(service_env, **present)
    assert excinfo.value.component == missing


@pytest.mark.parametrize("environment", ["development", "staging"])
def test_mvp_080_build_with_postgres_and_the_codec_persists(fake_codec, environment) -> None:
    with structlog.testing.capture_logs() as logs:
        orchestrator = _build(environment, pg_pool=object(), phi_codec=fake_codec)
    assert isinstance(orchestrator._repository, PostgresPersonalityRepository)
    assert orchestrator._repository._codec is fake_codec
    assert "personality_persistence_disabled" not in [entry["event"] for entry in logs]


@pytest.mark.parametrize(("has_pool", "missing"), [(True, ["phi_codec"]), (False, ["postgres", "phi_codec"])])
def test_mvp_080_dev_build_without_the_codec_warns_once_and_writes_nothing(has_pool, missing) -> None:
    with structlog.testing.capture_logs() as logs:
        orchestrator = _build(pg_pool=object() if has_pool else None)
    assert orchestrator._repository is None
    warnings = [entry for entry in logs if entry["event"] == "personality_persistence_disabled"]
    assert warnings == [{"event": "personality_persistence_disabled", "log_level": "warning", "missing": missing}]
