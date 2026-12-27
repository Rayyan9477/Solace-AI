"""MVP-096: therapy repositories write the migrated columns, as solace_app under RLS, with PHI encrypted at rest."""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import asyncpg
import fakeredis.aioredis
import pytest
from structlog.testing import capture_logs

from services.therapy_service.src.domain.entities import (
    HomeworkEntity,
    InterventionEntity,
    TherapySessionEntity,
    TreatmentGoalEntity,
    TreatmentPlanEntity,
)
from services.therapy_service.src.domain.value_objects import OutcomeMeasure, Technique
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.main import TherapyServiceAppSettings, build_therapy_components
from services.therapy_service.src.schemas import (
    GoalStatus,
    OutcomeInstrument,
    ResponseStatus,
    RiskLevel,
    SessionPhase,
    SeverityLevel,
    SteppedCareLevel,
    TechniqueCategory,
    TherapyModality,
    TreatmentPhase,
)
from services.therapy_service.tests.runtime_fakes import fake_runtime
from solace_common.request_context import acting_as_user
from solace_security.phi_codec import (
    PHICodec,
    PHIConfigError,
    PHIDecryptError,
    get_phi_codec,
    reset_phi_codec,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

OLD_KEY, NEW_KEY = b"\x01" * 32, b"\x02" * 32
PHI_COLUMNS = {  # every clinical free-text or item-level column; JSONB ones hold one encrypted string
    "treatment_plans": {"primary_diagnosis", "secondary_diagnoses", "treatment_goals", "termination_reason",
                        "contraindications", "skills_acquired", "skills_in_progress"},
    "therapy_sessions": {"agenda_items", "topics_covered", "skills_practiced", "insights_gained", "safety_flags",
                         "summary", "next_session_focus"},
    "outcome_measures": {"notes", "subscale_scores"},
}


def _codec(key_id: str = "test-k2", *, strict: bool = True) -> PHICodec:
    return PHICodec(active_key_id=key_id, keys={"test-k1": OLD_KEY, "test-k2": NEW_KEY},
                    search_salt=b"cd" * 16, allow_plaintext=not strict)


@pytest.fixture
def phi_codec(monkeypatch) -> Iterator[PHICodec]:
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "cd" * 16)
    reset_phi_codec()
    yield get_phi_codec()
    reset_phi_codec()


@pytest.fixture
def no_phi_key(monkeypatch) -> Iterator[None]:
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "")
    reset_phi_codec()
    yield
    reset_phi_codec()


async def _insert_user(dsn_superuser: str) -> UUID:
    uid = uuid4()
    conn = await asyncpg.connect(dsn_superuser)
    try:
        await conn.execute(
            "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
            "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", uid, f"{uid}@test.invalid")
    finally:
        await conn.close()
    return uid


async def _raw(pg, table: str, row_id: UUID) -> dict:
    """The stored row as the superuser sees it, with JSONB decoded: an encrypted list is one string."""
    rows = await pg.superuser_fetch(f"SELECT * FROM {table} WHERE id = $1", row_id)  # noqa: S608
    return dict(rows[0])


def _full_plan(user_id: UUID) -> TreatmentPlanEntity:
    now = datetime.now(UTC)
    return TreatmentPlanEntity(
        user_id=user_id, primary_diagnosis="PHI-MARK primary", secondary_diagnoses=["PHI-MARK secondary"],
        severity=SeverityLevel.SEVERE, stepped_care_level=SteppedCareLevel.WELLNESS,
        primary_modality=TherapyModality.DBT, adjunct_modalities=[TherapyModality.MINDFULNESS],
        current_phase=TreatmentPhase.CONSOLIDATION, phase_sessions_completed=2, total_sessions_completed=9,
        session_frequency_per_week=3, response_status=ResponseStatus.PARTIAL_RESPONSE,
        goals=[TreatmentGoalEntity(description="PHI-MARK goal", status=GoalStatus.IN_PROGRESS, progress_percentage=40,
                                   milestones=["m1", "m2"], completed_milestones=["m1"], notes=["PHI-MARK goal note"],
                                   target_date=now + timedelta(days=30))],
        skills_acquired=["PHI-MARK grounding"], skills_in_progress=["PHI-MARK defusion"],
        contraindications=["PHI-MARK contraindication"],
        baseline_phq9=21, latest_phq9=12, baseline_gad7=15, latest_gad7=8,
        target_completion=now + timedelta(days=84), review_date=now + timedelta(days=28), is_active=False,
        termination_reason="PHI-MARK reason", version=7)


def _full_session(user_id: UUID, plan_id: UUID, **changes) -> TherapySessionEntity:
    now = datetime.now(UTC)
    return replace(TherapySessionEntity(
        user_id=user_id, treatment_plan_id=plan_id, session_number=4, current_phase=SessionPhase.POST_SESSION,
        started_at=now - timedelta(minutes=50), ended_at=now, mood_rating_start=3, mood_rating_end=6,
        agenda_items=["PHI-MARK agenda"], topics_covered=["PHI-MARK topic"], skills_practiced=["PHI-MARK grounding"],
        insights_gained=["PHI-MARK insight"], current_risk=RiskLevel.HIGH, safety_flags=["PHI-MARK flag"],
        session_rating=4.5, alliance_score=0.75, summary="PHI-MARK summary", next_session_focus="PHI-MARK focus",
        version=5), **changes)


def _unchanged(old: object, new: object) -> set[str]:
    """The fields that a re-save would write with the value they already have, so that prove nothing."""
    return {f.name for f in fields(old) if getattr(old, f.name) == getattr(new, f.name)}


async def test_mvp_096_plan_and_session_round_trip_under_rls(pg_migrated, phi_codec) -> None:
    user_a, user_b = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    uow = create_unit_of_work("postgres", codec=phi_codec)
    plan = TreatmentPlanEntity(user_id=user_a, primary_diagnosis="unspecified")
    session = TherapySessionEntity(user_id=user_a, treatment_plan_id=plan.plan_id, current_phase=SessionPhase.POST_SESSION,
                                   ended_at=datetime.now(UTC), current_risk=RiskLevel.HIGH,
                                   safety_flags=["suicidal_ideation"], summary="Discussed sleep")
    measure = OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.PHQ9, raw_score=12, notes="baseline")
    with acting_as_user(user_a):
        await uow.treatment_plans.save(plan)
        await uow.sessions.save(session)
        await uow.outcomes.save(measure, user_a)
        got_plan, got_session = await uow.treatment_plans.get(plan.plan_id), await uow.sessions.get(session.session_id)
        history = await uow.outcomes.get_history(user_a, "phq9")
    assert got_plan.primary_diagnosis == "unspecified"
    assert (got_session.current_risk, got_session.safety_flags, got_session.summary) == (
        RiskLevel.HIGH, ["suicidal_ideation"], "Discussed sleep")
    assert history == [measure]
    prow = await _raw(pg_migrated, "treatment_plans", plan.plan_id)
    srow = await _raw(pg_migrated, "therapy_sessions", session.session_id)
    assert prow["primary_diagnosis"].startswith("enc:v1:") and prow["encryption_key_id"] == phi_codec.active_key_id
    assert srow["summary"].startswith("enc:v1:") and srow["safety_flags"].startswith("enc:v1:")
    with acting_as_user(user_b):
        assert await uow.treatment_plans.get(plan.plan_id) is None
        assert await uow.sessions.get_by_user(user_a) == []


async def test_mvp_096_every_field_survives_and_every_phi_column_is_ciphertext(pg_migrated) -> None:
    from services.therapy_service.src.infrastructure.postgres_repository import THERAPY_PHI_FIELDS

    user, codec = await _insert_user(pg_migrated.dsn_superuser), _codec()
    uow = create_unit_of_work("postgres", codec=codec)
    plan = _full_plan(user)
    session = _full_session(user, plan.plan_id)
    measure = OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.PHQ9, raw_score=18,
                             subscale_scores=(("PHI-MARK item_9", 3), ("somatic", 7)), session_id=session.session_id,
                             notes="PHI-MARK notes")
    with acting_as_user(user):
        await uow.treatment_plans.save(plan)
        await uow.sessions.save(session)
        await uow.outcomes.save(measure, user)
        assert await uow.treatment_plans.get(plan.plan_id) == plan
        assert await uow.sessions.get(session.session_id) == session
        got = await uow.outcomes.get(measure.measure_id)
    assert dict(got.subscale_scores) == dict(measure.subscale_scores)
    assert replace(got, subscale_scores=()) == replace(measure, subscale_scores=())

    assert {table: set(fields) for table, fields in THERAPY_PHI_FIELDS.items()} == PHI_COLUMNS
    ids = {"treatment_plans": plan.plan_id, "therapy_sessions": session.session_id, "outcome_measures": measure.measure_id}
    for table, columns in PHI_COLUMNS.items():
        row = await _raw(pg_migrated, table, ids[table])
        assert "PHI-MARK" not in str(row), table
        assert row["encryption_key_id"] == "test-k2"
        for column in columns:
            # IF-13: the bound name is table.column and the owner is the user.
            assert "PHI-MARK" in codec.decrypt(row[column], field=f"{table}.{column}", owner_id=user), column
    srow = await _raw(pg_migrated, "therapy_sessions", session.session_id)
    assert srow["created_at"] == session.started_at and srow["updated_at"] >= session.ended_at
    assert (await _raw(pg_migrated, "treatment_plans", plan.plan_id))["stepped_care_level"] == "0"


async def test_mvp_096_empty_and_null_values_round_trip(pg_migrated) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    uow = create_unit_of_work("postgres", codec=_codec())
    plan = TreatmentPlanEntity(user_id=user, primary_diagnosis="unspecified")
    session = TherapySessionEntity(user_id=user, treatment_plan_id=plan.plan_id)
    measure = OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.GAD7, raw_score=0)
    with acting_as_user(user):
        await uow.treatment_plans.save(plan)
        await uow.sessions.save(session)
        await uow.outcomes.save(measure, user)
        # Nullable columns that another writer left out read as the entity's empty text.
        await pg_migrated.superuser_fetch(
            "UPDATE therapy_sessions SET summary = NULL, next_session_focus = NULL WHERE id = $1", session.session_id)
        await pg_migrated.superuser_fetch("UPDATE outcome_measures SET notes = NULL WHERE id = $1", measure.measure_id)
        assert await uow.treatment_plans.get(plan.plan_id) == plan
        assert await uow.sessions.get(session.session_id) == session
        assert await uow.outcomes.get(measure.measure_id) == measure
    assert (await _raw(pg_migrated, "treatment_plans", plan.plan_id))["termination_reason"] is None


async def test_mvp_096_interventions_and_homework_are_reported_and_not_stored(pg_migrated) -> None:
    """They have their own tables, which nothing writes yet; losing them must at least be visible, without content."""
    user = await _insert_user(pg_migrated.dsn_superuser)
    uow = create_unit_of_work("postgres", codec=_codec())
    plan = TreatmentPlanEntity(user_id=user, primary_diagnosis="unspecified")
    session = _full_session(user, plan.plan_id)
    session.interventions = [InterventionEntity(technique_name="PHI-MARK technique")]
    session.homework_assigned = [HomeworkEntity(title="PHI-MARK homework")]
    with acting_as_user(user), capture_logs() as logs:
        await uow.treatment_plans.save(plan)
        await uow.sessions.save(session)
        got = await uow.sessions.get(session.session_id)
    assert got == replace(session, interventions=[], homework_assigned=[])
    assert [(e["log_level"], e["interventions"], e["homework"]) for e in logs
            if e["event"] == "therapy_session_children_not_stored"] == [("warning", 1, 1)]
    assert "PHI-MARK" not in str(logs)


async def test_mvp_096_saving_again_updates_the_row_and_its_key_id(pg_migrated) -> None:
    """Key rotation: a row written under the old key is read, and saving it moves every PHI column to the new key.

    The second save changes every field that an update writes, as when a session ends or a plan is reviewed.
    """
    user = await _insert_user(pg_migrated.dsn_superuser)
    before = create_unit_of_work("postgres", codec=_codec("test-k1"))
    after = create_unit_of_work("postgres", codec=_codec("test-k2"))
    plan = _full_plan(user)
    session = _full_session(user, plan.plan_id, current_phase=SessionPhase.WORKING, ended_at=None, mood_rating_end=None)
    measure = OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.PHQ9, raw_score=20, notes="first")
    now = datetime.now(UTC)
    with acting_as_user(user):
        await before.treatment_plans.save(plan)
        await before.sessions.save(session)
        await before.outcomes.save(measure, user)
        first = await _raw(pg_migrated, "therapy_sessions", session.session_id)
        first_measure = await _raw(pg_migrated, "outcome_measures", measure.measure_id)

        plan2 = await after.treatment_plans.get(plan.plan_id)
        assert plan2 == plan
        plan2.goals[0].update_progress(100)
        plan2 = replace(
            plan2, primary_diagnosis="revised", secondary_diagnoses=["second"], severity=SeverityLevel.MILD,
            stepped_care_level=SteppedCareLevel.HIGH_INTENSITY, primary_modality=TherapyModality.ACT,
            adjunct_modalities=[TherapyModality.CBT, TherapyModality.MI], current_phase=TreatmentPhase.MAINTENANCE,
            phase_sessions_completed=1, total_sessions_completed=10, session_frequency_per_week=2,
            response_status=ResponseStatus.REMISSION, skills_acquired=["grounding", "defusion"],
            skills_in_progress=["acceptance"], contraindications=["second contraindication"], baseline_phq9=20,
            latest_phq9=4, baseline_gad7=14, latest_gad7=3, updated_at=now, target_completion=now + timedelta(days=60),
            review_date=now + timedelta(days=14), is_active=True, termination_reason="second reason", version=8)
        session2 = await after.sessions.get(session.session_id)
        assert session2 == session == await after.sessions.get_active_by_user(user)
        session2 = replace(
            session2, current_phase=SessionPhase.POST_SESSION, ended_at=now, mood_rating_start=2, mood_rating_end=7,
            agenda_items=["second agenda"], topics_covered=["second topic"], skills_practiced=["defusion"],
            insights_gained=["second insight"], current_risk=RiskLevel.CRITICAL,
            safety_flags=[*session2.safety_flags, "second flag"], session_rating=3.5, alliance_score=0.5,
            summary="revised summary", next_session_focus="second focus", version=6)
        measure2 = replace(measure, raw_score=9, subscale_scores=(("item_9", 2),), recorded_at=now,
                           session_id=session.session_id, notes="second")
        # Every column of the three ON CONFLICT clauses takes a new value: only the insert-only fields may stay.
        assert _unchanged(plan, plan2) == {"plan_id", "user_id", "created_at", "_events"}
        assert _unchanged(session, session2) == {"session_id", "user_id", "treatment_plan_id", "session_number",
                                                 "started_at", "interventions", "homework_assigned", "_events"}
        assert _unchanged(measure, measure2) == {"measure_id", "instrument"}
        await after.treatment_plans.save(plan2)
        await after.sessions.save(session2)
        await after.outcomes.save(measure2, user)
        assert await after.treatment_plans.get(plan.plan_id) == plan2
        assert await after.sessions.get(session.session_id) == session2
        assert await after.sessions.get_active_by_user(user) is None
        assert await after.outcomes.get(measure.measure_id) == measure2
        assert (await after.treatment_plans.count(), await after.sessions.count(), await after.outcomes.count()) == (1, 1, 1)
    for table, row_id in (("treatment_plans", plan.plan_id), ("therapy_sessions", session.session_id),
                          ("outcome_measures", measure.measure_id)):
        row = await _raw(pg_migrated, table, row_id)
        assert row["encryption_key_id"] == "test-k2"
        assert "enc:v1:test-k1:" not in str(row), f"{table} still holds a value of the old key"
    again = await _raw(pg_migrated, "therapy_sessions", session.session_id)
    assert again["created_at"] == first["created_at"] and again["updated_at"] > first["updated_at"]
    again = await _raw(pg_migrated, "outcome_measures", measure.measure_id)
    assert again["created_at"] == first_measure["created_at"] and again["updated_at"] > first_measure["updated_at"]


async def test_mvp_096_another_user_cannot_read_change_or_delete(pg_migrated) -> None:
    owner, other = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    uow = create_unit_of_work("postgres", codec=_codec())
    plan = _full_plan(owner)
    session = _full_session(owner, plan.plan_id)
    measure = OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.PHQ9, raw_score=12,
                             session_id=session.session_id)
    with acting_as_user(owner):
        await uow.treatment_plans.save(plan)
        await uow.sessions.save(session)
        await uow.outcomes.save(measure, owner)
    for actor in (other, None):  # another user, and a caller with no user at all
        with acting_as_user(actor):
            assert await uow.treatment_plans.find_by_criteria() == []
            assert await uow.sessions.get_by_plan(plan.plan_id) == []
            assert await uow.outcomes.get_by_session(session.session_id) == []
            assert not await uow.treatment_plans.delete(plan.plan_id)
            assert not await uow.sessions.delete(session.session_id)
            assert not await uow.outcomes.delete(measure.measure_id)
            for write in (uow.treatment_plans.save(plan), uow.sessions.save(session), uow.outcomes.save(measure, owner)):
                with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
                    await write
            # The id of the owner's row under the actor's own name is refused too.
            if actor is not None:
                with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
                    await uow.treatment_plans.save(replace(plan, user_id=actor))
    with acting_as_user(owner):
        assert await uow.treatment_plans.get(plan.plan_id) == plan
        assert await uow.sessions.get(session.session_id) == session


async def test_mvp_096_a_row_that_cannot_be_read_raises_and_is_never_empty(pg_migrated) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    strict, lax = (create_unit_of_work("postgres", codec=_codec(strict=s)) for s in (True, False))
    plan = _full_plan(user)
    session = _full_session(user, plan.plan_id)
    with acting_as_user(user):
        await strict.treatment_plans.save(plan)
        await strict.sessions.save(session)
        # A value moved to another column of the same row does not decrypt.
        await pg_migrated.superuser_fetch(
            "UPDATE therapy_sessions SET next_session_focus = summary WHERE id = $1", session.session_id)
        with pytest.raises(PHIDecryptError):
            await strict.sessions.get(session.session_id)
        with pytest.raises(PHIDecryptError):
            await strict.sessions.get_by_user(user)
        # Clear text is refused in strict and read outside it, in a JSONB column as in a text one.
        await strict.sessions.save(session)
        await pg_migrated.superuser_fetch(
            """UPDATE therapy_sessions SET safety_flags = '["clear flag"]' WHERE id = $1""", session.session_id)
        with pytest.raises(PHIDecryptError):
            await strict.sessions.get(session.session_id)
        assert (await lax.sessions.get(session.session_id)).safety_flags == ["clear flag"]
        # A JSONB value of the wrong shape: not a ValueError (a 400), and the message quotes nothing.
        for broken in ('"not a list"', '{"a": "not a list"}'):
            await pg_migrated.superuser_fetch(
                "UPDATE therapy_sessions SET safety_flags = $2::text::jsonb WHERE id = $1", session.session_id, broken)
            with pytest.raises(PHIDecryptError) as refused:
                await lax.sessions.get(session.session_id)
            assert "not a list" not in str(refused.value)
            assert refused.value.__cause__ is None and refused.value.__context__ is None


async def test_mvp_096_every_query_method_runs_on_the_migrated_schema(pg_migrated) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    uow = create_unit_of_work("postgres", codec=_codec())
    now = datetime.now(UTC)
    done, active = _full_plan(user), TreatmentPlanEntity(user_id=user, primary_diagnosis="unspecified",
                                                         created_at=now + timedelta(seconds=1))
    old = _full_session(user, done.plan_id, session_number=1, started_at=now - timedelta(days=90),
                        ended_at=now - timedelta(days=90))
    live = _full_session(user, done.plan_id, session_number=2, started_at=now, ended_at=None)
    first, second = (OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.PHQ9, raw_score=score,
                                    recorded_at=at, session_id=live.session_id)
                     for score, at in ((15, now - timedelta(days=7)), (10, now)))
    with acting_as_user(user):
        for plan in (done, active):
            await uow.treatment_plans.save(plan)
        for session in (old, live):
            await uow.sessions.save(session)
        for measure in (first, second):
            await uow.outcomes.save(measure, user)

        assert await uow.treatment_plans.get_by_user(user) == [active, done]
        assert await uow.treatment_plans.get_active_by_user(user) == [active]
        assert await uow.treatment_plans.find_by_criteria(
            user_id=user, modality="dbt", is_active=False, min_sessions=9) == [done]
        assert await uow.treatment_plans.get(uuid4()) is None

        assert await uow.sessions.get_by_user(user) == [live, old]
        assert await uow.sessions.get_by_user(user, limit=1, offset=1) == [old]
        assert await uow.sessions.get_by_plan(done.plan_id) == [old, live]
        assert await uow.sessions.get_active_by_user(user) == live
        assert await uow.sessions.get_recent_sessions(user, days=30) == [live]
        assert await uow.sessions.count_by_plan(done.plan_id) == 2
        assert await uow.sessions.get(uuid4()) is None

        assert await uow.outcomes.get_history(user, "phq9") == [second, first]
        assert await uow.outcomes.get_latest(user, "phq9") == second
        assert await uow.outcomes.get_latest(user, "gad7") is None
        assert await uow.outcomes.get_by_session(live.session_id) == [first, second]
        assert await uow.outcomes.get(uuid4()) is None

        assert await uow.outcomes.delete(first.measure_id) and not await uow.outcomes.delete(first.measure_id)
        assert await uow.sessions.delete(old.session_id) and not await uow.sessions.delete(old.session_id)
        assert await uow.treatment_plans.delete(active.plan_id) and not await uow.treatment_plans.delete(active.plan_id)


def _technique(name: str, **changes) -> Technique:
    return replace(Technique(
        technique_id=uuid4(), name=name, modality=TherapyModality.DBT,
        category=TechniqueCategory.COGNITIVE_RESTRUCTURING, description="Synthetic description",
        contraindications=("acute_psychosis", "severe_dissociation"), evidence_level="high"), **changes)


async def test_mvp_096_technique_round_trip(pg_migrated) -> None:
    repo = create_unit_of_work("postgres", codec=_codec()).techniques
    tag = uuid4().hex[:8]
    technique, foreign = _technique(f"Distress  tolerance ({tag})"), _technique(f"呼吸法 {tag}", modality=TherapyModality.MI)
    try:
        for item in (technique, foreign):
            assert await repo.save(item) == item
            assert await repo.get(item.technique_id) == item
        rows = {t.technique_id: await _raw(pg_migrated, "therapy_techniques", t.technique_id) for t in (technique, foreign)}
        assert rows[technique.technique_id]["technique_code"] == f"DISTRESS_TOLERANCE_{tag.upper()}"
        assert rows[foreign.technique_id]["technique_code"] == f"呼吸法_{tag.upper()}"
        assert await repo.get_by_name(f"DISTRESS  TOLERANCE ({tag})") == technique
        assert technique in await repo.get_by_modality("dbt") and foreign not in await repo.get_by_modality("dbt")
        assert technique in await repo.search(modality="dbt") and foreign in await repo.search()
        assert await repo.count() >= 2

        renamed = replace(technique, name=f"Renamed {tag}", modality=TherapyModality.ACT, description="Second description",
                          contraindications=(), evidence_level="moderate")
        assert _unchanged(technique, renamed) == {  # the id, and the fields without a column
            "technique_id", "category", "instructions", "duration_minutes", "difficulty", "delivery_mode",
            "requires_homework", "prerequisites", "target_symptoms", "effectiveness_rating"}
        await repo.save(renamed)
        assert await repo.get(technique.technique_id) == renamed
        # The code is the row's stable key (the seeder matches on it), so a rename keeps it.
        code = (await _raw(pg_migrated, "therapy_techniques", technique.technique_id))["technique_code"]
        assert code == f"DISTRESS_TOLERANCE_{tag.upper()}"
    finally:
        assert await repo.delete(technique.technique_id) and await repo.delete(foreign.technique_id)
    assert await repo.get(technique.technique_id) is None and not await repo.delete(technique.technique_id)


@pytest.mark.parametrize("unsupported", [{"category": "exposure"}, {"difficulty": "beginner"}, {"max_duration": 15}])
async def test_mvp_096_technique_search_refuses_a_filter_without_a_column(pg_migrated, unsupported) -> None:
    repo = create_unit_of_work("postgres", codec=_codec()).techniques
    with pytest.raises(ValueError, match=next(iter(unsupported))):
        await repo.search(modality="cbt", **unsupported)


async def test_mvp_096_seeded_techniques_can_be_read(pg_migrated) -> None:
    """The seed provider, the only other writer of this table, stores the modality in upper case."""
    from solace_infrastructure.database.seed_data import Environment, TherapyTechniqueSeedProvider

    repo = create_unit_of_work("postgres", codec=_codec()).techniques
    seeds = TherapyTechniqueSeedProvider().get_data(Environment.DEVELOPMENT)
    ids = [UUID(seed["id"]) for seed in seeds]
    try:
        for seed in seeds:
            await pg_migrated.superuser_fetch(
                "INSERT INTO therapy_techniques (id, technique_code, name, modality, description, contraindications, "
                "evidence_level) VALUES ($1, $2, $3, $4, $5, $6::text::jsonb, $7)", UUID(seed["id"]), seed["technique_code"],
                seed["name"], seed["modality"], seed["description"], json.dumps(seed["contraindications"]),
                seed["evidence_level"])
        for seed in seeds:
            got = await repo.get(UUID(seed["id"]))
            assert got.modality == TherapyModality(seed["modality"].lower())
            assert got.contraindications == tuple(seed["contraindications"])
            assert got in await repo.get_by_modality(got.modality.value)
            assert got in await repo.search(modality=got.modality.value)
    finally:
        await pg_migrated.superuser_fetch("DELETE FROM therapy_techniques WHERE id = ANY($1::uuid[])", ids)


async def test_mvp_096_outcome_delete_user_data_counts_only_own_rows(pg_migrated) -> None:
    user, other = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    uow = create_unit_of_work("postgres", codec=_codec())
    for owner, count in ((user, 3), (other, 2)):
        with acting_as_user(owner):
            for _ in range(count):
                await uow.outcomes.save(
                    OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.PHQ9, raw_score=5), owner)
    with acting_as_user(user):
        assert await uow.outcomes.delete_user_data(other) == 0
        assert await uow.outcomes.delete_user_data(user) == 3
        assert await uow.outcomes.delete_user_data(user) == 0
    left = await pg_migrated.superuser_fetch(
        "SELECT user_id, count(*) AS n FROM outcome_measures WHERE user_id = ANY($1::uuid[]) GROUP BY user_id", [user, other])
    assert [(r["user_id"], r["n"]) for r in left] == [(other, 2)]


async def test_mvp_096_plan_and_session_erasure_counts_only_own_rows(pg_migrated) -> None:
    user, other = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    uow = create_unit_of_work("postgres", codec=_codec())
    for owner in (user, other):
        plan = _full_plan(owner)
        with acting_as_user(owner):
            await uow.treatment_plans.save(plan)
            await uow.sessions.save(_full_session(owner, plan.plan_id))
            await uow.sessions.save(_full_session(owner, plan.plan_id))
    with acting_as_user(user):
        assert await uow.sessions.delete_user_data(user) == 2
        assert await uow.treatment_plans.delete_user_data(user) == 1
    with acting_as_user(other):
        assert (await uow.sessions.count(), await uow.treatment_plans.count()) == (2, 1)


async def test_mvp_096_an_admin_erases_another_users_rows(pg_migrated, monkeypatch) -> None:
    """The erasure acts as its target: with the caller's own id, RLS would hide the rows and delete nothing."""
    monkeypatch.setenv("ENVIRONMENT", "development")
    admin, user = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), phi_codec=_codec())
    components = await build_therapy_components(runtime, TherapyServiceAppSettings(environment="development"))
    uow = components.unit_of_work
    kept, erased = {}, {}
    for owner, ids in ((admin, kept), (user, erased)):
        plan = _full_plan(owner)
        session = _full_session(owner, plan.plan_id)
        measure = OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.PHQ9, raw_score=5)
        with acting_as_user(owner):
            await uow.treatment_plans.save(plan)
            await uow.sessions.save(session)
            await uow.outcomes.save(measure, owner)
        ids.update(treatment_plans=plan.plan_id, therapy_sessions=session.session_id, outcome_measures=measure.measure_id)
    with acting_as_user(admin):
        assert (await components.orchestrator.erase_user_data(user)).complete
    for table in PHI_COLUMNS:
        left = await pg_migrated.superuser_fetch(
            f"SELECT id FROM {table} WHERE id = ANY($1::uuid[])", [kept[table], erased[table]])  # noqa: S608
        assert [row["id"] for row in left] == [kept[table]], table


# The composition: which codec the repositories get, and what happens without a key.


async def test_mvp_096_the_service_writes_with_the_runtime_codec(pg_migrated, no_phi_key, monkeypatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    user = await _insert_user(pg_migrated.dsn_superuser)
    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), phi_codec=_codec())
    components = await build_therapy_components(runtime, TherapyServiceAppSettings(environment="development"))
    measure = OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.PHQ9, raw_score=5, notes="note")
    with acting_as_user(user):
        await components.unit_of_work.outcomes.save(measure, user)
    assert (await _raw(pg_migrated, "outcome_measures", measure.measure_id))["encryption_key_id"] == "test-k2"
    check, _ = runtime.readiness_checks["therapy_repository"]
    assert await check() == (True, "postgres")


async def test_mvp_096_dev_without_a_key_uses_memory_and_is_not_ready(no_phi_key, monkeypatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True))
    components = await build_therapy_components(runtime, TherapyServiceAppSettings(environment="development"))
    assert components.unit_of_work.backend == "memory"
    check, critical = runtime.readiness_checks["therapy_repository"]
    assert critical is True and (await check())[0] is False


@pytest.mark.parametrize(("own", "bare"), [("staging", "test"), ("production", "development"), ("development", "production")])
def test_mvp_096_strict_without_a_key_is_refused(no_phi_key, monkeypatch, own, bare) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare)
    with pytest.raises(PHIConfigError):
        create_unit_of_work(environment=own)


def test_mvp_096_the_fallback_codec_takes_the_services_own_strictness(phi_codec, monkeypatch) -> None:
    """Only the service's own environment is strict: a too short search salt, fine in dev, is refused."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "short")
    reset_phi_codec()
    assert create_unit_of_work("postgres", environment="development").backend == "postgres"
    with pytest.raises(PHIConfigError):
        create_unit_of_work(environment="staging")
