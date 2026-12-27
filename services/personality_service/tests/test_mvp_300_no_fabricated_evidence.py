"""MVP-300 / MVP-305: only real evidence shapes scores, confidence and profiles (WS-18.15)."""
from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from services.personality_service.src.domain.errors import ProfileErasedError
from services.personality_service.src.domain.service import (
    PersonalityOrchestrator,
    PersonalityServiceSettings,
)
from services.personality_service.src.domain.trait_detector import (
    TextBasedDetector,
    TraitDetector,
    TraitDetectorSettings,
)
from services.personality_service.src.ml.liwc_features import LIWCProcessor
from services.personality_service.src.ml.roberta_model import RoBERTaPersonalityDetector
from services.personality_service.src.schemas import AssessmentSource as S
from services.personality_service.src.schemas import (
    DetectPersonalityRequest,
    OceanScoresDTO,
    PersonalityTrait,
    TraitScoreDTO,
)
from services.personality_service.tests.fixtures import InMemoryPersonalityRepository

LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")
NONSENSE_TEXT = "zz qq " * 15
SPANISH_TEXT = ("no he dormido, me duele la cabeza, no me concentro y mi jefe me grita a cada rato, "
                "no me deja en paz ni un dia")  # "no", "he", "me" and "a" are also English words
INFORMAL_TEXT = ("cant sleep again lol been scrolling since midnight and my roommate keeps blasting techno "
                 "through the wall honestly ready to scream tbh")
# English that a word count could misjudge: most cases are terse, with few words that the LIWC lists hold.
ANXIOUS_TEXT = ("Feeling anxious, overwhelmed, hopeless. Nothing interests me anymore: painting, cooking, hiking, "
                "reading novels, seeing friends. Everything seems pointless these days.")
HARD_ENGLISH = {
    "panic": ("Panic attacks started happening during meetings. Heart racing, palms sweating, breathing shallow, vision "
              "blurring, then embarrassment afterwards because coworkers definitely saw everything."),
    "contractions": ("I'm not sure what's wrong, I've stopped answering texts, haven't showered, didn't eat, won't leave "
                     "bed, can't explain why it's happening."),
    "anxious": ANXIOUS_TEXT,
    "exams": ("Exams start Monday. Chemistry, statistics, organic lab reports, zero sleep, three energy drinks, notes "
              "scattered everywhere, professors ignoring emails, hands shaking constantly, still revising."),
    "painting": ("Finished painting yesterday! Bright colors, huge canvas, sunflowers everywhere. Neighbors stopped by, "
                 "complimented everything, bought two prints. Feeling proud, inspired, energized, ready for bigger projects."),
    "avoidance": ("Restaurants, parties, crowded trains, supermarkets, elevators, waiting rooms: avoiding everything "
                  "lately. Sweating, trembling, dizziness, escaping early, apologizing afterwards, isolating again."),
    "foreign-names": ("Trip through Los Angeles, Las Vegas, San Diego, La Paz. Cheap motels, sunburn, bliss. Photographs "
                      "everywhere, blisters everywhere, zero regrets."),
    "words-of-both": ("I was ok and then I was not ok and no one noticed and I went home and I sat on the floor in the "
                      "dark"),  # "I", "was", "no", "on" and "in" are words of the other languages too
    # Here every word the lists know is a word of the other languages too: the pairs and contractions are the English.
    "i-am": ("I am numb. I am exhausted. I am worthless. I am invisible. I am broken. I am failing. I am drowning. "
             "I am done."),
    "i-am-so": ("I am so overwhelmed. I am so exhausted. I am crying in class, in bed, in meetings. I was so "
                "embarrassed. I am so done."),
    "i-am-once": ("I am numb, exhausted, worthless, invisible, broken, failing, drowning, trembling, shivering, sweating, "
                  "aching, bored, restless, clumsy, fragile, jealous, bitter, ugly, useless."),
    "i-m": ("I'm numb. I'm exhausted. I'm worthless. I'm invisible. I'm broken. I'm failing. I'm drowning. I'm done. I'm "
            "empty."),
    "curly-i-m": ("I\u2019m numb. I\u2019m exhausted. I\u2019m worthless. I\u2019m invisible. I\u2019m broken. "
                  "I\u2019m failing. I\u2019m drowning. I\u2019m done."),
    "he-is": ("He is cruel. He is violent. He is jealous. He was drunk. He was screaming. He was throwing plates. He "
              "will kick me."),
    # Other languages borrow "stress", "boss" and "panic"; one word that is only English ("sleep") is enough.
    "borrowed-words": ("Deadlines everywhere, stress, boss screaming, panic, skipped lunches, trembling fingers, "
                       "clenched jaw, chewed nails, ruined weekends, cancelled dates, zero sleep."),
    "i-dont": ("I don't shower. I don't answer texts. I didn\u2019t bathe. I won't smile. I dont iron. I haven't "
               "exercised. I don't knit."),
    "we-dont": ("We don't argue. We don't hug. We don't laugh. We're strangers. We're roommates. We'll separate. We've "
                "drifted. We don't celebrate."),
    "spanish-lesson": ("Studying Spanish verbs tonight: estoy, tengo, quiero, puedo, siento. My teacher laughs at my accent "
                       "but I enjoy every lesson and practice daily."),  # a fifth is foreign, more is English
    "family-words": ("Mi abuela passed away, and I miss her tamales, her laugh, her telenovelas. Mi mama cries nightly. "
                     "We feel so alone at Christmas."),  # "I", "we", "so" and "at" do not speak for the other language
}
# They hold words the English lists know: borrowed ones ("stress", "team"), look-alikes ("content") or shared ones ("me").
OTHER_LANGUAGES = {
    "spanish": SPANISH_TEXT,
    "spanish-look-alikes": ("Me siento terrible, vulnerable, agotada. Lloro cada noche, duermo fatal, discuto con mi marido, "
                            "grito a mis hijos, luego pido perdon, nadie ayuda."),
    "french-look-alikes": ("Semaine terrible, mal au muscle, frigo vide, juste du pain sec, aucun parent ne rappelle, "
                           "sensation de vide, nuit blanche encore."),
    "spanish-loanwords": ("Mi doctor dice que es ansiedad. Tengo miedo de ir al hospital, no puedo controlar los nervios y "
                          "me pongo mal en el metro."),
    "portuguese": ("Não consigo dormir, me sinto muito triste, o meu chefe grita comigo o dia todo e a minha "
                   "família não entende nada do que eu sinto."),
    "french": ("J'adore la musique, le cinéma, les voyages. Hier soir on a fini un projet important au bureau et je suis "
               "très content de moi."),
    "italian": ("Non riesco a dormire, ho sempre mal di testa, il mio capo mi urla contro e la mia famiglia non capisce "
                "come mi sento ogni giorno."),
    "german": ("Ich habe Stress im Job, das Team ist nett, aber der Boss will immer mehr, und am Ende bin ich nur noch "
               "müde und leer."),
    "dutch": ("Ik voel me alleen, mijn vrienden bellen niet meer en de stress op het werk is te veel, ik wil gewoon rust "
              "in mijn hoofd."),
    "tagalog": ("Ang sakit ng ulo ko, wala akong gana kumain, at ayoko nang pumasok sa opisina dahil galit na naman ang "
                "boss ko sa akin."),
    # Terse texts drop the everyday words; what the lists know is a borrowed word or a look-alike.
    "spanish-doctor": ("Tengo ansiedad todo el tiempo. Cuando llego al trabajo siento presión, quiero salir corriendo, "
                       "pienso cosas feas y duermo fatal. Ayuda, doctor."),
    "spanish-hospital": ("Hoy fui al hospital con mi mama. Estoy preocupado porque el doctor habla raro y nadie explica "
                         "nada claro, tengo miedo."),
    "spanish-terse": ("Cero control, puro stress, jefe gritando, piernas temblando, manos sudando, cabeza explotando, "
                      "ganas de llorar, noches sin dormir, nadie ayuda, todo mal."),
    "french-stress": ("Franchement j'en peux plus, tout va mal, personne ne comprend, toujours fatigué, envie de pleurer "
                      "chaque soir, stress total au travail."),
    "french-terse": ("Stress permanent, boss horrible, nuits blanches, ventre noué, larmes faciles, amis absents, famille "
                     "loin, argent rare, aucun projet, aucune envie, rien, vide."),
    "portuguese-terse": ("Stress total, chefe gritando, cabeça doendo, noites sem dormir, vontade de chorar, ninguém "
                         "ajuda, tudo errado, dinheiro acabando, amigos sumiram, nada presta."),
    "italian-male": ("Dormo male, mangio poco, piango spesso, capo cattivo, amici spariti, soldi finiti, testa pesante, "
                     "nessuno ascolta, sempre stanco, tutto inutile, niente cambia."),
    "german-terse": ("Bin total fertig, habe Stress, schlafe schlecht, esse kaum, weine oft, niemand versteht mich, Arbeit "
                     "nervt, Chef schreit, Kopf tut weh, keine Hoffnung mehr."),
    "german-look-alikes": ("Kind krank, Hand gebrochen, Mann weg, Job weg, alles still, nachts wach, tagsüber leer, "
                           "Freunde melden sich nie, keiner fragt, wozu noch aufstehen."),
    "dutch-terse": ("Stress, slecht geslapen, hoofd doet pijn, baas schreeuwt, vrienden weg, geld op, huilen, altijd moe, "
                    "nergens zin, niemand luistert, alles kapot, kind ziek."),
    "dutch-help": ("Boss woedend, team kapot, weekend verpest, vriendin vertrokken, kat ziek, salaris laag, huur hoog, "
                   "slapeloos, hartkloppingen, benauwd, duizelig, hoofdpijn, misselijk, trillend, help alsjeblieft."),
    "tagalog-terse": ("Stress, pagod, puyat, galit boss, walang pera, walang kaibigan, laging umiiyak, masakit ulo, hindi "
                      "makatulog, ayaw kumain, gusto lang matulog, sawa."),
    "hungarian-not-listed": ("Nem vagyok happy, minden éjjel ébren fekszem, hajnalban még sírok, reggel fáradt vagyok, "
                             "utálom a munkám, senki nem ért meg, nincs pénzem, beteg az anyám, félek, éhes vagyok, egyedül "
                             "élek, kevés barátom van, elég volt, nem megy tovább, nem akarok "
                             "semmit."),  # its accents show it
}
SHORT_TEXT = "I worry all the time and cannot stop thinking about it"
REPLY = ('{"openness": 0.5, "conscientiousness": 0.5, "extraversion": 0.5, "agreeableness": 0.5, '
         '"neuroticism": 0.95, "evidence": ["worry_language"]}')
SCORES = OceanScoresDTO(openness=0.9, conscientiousness=0.6, extraversion=0.5, agreeableness=0.8, neuroticism=0.4)


class _FakeLLM:
    is_available = True

    async def generate(self, **kwargs) -> str:
        return REPLY


class _Stub:
    """Stands for a tokenizer or a model; it cannot run."""

    def eval(self) -> None:
        pass


async def _detector(llm=None, **settings) -> TraitDetector:
    detector = TraitDetector(TraitDetectorSettings(**settings), llm_client=llm)
    await detector.initialize()
    return detector


def _orch(repo=None, detector: TraitDetector | None = None) -> PersonalityOrchestrator:
    return PersonalityOrchestrator(settings=PersonalityServiceSettings(enable_llm_detection=False),
                                   trait_detector=detector, llm_client=None, repository=repo)


def _request(user_id, text: str = SHORT_TEXT, **fields) -> DetectPersonalityRequest:
    return DetectPersonalityRequest(user_id=user_id, text=text, **fields)


async def _liwc_fails(*args, **kwargs):
    raise ValueError("synthetic")


async def test_mvp_305_liwc_placeholder_does_not_dilute_the_llm() -> None:
    assert len(SHORT_TEXT) >= 50 and len(SHORT_TEXT.split()) < 20
    outcome = await (await _detector(_FakeLLM())).assess(SHORT_TEXT)
    assert outcome.scores.neuroticism == pytest.approx(0.95)
    assert outcome.scores.overall_confidence == pytest.approx(0.65)
    assert outcome.contributing_sources == (S.LLM_ZERO_SHOT,)


async def test_mvp_300_untrained_roberta_adds_no_confidence_drag_or_evidence() -> None:
    scores = await (await _detector(_FakeLLM())).detect(LONG_TEXT)
    liwc = await LIWCProcessor().process(LONG_TEXT)
    markers = [m for ts in scores.trait_scores for m in ts.evidence_markers]
    assert not any(m.startswith("roberta_") for m in markers)
    assert scores.overall_confidence == pytest.approx((liwc.overall_confidence + 0.65) / 2)


async def test_mvp_305_no_evidence_leaves_the_profile_untouched() -> None:
    orch = _orch()
    user_id = uuid4()
    response = await orch.detect_personality(_request(user_id))
    assert response.confidence == pytest.approx(0.3)
    assert response.assessment_source == S.ENSEMBLE
    assert response.evidence == []
    assert orch._profile_store.get(user_id) is None


async def test_mvp_305_a_liwc_failure_is_no_evidence(monkeypatch) -> None:
    text_detector = TextBasedDetector()
    monkeypatch.setattr(text_detector._liwc, "process", _liwc_fails)
    assert (await text_detector.detect(LONG_TEXT)).has_evidence is False

    detector = await _detector()
    monkeypatch.setattr(detector._text_detector._liwc, "process", _liwc_fails)
    outcome = await detector.assess(LONG_TEXT)
    assert (outcome.contributing_sources, outcome.scores.trait_scores) == ((), [])


async def test_mvp_305_a_real_liwc_analysis_is_evidence() -> None:
    assert (await TextBasedDetector().detect(LONG_TEXT)).has_evidence is True
    assert (await TextBasedDetector().detect(SHORT_TEXT)).has_evidence is False


@pytest.mark.parametrize("text", [SHORT_TEXT, "short but valid"], ids=["few-words", "few-characters"])
async def test_mvp_305_no_evidence_changes_no_stored_profile(text) -> None:
    repo = InMemoryPersonalityRepository()
    orch = _orch(repo)
    user_id = uuid4()
    await orch.update_profile_from_scores(user_id, SCORES, S.SELF_REPORT)
    before = await orch.get_profile(user_id)
    stored = await repo.get_profile_by_user(user_id)
    version, count = stored.version, stored.assessment_count
    await orch.detect_personality(_request(user_id, text))
    stored = await repo.get_profile_by_user(user_id)
    assert (stored.version, stored.assessment_count) == (version, count)
    assert await orch.get_profile(user_id) == before


async def test_mvp_305_an_erased_user_is_still_refused_without_evidence() -> None:
    orch = _orch()
    user_id = uuid4()

    class _ErasedMeanwhile(TraitDetector):
        async def assess(self, text, sources=None):
            await orch.purge_user_state(user_id)
            return await super().assess(text, sources)

    orch._trait_detector = _ErasedMeanwhile(TraitDetectorSettings(enable_llm_detection=False))
    with pytest.raises(ProfileErasedError):
        await orch.detect_personality(_request(user_id))


def test_mvp_300_is_trained_needs_model_tokenizer_and_loaded_head() -> None:
    def _trained(model, tokenizer, loaded: bool) -> bool:
        roberta = RoBERTaPersonalityDetector(tokenizer=tokenizer, model=model)
        if loaded:
            roberta._classification_head.load_weights([[0.0]] * 5, [0.0] * 5)
        return roberta.is_trained

    assert _trained(_Stub(), _Stub(), True) is True
    assert _trained(None, _Stub(), True) is False
    assert _trained(_Stub(), None, True) is False
    assert _trained(_Stub(), _Stub(), False) is False


async def test_mvp_300_the_default_head_never_makes_the_detector_trained() -> None:
    roberta = RoBERTaPersonalityDetector(tokenizer=_Stub(), model=_Stub())
    roberta._classification_head.forward([0.1] * 8)  # creates the seeded-random weights
    assert roberta.is_trained is False


async def _roberta_run(monkeypatch, *, trained: bool, weight: float):
    detector = await _detector(ensemble_weights_roberta=weight)
    calls: list[str] = []

    async def _detect(text: str) -> OceanScoresDTO:
        calls.append(text)
        return OceanScoresDTO(openness=1.0, conscientiousness=1.0, extraversion=1.0, agreeableness=1.0,
                              neuroticism=1.0, overall_confidence=0.9,
                              trait_scores=[TraitScoreDTO(trait=PersonalityTrait.OPENNESS, value=1.0,
                                                          confidence_lower=0.9, confidence_upper=1.0)])

    monkeypatch.setattr(detector._roberta, "detect", _detect)
    monkeypatch.setattr(RoBERTaPersonalityDetector, "is_trained", trained)
    return calls, await detector.assess(LONG_TEXT)


@pytest.mark.parametrize("trained,weight", [(False, 0.5), (True, 0.0), (False, 0.0)])
async def test_mvp_300_roberta_runs_only_when_trained_and_weighted(monkeypatch, trained, weight) -> None:
    calls, outcome = await _roberta_run(monkeypatch, trained=trained, weight=weight)
    assert calls == []
    assert outcome.contributing_sources == (S.LIWC_FEATURES,)


async def test_mvp_300_a_trained_and_weighted_roberta_contributes(monkeypatch) -> None:
    calls, outcome = await _roberta_run(monkeypatch, trained=True, weight=0.5)
    assert calls == [LONG_TEXT]
    assert outcome.contributing_sources == (S.LIWC_FEATURES, S.TEXT_ANALYSIS)


async def test_mvp_305_no_evidence_detections_do_not_move_a_new_users_profile_in_parallel() -> None:
    orch = _orch(InMemoryPersonalityRepository())
    user_id = uuid4()
    await asyncio.gather(*(orch.detect_personality(_request(user_id)) for _ in range(5)))
    assert await orch.get_profile(user_id) is None


async def _with_weights(llm: float, liwc: float):
    detector = await _detector(_FakeLLM(), ensemble_weights_llm=llm, ensemble_weights_liwc=liwc)
    return await detector.assess(LONG_TEXT)


def _markers(outcome) -> set[str]:
    return {m for ts in outcome.scores.trait_scores for m in ts.evidence_markers}


async def test_mvp_300_a_source_with_no_weight_gives_no_scores_markers_or_confidence() -> None:
    liwc = await LIWCProcessor().process(LONG_TEXT)

    without_llm = await _with_weights(llm=0.0, liwc=0.4)
    assert without_llm.contributing_sources == (S.LIWC_FEATURES,)
    assert without_llm.scores.neuroticism == pytest.approx(liwc.neuroticism)
    assert without_llm.scores.overall_confidence == pytest.approx(liwc.overall_confidence)
    assert _markers(without_llm) and "worry_language" not in _markers(without_llm)

    without_liwc = await _with_weights(llm=0.6, liwc=0.0)
    assert without_liwc.contributing_sources == (S.LLM_ZERO_SHOT,)
    assert without_liwc.scores.neuroticism == pytest.approx(0.95)
    assert without_liwc.scores.overall_confidence == pytest.approx(0.65)
    assert _markers(without_liwc) == {"worry_language"}


@pytest.mark.parametrize("llm,liwc", [(0.2, 0.8), (0.6, 0.4), (0.3, 0.3)])
async def test_mvp_300_the_configured_weights_split_llm_and_liwc(llm, liwc) -> None:
    own = await LIWCProcessor().process(LONG_TEXT)
    from_llm, from_liwc = llm * 0.65, liwc * own.overall_confidence
    expected = (0.95 * from_llm + own.neuroticism * from_liwc) / (from_llm + from_liwc)
    outcome = await _with_weights(llm, liwc)
    assert outcome.contributing_sources == (S.LIWC_FEATURES, S.LLM_ZERO_SHOT)
    assert outcome.scores.neuroticism == pytest.approx(expected)


@pytest.mark.parametrize("text", ["ok ok" + " " * 60, "o" + " " * 60 + "k"], ids=["padded", "gap-inside"])
async def test_mvp_300_a_text_too_short_for_roberta_is_no_evidence(monkeypatch, text) -> None:
    detector = await _detector(ensemble_weights_roberta=0.5)
    detector._roberta = RoBERTaPersonalityDetector(tokenizer=_Stub(), model=_Stub())
    detector._roberta._classification_head.load_weights([[1.0] * 8] * 5, [0.0] * 5)
    runs: list[str] = []

    async def _run(processed_text: str) -> list[float]:
        runs.append(processed_text)
        return [0.5] * 8

    monkeypatch.setattr(detector._roberta, "_run_model", _run)
    outcome = await detector.assess(text)
    assert (runs, outcome.contributing_sources, outcome.scores.trait_scores) == ([], (), [])
    assert (await detector.assess(LONG_TEXT)).contributing_sources == (S.LIWC_FEATURES, S.TEXT_ANALYSIS)


@pytest.mark.parametrize("text", [NONSENSE_TEXT, *OTHER_LANGUAGES.values()], ids=["nonsense", *OTHER_LANGUAGES])
async def test_mvp_305_a_text_the_liwc_lists_cannot_read_is_no_evidence(text) -> None:
    assert (await LIWCProcessor().process(text)).trait_scores  # LIWC itself gives scores for it

    outcome = await (await _detector(_FakeLLM())).assess(text)
    assert outcome.contributing_sources == (S.LLM_ZERO_SHOT,)
    assert outcome.scores.neuroticism == pytest.approx(0.95)

    orch = _orch()
    user_id = uuid4()
    response = await orch.detect_personality(_request(user_id, text))
    assert (response.confidence, response.evidence) == (pytest.approx(0.3), [])
    assert orch._profile_store.get(user_id) is None


@pytest.mark.parametrize("text", [LONG_TEXT, INFORMAL_TEXT, *HARD_ENGLISH.values()],
                         ids=["plain", "informal", *HARD_ENGLISH])
async def test_mvp_305_ordinary_english_stays_evidence(text) -> None:
    assert (await (await _detector()).assess(text)).contributing_sources == (S.LIWC_FEATURES,)
    with_llm = await (await _detector(_FakeLLM())).assess(text)
    assert with_llm.contributing_sources == (S.LIWC_FEATURES, S.LLM_ZERO_SHOT)


async def test_mvp_305_terse_english_builds_a_profile_without_the_llm() -> None:
    liwc = await LIWCProcessor().process(ANXIOUS_TEXT)
    orch = _orch()
    user_id = uuid4()
    response = await orch.detect_personality(_request(user_id, ANXIOUS_TEXT, include_evidence=True))
    assert response.confidence == pytest.approx(liwc.overall_confidence)
    assert "anxiety_language" in response.evidence
    assert orch._profile_store.get(user_id).ocean_scores.neuroticism == pytest.approx(liwc.neuroticism)


async def test_mvp_305_an_erasure_elsewhere_is_seen_once_there_is_something_to_store() -> None:
    """A detection without evidence does not read the store, so it cannot see another process's tombstone."""
    repo = InMemoryPersonalityRepository()
    orch = _orch(repo)
    user_id = uuid4()
    await repo.delete_user_data(user_id)
    queries = repo._stats["queries"]
    response = await orch.detect_personality(_request(user_id))
    assert (response.confidence, response.evidence) == (pytest.approx(0.3), [])
    assert (repo._stats["queries"], repo._profiles) == (queries, {})
    with pytest.raises(ProfileErasedError):
        await orch.detect_personality(_request(user_id, LONG_TEXT))
    with pytest.raises(ProfileErasedError):  # now this process knows
        await orch.detect_personality(_request(user_id))
