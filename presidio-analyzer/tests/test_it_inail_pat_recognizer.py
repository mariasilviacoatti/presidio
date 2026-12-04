from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import ItInailPatRecognizer
from presidio_analyzer.recognizer_registry import RecognizerRegistryProvider

ENTITY = "IT_INAIL_PAT"


@pytest.fixture(scope="module")
def recognizer():
    return ItInailPatRecognizer()


@pytest.mark.parametrize(
    "text, expected_positions",
    [
        # 8-digit PAT
        ("12345678", [(0, 8)]),
        # PAT followed by its 2-digit check code
        ("1234567890", [(0, 10)]),
        # Embedded in a sentence; a check code written apart is not included
        ("PAT INAIL 12345678 C.C. 90", [(10, 18)]),
    ],
)
def test_when_pat_in_text_then_it_is_found(text, expected_positions, recognizer):
    results = recognizer.analyze(text, [ENTITY])

    assert [(r.start, r.end) for r in results] == expected_positions
    assert all(r.entity_type == ENTITY for r in results)
    assert all(r.score == pytest.approx(0.05) for r in results)


@pytest.mark.parametrize(
    "text",
    [
        # 7, 9 and 11 digits
        "1234567",
        "123456789",
        "12345678901",
        # Letters inside
        "1234A678",
    ],
)
def test_when_lookalike_number_in_text_then_it_is_not_found(text, recognizer):
    assert recognizer.analyze(text, [ENTITY]) == []


@pytest.mark.parametrize(
    "context, expected_score, expected_word",
    [
        (["pat inail"], 0.4, "inail"),
        (["p.a.t."], 0.4, "p.a.t."),
        (["posizione assicurativa"], 0.4, "assicurativa"),
        # "pat" alone is left out, so "patente" does not enhance the score.
        (["patente"], 0.05, None),
    ],
)
def test_context_word_enhances_score(
    recognizer, context, expected_score, expected_word
):
    text = "n. 12345678"
    nlp_artifacts = NlpArtifacts([], [], [], [], None, "it")
    results = recognizer.analyze(text, [ENTITY], nlp_artifacts)

    enhanced = LemmaContextAwareEnhancer().enhance_using_context(
        text, results, nlp_artifacts, [recognizer], context
    )

    assert enhanced[0].score == pytest.approx(expected_score)
    assert enhanced[0].analysis_explanation.supportive_context_word == (
        expected_word or ""
    )


def test_loads_from_default_recognizers_yaml_and_detects():
    """Recognizer loads through the configuration path users enable.

    The shipped entry is disabled and supports only Italian, so the test
    enables it and sets the top-level supported_languages to ["it"].
    """
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "ItInailPatRecognizer"]
    assert len(entries) == 1
    assert entries[0]["enabled"] is False

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["it"],
            "recognizers": [dict(entries[0], enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == ["ItInailPatRecognizer"]
    results = registry.recognizers[0].analyze("12345678", [ENTITY])
    assert [(r.entity_type, r.start, r.end) for r in results] == [(ENTITY, 0, 8)]


def test_constructor_accepts_yaml_loader_kwargs():
    recognizer = ItInailPatRecognizer(
        name="CustomItPat", supported_entity="CUSTOM", context=["infortuni"]
    )

    assert recognizer.name == "CustomItPat"
    assert recognizer.supported_entities == ["CUSTOM"]
    assert recognizer.context == ["infortuni"]
