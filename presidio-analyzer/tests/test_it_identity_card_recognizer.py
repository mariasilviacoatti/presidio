from pathlib import Path

import presidio_analyzer
import pytest
import yaml

from tests import assert_result_within_score_range
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import ItIdentityCardRecognizer
from presidio_analyzer.recognizer_registry import RecognizerRegistryProvider


@pytest.fixture(scope="module")
def recognizer():
    return ItIdentityCardRecognizer()


@pytest.fixture(scope="module")
def entities():
    return ["IT_IDENTITY_CARD"]


@pytest.mark.parametrize(
    "text, expected_len, expected_positions, expected_score_ranges",
    [
        # fmt: off
        # paper-based identity card
        (
            "AA1234567 aa 1234567",
            2,
            ((0, 9), (10, 20),),
            ((0.0, 0.05), (0.0, 0.05),),
        ),
        # CIE 2.0
        ("1234567Aa", 1, ((0, 9),), ((0.0, 0.05),),),
        # CIE 3.0
        ("AA12345aa", 1, ((0, 9),), ((0.0, 0.05),),),
        # fmt: on
    ],
)
def test_when_identity_card_in_text_then_all_it_identity_card_are_found(
    text,
    expected_len,
    expected_positions,
    expected_score_ranges,
    recognizer,
    entities,
    max_score,
):
    results = recognizer.analyze(text, entities)
    results = sorted(results, key=lambda x: x.start)
    assert len(results) == expected_len
    for res, (st_pos, fn_pos), (st_score, fn_score) in zip(
        results, expected_positions, expected_score_ranges
    ):
        if fn_score == "max":
            fn_score = max_score
        assert_result_within_score_range(
            res, entities[0], st_pos, fn_pos, st_score, fn_score
        )


def test_when_ci_abbreviation_precedes_number_then_score_is_enhanced(recognizer):
    """The abbreviation "C.I." (carta d'identità) counts as context."""
    text = "C.I. n. AB 1234567"
    nlp_artifacts = NlpArtifacts([], [], [], [], None, "it")
    results = recognizer.analyze(text, ["IT_IDENTITY_CARD"], nlp_artifacts)
    enhancer = LemmaContextAwareEnhancer()

    without_context = enhancer.enhance_using_context(
        text, results, nlp_artifacts, [recognizer]
    )
    with_context = enhancer.enhance_using_context(
        text, results, nlp_artifacts, [recognizer], ["C.I."]
    )

    assert (without_context[0].start, without_context[0].end) == (8, 18)
    assert without_context[0].score == pytest.approx(0.01)
    assert with_context[0].score == pytest.approx(0.4)
    assert with_context[0].analysis_explanation.supportive_context_word == "c.i."


def test_when_order_number_has_same_shape_then_score_stays_very_weak(recognizer):
    """A lookalike order number without context keeps the very weak score."""
    text = "Ordine n. AB1234567 del 3 marzo"
    results = recognizer.analyze(text, ["IT_IDENTITY_CARD"])

    assert [(r.start, r.end) for r in results] == [(10, 19)]
    assert results[0].score == pytest.approx(0.01)


def test_loads_from_default_recognizers_yaml_and_detects():
    """Recognizer loads through the configuration path users enable."""
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "ItIdentityCardRecognizer"]
    assert len(entries) == 1

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["it"],
            "recognizers": [dict(entries[0], enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == [
        "ItIdentityCardRecognizer"
    ]
    assert "c.i." in registry.recognizers[0].context
    results = registry.recognizers[0].analyze("CA12345BC", ["IT_IDENTITY_CARD"])
    assert [(r.entity_type, r.start, r.end) for r in results] == [
        ("IT_IDENTITY_CARD", 0, 9)
    ]
