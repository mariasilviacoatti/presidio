from pathlib import Path

import presidio_analyzer
import pytest
import spacy
import yaml

from tests import assert_result_within_score_range
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import ItIdentityCardRecognizer
from presidio_analyzer.recognizer_registry import RecognizerRegistryProvider

ENTITY = "IT_IDENTITY_CARD"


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


class _BlankItalianNlpEngine:
    """Stop words and punctuation of the blank Italian pipeline.

    CI ships only English spaCy models, so these tests tokenize with
    spacy.blank("it") and use the lowercase token texts as lemmas.
    """

    def __init__(self):
        self.nlp = spacy.blank("it")

    def is_stopword(self, word, language):
        return self.nlp.vocab[word].is_stop

    def is_punct(self, word, language):
        return self.nlp.vocab[word].is_punct


def _analyze_with_context(recognizer, text):
    """Analyze the text and apply the context words found in it."""
    engine = _BlankItalianNlpEngine()
    doc = engine.nlp(text)
    nlp_artifacts = NlpArtifacts(
        entities=[],
        tokens=doc,
        tokens_indices=[token.idx for token in doc],
        lemmas=[token.text.lower() for token in doc],
        nlp_engine=engine,
        language="it",
    )
    results = recognizer.analyze(text, [ENTITY], nlp_artifacts)
    return LemmaContextAwareEnhancer().enhance_using_context(
        text, results, nlp_artifacts, [recognizer]
    )


@pytest.mark.parametrize(
    "text, expected_position, expected_score, expected_word",
    [
        # fmt: off
        # The abbreviation "C.I." (carta d'identità) before the number
        ("C.I. n. AB1234567", (8, 17), 0.4, "c.i"),
        # Lowercase "c.i." is split into "c.i" and "."
        ("c.i. n. AB1234567", (8, 17), 0.4, "c.i"),
        # The same word after the number does not count
        ("AB1234567 è la C.I.", (0, 9), 0.01, ""),
        # A lookalike order number
        ("Ordine n. AB1234567", (10, 19), 0.01, ""),
        # fmt: on
    ],
)
def test_context_word_in_text_enhances_score_only_before_the_number(
    recognizer, text, expected_position, expected_score, expected_word
):
    results = _analyze_with_context(recognizer, text)

    assert [(r.start, r.end) for r in results] == [expected_position]
    assert results[0].score == pytest.approx(expected_score)
    explanation = results[0].analysis_explanation
    assert explanation.supportive_context_word == expected_word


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
    assert "c.i" in registry.recognizers[0].context
    results = registry.recognizers[0].analyze("CA12345BC", ["IT_IDENTITY_CARD"])
    assert [(r.entity_type, r.start, r.end) for r in results] == [
        ("IT_IDENTITY_CARD", 0, 9)
    ]
