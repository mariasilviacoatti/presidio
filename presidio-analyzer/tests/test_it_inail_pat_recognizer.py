from pathlib import Path

import presidio_analyzer
import pytest
import spacy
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
        # 7, 9, 10 and 11 digits
        "1234567",
        "123456789",
        "1234567890",
        "12345678901",
        # A 10-digit INPS company number is not a PAT
        "Matricola INPS 1234567890",
        # The check code is a separate field: written attached, no match
        "PAT INAIL 1234567890",
        # Letters inside
        "1234A678",
    ],
)
def test_when_lookalike_number_in_text_then_it_is_not_found(text, recognizer):
    assert recognizer.analyze(text, [ENTITY]) == []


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
        # Context word before the number
        ("PAT INAIL 12345678 della sede", (10, 18), 0.4, "inail"),
        ("La P.A.T. 12345678 è attiva", (10, 18), 0.4, "p.a.t"),
        # Lowercase "p.a.t." is split into "p.a.t" and "."
        ("la p.a.t. 12345678 è attiva", (10, 18), 0.4, "p.a.t"),
        ("Posizione assicurativa territoriale 12345678", (36, 44), 0.4, "territoriale"),
        # The same word after the number does not count
        ("12345678 è la PAT INAIL", (0, 8), 0.05, ""),
        # "pat" alone is left out, so "patente" does not count
        ("Patente 12345678", (8, 16), 0.05, ""),
        # "assicurativa" is left out: an INPS position is not a PAT
        ("Posizione assicurativa INPS n. 12345678", (31, 39), 0.05, ""),
        # A compact date has the same shape
        ("Rif. ordine 20261204", (12, 20), 0.05, ""),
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
