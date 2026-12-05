from pathlib import Path

import presidio_analyzer
import pytest
import spacy
import yaml
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import ItInpsCompanyNumberRecognizer
from presidio_analyzer.recognizer_registry import RecognizerRegistryProvider

ENTITY = "IT_INPS_COMPANY_NUMBER"


@pytest.fixture(scope="module")
def recognizer():
    return ItInpsCompanyNumberRecognizer()


@pytest.mark.parametrize(
    "text, expected_positions",
    [
        # Type 1: 10 digits
        ("1234567890", [(0, 10)]),
        # Type 2: 8 digits and 2 letters
        ("12345678AB", [(0, 10)]),
        # Presidio patterns ignore case by default
        ("12345678ab", [(0, 10)]),
        # Embedded in a sentence
        ("Matricola INPS 1234567890 della ditta", [(15, 25)]),
    ],
)
def test_when_inps_number_in_text_then_it_is_found(
    text, expected_positions, recognizer
):
    results = recognizer.analyze(text, [ENTITY])

    assert [(r.start, r.end) for r in results] == expected_positions
    assert all(r.entity_type == ENTITY for r in results)
    assert all(r.score == pytest.approx(0.05) for r in results)


@pytest.mark.parametrize(
    "text",
    [
        # 9 and 11 digits
        "123456789",
        "12345678901",
        # Type 2 with one letter or three letters
        "12345678A",
        "12345678ABC",
        # 7 digits and 2 letters
        "1234567AB",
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
        ("Matricola INPS 1234567890 della ditta", (15, 25), 0.4, "inps"),
        ("matricola inps: 12345678AB", (16, 26), 0.4, "inps"),
        # The same word after the number does not count
        ("1234567890 è la matricola INPS", (0, 10), 0.05, ""),
        # "matricola" alone is also the employee number
        ("Matricola dipendente 1234567890", (21, 31), 0.05, ""),
        # A mobile phone number and an order number have the same shape
        ("Cell. 3331234567", (6, 16), 0.05, ""),
        ("Ordine n. 1234567890", (10, 20), 0.05, ""),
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
    entries = [
        r for r in recognizers if r.get("name") == "ItInpsCompanyNumberRecognizer"
    ]
    assert len(entries) == 1
    assert entries[0]["enabled"] is False

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["it"],
            "recognizers": [dict(entries[0], enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == [
        "ItInpsCompanyNumberRecognizer"
    ]
    results = registry.recognizers[0].analyze("1234567890", [ENTITY])
    assert [(r.entity_type, r.start, r.end) for r in results] == [(ENTITY, 0, 10)]


def test_constructor_accepts_yaml_loader_kwargs():
    recognizer = ItInpsCompanyNumberRecognizer(
        name="CustomItInps", supported_entity="CUSTOM", context=["previdenza"]
    )

    assert recognizer.name == "CustomItInps"
    assert recognizer.supported_entities == ["CUSTOM"]
    assert recognizer.context == ["previdenza"]
