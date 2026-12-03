from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import ItHealthCardRecognizer
from presidio_analyzer.recognizer_registry import RecognizerRegistryProvider

ENTITY = "IT_HEALTH_CARD"


@pytest.fixture(scope="module")
def recognizer():
    return ItHealthCardRecognizer()


@pytest.mark.parametrize(
    "text, expected_positions",
    [
        # Piemonte (010), the first region code
        ("80380000100123456789", [(0, 20)]),
        # Bolzano (041) and Trento (042)
        ("80380000410123456789", [(0, 20)]),
        ("80380000420123456789", [(0, 20)]),
        # Lazio (120) and Sardegna (200), the last region code
        ("80380001200123456789", [(0, 20)]),
        ("80380002000123456789", [(0, 20)]),
        # Ministry of Health offices: SASN Genova (001), AIRE (003)
        ("80380000010123456789", [(0, 20)]),
        ("80380000030123456789", [(0, 20)]),
        # Embedded in a sentence
        ("Numero 80380000500123456789 in archivio", [(7, 27)]),
    ],
)
def test_when_health_card_number_in_text_then_it_is_found(
    text, expected_positions, recognizer
):
    results = recognizer.analyze(text, [ENTITY])

    assert [(r.start, r.end) for r in results] == expected_positions
    assert all(r.entity_type == ENTITY for r in results)
    assert all(r.score == pytest.approx(0.4) for r in results)


@pytest.mark.parametrize(
    "text",
    [
        # Wrong state code (390 instead of 380)
        "80390000100123456789",
        # Wrong card type (81 instead of 80)
        "81380000100123456789",
        # Issuer code not in the list: 040, 210, 999, 004
        "80380000400123456789",
        "80380002100123456789",
        "80380009990123456789",
        "80380000040123456789",
        # 19 and 21 digits
        "8038000010012345678",
        "803800001001234567890",
        # A 20-digit order number
        "12345678901234567890",
    ],
)
def test_when_lookalike_number_in_text_then_it_is_not_found(text, recognizer):
    assert recognizer.analyze(text, [ENTITY]) == []


def test_when_context_word_given_then_score_is_enhanced(recognizer):
    text = "n. 80380000100123456789"
    nlp_artifacts = NlpArtifacts([], [], [], [], None, "it")
    results = recognizer.analyze(text, [ENTITY], nlp_artifacts)
    enhancer = LemmaContextAwareEnhancer()

    without_context = enhancer.enhance_using_context(
        text, results, nlp_artifacts, [recognizer]
    )
    with_context = enhancer.enhance_using_context(
        text, results, nlp_artifacts, [recognizer], ["tessera sanitaria"]
    )

    assert without_context[0].score == pytest.approx(0.4)
    assert with_context[0].score == pytest.approx(0.75)
    assert with_context[0].analysis_explanation.supportive_context_word == "tessera"


def test_loads_from_default_recognizers_yaml_and_detects():
    """Recognizer loads through the configuration path users enable.

    The shipped entry is disabled and supports only Italian, so the test
    enables it and sets the top-level supported_languages to ["it"].
    """
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "ItHealthCardRecognizer"]
    assert len(entries) == 1
    assert entries[0]["enabled"] is False

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["it"],
            "recognizers": [dict(entries[0], enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == [
        "ItHealthCardRecognizer"
    ]
    results = registry.recognizers[0].analyze("80380000100123456789", [ENTITY])
    assert [(r.entity_type, r.start, r.end) for r in results] == [(ENTITY, 0, 20)]


def test_constructor_accepts_yaml_loader_kwargs():
    recognizer = ItHealthCardRecognizer(
        name="CustomItHealthCard", supported_entity="CUSTOM", context=["ssn"]
    )

    assert recognizer.name == "CustomItHealthCard"
    assert recognizer.supported_entities == ["CUSTOM"]
    assert recognizer.context == ["ssn"]
