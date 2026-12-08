import time
from pathlib import Path

import presidio_analyzer
import pytest
import spacy
import yaml
from presidio_analyzer import Pattern
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import ItHealthCardRecognizer
from presidio_analyzer.recognizer_registry import RecognizerRegistryProvider

ENTITY = "IT_HEALTH_CARD"


@pytest.fixture(scope="module")
def recognizer():
    return ItHealthCardRecognizer()


# Issuer codes listed in section 1.5 "Dati TEAM" of the Sistema TS technical
# document (v1.1): the 21 region codes, with 041 and 042 for Bolzano and Trento
# and no 040, and the Ministry of Health offices 001 (SASN Genova and Napoli)
# and 003 (AIRE).
VALID_ISSUER_CODES = {f"{code:03d}" for code in range(10, 201, 10)} - {"040"}
VALID_ISSUER_CODES |= {"041", "042", "001", "003"}


def _card(issuer_code, serial="012345678", check_digit="9"):
    """Build a synthetic number: 80 + 380 + 00 + issuer code + serial + check."""
    return f"8038000{issuer_code}{serial}{check_digit}"


@pytest.mark.parametrize(
    "text, expected_positions",
    [
        # Piemonte (010), the first region code
        (_card("010"), [(0, 20)]),
        # Bolzano (041) and Trento (042)
        (_card("041"), [(0, 20)]),
        (_card("042"), [(0, 20)]),
        # Lazio (120), a region code of the 1x0 family
        (_card("120", serial="000000000"), [(0, 20)]),
        # Sardegna (200), the last region code
        (_card("200", serial="999999999"), [(0, 20)]),
        # Ministry of Health offices: SASN Genova and Napoli (001), AIRE (003)
        (_card("001"), [(0, 20)]),
        (_card("003"), [(0, 20)]),
        # Embedded in a sentence
        ("Numero 80380000500123456789 in archivio", [(7, 27)]),
        # Followed by punctuation
        ("Numero 80380000500123456789.", [(7, 27)]),
        # Attached to a colon or to "n."
        ("TS:80380000500123456789", [(3, 23)]),
        ("n.80380000500123456789", [(2, 22)]),
    ],
)
def test_when_health_card_number_in_text_then_it_is_found(
    text, expected_positions, recognizer
):
    results = recognizer.analyze(text, [ENTITY])

    assert [(r.start, r.end) for r in results] == expected_positions
    assert all(r.entity_type == ENTITY for r in results)
    assert all(r.score == pytest.approx(0.4) for r in results)


def test_issuer_code_002_is_not_found(recognizer):
    # Section 1.5 lists only 001 and 003 for the Ministry of Health offices:
    # SASN Genova and SASN Napoli share 001, and 002 does not exist.
    assert recognizer.analyze("80380000020123456789", [ENTITY]) == []


def test_only_the_issuer_codes_of_section_1_5_are_found(recognizer):
    found = {
        f"{code:03d}"
        for code in range(1000)
        if recognizer.analyze(_card(f"{code:03d}"), [ENTITY])
    }

    assert found == VALID_ISSUER_CODES
    assert len(found) == 23


@pytest.mark.parametrize(
    "text",
    [
        # Issuer codes not listed in section 1.5: 002 (SASN Genova and Napoli
        # both use 001), 004 (no other Ministry office), 040 (no such region),
        # 210 (beyond the last region, 200), 999 and 000
        _card("002"),
        _card("004"),
        _card("040"),
        _card("210"),
        _card("999"),
        _card("000"),
    ],
)
def test_when_issuer_code_is_not_listed_then_it_is_not_found(text, recognizer):
    assert recognizer.analyze(text, [ENTITY]) == []


@pytest.mark.parametrize(
    "text",
    [
        # Card type must be 80 (health care); 81 is not a health card
        "81380000100123456789",
        # State must be 380 (Italy); 390 is not a state code of this card
        "80390000100123456789",
        # 276 is Germany: a European health card of another country
        "80276000100123456789",
    ],
)
def test_when_prefix_is_not_italian_health_card_then_it_is_not_found(text, recognizer):
    assert recognizer.analyze(text, [ENTITY]) == []


@pytest.mark.parametrize(
    "text",
    [
        # Section 1.5 fixes the number at 20 digits: 19 and 21 are rejected
        "8038000010012345678",
        "803800001001234567890",
        # 20 valid-looking digits inside a longer run of digits: there is no
        # word boundary, so the run is not a 20-digit number
        "1280380000100123456789",
        "8038000010012345678934",
    ],
)
def test_when_length_is_not_20_digits_then_it_is_not_found(text, recognizer):
    assert recognizer.analyze(text, [ENTITY]) == []


@pytest.mark.parametrize(
    "text",
    [
        # A letter attached before or after: the number is part of a longer code
        "A80380000100123456789",
        "80380000100123456789A",
        # Written with spaces: no source says how the number is printed, so
        # this is a declared limit of the pattern
        "80380 00010 0123456789",
    ],
)
def test_when_number_has_no_word_boundary_then_it_is_not_found(text, recognizer):
    assert recognizer.analyze(text, [ENTITY]) == []


@pytest.mark.parametrize(
    "text",
    [
        # Same shape, different identifiers: none starts with the fixed
        # 8038000 prefix of section 1.5.
        # A 20-digit order number
        "Ordine 12345678901234567890",
        # A synthetic Italian IBAN
        "IBAN IT60X0542811101000000123456",
        # A synthetic Italian fiscal code
        "Codice fiscale RSSMRA85T10A562S",
    ],
)
def test_when_other_identifier_in_text_then_it_is_not_found(text, recognizer):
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
        ("Tessera sanitaria 80380000100123456789", (18, 38), 0.75, "tessera"),
        ("TS-CNS n. 80380000100123456789", (10, 30), 0.75, "ts-cns"),
        # The same word after the number does not count
        ("80380000100123456789 è la tessera", (0, 20), 0.4, ""),
        # A neutral word does not count
        ("Numero 80380000100123456789", (7, 27), 0.4, ""),
        # "team" is left out: it fires on English text
        ("Team 80380000100123456789", (5, 25), 0.4, ""),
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
    patterns = [Pattern("Custom", r"\b\d{4}\b", 0.3)]
    recognizer = ItHealthCardRecognizer(
        patterns=patterns,
        name="CustomItHealthCard",
        supported_entity="CUSTOM",
        context=["ssn"],
    )

    assert recognizer.name == "CustomItHealthCard"
    assert recognizer.supported_entities == ["CUSTOM"]
    assert recognizer.context == ["ssn"]
    assert recognizer.patterns == patterns
    results = recognizer.analyze("Codice 1234", ["CUSTOM"])
    assert [(r.start, r.end, r.score) for r in results] == [(7, 11, 0.3)]


@pytest.mark.parametrize(
    "text",
    [
        # 100,000 digits in a row
        "8" * 100_000,
        # The number repeated 20,000 times without separators
        "80380000100123456789" * 20_000,
    ],
)
def test_hostile_input_is_analyzed_quickly(text, recognizer):
    start = time.perf_counter()
    results = recognizer.analyze(text, [ENTITY])
    elapsed = time.perf_counter() - start

    assert results == []
    assert elapsed < 1
