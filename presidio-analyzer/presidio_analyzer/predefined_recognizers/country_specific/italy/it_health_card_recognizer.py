from typing import List, Optional

from presidio_analyzer import Pattern, PatternRecognizer


class ItHealthCardRecognizer(PatternRecognizer):
    """
    Recognizes the identification number of the Italian health card (TS-CNS).

    The number is printed in field 8 of the European Health Insurance Card
    data on the back of the card. It has 20 digits: card type 80 (health
    care), state 380 (Italy), a 5-digit issuer code (two zeros and a region
    code, or 00001 and 00003 for Ministry of Health offices), a 9-digit
    serial number and a check digit. The check digit algorithm is not
    published, so it is not validated.

    Sources:
    - Sistema Tessera Sanitaria (Ministry of Economy and Finance),
      "Caratteristiche fisiche e modalità di gestione delle Tessere Sanitarie
      Carta nazionale dei servizi (TS-CNS)", technical document, version 1.1
      of 21/05/2026, section 1.5 "Dati TEAM" (20-digit structure, region
      codes and issuer codes 001 and 003):
      https://sistemats1.sanita.finanze.it/portale/documents/20182/34254/Documento%20caratteristiche%20tecniche%20e%20regole%20di%20gestione%20TS%20%E2%80%93%20CNS.pdf/ee7ef126-1e58-eded-b287-d75cc2a41a5a
    - Ministry of Economy and Finance, decree of 11 March 2004 on the
      health card, annex A (Gazzetta Ufficiale n. 251 of 25/10/2004,
      ordinary supplement n. 159):
      https://www.gazzettaufficiale.it/eli/id/2004/10/25/04A10371/sg

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param name: Name of this recognizer
    """

    COUNTRY_CODE = "it"

    PATTERNS = [
        Pattern(
            "Health card number (medium)",
            # 80 + 380 + 00 + region code (010-200, 041 and 042 for Bolzano
            # and Trento) or Ministry of Health office code (001 for SASN
            # Genova and Napoli, 003 for AIRE) + 9-digit serial + check digit.
            r"\b8038000(?:00[13]|0[1-35-9]0|04[12]|1\d0|200)\d{10}\b",
            0.4,
        ),
    ]

    CONTEXT = [
        "tessera",
        "sanitaria",
        "ts-cns",
    ]

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "it",
        supported_entity: str = "IT_HEALTH_CARD",
        name: Optional[str] = None,
    ):
        patterns = patterns if patterns else self.PATTERNS
        context = context if context else self.CONTEXT
        super().__init__(
            supported_entity=supported_entity,
            patterns=patterns,
            context=context,
            supported_language=supported_language,
            name=name,
        )
