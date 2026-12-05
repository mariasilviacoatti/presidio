from typing import List, Optional

from presidio_analyzer import Pattern, PatternRecognizer


class ItHealthCardRecognizer(PatternRecognizer):
    """
    Recognizes the identification number of the Italian health card (TS-CNS).

    The number is printed in field 8 of the European Health Insurance Card
    data on the back of the card. It has 20 digits: card type 80 (health
    care), state 380 (Italy), issuer code made of two zeros and the region
    code, a 9-digit regional serial number and a check digit. The check
    digit algorithm is not published, so it is not validated.

    Sources:
    - Ministry of Economy and Finance, decree of 11 March 2004 on the
      health card, annex A, section 6 "Codici delle regioni" (region codes;
      Gazzetta Ufficiale n. 251 of 25/10/2004):
      https://www.gazzettaufficiale.it/atto/serie_generale/caricaArticolo?art.versione=1&art.idGruppo=0&art.flagTipoArticolo=1&art.codiceRedazionale=04A10371&art.idArticolo=1&art.idSottoArticolo=1&art.idSottoArticolo1=10&art.dataPubblicazioneGazzetta=2004-10-25&art.progressivo=0
    - "Caratteristiche fisiche e modalità di gestione delle Tessere Sanitarie
      Carta nazionale dei servizi (TS-CNS)", section 4.2 (full 20-digit
      structure), technical specification agreed with the Ministry of
      Economy and Finance, published by Regione Piemonte:
      https://servizi.regione.piemonte.it/media/1923/download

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
            # and Trento, 001-003 for other Ministry of Health offices)
            # + 9-digit serial + check digit.
            r"\b8038000(?:00[1-3]|0[1-35-9]0|04[12]|1\d0|200)\d{10}\b",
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
