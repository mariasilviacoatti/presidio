from typing import List, Optional

from presidio_analyzer import Pattern, PatternRecognizer


class ItInpsCompanyNumberRecognizer(PatternRecognizer):
    """
    Recognizes the Italian INPS company registration number (matricola INPS).

    INPS, the Italian social security institute, assigns this number to
    employers. Two formats exist: 10 digits (type 1) and 8 digits followed
    by 2 letters (type 2). The number has no published check algorithm and
    no other structure, so a bare match is very weak: the context word
    "inps" is what raises its score.

    Sources:
    - Agenzia delle Entrate, "Tabella dei valori che può assumere il campo
      'matricola INPS/codice INPS/filiale azienda' della sezione INPS del
      modello F24" (14/12/2017), formats 1 and 4:
      https://www.agenziaentrate.gov.it/portale/documents/20143/448438/Tabella+formati+matricole+e+codici_formati_+INPS_14_12_2017.pdf/fcc0dc75-ac16-92bc-0728-e77b7ac158f7
    - INPS, "Documento tecnico per la comunicazione delle unità operative",
      element MatricolaAccentrante ("10 caratteri numerici"):
      https://www.inps.it/content/dam/inps-site/pdf/allegati/851KEY-886documento_tecnico_unita_operativa.pdf

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param name: Name of this recognizer
    """

    COUNTRY_CODE = "it"

    PATTERNS = [
        Pattern("INPS company number, 10 digits (very weak)", r"\b\d{10}\b", 0.05),
        Pattern(
            "INPS company number, 8 digits and 2 letters (very weak)",
            r"\b\d{8}[A-Z]{2}\b",
            0.05,
        ),
    ]

    # "matricola" alone is left out on purpose: in HR letters it is also the
    # employee number.
    CONTEXT = [
        "inps",
    ]

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "it",
        supported_entity: str = "IT_INPS_COMPANY_NUMBER",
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
