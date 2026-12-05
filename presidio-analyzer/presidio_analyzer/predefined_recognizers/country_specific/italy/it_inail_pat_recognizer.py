from typing import List, Optional

from presidio_analyzer import Pattern, PatternRecognizer


class ItInailPatRecognizer(PatternRecognizer):
    """
    Recognizes the Italian INAIL territorial insurance position (PAT).

    INAIL, the Italian workplace insurance institute, assigns a PAT
    (Posizione Assicurativa Territoriale) to each employer site. The number
    has 8 digits. INAIL forms keep its 2-character check code ("C.C.") in a
    separate field, so a 10-digit run is not matched. The check code
    algorithm is not published, so it is not validated. A bare match is
    very weak: the context words are what raise its score.

    Sources:
    - Ministero del Lavoro, "Comunicazioni obbligatorie - modelli e regole"
      (15/11/2007), field "PAT INAIL" (8-digit codes such as 00000000,
      "In attesa di codice PAT"):
      https://www.lavoro.gov.it/sites/default/files/archivio-doc-pregressi/Notizie/Notizie/CO_ModellieRegole15novembre2007.pdf
    - INAIL, instructions for form 1131, fields 7 and 8 (PAT and its "C.C."):
      https://www.inail.it/content/dam/inail-hub-site/documenti/modulistica-assicurazione/12/Istruzioni%20per%20la%20compilazione%20del%20modello%201131.pdf
    - INAIL, "Autoliquidazione 2022/2023", record layout: "CodicePat"
      (integer, 8) and "ControcodicePat" (string, 2) are separate fields:
      https://www.inail.it/content/dam/assicurazione/documenti/2023/03/guida%20autoliquidazione%202022-2023.pdf

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param name: Name of this recognizer
    """

    COUNTRY_CODE = "it"

    PATTERNS = [
        Pattern(
            "INAIL PAT (very weak)",
            r"\b\d{8}\b",
            0.05,
        ),
    ]

    # "pat" alone is left out on purpose: context words match as substrings,
    # so it would also fire on "patente", "patto" and "patrimonio".
    # "assicurativa" is left out too: it also fires on "posizione assicurativa
    # INPS". "p.a.t" has no final dot because the Italian tokenizer splits
    # the lowercase "p.a.t." into "p.a.t" and ".".
    CONTEXT = [
        "inail",
        "p.a.t",
        "territoriale",
    ]

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "it",
        supported_entity: str = "IT_INAIL_PAT",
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
