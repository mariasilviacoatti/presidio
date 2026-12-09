from typing import List, Optional

from presidio_analyzer import Pattern, PatternRecognizer


class ItInailPatRecognizer(PatternRecognizer):
    """
    Recognizes the Italian INAIL territorial insurance position (PAT).

    INAIL, the Italian workplace insurance institute, assigns one or more
    PATs (Posizione Assicurativa Territoriale) to each employer, that is
    the company or the person who hires staff. It identifies the employer,
    not the employees. When the employer is a self-employed person (a sole
    trader, a craftsman, a professional with staff), the number identifies
    that person, so it is personal data. In a small company it can also
    single out its employees indirectly.

    The number has 8 digits, padded with leading zeros. INAIL forms keep
    its 2-character check code ("C.C.") in a separate field, so a 10-digit
    run is not matched. The check code algorithm is not published, so it
    is not validated. A bare match is very weak: the context words are
    what raise its score.

    Some 8-digit values are placeholders that identify no one, such as
    00000000 ("In attesa di codice PAT", for new companies) and the
    9999xxxx codes for employer categories outside INAIL insurance. With
    context they are matched too: a harmless false positive.

    Sources:
    - INAIL, "Autoliquidazione 2024/2025 - Premi e contributi associativi"
      (version of 20/12/2024), record layouts: TXT record TRK 100, "Codice
      pat" (8 digits, right-aligned, zero-padded) and "Controcodice pat"
      (2 digits), page 51; JSON, "CodicePat" (integer, 8) and
      "ControcodicePat" (string, 2), pages 61-62:
      https://www.inail.it/content/dam/assicurazione/documenti/2023/12/autoliquidazione-24-25.pdf
    - INAIL, instructions for form 1131 (updated 12/12/2024), fields 7 and
      8: the PAT number and its check code are separate fields:
      https://www.inail.it/content/dam/inail-hub-site/documenti/modulistica-assicurazione/12/Istruzioni%20per%20la%20compilazione%20del%20modello%201131.pdf
    - Ministero del Lavoro, "Comunicazioni obbligatorie - modelli e regole"
      (15/11/2007), field "PAT INAIL" ("Posizione Assicurativa Territoriale
      del datore di lavoro assegnata dall'INAIL") and its special codes,
      such as 00000000 and 99990001:
      https://www.lavoro.gov.it/sites/default/files/archivio-doc-pregressi/Notizie/Notizie/CO_ModellieRegole15novembre2007.pdf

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
