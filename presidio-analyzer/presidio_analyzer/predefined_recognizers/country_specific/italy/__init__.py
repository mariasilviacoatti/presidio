"""Italy-specific recognizers."""

from .it_driver_license_recognizer import ItDriverLicenseRecognizer
from .it_fiscal_code_recognizer import ItFiscalCodeRecognizer
from .it_health_card_recognizer import ItHealthCardRecognizer
from .it_identity_card_recognizer import ItIdentityCardRecognizer
from .it_inail_pat_recognizer import ItInailPatRecognizer
from .it_inps_company_number_recognizer import ItInpsCompanyNumberRecognizer
from .it_passport_recognizer import ItPassportRecognizer
from .it_vat_code import ItVatCodeRecognizer

__all__ = [
    "ItFiscalCodeRecognizer",
    "ItDriverLicenseRecognizer",
    "ItHealthCardRecognizer",
    "ItIdentityCardRecognizer",
    "ItInailPatRecognizer",
    "ItInpsCompanyNumberRecognizer",
    "ItPassportRecognizer",
    "ItVatCodeRecognizer",
]
