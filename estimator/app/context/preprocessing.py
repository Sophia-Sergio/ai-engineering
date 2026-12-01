"""Preprocessing layer for the CAG context.

Raw records are cleaned before they are injected into the prompt: only the
fields the model needs are kept, text is normalised and obvious personal or
company data is replaced with neutral placeholders.
"""

import re

# Fields the model needs from each record. Anything else (ids, dates, owners,
# audit data...) is dropped so it never reaches the prompt or spends tokens.
KEPT_FIELDS = ("meeting_summary", "estimation")

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"https?://[^\s)]+")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
# Company names ending in a legal suffix, e.g. "ACME S.L.", "Foo Bar GmbH".
_COMPANY = re.compile(
    r"\b(?:[A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ&-]*\s+){1,3}"
    r"(?:S\.?L\.?U?\.?|S\.?A\.?|Inc\.?|Ltd\.?|LLC|GmbH)(?!\w)"
)


def anonymize(text: str) -> str:
    """Replace emails, URLs, phone numbers and company names with placeholders.

    Person names cannot be detected reliably with regular expressions, so
    records that contain them must be reviewed before they are added.
    """
    text = _EMAIL.sub("[email]", text)
    text = _URL.sub("[url]", text)
    text = _PHONE.sub("[teléfono]", text)
    return _COMPANY.sub("el cliente", text)


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


def prepare_example(record: dict) -> dict:
    """Return a cleaned copy of a record with only the fields the prompt uses."""
    missing = [field for field in KEPT_FIELDS if field not in record]
    if missing:
        raise ValueError(f"Example is missing required fields: {', '.join(missing)}")
    return {
        "meeting_summary": anonymize(_normalize_whitespace(record["meeting_summary"])),
        "estimation": record["estimation"].strip(),
    }
