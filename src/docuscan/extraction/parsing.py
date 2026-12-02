"""Low-level parsers for money amounts, dates, identifiers and other tokens found in OCR text.

Everything here is deterministic and dependency-free so it can be unit tested in isolation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR", "CHF": "CHF"}
CURRENCY_CODES = {"USD", "EUR", "GBP", "CHF", "CAD", "AUD", "JPY", "INR", "SEK", "NOK", "DKK", "PLN", "NZD"}

_CUR = r"(?:[$€£¥₹]|(?:USD|EUR|GBP|CHF|CAD|AUD|JPY|INR|SEK|NOK|DKK|PLN|NZD)\b)"
MONEY_RE = re.compile(
    rf"(?P<pre>{_CUR})?\s?(?P<neg>[-−])?\s?"
    r"(?P<num>\d{1,3}(?:[,.']\d{3})+(?:[.,]\d{2})?(?!\d)|\d+[.,]\d{2}(?!\d)|\d+(?![\d.,]))"
    rf"(?:\s?(?P<post>{_CUR}))?"
)


@dataclass(frozen=True)
class Amount:
    value: float
    start: int
    end: int
    raw: str
    currency: str | None = None

    @property
    def has_currency(self) -> bool:
        return self.currency is not None


def parse_number(text: str) -> float | None:
    """Parse '1,234.56', '1.234,56', "1'234.56", '12,50', '1234' into a float."""
    s = text.strip().replace(" ", "").replace("'", "").replace("−", "-")
    if not s:
        return None
    neg = s.startswith("-")
    s = s.lstrip("-+")
    if not re.fullmatch(r"[\d.,]+", s):
        return None
    last_dot, last_comma = s.rfind("."), s.rfind(",")
    last = max(last_dot, last_comma)
    if last == -1:
        num = s
    else:
        decimals = len(s) - last - 1
        if decimals in (1, 2) or (decimals != 3 and last_dot >= 0 and last_comma >= 0):
            integer = re.sub(r"[.,]", "", s[:last])
            num = f"{integer}.{s[last + 1:]}"
        elif last_dot >= 0 and last_comma >= 0:
            num = re.sub(r"[.,]", "", s[:last]) + "." + s[last + 1 :]
        else:
            # Single separator type followed by three digits: thousands separator.
            num = re.sub(r"[.,]", "", s)
    try:
        value = float(num)
    except ValueError:
        return None
    return -value if neg else value


def _currency_of(token: str | None) -> str | None:
    if not token:
        return None
    token = token.strip()
    return CURRENCY_SYMBOLS.get(token, token if token in CURRENCY_CODES else None)


def find_amounts(text: str, require_decimals: bool = True) -> list[Amount]:
    """Find money amounts in a line.

    Integers are only accepted when they carry a currency marker (or ``require_decimals`` is False),
    which avoids picking up quantities, years and phone numbers.
    """
    spans_to_skip = [m.span() for m in _DATE_ANY_RE.finditer(text)]
    spans_to_skip += [m.span() for m in _PHONE_RE.finditer(text)]
    out: list[Amount] = []
    for m in MONEY_RE.finditer(text):
        num = m.group("num")
        start, end = m.span()
        if any(s <= m.start("num") < e for s, e in spans_to_skip):
            continue
        tail = text[end : end + 2].strip()
        if tail.startswith("%"):
            continue
        # A number glued to letters (e.g. INV-2024-0012, A12.50B) is not an amount.
        before = text[m.start("num") - 1] if m.start("num") > 0 else " "
        if (before.isalpha() or before in "#/-_") and not m.group("pre") and not m.group("neg"):
            continue
        if end < len(text) and text[end].isalpha() and not m.group("post"):
            continue
        cur = _currency_of(m.group("pre")) or _currency_of(m.group("post"))
        has_dec = bool(re.search(r"[.,]\d{2}$", num))
        if require_decimals and not has_dec and cur is None:
            continue
        value = parse_number(num)
        if value is None:
            continue
        if m.group("neg"):
            value = -value
        # Parenthesised amounts are negative in accounting notation.
        if start > 0 and text[start - 1] == "(" and text[end : end + 1] == ")":
            value = -abs(value)
        out.append(Amount(round(value, 2), start, end, m.group(0).strip(), cur))
    return out


def detect_currency(text: str) -> str | None:
    """Most frequent currency marker in the text."""
    counts: dict[str, int] = {}
    for sym, code in CURRENCY_SYMBOLS.items():
        if sym == "CHF":
            continue
        n = text.count(sym)
        if n:
            counts[code] = counts.get(code, 0) + n
    for code in re.findall(r"\b(" + "|".join(sorted(CURRENCY_CODES)) + r")\b", text):
        counts[code] = counts.get(code, 0) + 2  # explicit ISO codes are strong evidence
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


# --------------------------------------------------------------------------- dates

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MON = r"(?P<mon>jan|feb|mar|apr|may|jun|jul|aug|sept?|oct|nov|dec)[a-z]*\.?"
_ISO_RE = re.compile(r"\b(?P<y>\d{4})[-/.](?P<m>\d{1,2})[-/.](?P<d>\d{1,2})\b")
_NUM_RE = re.compile(r"\b(?P<a>\d{1,2})(?P<sep>[/.-])(?P<b>\d{1,2})(?P=sep)(?P<y>\d{4}|\d{2})\b")
_DMY_TXT_RE = re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?[\s-]+{_MON}[\s,-]+(?P<y>\d{{4}})\b", re.I)
_MDY_TXT_RE = re.compile(rf"\b{_MON}\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y>\d{{4}})\b", re.I)
_DATE_ANY_RE = re.compile(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[/.-]\d{1,2}[/.-](?:\d{4}|\d{2})\b")
_PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s-]?)?\(?\d{2,4}\)?[\s-]\d{3,4}[\s-]\d{3,4}\b")


@dataclass(frozen=True)
class DateMatch:
    value: date
    start: int
    end: int
    raw: str
    ambiguous: bool = False


def _mk_date(y: int, m: int, d: int) -> date | None:
    if y < 100:
        y += 2000 if y < 70 else 1900
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str, order: str = "auto") -> list[DateMatch]:
    """Find dates. ``order`` is 'dmy', 'mdy' or 'auto' (dot separators => DMY, otherwise MDY unless impossible)."""
    found: list[DateMatch] = []
    taken: list[tuple[int, int]] = []

    def add(dt: date | None, m: re.Match, ambiguous: bool = False) -> None:
        if dt is None:
            return
        s, e = m.span()
        if any(s < te and ts < e for ts, te in taken):
            return
        taken.append((s, e))
        found.append(DateMatch(dt, s, e, m.group(0), ambiguous))

    for m in _ISO_RE.finditer(text):
        add(_mk_date(int(m["y"]), int(m["m"]), int(m["d"])), m)
    for m in _DMY_TXT_RE.finditer(text):
        add(_mk_date(int(m["y"]), MONTHS[m["mon"].lower()[:3]], int(m["d"])), m)
    for m in _MDY_TXT_RE.finditer(text):
        add(_mk_date(int(m["y"]), MONTHS[m["mon"].lower()[:3]], int(m["d"])), m)
    for m in _NUM_RE.finditer(text):
        a, b, y = int(m["a"]), int(m["b"]), int(m["y"])
        if a > 12 and b <= 12:
            add(_mk_date(y, b, a), m)
        elif b > 12 and a <= 12:
            add(_mk_date(y, a, b), m)
        else:
            dmy = order == "dmy" or (order == "auto" and m["sep"] in ".-")
            add(_mk_date(y, b, a) if dmy else _mk_date(y, a, b), m, ambiguous=a != b)
    found.sort(key=lambda d: d.start)
    return found


def infer_date_order(text: str) -> str:
    """Look at all numeric dates in a document: if any is unambiguous, it decides the order."""
    votes = {"dmy": 0, "mdy": 0}
    for m in _NUM_RE.finditer(text):
        a, b = int(m["a"]), int(m["b"])
        if a > 12 >= b:
            votes["dmy"] += 1
        elif b > 12 >= a:
            votes["mdy"] += 1
    if votes["dmy"] == votes["mdy"]:
        return "auto"
    return "dmy" if votes["dmy"] > votes["mdy"] else "mdy"


def resolve_date_order(text: str, currency: str | None = None, setting: str = "auto") -> str:
    """Pick DMY/MDY for a document: explicit setting > unambiguous dates in the text > currency hint."""
    if setting in ("dmy", "mdy"):
        return setting
    inferred = infer_date_order(text)
    if inferred != "auto":
        return inferred
    currency = currency or detect_currency(text)
    if currency in ("USD", "CAD"):
        return "mdy"
    if currency is not None:
        return "dmy"
    return "auto"


# --------------------------------------------------------------------------- identifiers

IBAN_RE = re.compile(r"\b([A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,3})?)\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
URL_RE = re.compile(r"\b(?:https?://)?(?:www\.)[\w-]+(?:\.[\w-]+)+(?:/\S*)?\b", re.I)
PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?\(?\d{2,4}\)?[\s.-]\d{3,4}[\s.-]\d{3,4}\b")
VAT_RE = re.compile(
    r"\b(?:(?:ATU\d{8})|(?:BE0?\d{9})|(?:DE\d{9})|(?:DK\d{8})|(?:EL\d{9})|(?:ES[A-Z0-9]\d{7}[A-Z0-9])|(?:FI\d{8})"
    r"|(?:FR[A-Z0-9]{2}\d{9})|(?:GB\d{9}(?:\d{3})?)|(?:IE\d{7}[A-Z]{1,2})|(?:IT\d{11})|(?:NL\d{9}B\d{2})"
    r"|(?:PL\d{10})|(?:PT\d{9})|(?:SE\d{12})|(?:CHE-?\d{3}\.?\d{3}\.?\d{3}))\b"
)
EIN_RE = re.compile(r"\b\d{2}-\d{7}\b")
PERCENT_RE = re.compile(r"(\d{1,2}(?:[.,]\d{1,3})?)\s?%")
CARD_RE = re.compile(r"(?:\*{2,}|x{2,}|X{2,})\s?(\d{4})\b")


def iban_is_valid(iban: str) -> bool:
    """ISO 13616 mod-97 checksum."""
    s = re.sub(r"\s+", "", iban).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", s):
        return False
    rearranged = s[4:] + s[:4]
    digits = "".join(str(int(c, 36)) for c in rearranged)
    return int(digits) % 97 == 1


_IBAN_LOOSE_RE = re.compile(r"\b([A-Z0-9]{2}[0-9O]{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,3})?)\b")
_DIGIT_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"}


def _iban_variants(candidate: str):
    """OCR-error repair guided by the checksum: letters in the country code, digits in the check digits."""
    cc = "".join(_DIGIT_TO_LETTER.get(c, c) for c in candidate[:2])
    check = candidate[2:4].replace("O", "0")
    yield cc + check + candidate[4:]
    yield cc + check + candidate[4:].replace("O", "0")


def find_iban(text: str) -> str | None:
    for m in _IBAN_LOOSE_RE.finditer(text.upper()):
        raw = re.sub(r"\s+", "", m.group(1))
        for candidate in _iban_variants(raw):
            # Greedy matches may swallow a trailing word; shrink until the checksum passes.
            for end in range(len(candidate), 14, -1):
                if iban_is_valid(candidate[:end]):
                    return candidate[:end]
    return None


def fix_ocr_line(text: str) -> str:
    """Repair common OCR artefacts in numbers: '69 .83' → '69.83', '1O0.00' → '100.00'."""
    text = re.sub(r"(?<=\d) (?=[.,]\d{2}\b)", "", text)
    text = re.sub(r"(?<=\d[.,]) (?=\d{2}\b)", "", text)
    text = re.sub(r"(?<=\d)[Oo](?=\d)|(?<=\d)[Oo](?=[.,]\d)", "0", text)
    text = re.sub(r"\b([A-Z]{2})O(?=\d{6,})", r"\g<1>0", text)  # VAT ids such as NLO74976314B01
    return text


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\t", " ")).strip()
