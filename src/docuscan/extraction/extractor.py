"""Field extraction: combines the ML rankers (amounts, dates) with deterministic parsers
(identifiers, parties, line items) into a single set of typed fields."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from docuscan.extraction.parsing import (
    CARD_RE,
    EIN_RE,
    EMAIL_RE,
    PERCENT_RE,
    PHONE_RE,
    URL_RE,
    VAT_RE,
    detect_currency,
    find_amounts,
    find_dates,
    find_iban,
    resolve_date_order,
)
from docuscan.ml.ranker import FieldRanker
from docuscan.schemas import FieldValue, LineItem

INVOICE_LIKE = {"invoice", "receipt", "purchase_order", "credit_note"}

TITLE_WORDS = re.compile(
    r"^(tax\s+)?(invoice|receipt|purchase order|po|credit (note|memo)|commercial invoice|statement|"
    r"account statement|bank statement|statement of account|monthly statement|bill|quotation|estimate)\b",
    re.I,
)
NUMBER_RE = re.compile(
    r"(?:invoice|inv\.?|p\.?\s?o\.?|order|receipt|trans(?:action)?|check|credit (?:note|memo)|document|bill|ref(?:erence)?)"
    r"\s*(?:no\.?|number|num\.?|#|nr\.?)?\s*[:#.]?\s*(?:no\.?\s*)?(?P<num>[A-Z0-9][A-Z0-9\-/_.]*\d[A-Z0-9\-/_]*)",
    re.I,
)
GENERIC_NUMBER_RE = re.compile(r"^(?:no\.?|number|#)\s*[:#]?\s*(?P<num>[A-Z0-9][A-Z0-9\-/_]*\d[A-Z0-9\-/_]*)", re.I)
PARTY_LABEL_RE = re.compile(
    r"^(bill(?:ed)? to|invoice to|sold to|customer|client|ship to|deliver to|vendor|supplier|account holder|to)\s*:?\s*(?P<rest>.*)$",
    re.I,
)
TERMS_RE = re.compile(r"(?:payment\s+)?terms\s*:?\s*(?P<t>.+)$|\b(?P<net>net\s?\d{1,3})\b|\b(?P<dor>due on receipt)\b", re.I)
ACCOUNT_RE = re.compile(r"account\s*(?:number|no\.?|#)\s*:?\s*(?P<acct>[\d\- ]{6,20}\d)", re.I)
HEADER_WORDS = re.compile(r"\b(description|item|qty|quantity|unit|price|rate|amount|total|cost)\b", re.I)
STOP_ITEMS = re.compile(
    r"\b(sub[\s-]?total|total|tax|vat|gst|hst|mwst|balance|amount due|change|cash|visa|mastercard|amex|debit|"
    r"tip|discount|shipping|delivery|freight|paid|net amount|excl|incl)\b",
    re.I,
)
TOTALS_LABEL = re.compile(r"\b(sub[\s-]?total|total|balance due|amount due|change|cash|tip)\b", re.I)
QTY_X_RE = re.compile(r"(?P<q>\d+(?:[.,]\d+)?)\s?[xX@]\s?")


@dataclass
class Extraction:
    fields: dict[str, FieldValue] = field(default_factory=dict)
    line_items: list[LineItem] = field(default_factory=list)
    currency: str | None = None
    date_order: str = "auto"


def _conf(base: float, line_conf: float) -> float:
    return round(max(0.0, min(1.0, base * (0.5 + 0.5 * line_conf))), 4)


class FieldExtractor:
    def __init__(self, ranker: FieldRanker, date_order: str = "auto") -> None:
        self.ranker = ranker
        self.date_order_setting = date_order

    def extract(self, lines: list[str], doc_type: str, line_conf: list[float] | None = None) -> Extraction:
        line_conf = line_conf or [1.0] * len(lines)
        text = "\n".join(lines)
        ex = Extraction()
        ex.currency = detect_currency(text)
        iban = find_iban(text)
        if ex.currency is None and iban and iban[:2] in {"DE", "FR", "NL", "IE", "IT", "ES", "AT", "BE", "FI", "PT"}:
            ex.currency = "EUR"
        ex.date_order = resolve_date_order(text, ex.currency, self.date_order_setting)

        def put(name: str, value, conf: float, line: int | None, raw: str | None = None, method: str = "rule") -> None:
            if value in (None, ""):
                return
            lc = line_conf[line] if line is not None and 0 <= line < len(line_conf) else 1.0
            ex.fields[name] = FieldValue(value=value, confidence=_conf(conf, lc), raw=raw, line=line, method=method)

        # --- ML-ranked amounts and dates
        if doc_type in INVOICE_LIKE:
            for name, rf in self.ranker.rank_money(lines).items():
                put(name, round(float(rf.value), 2), rf.confidence, rf.line, rf.raw, "ml")
            for name, rf in self.ranker.rank_dates(lines, ex.date_order).items():
                put(name, rf.value, rf.confidence, rf.line, rf.raw, "ml")
            if doc_type == "receipt":
                ex.fields.pop("due_date", None)
        elif doc_type == "bank_statement":
            self._statement(lines, ex, put)
        else:
            dates = [(i, d) for i, line in enumerate(lines) for d in find_dates(line, ex.date_order)]
            if dates:
                i, d = dates[0]
                put("date", d.value.isoformat(), 0.6, i, d.raw)

        # --- identifiers & parties
        if doc_type != "other":
            self._document_number(lines, doc_type, put)
            self._vendor(lines, put)
            self._customer(lines, put)
        if iban:
            idx = next((i for i, line in enumerate(lines) if iban[:8] in line.replace(" ", "").upper()), None)
            put("iban", iban, 0.99, idx, method="rule+checksum")
        for i, line in enumerate(lines):
            if "vendor_tax_id" not in ex.fields:
                m = VAT_RE.search(line.upper()) or (
                    EIN_RE.search(line) if re.search(r"\b(ein|tax|tin|vat|id)\b", line, re.I) else None
                )
                if m:
                    put("vendor_tax_id", m.group(0), 0.9, i)
            if "email" not in ex.fields and (m := EMAIL_RE.search(line)):
                put("email", m.group(0).lower(), 0.95, i)
            if "website" not in ex.fields and (m := URL_RE.search(line)):
                put("website", m.group(0).lower(), 0.9, i)
            if "phone" not in ex.fields and re.search(r"\b(tel|phone|ph|fax|mobile)\b", line, re.I) and (m := PHONE_RE.search(line)):
                put("phone", m.group(0).strip(), 0.85, i)
            if "payment_terms" not in ex.fields and doc_type == "invoice" and (m := TERMS_RE.search(line)):
                terms = (m.group("t") or m.group("net") or m.group("dor") or "").strip()
                if terms and len(terms) < 40:
                    put("payment_terms", terms, 0.8, i)
            if "card_last4" not in ex.fields and doc_type == "receipt" and (m := CARD_RE.search(line)):
                put("card_last4", m.group(1), 0.9, i)
        tax = ex.fields.get("tax")
        if tax is not None and tax.line is not None:
            m = PERCENT_RE.search(lines[tax.line])
            if m:
                put("tax_rate", float(m.group(1).replace(",", ".")), 0.9, tax.line)

        if doc_type in INVOICE_LIKE:
            ex.line_items = self._line_items(lines, doc_type, ex)
        if "subtotal" not in ex.fields and "total" in ex.fields and "tax" in ex.fields:
            sub = round(ex.fields["total"].value - ex.fields["tax"].value, 2)
            ex.fields["subtotal"] = FieldValue(value=sub, confidence=round(min(ex.fields["total"].confidence, ex.fields["tax"].confidence) * 0.9, 4), method="derived")
        if ex.currency:
            ex.fields["currency"] = FieldValue(value=ex.currency, confidence=0.9, method="rule")
        return ex

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _document_number(lines: list[str], doc_type: str, put) -> None:
        for i, line in enumerate(lines[:40]):
            if re.search(r"original invoice|reference|ref\b|po reference", line, re.I) and doc_type != "purchase_order":
                continue
            m = NUMBER_RE.search(line) or GENERIC_NUMBER_RE.search(line.strip())
            if m:
                num = m.group("num").rstrip(".:/")
                if find_dates(num) or len(num) > 30:
                    continue
                put("document_number", num, 0.85, i, line.strip())
                return

    @staticmethod
    def _vendor(lines: list[str], put) -> None:
        for i, line in enumerate(lines[:8]):
            s = line.strip()
            if not s or len(s) < 3 or TITLE_WORDS.match(s) or not re.search(r"[A-Za-z]{2}", s):
                continue
            if re.match(r"^\d", s) or EMAIL_RE.search(s) or PHONE_RE.search(s) or find_dates(s) or find_amounts(s):
                continue
            if re.search(r"\b(tel|phone|vat|tax|invoice|date|www\.|http)\b", s, re.I):
                continue
            put("vendor_name", s, 0.75, i)
            return

    @staticmethod
    def _customer(lines: list[str], put) -> None:
        for i, line in enumerate(lines):
            m = PARTY_LABEL_RE.match(line.strip())
            if not m:
                continue
            label = m.group(1).lower()
            if label == "to" and not line.strip().lower().startswith("to:"):
                continue
            rest = m.group("rest").strip(" :")
            if not rest:
                rest = next((nxt.strip() for nxt in lines[i + 1 : i + 3] if nxt.strip()), "")
            if rest and not find_amounts(rest) and len(rest) < 80:
                put("customer_name", rest, 0.75, i)
                return

    def _statement(self, lines: list[str], ex: Extraction, put) -> None:
        for i, line in enumerate(lines):
            low = line.lower()
            amounts = find_amounts(line)
            if "opening balance" in low and amounts:
                put("opening_balance", amounts[-1].value, 0.9, i, amounts[-1].raw)
            elif "closing balance" in low and amounts:
                put("closing_balance", amounts[-1].value, 0.9, i, amounts[-1].raw)
            elif ("period" in low or " - " in line or " to " in low) and "period_start" not in ex.fields:
                ds = find_dates(line, ex.date_order)
                if len(ds) >= 2:
                    put("period_start", ds[0].value.isoformat(), 0.9, i, ds[0].raw)
                    put("period_end", ds[1].value.isoformat(), 0.9, i, ds[1].raw)
            if "account_number" not in ex.fields and (m := ACCOUNT_RE.search(line)):
                put("account_number", re.sub(r"\D", "", m.group("acct")), 0.9, i)
        for i, line in enumerate(lines):
            ds = find_dates(line, ex.date_order)
            amounts = find_amounts(line)
            if len(ds) == 1 and ds[0].start < 3 and len(amounts) >= 1:
                desc = line[ds[0].end : amounts[0].start].strip()
                ex.line_items.append(LineItem(description=desc, date=ds[0].value.isoformat(),
                                              amount=amounts[0].value, line=i))

    def _line_items(self, lines: list[str], doc_type: str, ex: Extraction) -> list[LineItem]:
        header = next((i for i, line in enumerate(lines)
                       if len(HEADER_WORDS.findall(line)) >= 2 and not find_amounts(line)), None)
        stops = [fv.line for k, fv in ex.fields.items() if k in ("subtotal", "tax", "total") and fv.line is not None]
        if header is not None:
            start = header + 1
        else:
            anchors = [fv.line for k, fv in ex.fields.items()
                       if k in ("issue_date", "document_number") and fv.line is not None]
            start = (max(anchors) + 1) if anchors else 0
        end = min(stops) if stops else len(lines)
        items: list[LineItem] = []
        pending_desc: str | None = None
        for i in range(start, end):
            line = lines[i].strip()
            if not line:
                pending_desc = None
                continue
            if find_amounts(line) and (TOTALS_LABEL.search(line) or (not stops and STOP_ITEMS.search(line))):
                # Inside the table, only real totals lines end the items ("Delivery fee" is an item).
                if not stops:
                    break
                continue
            amounts = find_amounts(line)
            if not amounts:
                if re.search(r"[A-Za-z]{2}", line) and not re.search(r"cashier|tel|server|table", line, re.I):
                    pending_desc = line
                continue
            desc = line[: amounts[0].start].strip(" :-\t")
            qty = None
            mq = QTY_X_RE.search(desc + " ")
            if mq and (mq.end() >= len(desc) or not re.search(r"[A-Za-z]", desc[mq.end():])):
                qty = float(mq.group("q").replace(",", "."))
                desc = desc[: mq.start()].strip()
            else:
                mt = re.search(r"\s(\d{1,4}(?:[.,]\d+)?)$", desc)
                ml = re.match(r"^(\d{1,3})\s+(?=[A-Za-z])", desc)
                if mt:
                    qty = float(mt.group(1).replace(",", "."))
                    desc = desc[: mt.start()].strip()
                elif ml:
                    qty = float(ml.group(1))
                    desc = desc[ml.end():].strip()
            if not re.search(r"[A-Za-z]", desc):
                desc = pending_desc or desc
            pending_desc = None
            if not desc:
                continue
            amount = amounts[-1].value
            unit = amounts[-2].value if len(amounts) >= 2 else None
            if unit is None and qty:
                unit = round(amount / qty, 2) if qty else None
            if qty is None and unit is not None and unit:
                q = amount / unit
                qty = round(q) if abs(q - round(q)) < 0.01 else None
            items.append(LineItem(description=desc, quantity=qty if qty is not None else 1.0,
                                  unit_price=unit if unit is not None else amount, amount=amount, line=i))
        return items
