"""Business-rule validation and confidence scoring of an extraction."""

from __future__ import annotations

from datetime import date, timedelta

from docuscan.extraction.parsing import iban_is_valid
from docuscan.schemas import FieldValue, Issue, LineItem

REQUIRED = {
    "invoice": ["vendor_name", "document_number", "issue_date", "total"],
    "receipt": ["vendor_name", "issue_date", "total"],
    "purchase_order": ["document_number", "issue_date", "total"],
    "credit_note": ["document_number", "issue_date", "total"],
    "bank_statement": ["closing_balance"],
    "other": [],
}
KEY_FIELDS = {
    "invoice": ["vendor_name", "document_number", "issue_date", "due_date", "total", "subtotal", "tax"],
    "receipt": ["vendor_name", "issue_date", "total", "tax"],
    "purchase_order": ["document_number", "issue_date", "total"],
    "credit_note": ["document_number", "issue_date", "total"],
    "bank_statement": ["opening_balance", "closing_balance", "period_start", "period_end"],
    "other": [],
}
TOL = 0.02
REVIEW_THRESHOLD = 0.6


def _v(fields: dict[str, FieldValue], name: str):
    fv = fields.get(name)
    return fv.value if fv is not None else None


def validate(doc_type: str, fields: dict[str, FieldValue], items: list[LineItem], today: date | None = None) -> list[Issue]:
    today = today or date.today()
    issues: list[Issue] = []

    for name in REQUIRED.get(doc_type, []):
        if name not in fields:
            issues.append(Issue(code="missing_field", severity="warning", field=name, message=f"Could not find {name.replace('_', ' ')}."))

    total, sub, tax = _v(fields, "total"), _v(fields, "subtotal"), _v(fields, "tax")
    derived_sub = fields.get("subtotal") is not None and fields["subtotal"].method == "derived"
    if total is not None and sub is not None and tax is not None and not derived_sub:
        if abs(sub + tax - total) > TOL and abs(sub - total) > TOL:
            issues.append(Issue(code="totals_mismatch", severity="warning", field="total",
                                message=f"Subtotal {sub:.2f} + tax {tax:.2f} = {sub + tax:.2f}, but total is {total:.2f} "
                                        "(discount, shipping or tip may explain the difference)."))
    if total is not None and tax is not None and tax > total:
        issues.append(Issue(code="tax_exceeds_total", severity="error", field="tax", message="Tax is larger than the total."))
    base = sub if sub else (total - tax if total is not None and tax is not None else None)
    if tax is not None and base:
        rate = tax / base
        if rate > 0.3:
            issues.append(Issue(code="unusual_tax_rate", severity="warning", field="tax",
                                message=f"Effective tax rate {rate:.1%} is unusually high."))

    if items and doc_type != "bank_statement":
        item_sum = round(sum(i.amount or 0 for i in items), 2)
        ref = sub if sub is not None else total
        if ref is not None and abs(item_sum - ref) > max(TOL, 0.005 * abs(ref)):
            issues.append(Issue(code="line_items_mismatch", severity="info", field="line_items",
                                message=f"Line items add up to {item_sum:.2f}, expected {ref:.2f}."))
        for it in items:
            if it.quantity and it.unit_price and it.amount is not None and abs(it.quantity * it.unit_price - it.amount) > max(0.02, 0.01 * abs(it.amount)):
                issues.append(Issue(code="line_item_arithmetic", severity="info", field="line_items",
                                    message=f"'{it.description}': {it.quantity:g} x {it.unit_price:.2f} != {it.amount:.2f}."))

    if doc_type == "bank_statement":
        opening, closing = _v(fields, "opening_balance"), _v(fields, "closing_balance")
        if opening is not None and closing is not None and items:
            expected = round(opening + sum(i.amount or 0 for i in items), 2)
            if abs(expected - closing) > TOL:
                issues.append(Issue(code="balance_mismatch", severity="warning", field="closing_balance",
                                    message=f"Opening balance plus transactions is {expected:.2f}, closing balance is {closing:.2f}."))

    issue_d, due_d = _v(fields, "issue_date"), _v(fields, "due_date")
    try:
        di = date.fromisoformat(issue_d) if issue_d else None
        dd = date.fromisoformat(due_d) if due_d else None
    except ValueError:
        di = dd = None
    if di and di > today + timedelta(days=2):
        issues.append(Issue(code="future_date", severity="warning", field="issue_date", message=f"Issue date {di} is in the future."))
    if di and di < today - timedelta(days=365 * 10):
        issues.append(Issue(code="old_date", severity="info", field="issue_date", message=f"Issue date {di} is more than 10 years ago."))
    if di and dd and dd < di:
        issues.append(Issue(code="due_before_issue", severity="warning", field="due_date", message="Due date is before the issue date."))
    if di and dd and (dd - di).days > 180:
        issues.append(Issue(code="long_payment_term", severity="info", field="due_date",
                            message=f"Payment term of {(dd - di).days} days is unusually long."))

    iban = _v(fields, "iban")
    if iban and not iban_is_valid(iban):
        issues.append(Issue(code="invalid_iban", severity="error", field="iban", message="IBAN checksum is invalid."))
    return issues


def overall_confidence(doc_type: str, class_conf: float, fields: dict[str, FieldValue], issues: list[Issue]) -> float:
    keys = KEY_FIELDS.get(doc_type, [])
    if keys:
        scores = [fields[k].confidence if k in fields else (0.0 if k in REQUIRED.get(doc_type, []) else 0.7) for k in keys]
        field_conf = sum(scores) / len(scores)
    else:
        field_conf = 1.0
    penalty = sum({"error": 0.25, "warning": 0.1, "info": 0.02}[i.severity] for i in issues)
    return round(max(0.0, min(1.0, class_conf * 0.3 + field_conf * 0.7 - penalty)), 4)


def needs_review(confidence: float, issues: list[Issue]) -> bool:
    return confidence < REVIEW_THRESHOLD or any(i.severity == "error" for i in issues) or any(
        i.code in ("missing_field", "totals_mismatch", "anomaly", "possible_duplicate") for i in issues
    )
