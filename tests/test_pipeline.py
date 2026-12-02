import random

import pytest
from conftest import needs_ocr

from docuscan import synth

INVOICE = """Northwind Traders
12 Market Rd
London EC1A 1BB
VAT No: GB123456789

INVOICE
Invoice No: INV-2024-0042
Invoice Date: 14/03/2024
Due Date: 13/04/2024

Bill To:
Contoso Ltd

Description Qty Unit Price Amount
Consulting services 10 120.00 1,200.00
Travel expenses 1 85.50 85.50

Subtotal 1,285.50
VAT 20% 257.10
Total Due £1,542.60

IBAN: GB82 WEST 1234 5698 7654 32
Payment terms: Net 30
"""


def test_scan_text_invoice(scanner):
    r = scanner.scan_text(INVOICE)
    assert r.doc_type == "invoice"
    v = {k: f.value for k, f in r.fields.items()}
    assert v["total"] == 1542.60 and v["subtotal"] == 1285.50 and v["tax"] == 257.10
    assert v["issue_date"] == "2024-03-14" and v["due_date"] == "2024-04-13"
    assert v["document_number"] == "INV-2024-0042"
    assert v["vendor_name"] == "Northwind Traders"
    assert v["customer_name"] == "Contoso Ltd"
    assert v["iban"] == "GB82WEST12345698765432"
    assert v["vendor_tax_id"] == "GB123456789"
    assert v["tax_rate"] == 20.0
    assert v["currency"] == "GBP"
    assert v["payment_terms"] == "Net 30"
    assert [(i.description, i.quantity, i.amount) for i in r.line_items] == [
        ("Consulting services", 10, 1200.0), ("Travel expenses", 1, 85.5)]
    assert not r.needs_review and r.confidence > 0.7
    assert r.flat()["total"] == 1542.60


def test_validation_flags_inconsistent_totals(scanner):
    r = scanner.scan_text(INVOICE.replace("Total Due £1,542.60", "Total Due £1,642.60"))
    assert any(i.code in ("totals_mismatch", "anomaly") for i in r.issues) or r.value("total") != 1642.60


def test_bank_statement(scanner):
    d = synth.generate("bank_statement", seed=5)
    r = scanner.scan_text(d.text)
    assert r.doc_type == "bank_statement"
    assert r.value("closing_balance") == d.truth["closing_balance"]
    assert r.value("opening_balance") == d.truth["opening_balance"]
    assert r.line_items and not any(i.code == "balance_mismatch" for i in r.issues)


def test_text_accuracy_on_heldout(scanner):
    from docuscan.evaluation import evaluate

    rep = evaluate(scanner, n=60, mode="text", seed=99)
    assert rep.type_accuracy > 0.95
    acc = rep.field_accuracy()
    assert acc["total"] > 0.95 and acc["issue_date"] > 0.9


def test_unsupported_file(scanner):
    from docuscan.ingest import UnsupportedDocument

    with pytest.raises(UnsupportedDocument):
        scanner.scan_bytes(b"\x00\x01\x02\x03" * 100, filename="x.bin")


@needs_ocr
def test_scan_rendered_invoice_image(scanner):
    d = synth.generate("invoice", seed=21)
    r = scanner.scan_image(synth.render(d))
    assert r.doc_type == "invoice"
    assert r.value("total") == d.truth["total"]
    assert r.source == "image" and r.quality


@needs_ocr
def test_scan_photographed_receipt(scanner):
    rng = random.Random(4)
    d = synth.generate("receipt", seed=8)
    photo = synth.photograph(synth.render(d), rng, angle=5)
    r = scanner.scan_image(photo)
    assert r.doc_type == "receipt"
    assert r.value("total") == d.truth["total"]
    q = r.quality[0]
    assert q.perspective_corrected


@needs_ocr
def test_scan_pdf(scanner, tmp_path):
    d = synth.generate("invoice", seed=33)
    pdf = tmp_path / "inv.pdf"
    synth.render(d).convert("RGB").save(pdf, resolution=150)
    r = scanner.scan_path(pdf)
    assert r.source == "pdf_scan" and r.value("total") == d.truth["total"]
