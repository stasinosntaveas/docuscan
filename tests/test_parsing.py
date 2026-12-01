from datetime import date

import pytest

from docuscan.extraction.parsing import (
    detect_currency,
    find_amounts,
    find_dates,
    find_iban,
    fix_ocr_line,
    iban_is_valid,
    infer_date_order,
    parse_number,
    resolve_date_order,
)


@pytest.mark.parametrize("raw,value", [
    ("1,234.56", 1234.56), ("1.234,56", 1234.56), ("1'234.50", 1234.5), ("12,50", 12.5), ("1234", 1234.0),
    ("1,234", 1234.0), ("-5.00", -5.0), ("0.99", 0.99), ("12.345.678,90", 12345678.9),
])
def test_parse_number(raw, value):
    assert parse_number(raw) == pytest.approx(value)


def test_find_amounts_ignores_non_money():
    assert [a.value for a in find_amounts("Total $1,234.56")] == [1234.56]
    assert find_amounts("Invoice INV-2024-0012 dated 12/03/2024") == []
    assert find_amounts("Call +1 555 123 4567") == []
    assert [a.value for a in find_amounts("VAT 20% 15.00")] == [15.0]
    assert [a.value for a in find_amounts("Qty 2 199.00")] == [199.0]


def test_find_amounts_currency_and_negative():
    a = find_amounts("TOTAL 12,50 EUR")[0]
    assert (a.value, a.currency) == (12.5, "EUR")
    assert find_amounts("Total: USD 300")[0].value == 300.0
    assert find_amounts("Refund (45.00)")[0].value == -45.0


@pytest.mark.parametrize("text,expected", [
    ("Date: 15/03/2024", date(2024, 3, 15)),
    ("March 5, 2024", date(2024, 3, 5)),
    ("5 Sept 2024", date(2024, 9, 5)),
    ("2024-03-05", date(2024, 3, 5)),
    ("05.03.2024", date(2024, 3, 5)),
    ("Due 7th Jan 2025", date(2025, 1, 7)),
])
def test_find_dates(text, expected):
    assert find_dates(text)[0].value == expected


def test_ambiguous_dates_follow_document_order():
    text = "Invoice date 03/04/2024\nDue 25/04/2024"
    assert infer_date_order(text) == "dmy"
    assert find_dates("03/04/2024", "dmy")[0].value == date(2024, 4, 3)
    assert find_dates("03/04/2024", "mdy")[0].value == date(2024, 3, 4)
    assert resolve_date_order("Total £5.00 on 03/04/2024") == "dmy"
    assert resolve_date_order("Total $5.00 on 03/04/2024") == "mdy"


def test_iban_checksum_and_ocr_repair():
    assert iban_is_valid("GB82 WEST 1234 5698 7654 32")
    assert not iban_is_valid("GB82 WEST 1234 5698 7654 33")
    assert find_iban("IBAN: DE89 3704 0044 0532 0130 00 BIC: X") == "DE89370400440532013000"
    # OCR read the 'I' of IE as '1': the checksum lets us repair it.
    assert find_iban("IBAN: 1E95364741055873435685") == "IE95364741055873435685"


def test_detect_currency():
    assert detect_currency("Total €12.00\nVAT €2.00") == "EUR"
    assert detect_currency("Amount CHF 1'200.00") == "CHF"
    assert detect_currency("nothing here") is None


def test_fix_ocr_line():
    assert fix_ocr_line("Total $69 .83") == "Total $69.83"
    assert fix_ocr_line("1O0.00") == "100.00"
