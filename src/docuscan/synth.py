"""Synthetic business-document generator.

Produces realistic invoices, receipts, purchase orders, credit notes, bank statements and
"other" documents together with their ground truth. It is used to:

* train the ML models (document classifier, field rankers, anomaly detector) without
  shipping any customer data,
* render test images for the computer-vision / OCR pipeline,
* evaluate end-to-end accuracy (``docuscan eval``).

Lines are plain strings; a tab (``\\t``) separates visual columns, which the renderer lays
out left/right aligned and which collapse to single spaces in the text representation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

VENDORS = [
    "Acme Office Supplies", "Northwind Traders", "Blue Harbor Consulting", "Greenleaf Catering Ltd",
    "Pixel Forge Studio", "Summit Logistics GmbH", "Brightline Electric", "Oakridge Hardware",
    "Nordic Cloud AB", "Helios Solar Systems", "Cedar & Pine Legal LLP", "Atlas Freight Co",
    "Lumen Print House", "Riverbend Plumbing", "Quantum Data Labs", "Maple Street Bakery",
    "Vertex Marketing Group", "Ironclad Security Inc", "Silverline Software Ltd", "Bluebird Cleaning Services",
    "Harbor View Hotel", "Copperleaf Interiors", "Evergreen Landscaping", "Polaris Engineering SA",
    "Redwood Medical Supply", "Starlight Events", "Kite & Kettle Cafe", "Granite Peak Outfitters",
]
STORES = [
    "FRESHMART", "CITY GROCER", "QUICKSTOP 24", "THE CORNER CAFE", "MEGA HARDWARE", "GREEN BASKET",
    "SUNRISE PHARMACY", "PETRO FUEL #221", "BOOK NOOK", "TECH DEPOT", "URBAN BURGER", "DAILY BREW COFFEE",
    "OFFICE WORLD", "HOME & GARDEN", "BELLA PIZZERIA", "SPEEDY MART",
]
BANKS = ["First National Bank", "Union Savings Bank", "Metro Credit Union", "Alpine Bank AG", "Crown Bank plc"]
CUSTOMERS = [
    "Jordan Ellis", "Contoso Ltd", "Fabrikam Inc", "Globex Corporation", "Initech LLC", "Umbrella Health",
    "Wayne Enterprises", "Stark Industries", "Hooli Europe BV", "Sam Rivera", "Alex Morgan", "Pied Piper Inc",
    "Soylent Foods", "Tyrell Robotics", "Wonka Confectionery", "Cyberdyne Systems",
]
STREETS = ["Main St", "High Street", "Market Rd", "Oak Avenue", "Station Rd", "King St", "Harbour Way", "Elm Drive",
           "Bahnhofstrasse", "Rue de la Paix", "Church Lane", "Park Road"]
CITIES = ["Springfield, IL 62701", "London EC1A 1BB", "Berlin 10115", "Austin, TX 78701", "Dublin D02 X285",
          "Paris 75002", "Manchester M1 1AE", "Seattle, WA 98101", "Amsterdam 1012 AB", "Zurich 8001",
          "Denver, CO 80202", "Munich 80331"]
SERVICES = [
    "Consulting services", "Website maintenance", "Cloud hosting (monthly)", "Logo design", "Software license",
    "Annual support plan", "Office chairs", "Printer toner cartridge", "Catering for event", "Network setup",
    "Legal advisory hours", "Freight charges", "Solar panel installation", "Copy paper A4 (box)", "Plumbing repair",
    "Data migration", "SEO audit", "Security assessment", "Training workshop", "Desk lamp", "USB-C docking station",
    "Monitor 27 inch", "Cleaning service", "Delivery fee", "Project management", "Translation services",
]
GROCERIES = [
    "MILK 2L", "BREAD WHOLEGRAIN", "EGGS 12PK", "BANANAS", "COFFEE BEANS", "CHEDDAR CHEESE", "APPLES GALA",
    "PASTA 500G", "TOMATO SAUCE", "OLIVE OIL", "CHICKEN BREAST", "RICE 1KG", "YOGURT", "ORANGE JUICE",
    "CAPPUCCINO", "LATTE LARGE", "CROISSANT", "BAGEL", "SANDWICH", "SPARKLING WATER", "BATTERIES AA",
    "SCREWS 50PK", "PAINT BRUSH", "NOTEBOOK", "PEN SET", "SHAMPOO", "TOOTHPASTE", "UNLEADED FUEL",
    "CHEESEBURGER", "FRIES", "COLA", "SALAD", "MARGHERITA PIZZA", "PAPERBACK NOVEL", "HDMI CABLE",
]
OTHER_TEXTS = [
    ["MEETING NOTES", "Project kickoff - {d}", "Attendees: {c}, {c2}", "Agenda:", "1. Scope and timeline",
     "2. Budget review - approx {a} discussed", "3. Next steps", "Action items: send proposal by {d2}"],
    ["Dear {c},", "Thank you for your letter dated {d}.", "We are pleased to confirm your appointment.",
     "Please arrive 15 minutes early and bring a photo ID.", "Kind regards,", "{v}"],
    ["EMPLOYMENT AGREEMENT", "This agreement is made on {d} between {v} and {c}.",
     "1. Position: Senior Analyst", "2. Start date: {d2}", "3. Annual salary: {a}", "4. Probation period: 3 months",
     "Signed: ____________"],
    ["SHIPPING LABEL", "FROM: {v}", "{street}", "{city}", "TO: {c}", "{street2}", "{city2}",
     "Tracking: 1Z{track}", "Weight: 2.4 kg", "Ship date: {d}"],
    ["NEWSLETTER - {month} EDITION", "Welcome to our monthly update!", "Our team grew by 4 people this month.",
     "Upcoming events on {d2}", "Read more on our website.", "Unsubscribe at any time."],
    ["CERTIFICATE OF COMPLETION", "This certifies that", "{c}", "has successfully completed the course",
     "Advanced Data Analysis", "on {d}", "{v}"],
    ["PACKING SLIP", "Order #{num}", "Ship to: {c}", "Items:", "1 x Desk lamp", "2 x Notebook",
     "Packed by: warehouse team", "Date: {d}"],
    ["QUOTATION REQUEST", "To: {v}", "From: {c}", "Date: {d}", "We would like a quote for the following:",
     "- 20 office chairs", "- 5 standing desks", "Please reply by {d2}."],
]

DATE_FORMATS = {
    "iso": lambda d: d.strftime("%Y-%m-%d"),
    "dmy_slash": lambda d: d.strftime("%d/%m/%Y"),
    "mdy_slash": lambda d: d.strftime("%m/%d/%Y"),
    "dmy_dot": lambda d: d.strftime("%d.%m.%Y"),
    "long": lambda d: d.strftime("%B %d, %Y").replace(" 0", " "),
    "short": lambda d: d.strftime("%d %b %Y"),
}
CURRENCIES = [
    # code, symbol, style ("pre" symbol, "post" code), decimal sep, thousands sep, date format family
    ("USD", "$", "pre", ".", ",", ["mdy_slash", "long", "iso"]),
    ("EUR", "€", "post", ",", ".", ["dmy_dot", "dmy_slash", "iso", "short"]),
    ("EUR", "€", "pre", ".", ",", ["dmy_slash", "iso", "short"]),
    ("GBP", "£", "pre", ".", ",", ["dmy_slash", "short", "long"]),
    ("CHF", "CHF", "code", ".", "'", ["dmy_dot", "iso"]),
    ("CAD", "$", "pre", ".", ",", ["iso", "long", "mdy_slash"]),
]
TAX_RATES = {"USD": [0.0, 0.0625, 0.0725, 0.0825, 0.08875], "EUR": [0.19, 0.20, 0.21, 0.07, 0.10],
             "GBP": [0.20, 0.05], "CHF": [0.081, 0.026], "CAD": [0.05, 0.13, 0.15]}


@dataclass
class SynthDoc:
    doc_type: str
    lines: list[str]
    truth: dict[str, Any] = field(default_factory=dict)
    # field name -> index of the line holding the value (for ranker training)
    truth_lines: dict[str, int] = field(default_factory=dict)
    line_items: list[dict[str, Any]] = field(default_factory=list)
    style: str = "a4"  # "a4" or "receipt"

    @property
    def text(self) -> str:
        return "\n".join(" ".join(line.replace("\t", " ").split()) for line in self.lines)

    @property
    def text_lines(self) -> list[str]:
        return [" ".join(line.replace("\t", " ").split()) for line in self.lines]


class _Fmt:
    def __init__(self, rng: random.Random, cur: tuple):
        self.rng = rng
        self.code, self.symbol, self.style, self.dec, self.thou, date_formats = cur
        self.date_fmt = rng.choice(date_formats)
        self.show_symbol_everywhere = rng.random() < 0.35

    def num(self, v: float) -> str:
        s = f"{abs(v):,.2f}"
        s = s.replace(",", "\x00").replace(".", self.dec).replace("\x00", self.thou)
        return ("-" if v < 0 else "") + s

    def money(self, v: float, force_symbol: bool = False) -> str:
        n = self.num(v)
        if not (force_symbol or self.show_symbol_everywhere):
            return n
        if self.style == "pre":
            return f"{self.symbol}{n}"
        if self.style == "post":
            return f"{n} {self.symbol}"
        return f"{self.code} {n}"

    def date(self, d: date) -> str:
        return DATE_FORMATS[self.date_fmt](d)


def _r2(v: float) -> float:
    return round(v + 1e-9, 2)


def _rand_date(rng: random.Random) -> date:
    return date(2022, 1, 1) + timedelta(days=rng.randint(0, 365 * 4))


def _address(rng: random.Random) -> tuple[str, str]:
    return f"{rng.randint(1, 980)} {rng.choice(STREETS)}", rng.choice(CITIES)


def _vat_id(rng: random.Random, code: str) -> str:
    if code == "GBP":
        return "GB" + "".join(rng.choice("0123456789") for _ in range(9))
    if code == "EUR":
        cc = rng.choice(["DE", "FR", "NL", "IE", "IT"])
        if cc == "DE":
            return "DE" + "".join(rng.choice("0123456789") for _ in range(9))
        if cc == "FR":
            return "FR" + "".join(rng.choice("0123456789") for _ in range(11))
        if cc == "NL":
            return "NL" + "".join(rng.choice("0123456789") for _ in range(9)) + "B01"
        if cc == "IE":
            return "IE" + "".join(rng.choice("0123456789") for _ in range(7)) + "A"
        return "IT" + "".join(rng.choice("0123456789") for _ in range(11))
    if code == "CHF":
        return f"CHE-{rng.randint(100, 999)}.{rng.randint(100, 999)}.{rng.randint(100, 999)}"
    return f"{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}"


def make_iban(rng: random.Random, country: str = "DE") -> str:
    bban = "".join(rng.choice("0123456789") for _ in range(18))
    rearranged = bban + country + "00"
    digits = "".join(str(int(c, 36)) for c in rearranged)
    check = 98 - int(digits) % 97
    return f"{country}{check:02d}{bban}"


def _group4(s: str) -> str:
    return " ".join(s[i : i + 4] for i in range(0, len(s), 4))


def _items(rng: random.Random, pool: list[str], n: int, lo: float, hi: float) -> list[dict[str, Any]]:
    items = []
    for name in rng.sample(pool, n):
        qty = rng.choice([1, 1, 1, 2, 3, 4, 5, 10]) if rng.random() < 0.8 else rng.randint(1, 40)
        unit = _r2(rng.uniform(lo, hi))
        if rng.random() < 0.3:
            unit = float(round(unit))
        items.append({"description": name, "quantity": qty, "unit_price": unit, "amount": _r2(qty * unit)})
    return items


# --------------------------------------------------------------------------- invoice-like documents


def _invoice_like(rng: random.Random, kind: str) -> SynthDoc:
    cur = rng.choice(CURRENCIES)
    f = _Fmt(rng, cur)
    vendor = rng.choice(VENDORS)
    customer = rng.choice([c for c in CUSTOMERS if c != vendor])
    street, city = _address(rng)
    cstreet, ccity = _address(rng)
    issue = _rand_date(rng)
    due = issue + timedelta(days=rng.choice([7, 14, 15, 30, 30, 30, 45, 60]))
    lines: list[str] = []
    tl: dict[str, int] = {}
    truth: dict[str, Any] = {"currency": f.code}

    def add(line: str, key: str | None = None) -> None:
        if key:
            tl[key] = len(lines)
        lines.append(line)

    titles = {
        "invoice": ["INVOICE", "Invoice", "TAX INVOICE", "Commercial Invoice", "INVOICE"],
        "purchase_order": ["PURCHASE ORDER", "Purchase Order", "PO"],
        "credit_note": ["CREDIT NOTE", "Credit Note", "CREDIT MEMO", "Credit Memo"],
    }[kind]
    title = rng.choice(titles)
    title_first = rng.random() < 0.3
    if title_first:
        add(title)
    add(vendor, "vendor_name")
    add(street)
    add(city)
    if rng.random() < 0.7:
        add(f"Tel: +{rng.randint(1, 49)} {rng.randint(100, 999)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}")
    if rng.random() < 0.6:
        add(f"{vendor.split()[0].lower()}@{vendor.split()[0].lower()}.com")
    if rng.random() < 0.6:
        vat = _vat_id(rng, f.code)
        add(f"{rng.choice(['VAT No:', 'VAT Reg No.', 'Tax ID:', 'VAT ID:', 'EIN:' if f.code == 'USD' else 'VAT:'])} {vat}")
        truth["vendor_tax_id"] = vat
    add("")
    if not title_first:
        add(title)

    prefix = {"invoice": ["INV-", "INV", "", "F", "A-"], "purchase_order": ["PO-", "PO", "P"],
              "credit_note": ["CN-", "CR-", "CN"]}[kind]
    number = f"{rng.choice(prefix)}{rng.choice(['', str(issue.year) + '-'])}{rng.randint(10, 99999):0{rng.choice([4, 5, 6])}d}"
    truth["document_number"] = number
    num_label = {
        "invoice": ["Invoice No:", "Invoice #", "Invoice Number:", "Inv. No.", "Invoice no.", "Number:"],
        "purchase_order": ["PO Number:", "PO #", "Order No:", "P.O. No.:"],
        "credit_note": ["Credit Note No:", "Credit Memo #", "Document No:"],
    }[kind]
    date_label = {
        "invoice": ["Invoice Date:", "Date:", "Issue Date:", "Date of issue:", "Dated:"],
        "purchase_order": ["Order Date:", "Date:", "PO Date:"],
        "credit_note": ["Date:", "Credit Date:", "Issue Date:"],
    }[kind]
    due_label = {
        "invoice": ["Due Date:", "Payment Due:", "Due:", "Pay by:"],
        "purchase_order": ["Delivery Date:", "Required by:", "Deliver by:"],
        "credit_note": [],
    }[kind]
    sep = "\t" if rng.random() < 0.5 else " "
    add(f"{rng.choice(num_label)}{sep}{number}", "document_number")
    add(f"{rng.choice(date_label)}{sep}{f.date(issue)}", "issue_date")
    truth["issue_date"] = issue.isoformat()
    if due_label and rng.random() < 0.85:
        add(f"{rng.choice(due_label)}{sep}{f.date(due)}", "due_date")
        truth["due_date"] = due.isoformat()
    if kind == "credit_note":
        add(f"Original invoice: INV-{rng.randint(1000, 99999)}")
    if kind == "invoice" and rng.random() < 0.4:
        add(f"PO Reference: PO-{rng.randint(1000, 99999)}")
    add("")
    add(rng.choice(["Bill To:", "BILL TO", "Customer:", "Invoice to:", "Sold To:"]) if kind != "purchase_order"
        else rng.choice(["Vendor:", "Supplier:", "Ship To:"]))
    add(customer, "customer_name")
    truth["customer_name"] = customer
    add(cstreet)
    add(ccity)
    add("")

    n = rng.randint(1, 7)
    items = _items(rng, SERVICES, n, 5, 1800 if rng.random() < 0.5 else 300)
    header = rng.choice([
        "Description\tQty\tUnit Price\tAmount", "Item\tQty\tPrice\tTotal", "DESCRIPTION\tQTY\tRATE\tAMOUNT",
        "Description\tQuantity\tUnit cost\tLine total",
    ])
    add(header)
    for it in items:
        it["line"] = len(lines)
        add(f"{it['description']}\t{it['quantity']:g}\t{f.money(it['unit_price'])}\t{f.money(it['amount'])}")
    add("")
    subtotal = _r2(sum(i["amount"] for i in items))
    discount = 0.0
    if rng.random() < 0.15:
        discount = _r2(subtotal * rng.choice([0.05, 0.1]))
    shipping = _r2(rng.uniform(5, 60)) if rng.random() < 0.15 else 0.0
    rate = rng.choice(TAX_RATES[f.code])
    taxable = subtotal - discount + shipping
    tax = _r2(taxable * rate)
    total = _r2(taxable + tax)
    tax_label = rng.choice({
        "USD": ["Sales Tax", "Tax", "Sales tax ({r})", "Tax ({r})"],
        "CAD": ["GST ({r})", "HST", "Tax", "GST/HST"],
    }.get(f.code, ["VAT {r}", "VAT ({r})", "Tax", "VAT", "MwSt. {r}" if f.code == "EUR" else "VAT"]))
    tax_label = tax_label.replace("{r}", f"{rate * 100:g}%")
    show_sub = rng.random() < 0.92 or discount or shipping
    if show_sub:
        add(f"{rng.choice(['Subtotal', 'Sub-total', 'SUBTOTAL', 'Net amount', 'Total excl. VAT' if f.code != 'USD' else 'Subtotal'])}\t{f.money(subtotal)}", "subtotal")
        truth["subtotal"] = subtotal
    if discount:
        add(f"Discount\t-{f.money(discount)}")
    if shipping:
        add(f"{rng.choice(['Shipping', 'Delivery', 'Freight'])}\t{f.money(shipping)}")
    if rate > 0 or rng.random() < 0.5:
        add(f"{tax_label}\t{f.money(tax)}", "tax")
        truth["tax"] = tax
    total_label = {
        "invoice": ["Total", "TOTAL", "Total Due", "Amount Due", "Grand Total", "Balance Due", "Total incl. VAT", "Invoice Total"],
        "purchase_order": ["Total", "TOTAL", "Order Total", "Grand Total"],
        "credit_note": ["Total Credit", "Total", "Credit Total", "Amount Credited"],
    }[kind]
    add(f"{rng.choice(total_label)}\t{f.money(total, force_symbol=rng.random() < 0.6)}", "total")
    truth["total"] = total
    if kind == "invoice" and rng.random() < 0.25:
        paid = _r2(total * rng.choice([0.0, 0.5]))
        if paid:
            add(f"Amount Paid\t{f.money(paid)}")
            add(f"Balance Remaining\t{f.money(total - paid)}")
    add("")
    if kind == "invoice":
        if rng.random() < 0.6:
            terms = rng.choice(["Net 30", "Net 15", "Due on receipt", "Net 60", "14 days"])
            add(f"Payment terms: {terms}")
            truth["payment_terms"] = terms
        if f.code in ("EUR", "GBP", "CHF") and rng.random() < 0.7:
            iban = make_iban(rng, rng.choice(["DE", "FR", "NL", "GB", "CH", "IE"]))
            add(f"IBAN: {_group4(iban) if rng.random() < 0.6 else iban}")
            truth["iban"] = iban
            add(f"BIC: {rng.choice(['DEUTDEFF', 'BNPAFRPP', 'INGBNL2A', 'NWBKGB2L', 'UBSWCHZH'])}")
        elif rng.random() < 0.5:
            add(f"Bank: {rng.choice(BANKS)}  Account: {rng.randint(10000000, 99999999)}")
        add(rng.choice(["Thank you for your business!", "Please include the invoice number with your payment.",
                        "Questions? Contact billing.", ""]))
    elif kind == "purchase_order":
        add(f"Authorized by: {rng.choice(CUSTOMERS)}")
        add("Please confirm receipt of this order.")
    else:
        add("This credit will be applied to your account.")

    if kind == "credit_note":
        truth["total"] = total  # credit amounts are reported as positive values
    truth["vendor_name"] = vendor
    for k in ("subtotal", "tax", "total"):
        if k in truth:
            truth[k] = _r2(truth[k])
    return SynthDoc(kind, lines, truth, tl, items)


def _receipt(rng: random.Random) -> SynthDoc:
    cur = rng.choice(CURRENCIES[:4] + [CURRENCIES[5]])
    f = _Fmt(rng, cur)
    f.show_symbol_everywhere = rng.random() < 0.25
    store = rng.choice(STORES)
    street, city = _address(rng)
    dt = _rand_date(rng)
    lines: list[str] = []
    tl: dict[str, int] = {}

    def add(line: str, key: str | None = None) -> None:
        if key:
            tl[key] = len(lines)
        lines.append(line)

    add(store, "vendor_name")
    add(street)
    add(city)
    if rng.random() < 0.7:
        add(f"TEL {rng.randint(100, 999)}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}")
    vat = None
    if f.code != "USD" and rng.random() < 0.4:
        vat = _vat_id(rng, f.code)
        add(f"VAT {vat}")
    add("")
    time = f"{rng.randint(6, 22):02d}:{rng.randint(0, 59):02d}"
    add(rng.choice([f"{f.date(dt)} {time}", f"Date: {f.date(dt)}\tTime: {time}", f"{f.date(dt)}\t{time}"]), "issue_date")
    number = f"{rng.randint(1, 9999):04d}"
    add(rng.choice([f"Receipt #{number}", f"Trans: {number}", f"Order #{number}", f"Check #{number}"]), "document_number")
    if rng.random() < 0.5:
        add(f"Cashier: {rng.choice(['Anna', 'Ben', 'Carla', 'Dev', 'Eli', 'Fay'])}")
    add("")
    items = _items(rng, GROCERIES, rng.randint(1, 9), 0.5, 25)
    for it in items:  # shoppers rarely buy 30 of anything
        it["quantity"] = min(it["quantity"], rng.randint(1, 6))
        it["amount"] = _r2(it["quantity"] * it["unit_price"])
    for it in items:
        it["line"] = len(lines)
        if it["quantity"] > 1 and rng.random() < 0.6:
            add(f"{it['description']}")
            add(f"  {it['quantity']:g} x {f.num(it['unit_price'])}\t{f.money(it['amount'])}")
            it["line"] = len(lines) - 1
        else:
            if it["quantity"] > 1:
                add(f"{it['quantity']:g} {it['description']}\t{f.money(it['amount'])}")
            else:
                it["unit_price"] = it["amount"]
                add(f"{it['description']}\t{f.money(it['amount'])}")
    add(rng.choice(["-" * 24, "", "=" * 24]))
    subtotal = _r2(sum(i["amount"] for i in items))
    rate = rng.choice(TAX_RATES[f.code])
    inclusive = f.code in ("EUR", "GBP", "CHF") and rng.random() < 0.5
    truth: dict[str, Any] = {"currency": f.code, "vendor_name": store, "issue_date": dt.isoformat(),
                             "document_number": number}
    if vat:
        truth["vendor_tax_id"] = vat
    if inclusive:
        total = subtotal
        tax = _r2(total - total / (1 + rate))
        add(f"{rng.choice(['TOTAL', 'Total', 'AMOUNT', 'TOTAL DUE'])}\t{f.money(total, force_symbol=rng.random() < 0.5)}", "total")
        truth["total"] = total
        add(f"{rng.choice(['incl. VAT', 'VAT included', 'Incl. tax'])} {rate * 100:g}%\t{f.money(tax)}", "tax")
        truth["tax"] = tax
    else:
        add(f"{rng.choice(['SUBTOTAL', 'Subtotal', 'SUB TOTAL'])}\t{f.money(subtotal)}", "subtotal")
        truth["subtotal"] = subtotal
        tax = _r2(subtotal * rate)
        add(f"{rng.choice(['TAX', 'Tax', 'SALES TAX', 'VAT'])}\t{f.money(tax)}", "tax")
        truth["tax"] = tax
        total = _r2(subtotal + tax)
        if rng.random() < 0.2:
            tip = _r2(total * rng.choice([0.1, 0.15, 0.2]))
            add(f"TIP\t{f.money(tip)}")
            total = _r2(total + tip)
        add(f"{rng.choice(['TOTAL', 'Total', 'BALANCE DUE', 'AMOUNT DUE', 'TOTAL DUE'])}\t{f.money(total, force_symbol=rng.random() < 0.5)}", "total")
        truth["total"] = total
    if rng.random() < 0.45:
        tendered = _r2(max(total, rng.choice([5, 10, 20, 50, 100, 200]) * (1 + int(total // 100))))
        if tendered < total:
            tendered = _r2(total + rng.choice([0.0, 5.0, 10.0]))
        add(f"CASH\t{f.money(tendered)}")
        add(f"CHANGE\t{f.money(tendered - total)}")
    else:
        card = rng.choice(["VISA", "MASTERCARD", "AMEX", "DEBIT"])
        add(f"{card} ****{rng.randint(1000, 9999)}\t{f.money(total)}")
        if rng.random() < 0.5:
            add(f"AUTH CODE: {rng.randint(100000, 999999)}")
    add("")
    add(rng.choice(["THANK YOU FOR SHOPPING!", "Thank you, come again", "Please keep your receipt",
                    "Returns within 30 days with receipt", "Have a nice day!"]))
    return SynthDoc("receipt", lines, truth, tl, items, style="receipt")


def _bank_statement(rng: random.Random) -> SynthDoc:
    cur = rng.choice(CURRENCIES)
    f = _Fmt(rng, cur)
    bank = rng.choice(BANKS)
    holder = rng.choice(CUSTOMERS)
    start = _rand_date(rng).replace(day=1)
    end = (start + timedelta(days=32)).replace(day=1) - timedelta(days=1)
    lines = [bank, rng.choice(["Account Statement", "STATEMENT OF ACCOUNT", "Monthly Statement", "Bank Statement"]),
             f"Account holder: {holder}"]
    truth: dict[str, Any] = {"currency": f.code, "vendor_name": bank, "customer_name": holder}
    if f.code in ("EUR", "GBP", "CHF"):
        iban = make_iban(rng, rng.choice(["DE", "GB", "CH", "FR"]))
        lines.append(f"IBAN: {_group4(iban)}")
        truth["iban"] = iban
    else:
        acct = str(rng.randint(10**9, 10**10 - 1))
        lines.append(f"Account number: {acct}")
        truth["account_number"] = acct
    lines.append(f"Statement period: {f.date(start)} - {f.date(end)}")
    truth["period_start"], truth["period_end"] = start.isoformat(), end.isoformat()
    lines.append("")
    balance = _r2(rng.uniform(200, 20000))
    lines.append(f"Opening balance\t{f.money(balance)}")
    truth["opening_balance"] = balance
    lines.append("Date\tDescription\tAmount\tBalance")
    d = start
    for _ in range(rng.randint(4, 14)):
        d = min(end, d + timedelta(days=rng.randint(0, 4)))
        if rng.random() < 0.3:
            amt = _r2(rng.uniform(100, 4000))
            desc = rng.choice(["SALARY", "TRANSFER IN", "REFUND", "DEPOSIT"])
        else:
            amt = -_r2(rng.uniform(3, 600))
            desc = rng.choice(["CARD PAYMENT " + rng.choice(STORES), "DIRECT DEBIT", "ATM WITHDRAWAL",
                               "STANDING ORDER RENT", "ONLINE PAYMENT " + rng.choice(VENDORS)])
        balance = _r2(balance + amt)
        lines.append(f"{f.date(d)}\t{desc}\t{f.money(amt)}\t{f.money(balance)}")
    lines.append(f"Closing balance\t{f.money(balance)}")
    truth["closing_balance"] = balance
    lines.append("")
    lines.append("Please check this statement and report any discrepancies within 30 days.")
    return SynthDoc("bank_statement", lines, truth, {})


def _other(rng: random.Random) -> SynthDoc:
    tpl = rng.choice(OTHER_TEXTS)
    f = _Fmt(rng, rng.choice(CURRENCIES))
    d = _rand_date(rng)
    street, city = _address(rng)
    street2, city2 = _address(rng)
    subs = {
        "d": f.date(d), "d2": f.date(d + timedelta(days=rng.randint(3, 60))),
        "c": rng.choice(CUSTOMERS), "c2": rng.choice(CUSTOMERS), "v": rng.choice(VENDORS),
        "a": f.money(_r2(rng.uniform(1000, 90000)), force_symbol=True), "street": street, "city": city,
        "street2": street2, "city2": city2, "track": str(rng.randint(10**9, 10**10)), "num": str(rng.randint(1000, 99999)),
        "month": d.strftime("%B").upper(),
    }
    lines = [line.format(**subs) for line in tpl]
    return SynthDoc("other", lines, {}, {})


GENERATORS = {
    "invoice": lambda rng: _invoice_like(rng, "invoice"),
    "receipt": _receipt,
    "purchase_order": lambda rng: _invoice_like(rng, "purchase_order"),
    "credit_note": lambda rng: _invoice_like(rng, "credit_note"),
    "bank_statement": _bank_statement,
    "other": _other,
}
DEFAULT_MIX = {"invoice": 0.3, "receipt": 0.25, "purchase_order": 0.12, "credit_note": 0.1,
               "bank_statement": 0.1, "other": 0.13}

_OCR_CONFUSIONS = {"O": "0", "0": "O", "l": "1", "1": "l", "S": "5", "I": "l", "B": "8", "e": "c", "m": "rn"}


def ocr_noise(line: str, rng: random.Random, p: float = 0.02) -> str:
    """Simulate OCR mistakes on letters (amounts are kept intact so labels stay valid)."""
    out = []
    for ch in line:
        if ch.isalpha() and rng.random() < p:
            out.append(_OCR_CONFUSIONS.get(ch, ch.swapcase()))
        else:
            out.append(ch)
    return "".join(out)


def generate(doc_type: str | None = None, seed: int | None = None, rng: random.Random | None = None) -> SynthDoc:
    rng = rng or random.Random(seed)
    if doc_type is None:
        doc_type = rng.choices(list(DEFAULT_MIX), weights=list(DEFAULT_MIX.values()))[0]
    return GENERATORS[doc_type](rng)


def corpus(n: int, seed: int = 0, noise: float = 0.0, mix: dict[str, float] | None = None) -> list[SynthDoc]:
    rng = random.Random(seed)
    mix = mix or DEFAULT_MIX
    docs = []
    for _ in range(n):
        doc_type = rng.choices(list(mix), weights=list(mix.values()))[0]
        doc = GENERATORS[doc_type](rng)
        if noise:
            doc.lines = [ocr_noise(line, rng, noise) for line in doc.lines]
        docs.append(doc)
    return docs


# --------------------------------------------------------------------------- rendering


def _font(size: int, mono: bool = False, bold: bool = False):
    from PIL import ImageFont

    names = (["DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"] if mono else ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"])
    if not bold:
        names = names[::-1]
    for name in names + ["LiberationSans-Regular.ttf", "Arial.ttf"]:
        for base in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation", "/Library/Fonts", ""):
            try:
                return ImageFont.truetype(str(Path(base) / name) if base else name, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def render(doc: SynthDoc, scale: float = 1.0):
    """Render a document to a clean, upright PIL image (white paper, black text)."""
    from PIL import Image, ImageDraw

    receipt = doc.style == "receipt"
    width = int((640 if receipt else 1240) * scale)
    size = int((24 if receipt else 22) * scale)
    font = _font(size, mono=receipt)
    bold = _font(int(size * 1.15), mono=receipt, bold=True)
    line_h = int(size * 1.55)
    margin = int(50 * scale)
    height = max(int(400 * scale), margin * 2 + line_h * (len(doc.lines) + 1))
    if not receipt:
        height = max(height, int(width * 1.414))
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    y = margin
    for i, line in enumerate(doc.lines):
        cols = line.split("\t")
        f = bold if i < 1 or line.strip().upper() in {"INVOICE", "TAX INVOICE", "PURCHASE ORDER", "CREDIT NOTE"} else font
        if len(cols) == 1:
            x = (width - draw.textlength(line, font=f)) / 2 if receipt and i < 4 else margin
            draw.text((x, y), line, fill=0, font=f)
        else:
            right = width - margin
            draw.text((margin, y), cols[0], fill=0, font=f)
            if len(cols) == 2:
                draw.text((right - draw.textlength(cols[1], font=f), y), cols[1], fill=0, font=f)
            else:
                n_mid = len(cols) - 2
                for j, col in enumerate(cols[1:-1]):
                    cx = width * (0.55 + 0.25 * (j + 1) / (n_mid + 1)) if not receipt else width * 0.55
                    draw.text((cx - draw.textlength(col, font=f), y), col, fill=0, font=f)
                draw.text((right - draw.textlength(cols[-1], font=f), y), cols[-1], fill=0, font=f)
        y += line_h
    return img


def photograph(img, rng: random.Random | None = None, angle: float | None = None, perspective: bool = True,
               noise: float = 6.0, shadow: bool = True):
    """Simulate a phone photo of a printed page: rotation, perspective, background, shadow and noise."""
    import cv2
    import numpy as np

    rng = rng or random.Random(0)
    page = np.array(img.convert("L"))
    h, w = page.shape
    pad = int(max(h, w) * 0.12)
    canvas = np.full((h + 2 * pad, w + 2 * pad), rng.randint(40, 90), np.uint8)
    canvas[pad : pad + h, pad : pad + w] = page
    H, W = canvas.shape
    src = np.float32([[pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]])
    if perspective:
        j = lambda: rng.uniform(-0.05, 0.05) * w  # noqa: E731
        dst = np.float32([[pad + j(), pad + j()], [pad + w + j(), pad + j()],
                          [pad + w + j(), pad + h + j()], [pad + j(), pad + h + j()]])
        M = cv2.getPerspectiveTransform(src, dst)
        canvas = cv2.warpPerspective(canvas, M, (W, H), borderValue=int(canvas[0, 0]))
    angle = rng.uniform(-6, 6) if angle is None else angle
    if angle:
        R = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
        canvas = cv2.warpAffine(canvas, R, (W, H), borderValue=int(canvas[0, 0]))
    out = canvas.astype(np.float32)
    if shadow:
        gx = np.linspace(rng.uniform(0.75, 0.95), 1.0, W, dtype=np.float32)
        out *= gx[None, :]
    if noise:
        out += np.random.default_rng(rng.randint(0, 10**6)).normal(0, noise, out.shape).astype(np.float32)
    from PIL import Image

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
