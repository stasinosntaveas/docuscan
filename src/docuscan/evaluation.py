"""Accuracy evaluation on held-out synthetic documents (text, rendered scans or simulated phone photos)."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from docuscan import synth
from docuscan.pipeline import DocuScanner

EVAL_FIELDS = ["total", "subtotal", "tax", "issue_date", "due_date", "document_number", "vendor_name",
               "customer_name", "iban", "vendor_tax_id", "opening_balance", "closing_balance"]


def _match(name: str, got, want) -> bool:
    if got is None:
        return False
    if isinstance(want, float):
        try:
            return abs(float(got) - want) < 0.011
        except (TypeError, ValueError):
            return False
    g, w = str(got).strip().lower(), str(want).strip().lower()
    if name in ("vendor_name", "customer_name"):
        return g == w or (len(w) > 4 and (w in g or g in w))
    return g == w


@dataclass
class EvalReport:
    mode: str
    n: int = 0
    type_correct: int = 0
    field_hits: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    field_total: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    confusion: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))
    failures: list[dict] = field(default_factory=list)

    @property
    def type_accuracy(self) -> float:
        return self.type_correct / self.n if self.n else 0.0

    def field_accuracy(self) -> dict[str, float]:
        return {k: self.field_hits[k] / v for k, v in sorted(self.field_total.items()) if v}

    def as_dict(self) -> dict:
        return {"mode": self.mode, "documents": self.n, "doc_type_accuracy": round(self.type_accuracy, 4),
                "field_accuracy": {k: round(v, 4) for k, v in self.field_accuracy().items()},
                "confusion": {k: dict(v) for k, v in self.confusion.items()}}


def evaluate(scanner: DocuScanner, n: int = 50, mode: str = "text", seed: int = 12345) -> EvalReport:
    """``mode``: 'text' (perfect text), 'image' (clean render + OCR) or 'photo' (photo simulation + CV + OCR)."""
    rng = random.Random(seed)
    report = EvalReport(mode)
    for i in range(n):
        doc = synth.generate(rng=rng)
        if mode == "text":
            res = scanner.scan_text(doc.text)
        else:
            img = synth.render(doc)
            if mode == "photo":
                img = synth.photograph(img, rng)
            res = scanner.scan_image(img, filename=f"eval-{i}.png")
        report.n += 1
        report.confusion[doc.doc_type][res.doc_type] += 1
        if res.doc_type == doc.doc_type:
            report.type_correct += 1
        for name in EVAL_FIELDS:
            if name not in doc.truth:
                continue
            report.field_total[name] += 1
            got = res.value(name)
            if _match(name, got, doc.truth[name]):
                report.field_hits[name] += 1
            elif len(report.failures) < 200:
                report.failures.append({"doc": i, "type": doc.doc_type, "field": name, "want": doc.truth[name], "got": got})
    return report
