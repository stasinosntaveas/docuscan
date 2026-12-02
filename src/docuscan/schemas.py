"""Pydantic data models shared by the pipeline, the API and the CLI."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DOC_TYPES = ["invoice", "receipt", "purchase_order", "credit_note", "bank_statement", "other"]


class BBox(BaseModel):
    """Bounding box, normalised to the page (0..1)."""

    x: float
    y: float
    w: float
    h: float


class Line(BaseModel):
    text: str
    page: int = 0
    bbox: BBox | None = None
    confidence: float = 1.0  # OCR confidence 0..1

    @property
    def y_center(self) -> float:
        if self.bbox is None:
            return 0.0
        return self.bbox.y + self.bbox.h / 2


class FieldValue(BaseModel):
    value: Any
    confidence: float = Field(ge=0, le=1)
    raw: str | None = None
    line: int | None = None  # index into ScanResult.lines
    method: str = "rule"  # "rule", "ml", "derived", "user"


class LineItem(BaseModel):
    description: str
    date: str | None = None  # bank statement transactions
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None
    line: int | None = None


class Issue(BaseModel):
    code: str
    severity: Literal["info", "warning", "error"]
    message: str
    field: str | None = None


class Classification(BaseModel):
    doc_type: str
    confidence: float
    probabilities: dict[str, float]
    explanation: list[str] = []


class QualityReport(BaseModel):
    page: int = 0
    width: int = 0
    height: int = 0
    blur_score: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    skew_angle: float = 0.0
    rotation: int = 0
    perspective_corrected: bool = False
    illumination_corrected: bool = False
    warnings: list[str] = []


class ScanResult(BaseModel):
    version: str
    filename: str | None = None
    source: Literal["image", "pdf_text", "pdf_scan", "text"] = "image"
    pages: int = 1
    doc_type: str
    classification: Classification
    currency: str | None = None
    fields: dict[str, FieldValue] = {}
    line_items: list[LineItem] = []
    issues: list[Issue] = []
    anomaly_score: float = 0.0
    confidence: float = 0.0
    needs_review: bool = False
    ocr_confidence: float = 1.0
    quality: list[QualityReport] = []
    lines: list[Line] = []
    timings_ms: dict[str, float] = {}

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    def value(self, name: str, default: Any = None) -> Any:
        fv = self.fields.get(name)
        return fv.value if fv is not None else default

    def flat(self) -> dict[str, Any]:
        """One flat dict per document: handy for CSV / spreadsheets."""
        row: dict[str, Any] = {
            "filename": self.filename,
            "doc_type": self.doc_type,
            "doc_type_confidence": round(self.classification.confidence, 3),
            "currency": self.currency,
        }
        for name, fv in sorted(self.fields.items()):
            row[name] = fv.value
        row["line_item_count"] = len(self.line_items)
        row["confidence"] = round(self.confidence, 3)
        row["needs_review"] = self.needs_review
        row["issues"] = "; ".join(i.code for i in self.issues)
        return row
