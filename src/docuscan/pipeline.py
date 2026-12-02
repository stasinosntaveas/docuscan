"""End-to-end pipeline: ingest → CV preprocessing → OCR → classification → extraction → validation."""

from __future__ import annotations

import time
from pathlib import Path

from docuscan import __version__, ingest
from docuscan.config import Settings, get_settings
from docuscan.extraction.extractor import FieldExtractor
from docuscan.extraction.parsing import fix_ocr_line, normalize_space
from docuscan.ml import registry
from docuscan.ml.registry import ModelBundle
from docuscan.schemas import BBox, Issue, Line, ScanResult
from docuscan.validation import needs_review, overall_confidence, validate
from docuscan.vision.ocr import OcrEngine

ANOMALY_THRESHOLD = 0.985


class DocuScanner:
    """Thread-safe, reusable scanner. Models are loaded (or trained) once per model directory."""

    def __init__(self, settings: Settings | None = None, models: ModelBundle | None = None,
                 ocr: OcrEngine | None = None) -> None:
        self.settings = settings or get_settings()
        self.models = models or registry.load(self.settings.model_dir)
        self._ocr = ocr
        self.extractor = FieldExtractor(self.models.ranker, self.settings.date_order)

    @property
    def ocr(self) -> OcrEngine:
        if self._ocr is None:
            from docuscan.vision.ocr import default_engine

            s = self.settings
            self._ocr = default_engine(s.ocr_lang, s.ocr_psm, s.tesseract_cmd)
        return self._ocr

    # ------------------------------------------------------------------ entry points
    def scan_path(self, path: str | Path) -> ScanResult:
        p = Path(path)
        return self.scan_bytes(p.read_bytes(), filename=p.name)

    def scan_text(self, text: str, filename: str | None = None) -> ScanResult:
        return self.scan_bytes(text.encode("utf-8"), filename=filename or "document.txt", content_type="text/plain")

    def scan_image(self, image, filename: str | None = None) -> ScanResult:
        import io

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return self.scan_bytes(buf.getvalue(), filename=filename or "image.png")

    def scan_bytes(self, data: bytes, filename: str | None = None, content_type: str | None = None) -> ScanResult:
        timings: dict[str, float] = {}
        t = time.perf_counter()
        doc = ingest.load(data, filename, content_type, dpi=self.settings.ocr_dpi, max_pages=self.settings.max_pages)
        timings["ingest"] = _ms(t)

        lines: list[Line] = []
        quality = []
        t_cv = t_ocr = 0.0
        for page in doc.pages:
            if page.text_lines is not None:
                texts = [normalize_space(x) for x in page.text_lines]
                texts = [x for x in texts if x] if doc.kind != "text" else texts
                n = max(1, len(texts))
                lines += [Line(text=x, page=page.index, confidence=1.0, bbox=BBox(x=0, y=i / n, w=1, h=1 / n))
                          for i, x in enumerate(texts)]
                continue
            from docuscan.vision.preprocess import preprocess

            t0 = time.perf_counter()
            gray, report = preprocess(page.image, page=page.index, detect_rotation=self.settings.detect_orientation)
            t_cv += _ms(t0)
            quality.append(report)
            t0 = time.perf_counter()
            for line in self.ocr.recognize(gray, page=page.index):
                line.text = fix_ocr_line(line.text)
                lines.append(line)
            t_ocr += _ms(t0)
        if quality:
            timings["preprocess"] = round(t_cv, 1)
            timings["ocr"] = round(t_ocr, 1)
        result = self.analyze(lines, timings=timings)
        result.filename = filename
        result.source = doc.kind  # type: ignore[assignment]
        result.pages = len(doc.pages)
        result.quality = quality
        if quality and any(q.warnings for q in quality):
            for q in quality:
                for w in q.warnings:
                    result.issues.append(Issue(code="image_quality", severity="info", message=f"Page {q.page + 1}: {w}"))
        return result

    # ------------------------------------------------------------------ analysis of recognised text
    def analyze(self, lines: list[Line], timings: dict[str, float] | None = None) -> ScanResult:
        timings = dict(timings or {})
        texts = [line.text for line in lines]
        full_text = "\n".join(texts)

        t = time.perf_counter()
        classification = self.models.classifier.classify(full_text)
        timings["classify"] = _ms(t)
        doc_type = classification.doc_type

        t = time.perf_counter()
        ex = self.extractor.extract(texts, doc_type, [line.confidence for line in lines])
        timings["extract"] = _ms(t)

        issues = validate(doc_type, ex.fields, ex.line_items)
        anomaly = 0.0
        if doc_type in ("invoice", "receipt", "purchase_order", "credit_note"):
            score = self.models.anomaly.score({k: v.value for k, v in ex.fields.items()},
                                              [i.model_dump() for i in ex.line_items])
            if score is not None:
                anomaly = round(score, 4)
                if anomaly >= ANOMALY_THRESHOLD:
                    issues.append(Issue(code="anomaly", severity="warning",
                                        message=f"The numbers on this document are unusual (anomaly score {anomaly:.2f})."))
        if classification.confidence < 0.5:
            issues.append(Issue(code="uncertain_type", severity="info",
                                message=f"Document type is uncertain ({classification.confidence:.0%})."))
        ocr_conf = round(sum(line.confidence for line in lines) / len(lines), 4) if lines else 0.0
        confidence = overall_confidence(doc_type, classification.confidence, ex.fields, issues)
        if ocr_conf < 0.8:
            confidence = round(confidence * (0.6 + 0.5 * ocr_conf), 4)
        timings["total"] = round(sum(v for k, v in timings.items() if k != "total"), 1)
        return ScanResult(
            version=__version__,
            doc_type=doc_type,
            classification=classification,
            currency=ex.currency,
            fields=ex.fields,
            line_items=ex.line_items,
            issues=issues,
            anomaly_score=anomaly,
            confidence=confidence,
            needs_review=needs_review(confidence, issues),
            ocr_confidence=ocr_conf,
            lines=lines,
            timings_ms=timings,
        )


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


_default: DocuScanner | None = None


def scan(source: str | Path | bytes, filename: str | None = None) -> ScanResult:
    """Convenience one-liner: ``docuscan.scan("invoice.pdf")``."""
    global _default
    if _default is None:
        _default = DocuScanner()
    if isinstance(source, bytes):
        return _default.scan_bytes(source, filename)
    return _default.scan_path(source)
