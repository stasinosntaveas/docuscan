"""OCR engines.

``TesseractEngine`` returns words with boxes and confidences; words are then regrouped into
visual rows (``group_rows``) so that a label on the left and its amount on the far right end up
on the same line, which is what the field rankers expect.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from docuscan.schemas import BBox, Line


@dataclass
class Word:
    text: str
    x: int
    y: int
    w: int
    h: int
    conf: float

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


class OcrEngine(Protocol):
    name: str

    def recognize(self, gray: np.ndarray, page: int = 0) -> list[Line]: ...


class OcrUnavailable(RuntimeError):
    pass


def group_rows(words: list[Word], width: int, height: int, page: int = 0) -> list[Line]:
    """Cluster words into rows by vertical overlap, then sort each row left→right."""
    rows: list[list[Word]] = []
    for w in sorted(words, key=lambda w: (w.cy, w.x)):
        if rows:
            row = rows[-1]
            top = np.median([r.y for r in row])
            bottom = np.median([r.y + r.h for r in row])
            overlap = min(bottom, w.y + w.h) - max(top, w.y)
            if overlap > 0.5 * min(bottom - top, w.h):
                row.append(w)
                continue
        rows.append([w])
    lines = []
    for row in rows:
        row.sort(key=lambda w: w.x)
        x0, y0 = min(w.x for w in row), min(w.y for w in row)
        x1, y1 = max(w.x + w.w for w in row), max(w.y + w.h for w in row)
        text = " ".join(w.text for w in row)
        conf = float(np.mean([w.conf for w in row]))
        lines.append(Line(text=text, page=page, confidence=round(conf, 3),
                          bbox=BBox(x=x0 / width, y=y0 / height, w=(x1 - x0) / width, h=(y1 - y0) / height)))
    return lines


# Tesseract's OpenMP threading oversubscribes the CPU when several pages are OCR'd in parallel
# (API workers, `docuscan scan -j N`) and can make it 10-100x slower. Parallelism comes from our side.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")


class TesseractEngine:
    name = "tesseract"

    def __init__(self, lang: str = "eng", psm: int = 6, tesseract_cmd: str | None = None) -> None:
        import pytesseract

        self._pt = pytesseract
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        if not (tesseract_cmd or shutil.which("tesseract")):
            raise OcrUnavailable(
                "Tesseract OCR is not installed. Install it (apt install tesseract-ocr / brew install tesseract) "
                "or set DOCUSCAN_TESSERACT_CMD."
            )
        self.lang = lang
        self.psm = psm

    def recognize(self, gray: np.ndarray, page: int = 0) -> list[Line]:
        data = self._pt.image_to_data(gray, lang=self.lang, config=f"--oem 1 --psm {self.psm} -c preserve_interword_spaces=1",
                                      output_type=self._pt.Output.DICT)
        words = []
        for i, text in enumerate(data["text"]):
            text = (text or "").strip()
            conf = float(data["conf"][i])
            if not text or conf < 0:
                continue
            words.append(Word(text, data["left"][i], data["top"][i], data["width"][i], data["height"][i], conf / 100.0))
        h, w = gray.shape[:2]
        return group_rows(words, w, h, page)


def default_engine(lang: str = "eng", psm: int = 6, tesseract_cmd: str | None = None) -> OcrEngine:
    return TesseractEngine(lang=lang, psm=psm, tesseract_cmd=tesseract_cmd)
