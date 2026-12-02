"""Turn uploaded bytes (images, PDFs, text) into pages: either images to OCR or text lines."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

from PIL import Image, ImageOps

IMAGE_TYPES = {"image/png", "image/jpeg", "image/tiff", "image/webp", "image/bmp", "image/gif"}
TEXT_TYPES = {"text/plain"}
PDF_TYPES = {"application/pdf"}


class UnsupportedDocument(ValueError):
    pass


@dataclass
class Page:
    index: int
    image: Image.Image | None = None
    text_lines: list[str] | None = None  # set when the page has a usable text layer


@dataclass
class LoadedDocument:
    kind: str  # "image", "pdf_text", "pdf_scan", "text"
    pages: list[Page] = field(default_factory=list)


def sniff(data: bytes, filename: str | None = None, content_type: str | None = None) -> str:
    if data[:5] == b"%PDF-":
        return "application/pdf"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:2] == b"BM":
        return "image/bmp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    name = (filename or "").lower()
    if name.endswith((".txt", ".text")) or content_type == "text/plain":
        return "text/plain"
    try:
        data[:4096].decode("utf-8")
        if b"\x00" not in data[:4096]:
            return "text/plain"
    except UnicodeDecodeError:
        pass
    raise UnsupportedDocument("Unsupported file type. Send a PDF, PNG, JPEG, TIFF, WEBP, BMP or plain-text file.")


def load(data: bytes, filename: str | None = None, content_type: str | None = None, dpi: int = 300,
         max_pages: int = 20) -> LoadedDocument:
    if not data:
        raise UnsupportedDocument("The file is empty.")
    mime = sniff(data, filename, content_type)
    if mime in TEXT_TYPES:
        text = data.decode("utf-8", errors="replace")
        return LoadedDocument("text", [Page(0, text_lines=text.splitlines())])
    if mime in PDF_TYPES:
        return _load_pdf(data, dpi, max_pages)
    img = Image.open(io.BytesIO(data))
    pages = []
    for i in range(min(getattr(img, "n_frames", 1), max_pages)):
        img.seek(i)
        frame = ImageOps.exif_transpose(img.copy()) or img.copy()
        pages.append(Page(i, image=frame))
    return LoadedDocument("image", pages)


def _load_pdf(data: bytes, dpi: int, max_pages: int) -> LoadedDocument:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as exc:  # noqa: BLE001
        raise UnsupportedDocument(f"Could not open PDF: {exc}") from exc
    pages: list[Page] = []
    has_text = True
    for i in range(min(len(pdf), max_pages)):
        page = pdf[i]
        text = page.get_textpage().get_text_range() or ""
        lines = [line for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        if sum(len(line.strip()) for line in lines) >= 20:
            pages.append(Page(i, text_lines=lines))
        else:
            has_text = False
            pages.append(Page(i, image=page.render(scale=dpi / 72).to_pil()))
    return LoadedDocument("pdf_text" if has_text else "pdf_scan", pages)
