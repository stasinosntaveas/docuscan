"""Computer-vision preprocessing for photos and scans of documents (OpenCV).

Steps (each optional and measured in the QualityReport):

1. **Quality assessment**: blur (variance of the Laplacian), brightness, contrast.
2. **Page detection + perspective correction**: Canny edges → largest 4-corner contour →
   homography to a flat, front-facing page (phone photos).
3. **Orientation** (0/90/180/270°) with Tesseract OSD, when available.
4. **Deskew**: projection-profile search for the angle that makes text rows sharpest.
5. **Illumination correction**: divide by a morphological estimate of the background to remove
   shadows and uneven lighting.
6. **Upscaling** of small images so characters reach a size Tesseract handles well.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

from docuscan.schemas import QualityReport

log = logging.getLogger(__name__)


def to_gray(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, Image.Image):
        if img.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            img = img.convert("RGBA")
            bg.paste(img, mask=img.split()[-1])
            img = bg
        arr = np.array(img.convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def assess_quality(gray: np.ndarray) -> dict[str, float]:
    small = _resize_max(gray, 1600)
    return {
        "blur_score": float(cv2.Laplacian(small, cv2.CV_64F).var()),
        "brightness": float(small.mean()),
        "contrast": float(small.std()),
    }


def _resize_max(gray: np.ndarray, max_side: int) -> np.ndarray:
    h, w = gray.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return gray
    return cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_document_quad(gray: np.ndarray, min_area_ratio: float = 0.25) -> np.ndarray | None:
    """Return the 4 corners (tl, tr, br, bl) of the page in ``gray`` or None if there is no clear page edge."""
    small = _resize_max(gray, 1000)
    scale = gray.shape[1] / small.shape[1]
    # A page is a large bright region: threshold (Otsu) and close the text holes.
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    candidates = []
    for source in (th, cv2.dilate(cv2.Canny(blur, 50, 150), np.ones((5, 5), np.uint8))):
        contours, _ = cv2.findContours(source, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates += sorted(contours, key=cv2.contourArea, reverse=True)[:3]
    area_img = small.shape[0] * small.shape[1]
    for c in sorted(candidates, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if area < min_area_ratio * area_img or area > 0.98 * area_img:
            continue
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return order_corners(approx * scale)
    return None


def four_point_transform(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(gray, M, (width, height), flags=cv2.INTER_CUBIC, borderValue=255)


def estimate_skew(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Correction angle in degrees: ``rotate(gray, estimate_skew(gray))`` straightens the text rows."""
    small = _resize_max(gray, 1000)
    if float(small.std()) < 2.0:  # blank / uniform page
        return 0.0
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bw.mean() < 1:  # blank page
        return 0.0
    h, w = bw.shape
    center = (w / 2, h / 2)

    def score(angle: float) -> float:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(bw, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        profile = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(np.diff(profile)))

    best = max(np.arange(-max_angle, max_angle + 0.01, 1.0), key=score)
    fine = max(np.arange(best - 1.0, best + 1.01, 0.1), key=score)
    return -round(float(fine), 2)


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    """Rotate by ``-angle`` degrees around the centre, expanding the canvas (white border)."""
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(gray, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=255)


def correct_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove shadows / gradients: divide the image by its blurred, text-free background."""
    k = max(15, (min(gray.shape) // 30) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    background = cv2.GaussianBlur(background, (k, k), 0)
    norm = cv2.divide(gray, background, scale=255)
    return cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)


def detect_orientation(gray: np.ndarray) -> int:
    """0/90/180/270 via Tesseract OSD; 0 when OSD is unavailable or unsure."""
    try:
        import pytesseract

        osd = pytesseract.image_to_osd(_resize_max(gray, 2000), output_type=pytesseract.Output.DICT, config="--psm 0")
        if float(osd.get("orientation_conf", 0)) >= 2.0:
            return int(osd.get("rotate", 0)) % 360
    except Exception as exc:  # noqa: BLE001 - OSD fails on sparse pages; that's fine
        log.debug("orientation detection skipped: %s", exc)
    return 0


def preprocess(img: Image.Image | np.ndarray, page: int = 0, detect_rotation: bool = True) -> tuple[np.ndarray, QualityReport]:
    gray = to_gray(img)
    q = assess_quality(gray)
    report = QualityReport(page=page, width=int(gray.shape[1]), height=int(gray.shape[0]),
                           blur_score=round(q["blur_score"], 1), brightness=round(q["brightness"], 1),
                           contrast=round(q["contrast"], 1))
    if q["blur_score"] < 60:
        report.warnings.append("Image looks blurry; extraction quality may suffer.")
    if q["brightness"] < 70:
        report.warnings.append("Image is dark.")
    if q["contrast"] < 25:
        report.warnings.append("Image has low contrast.")

    # The page is "photographed" when its borders are darker than its centre.
    border = np.concatenate([gray[:10].ravel(), gray[-10:].ravel(), gray[:, :10].ravel(), gray[:, -10:].ravel()])
    looks_like_photo = border.mean() < gray[gray.shape[0] // 4 : -gray.shape[0] // 4, gray.shape[1] // 4 : -gray.shape[1] // 4].mean() - 40
    if looks_like_photo:
        quad = find_document_quad(gray)
        if quad is not None:
            gray = four_point_transform(gray, quad)
            report.perspective_corrected = True

    if looks_like_photo or q["contrast"] < 50 or _uneven(gray):
        gray = correct_illumination(gray)
        report.illumination_corrected = True

    if detect_rotation:
        rot = detect_orientation(gray)
        if rot:
            gray = np.ascontiguousarray(np.rot90(gray, k={90: -1, 180: 2, 270: 1}[rot]))
            report.rotation = rot

    angle = estimate_skew(gray)
    if abs(angle) >= 0.3:
        gray = rotate(gray, angle)
    report.skew_angle = angle

    h, w = gray.shape
    if max(h, w) < 1400:
        s = 1400 / max(h, w)
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
    return gray, report


def _uneven(gray: np.ndarray) -> bool:
    small = _resize_max(gray, 400)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return float(np.percentile(bg, 95) - np.percentile(bg, 5)) > 60
