import random

import numpy as np

from docuscan import synth
from docuscan.vision.preprocess import estimate_skew, find_document_quad, preprocess, rotate, to_gray


def _page():
    return to_gray(synth.render(synth.generate("invoice", seed=2)))


def test_estimate_skew_recovers_rotation():
    page = _page()
    for angle in (-4.0, 2.5, 7.0):
        rotated = rotate(page, angle)
        est = estimate_skew(rotated)
        assert abs(est + angle) < 0.6, (angle, est)  # the correction undoes the rotation


def test_find_document_quad_on_photo():
    photo = synth.photograph(synth.render(synth.generate("invoice", seed=3)), random.Random(1), angle=3)
    quad = find_document_quad(to_gray(photo))
    assert quad is not None and quad.shape == (4, 2)


def test_preprocess_reports_quality():
    gray, report = preprocess(synth.render(synth.generate("receipt", seed=1)), detect_rotation=False)
    assert gray.ndim == 2 and report.blur_score > 0 and report.width > 0
    assert not report.perspective_corrected


def test_blank_image_is_safe():
    gray, report = preprocess(np.full((300, 300), 255, np.uint8), detect_rotation=False)
    assert report.skew_angle == 0.0
