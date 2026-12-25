"""Tests mit synthetisch erzeugten Anzeigen (ohne Kamera)."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import (label_from_filename, load_digit_templates, normalize_char,  # noqa: E402
                    split_characters, to_binary)
from template_matching import read_number  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def render(text, scale, step, size=(420, 120), noise=0):
    img = np.full((size[1], size[0], 3), 215, np.uint8)
    x = 15
    for ch in text:
        cv2.putText(img, ch, (x, 85), FONT, scale, (30, 30, 30), 3, cv2.LINE_AA)
        x += step if ch not in ".-" else int(step * 0.5)
    if noise:
        rng = np.random.default_rng(0)
        img = np.clip(img.astype(int) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def make_templates(folder):
    folder.mkdir(exist_ok=True)
    for d in "0123456789":
        img = render(d, 2.0, 60, size=(80, 120))
        cv2.imwrite(str(folder / f"{d}_1.png"), img)
    return load_digit_templates(folder)


def test_label_from_filename():
    assert label_from_filename("7_3.jpg") == "7"
    assert label_from_filename("dot_11.jpg") == "."
    assert label_from_filename("mV_V_2.png") == "mV_V"


def test_split_characters_finds_all_chars():
    bw = to_binary(render("12.345", 2.0, 60))
    assert len(split_characters(bw)) == 6


def test_read_number_with_other_scale_and_noise(tmp_path):
    templates = make_templates(tmp_path / "tpl")
    for text in ["12.345", "0.987", "-5.60", "301.4"]:
        img = render(text, 1.7, 52, noise=6)
        result, scores, _ = read_number(img, templates, 0.6)
        assert result == text, (text, result, scores)


def test_low_score_gives_question_mark(tmp_path):
    templates = make_templates(tmp_path / "tpl")
    img = render("8", 2.0, 60)
    # Template-Satz ohne "8" -> Zeichen darf nicht sicher erkannt werden
    reduced = [t for t in templates if t[0] != "8"]
    result, _, _ = read_number(img, reduced, 0.95)
    assert "?" in result
