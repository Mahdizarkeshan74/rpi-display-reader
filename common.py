"""Gemeinsame Hilfsfunktionen: Bildquelle (Kamera oder Datei), Konfiguration,
Vorverarbeitung und Zeichen-Segmentierung."""

import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

CONFIG_FILE = Path("display_config.json")
DIGIT_DIR = Path("templates_digits")
UNIT_DIR = Path("templates_units")

DEFAULT_EXPOSURE_US = 300
DEFAULT_GAIN = 1.5

CHAR_SIZE = (32, 48)   # (Breite, Höhe), auf diese Größe werden Zeichen normiert
UNIT_SIZE = (96, 32)   # Größe, auf die der Einheitenbereich normiert wird

# Dateiname -> Zeichen (z. B. "dot_3.jpg" -> ".")
LABEL_ALIASES = {"dot": ".", "minus": "-"}


# --------------------------------------------------------------------------
# Bildquelle
# --------------------------------------------------------------------------
class FrameSource:
    """Liefert Bilder (BGR) entweder von der Pi-Kamera oder aus einer Bilddatei.

    Mit `image=...` lässt sich alles ohne Hardware testen.
    """

    def __init__(self, image=None, exposure_us=DEFAULT_EXPOSURE_US, gain=DEFAULT_GAIN):
        self.image = None
        self.cam = None
        if image is not None:
            self.image = cv2.imread(str(image))
            if self.image is None:
                raise FileNotFoundError(f"Bild nicht lesbar: {image}")
            return

        from picamera2 import Picamera2  # nur auf dem Raspberry Pi nötig

        self.cam = Picamera2()
        # "RGB888" liefert in Picamera2 ein Array in BGR-Reihenfolge (passt zu OpenCV)
        self.cam.configure(self.cam.create_preview_configuration(main={"format": "RGB888"}))
        self.cam.set_controls({
            "AeEnable": False,
            "ExposureTime": int(exposure_us),
            "AnalogueGain": float(gain),
        })
        self.cam.start()
        time.sleep(1)  # Kamera einschwingen lassen

    def stable_frame(self, n=20, pause=0.005):
        """Median über n Aufnahmen: reduziert Rauschen und Flackern des Displays."""
        if self.image is not None:
            return self.image.copy()
        frames = []
        for _ in range(n):
            frames.append(self.cam.capture_array())
            time.sleep(pause)
        return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)

    def close(self):
        if self.cam is not None:
            self.cam.stop()
            self.cam.close()
            self.cam = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------
# Konfiguration
# --------------------------------------------------------------------------
def save_config(data, path=CONFIG_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_config(path=CONFIG_FILE):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} fehlt. Bitte zuerst initial_calibration.py ausführen.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def crop(frame, roi):
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    return frame[y:y + h, x:x + w]


# --------------------------------------------------------------------------
# Vorverarbeitung und Segmentierung
# --------------------------------------------------------------------------
def to_binary(img):
    """Graustufen -> Otsu-Schwelle; Zeichen sind danach immer weiß auf schwarz."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(bw) > bw.size / 2:  # Zeichen sind die Minderheit
        bw = cv2.bitwise_not(bw)
    return bw


def tight_crop(bw):
    """Schneidet ein Binärbild auf den Bereich mit weißen Pixeln zu."""
    ys, xs = np.where(bw > 0)
    if len(xs) == 0:
        return None
    return bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def normalize_char(bw, size=CHAR_SIZE):
    cropped = tight_crop(bw)
    if cropped is None:
        return None
    return cv2.resize(cropped, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def split_characters(bw, merge_gap=1, min_pixels=4):
    """Trennt Zeichen über Spaltenprojektion.

    Gibt Boxen (x0, y0, x1, y1) von links nach rechts zurück. Siebensegment-Ziffern
    zerfallen dabei nicht in Segmente, weil sich ihre Segmente in den Spalten überlappen.
    """
    cols = (bw > 0).any(axis=0)
    runs, start = [], None
    for x, filled in enumerate(cols):
        if filled and start is None:
            start = x
        elif not filled and start is not None:
            runs.append([start, x])
            start = None
    if start is not None:
        runs.append([start, len(cols)])

    merged = []  # sehr kleine Lücken zusammenfassen
    for run in runs:
        if merged and run[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = run[1]
        else:
            merged.append(run)

    boxes = []
    for x0, x1 in merged:
        sub = bw[:, x0:x1]
        if np.count_nonzero(sub) < min_pixels:  # Rauschen
            continue
        rows = np.where((sub > 0).any(axis=1))[0]
        boxes.append((x0, int(rows[0]), x1, int(rows[-1]) + 1))
    return boxes


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------
def label_from_filename(path):
    """'7_3.jpg' -> '7', 'dot_11.jpg' -> '.', 'mV_V_2.png' -> 'mV_V'."""
    stem = Path(path).stem
    stem = re.sub(r"_\d+$", "", stem)
    return LABEL_ALIASES.get(stem, stem)


def load_digit_templates(folder=DIGIT_DIR):
    templates = []
    for p in sorted(Path(folder).glob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        norm = normalize_char(to_binary(img))
        if norm is not None:
            templates.append((label_from_filename(p), norm))
    return templates


def load_unit_templates(folder=UNIT_DIR):
    templates = []
    for p in sorted(Path(folder).glob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        bw = to_binary(img)
        templates.append((label_from_filename(p), cv2.resize(bw, UNIT_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)))
    return templates
