"""Schritt 3: Anzeige auslesen (Template Matching).

Ablauf pro Bild:
  1. Zahlen- und Einheitenbereich aus display_config.json ausschneiden
  2. Binarisieren (Otsu) und Zeichen über die Spaltenprojektion trennen
  3. Jedes Zeichen mit allen Ziffern-Templates vergleichen (cv2.matchTemplate)
  4. Punkt und Minus über ihre Form erkennen
  5. Einheit als Ganzes mit den Einheiten-Templates vergleichen

Aufruf:
    python3 template_matching.py                     # einmal lesen
    python3 template_matching.py --loop --csv log.csv
    python3 template_matching.py --image test_display.png --debug
"""

import argparse
import csv
import time
from datetime import datetime

import cv2
import numpy as np

from common import (CHAR_SIZE, UNIT_SIZE, FrameSource, crop, load_config,
                    load_digit_templates, load_unit_templates, normalize_char,
                    split_characters, to_binary)


def score(a, b):
    """Normierte Korrelation zweier gleich großer Bilder (1.0 = identisch)."""
    s = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0][0])
    return -1.0 if np.isnan(s) else s


def best_match(norm, templates):
    best_label, best_score = "?", -1.0
    for label, tpl in templates:
        s = score(norm, tpl)
        if s > best_score:
            best_label, best_score = label, s
    return best_label, best_score


def classify_by_shape(box, max_h):
    """Punkt und Minus sind deutlich niedriger als eine Ziffer."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if h >= 0.35 * max_h:
        return None
    return "-" if w >= 1.5 * h else "."


def read_number(number_img, templates, min_score):
    bw = to_binary(number_img)
    boxes = split_characters(bw)
    if not boxes:
        return None, [], bw
    max_h = max(y1 - y0 for _, y0, _, y1 in boxes)
    text, scores = "", []
    for box in boxes:
        shape = classify_by_shape(box, max_h)
        if shape is not None:
            text += shape
            continue
        x0, y0, x1, y1 = box
        norm = normalize_char(bw[y0:y1, x0:x1])
        label, s = best_match(norm, templates)
        scores.append(s)
        text += label if s >= min_score else "?"
    return text, scores, bw


def read_unit(unit_img, templates, min_score):
    if not templates:
        return None, 0.0
    bw = cv2.resize(to_binary(unit_img), UNIT_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    label, s = best_match(bw, templates)
    return (label if s >= min_score else "?"), s


def read_display(frame, cfg, digit_tpl, unit_tpl, min_score, debug=False):
    number_img = crop(frame, cfg["number_roi"])
    unit_img = crop(frame, cfg["unit_roi"])
    text, scores, bw = read_number(number_img, digit_tpl, min_score)
    unit, unit_score = read_unit(unit_img, unit_tpl, min_score)
    if debug:
        cv2.imwrite("debug_number_binary.png", bw)
        cv2.imwrite("debug_number.png", number_img)
    value = None
    if text:
        try:
            value = float(text)
        except ValueError:
            value = None  # enthält "?" oder ist unvollständig
    return {"text": text, "value": value, "unit": unit,
            "min_score": min(scores) if scores else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="Bilddatei statt Kamera verwenden (zum Testen)")
    ap.add_argument("--config", default="display_config.json")
    ap.add_argument("--loop", action="store_true", help="fortlaufend lesen (Strg+C beendet)")
    ap.add_argument("--interval", type=float, default=1.0, help="Sekunden zwischen zwei Messungen")
    ap.add_argument("--csv", help="Messwerte in diese CSV-Datei schreiben")
    ap.add_argument("--min-score", type=float, default=0.6, help="Mindest-Ähnlichkeit (0..1)")
    ap.add_argument("--debug", action="store_true", help="Zwischenbilder speichern")
    args = ap.parse_args()

    cfg = load_config(args.config)
    digit_tpl = load_digit_templates()
    unit_tpl = load_unit_templates()
    if not digit_tpl:
        raise SystemExit("Keine Ziffern-Templates gefunden. Bitte zuerst create_templates.py digits ausführen.")
    cam = cfg.get("camera", {})

    csv_file = writer = None
    if args.csv:
        csv_file = open(args.csv, "a", newline="", encoding="utf-8")
        writer = csv.writer(csv_file)
        if csv_file.tell() == 0:
            writer.writerow(["zeit", "wert", "einheit", "text", "min_score"])

    try:
        with FrameSource(args.image, cam.get("exposure_us", 300), cam.get("gain", 1.5)) as src:
            while True:
                r = read_display(src.stable_frame(n=5), cfg, digit_tpl, unit_tpl, args.min_score, args.debug)
                shown = r["text"] if r["text"] else "(nichts erkannt)"
                print(f"{shown} {r['unit'] or ''}".strip(),
                      f"  [min. Ähnlichkeit: {r['min_score']:.2f}]" if r["min_score"] is not None else "")
                if "?" in (r["text"] or "") or r["unit"] == "?":
                    print("  Warnung: Zeichen nicht sicher erkannt, Templates oder Beleuchtung prüfen.")
                if writer:
                    writer.writerow([datetime.now().isoformat(timespec="seconds"), r["value"],
                                     r["unit"], r["text"], r["min_score"]])
                    csv_file.flush()
                if not args.loop:
                    break
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nBeendet.")
    finally:
        if csv_file:
            csv_file.close()


if __name__ == "__main__":
    main()
