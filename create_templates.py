"""Schritt 2: Vorlagen (Templates) für Ziffern und Einheit anlegen.

Ziffern: In einem aufgenommenen Bild des Zahlenbereichs jedes Zeichen mit der
Maus markieren und benennen (0-9; "dot" und "minus" sind optional, Punkt und
Minus werden auch über ihre Form erkannt). Pro Ziffer genügt ein Beispiel,
mehr Varianten verbessern die Erkennung.

Einheit: Der ganze Einheitenbereich wird als eine Vorlage gespeichert
(z. B. Name "mV-V" oder "kg").

Aufruf:
    python3 create_templates.py digits
    python3 create_templates.py unit
    python3 create_templates.py digits --image test_display.png
"""

import argparse
from pathlib import Path

import cv2

from common import (DIGIT_DIR, UNIT_DIR, FrameSource, crop, load_config)

ZOOM = 4  # Ausschnitt zum Markieren vergrößern


def next_index(folder, label):
    return len(list(Path(folder).glob(f"{label}_*"))) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["digits", "unit"])
    ap.add_argument("--image", help="Bilddatei statt Kamera verwenden (zum Testen)")
    ap.add_argument("--config", default="display_config.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cam = cfg.get("camera", {})
    roi_key = "number_roi" if args.kind == "digits" else "unit_roi"
    folder = DIGIT_DIR if args.kind == "digits" else UNIT_DIR
    folder.mkdir(exist_ok=True)

    with FrameSource(args.image, cam.get("exposure_us", 300), cam.get("gain", 1.5)) as src:
        while True:
            answer = input("\nEnter = neues Bild aufnehmen, q = beenden: ").strip().lower()
            if answer == "q":
                break
            region = crop(src.stable_frame(), cfg[roi_key])
            big = cv2.resize(region, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)

            while True:
                if args.kind == "digits":
                    x, y, w, h = cv2.selectROI("Zeichen markieren (Enter = ok, c = abbrechen)", big,
                                               fromCenter=False, showCrosshair=True)
                    cv2.destroyAllWindows()
                    if w == 0 or h == 0:
                        break
                    char_img = big[y:y + h, x:x + w]
                else:
                    char_img = region
                label = input("Name (z. B. 0, 1, ..., dot, minus; leer = Schritt beenden): ").strip()
                if not label:
                    break
                path = folder / f"{label}_{next_index(folder, label)}.png"
                cv2.imwrite(str(path), char_img)
                print(f"Gespeichert: {path}")
                if args.kind == "unit":
                    break

    print("Fertig.")


if __name__ == "__main__":
    main()
