"""Schritt 1: Kalibrierung.

Die Kamera steht frontal vor der Anzeige. Hier werden nur der Bereich der Zahl
und der Bereich der Einheit markiert; alle weiteren Schritte arbeiten nur noch
mit diesen beiden Ausschnitten.

Aufruf:
    python3 initial_calibration.py
    python3 initial_calibration.py --image test_display.png   # ohne Kamera
"""

import argparse

import cv2

from common import (DEFAULT_EXPOSURE_US, DEFAULT_GAIN, FrameSource, save_config)


def select_roi(window, image, text):
    print(text)
    x, y, w, h = cv2.selectROI(window, image, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise SystemExit("Kein Bereich gewählt, Kalibrierung abgebrochen.")
    return {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="Bilddatei statt Kamera verwenden (zum Testen)")
    ap.add_argument("--exposure", type=int, default=DEFAULT_EXPOSURE_US, help="Belichtungszeit in µs")
    ap.add_argument("--gain", type=float, default=DEFAULT_GAIN, help="Analog-Verstärkung")
    ap.add_argument("--output", default="display_config.json")
    args = ap.parse_args()

    with FrameSource(args.image, args.exposure, args.gain) as src:
        frame = src.stable_frame()

    number_roi = select_roi("Zahlenbereich", frame,
                            "Bitte zuerst den Zahlenbereich auswählen und Enter drücken.")
    unit_roi = select_roi("Einheitenbereich", frame,
                          "Bitte jetzt den Einheitenbereich auswählen und Enter drücken.")

    save_config({
        "camera": {"exposure_us": args.exposure, "gain": args.gain},
        "image_size": {"w": int(frame.shape[1]), "h": int(frame.shape[0])},
        "number_roi": number_roi,
        "unit_roi": unit_roi,
    }, args.output)
    cv2.imwrite("calibration_frame.png", frame)
    print(f"Kalibrierung gespeichert: {args.output} (Referenzbild: calibration_frame.png)")


if __name__ == "__main__":
    main()
