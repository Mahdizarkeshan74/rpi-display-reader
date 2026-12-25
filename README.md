# Display-Auslesen mit Raspberry Pi 5 und Kamera (Python, OpenCV)

Python-Anwendung, die den Messwert und die Einheit von der Anzeige eines
Messverstärkers per Kamera ausliest und als Zahl weiterverarbeitet (Ausgabe in
der Konsole, optional als CSV-Protokoll).

## Idee

Die Kamera steht frontal vor der Anzeige. Damit die Erkennung einfach bleibt,
wird nur der Bereich mit Zahl und Einheit verwendet:

1. **Kalibrierung:** Zahlen- und Einheitenbereich einmal mit der Maus markieren.
2. **Templates:** Jede Ziffer und die Einheit einmal als Vorlage aufnehmen.
3. **Auslesen:** Zeichen trennen und per Template Matching erkennen.

## Aufbau

| Datei | Aufgabe |
|---|---|
| `initial_calibration.py` | Zahlen- und Einheitenbereich markieren, Kameraeinstellungen speichern (`display_config.json`) |
| `create_templates.py` | Ziffern-Templates (`digits`) und Einheiten-Template (`unit`) aufnehmen |
| `template_matching.py` | Anzeige auslesen (einmalig oder fortlaufend, optional CSV) |
| `common.py` | Bildquelle (Kamera oder Datei), Vorverarbeitung, Zeichen-Trennung |
| `tests/` | Tests mit synthetischen Anzeigen, ohne Kamera lauffähig |

## Erkennung im Detail

- Median über mehrere Aufnahmen gegen Rauschen und Flackern
- Binarisierung mit Otsu-Schwelle; Zeichen sind danach immer weiß auf schwarz
- Zeichen-Trennung über die Spaltenprojektion (funktioniert auch bei Siebensegment-Ziffern)
- Ziffern: `cv2.matchTemplate` (normierte Korrelation) auf einheitliche Größe
- Punkt und Minus werden über ihre Form erkannt (deutlich niedriger als eine Ziffer)
- Einheit: ganzer Ausschnitt gegen die Einheiten-Templates
- Unsichere Zeichen werden als `?` ausgegeben (Schwelle `--min-score`, Standard 0,6)

## Benutzung

```bash
# Raspberry Pi OS
sudo apt install python3-picamera2 python3-opencv python3-numpy

python3 initial_calibration.py        # 1. Bereiche markieren
python3 create_templates.py digits    # 2. Ziffern 0-9 aufnehmen
python3 create_templates.py unit      #    Einheit aufnehmen
python3 template_matching.py          # 3. einmal auslesen
python3 template_matching.py --loop --interval 1 --csv messwerte.csv
```

Alle Skripte lassen sich ohne Kamera mit einer Bilddatei ausprobieren, z. B.
`python3 template_matching.py --image test_display.png`.

Tests: `python3 -m pytest tests`

## Hinweise

- Die Beleuchtung und die Kameraeinstellungen müssen bei Templates und Messung
  gleich sein. Sie werden deshalb bei der Kalibrierung gespeichert und von allen
  Skripten verwendet.
- `display_config.json`, Templates und Aufnahmen sind per `.gitignore`
  ausgeschlossen, weil sie vom eigenen Aufbau abhängen.
