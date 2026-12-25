# Messwerte per Kamera auslesen: Template Matching ohne KI (Raspberry Pi 5)

Python-Projekt, das die Anzeige eines Messverstärkers mit einer Raspberry-Pi-Kamera
filmt und die angezeigte Zahl und die Einheit mit OpenCV erkennt.

## Ansatz: klassische Bildverarbeitung statt KI

Die Erkennung kommt **ohne Machine Learning** aus. Es gibt kein neuronales Netz,
kein Training und keine Trainingsdaten. Verwendet werden nur klassische
OpenCV-Verfahren und **Template Matching**: Jedes erkannte Zeichen wird mit
gespeicherten Beispielbildern (Templates) der Ziffern 0 bis 9 und des Punktes
verglichen.

Warum dieser Weg?

- Die Anzeige hat einen festen, gleichbleibenden Zeichensatz und die Kamera steht
  starr davor. Für diese Aufgabe reicht der Vergleich mit Vorlagen.
- Das Verfahren ist deterministisch und gut nachvollziehbar: Jeder Schritt lässt
  sich als Bild ansehen (Ausschnitt, Schwarz-Weiß-Bild, gefundene Zeichen).
- Es braucht wenig Rechenleistung und läuft direkt auf dem Raspberry Pi.

## Ablauf

1. **Kalibrierung** (`Initial_Calibration.py`)
   - Belichtung fest einstellen (`AeEnable = False`, 300 µs, Gain 1,5), damit das
     Bild nicht von einer Automatik verändert wird.
   - 20 Aufnahmen und pixelweiser **Median** gegen Bildrauschen und Flackern.
   - Auf dem stabilen Bild markiert der Benutzer mit der Maus (`cv2.selectROI`) den
     **Zahlenbereich** und den **Einheitenbereich**. Alle weiteren Schritte
     arbeiten nur noch mit diesen Ausschnitten.
   - Die Rechtecke werden in `display_config.json` gespeichert.
2. **Segmentierung** (`segmentation.py`)
   - Ausschnitt in Graustufen umwandeln und mit der **Otsu-Schwelle** in ein
     Schwarz-Weiß-Bild bringen (Schwellwert wird automatisch bestimmt).
   - Zeichen über `cv2.findContours` (nur äußere Konturen) und
     `cv2.boundingRect` finden, Rauschen herausfiltern (Breite > 2, Höhe > 5
     Pixel) und von links nach rechts sortieren.
   - Testskript: zeigt Ausschnitt, Schwarz-Weiß-Bild und die gefundenen Boxen und
     gibt die Anzahl der Zeichen aus. So prüft man, ob jedes Zeichen einzeln
     gefunden wurde.
3. **Erkennung mit Templates** (`read_number_with_templates.py`)
   - Templates laden; der Zeichenname steht im Dateinamen (`7_3.jpg` = Ziffer 7,
     `dot_1.jpg` = Punkt).
   - Jedes gefundene Zeichen wird mit etwas Rand ausgeschnitten, auf
     **40 × 80 Pixel** skaliert und mit Otsu binarisiert, genauso wie die Templates.
   - Vergleich mit allen Templates über `cv2.matchTemplate` mit
     `TM_CCOEFF_NORMED` (normierte Korrelation, Wert bis 1). Das Template mit dem
     höchsten Wert bestimmt die Ziffer.
   - Der Punkt wird über seine Größe erkannt (Höhe unter 12 Pixel).
   - Ausgabe: erkannte Zahl, dazu für jede Ziffer die Scores aller Templates.
4. **Echtzeit-Ansicht** (`read_realtime_display.py`)
   - Läuft in einer Schleife und zeigt Zahlen- und Einheitenbereich live an,
     zusammen mit dem Ergebnis der Vorverarbeitung.
   - Hier wird statt Otsu ein **adaptiver Schwellwert** (Gauß, Blockgröße 11) verwendet,
     weil er bei ungleichmäßiger Beleuchtung stabiler ist.
   - Beenden mit `q`.

## Dateien

| Datei | Aufgabe |
|---|---|
| `src/Initial_Calibration.py` | Bereiche für Zahl und Einheit auswählen, Konfiguration speichern |
| `src/segmentation.py` | Test: Werden alle Zeichen einzeln gefunden? |
| `src/read_number_with_templates.py` | Zahl über Template Matching erkennen |
| `src/read_realtime_display.py` | Live-Ansicht der Bereiche und der Vorverarbeitung |

## Benutzung

```bash
# Raspberry Pi OS
sudo apt install python3-picamera2 python3-opencv python3-numpy

cd src
python3 Initial_Calibration.py          # 1. Bereiche markieren -> display_config.json
python3 segmentation.py                 # 2. prüfen, ob alle Zeichen gefunden werden
python3 read_number_with_templates.py   # 3. Zahl erkennen
python3 read_realtime_display.py        # 4. Live-Ansicht (q = beenden)
```

`display_config.json` liegt im Ordner, aus dem die Skripte gestartet werden, und hat
diese Form:

```json
{
  "number_roi": {"x": 120, "y": 80, "w": 300, "h": 90},
  "unit_roi":   {"x": 440, "y": 90, "w": 100, "h": 60}
}
```

### Templates

Die Templates sind kleine Bilder einzelner Zeichen, die vorab aus Kamerabildern
der Anzeige ausgeschnitten wurden. Sie liegen in `data/templates_digits/` (relativ
zum Ordner `src`: `../data/templates_digits`) und heißen `<Zeichen>_<Nummer>.jpg`,
z. B. `0_1.jpg`, `7_3.jpg`, `dot_1.jpg`. Pro Zeichen können mehrere Varianten
vorhanden sein. Die Templates sind nicht im Repository, weil sie Aufnahmen des
eigenen Aufbaus sind.

## Grenzen

- Kamera und Anzeige müssen fest stehen. Ändern sich Abstand oder Winkel, muss neu
  kalibriert werden.
- Templates und Messung brauchen die gleiche Beleuchtung und Belichtung. Die
  Belichtungszeit steht in den Skripten fest im Code.
- Im Echtzeit-Skript wird bisher nur die Vorverarbeitung angezeigt. Die Zeichen
  werden in `read_number_with_templates.py` erkannt.
- Die Einheit wird bisher nur ausgeschnitten und vorverarbeitet, nicht erkannt.
