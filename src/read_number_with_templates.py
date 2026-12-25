from picamera2 import Picamera2
import cv2
import json
import os
import time

TEMPLATE_DIR = "../data/templates_digits"
WIDTH = 40
HEIGHT = 80

def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (WIDTH, HEIGHT))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

# Templates laden
templates = []

for filename in os.listdir(TEMPLATE_DIR):
    path = os.path.join(TEMPLATE_DIR, filename)
    img = cv2.imread(path)

    if img is None:
        continue

    temp_proc = preprocess(img)
    label = filename.split("_")[0]
    if label == "dot":
        label = "."
    templates.append((label, temp_proc))

if len(templates) == 0:
    print("Keine Templates gefunden.")
    exit()

# JSON laden
with open("display_config.json", "r") as f:
    config = json.load(f)

nx = config["number_roi"]["x"]
ny = config["number_roi"]["y"]
nw = config["number_roi"]["w"]
nh = config["number_roi"]["h"]

# Die Kamera starten 
picam2 = Picamera2()  #Ein Objekt wird erstellt 
picam2.configure(picam2.create_preview_configuration()) # wird die Konfiguration gesetzt
picam2.start() # Die Kammera wird startet

time.sleep(2) # 2 sekunden warten,damit die Kamera stabil wird

# Belichtung setzen
picam2.set_controls({
    "AeEnable":False,
    "ExposureTime":300,
    "AnalogueGain":1.5
})
time.sleep(1) # warten, bis die neue Belichtung im Bild angekommen ist


# Hauptbild aufnehmen
frame = picam2.capture_array()
frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

# Number ROI ausschneiden
number_roi = frame[ny:ny+nh, nx:nx+nw]

# Graustufen
gray = cv2.cvtColor(number_roi, cv2.COLOR_BGR2GRAY)

# Threshold
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Konturen finden
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

boxes = []

for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)

    if w > 2 and h > 5:
        boxes.append((x, y, w, h))

# Von links nach rechts sortieren
boxes = sorted(boxes, key=lambda b: b[0])

roi_with_boxes = number_roi.copy()
recognized_text = ""

for (x, y, w, h) in boxes:
    # etwas Rand um das Zeichen
    pad_x = 1
    pad_y = 3

    x1 = max(x - pad_x, 0)
    y1 = max(y - pad_y, 0)
    x2 = min(x + w + pad_x, number_roi.shape[1])
    y2 = min(y + h + pad_y, number_roi.shape[0])

    # Zeichen ausschneiden
    char_img = number_roi[y1:y2, x1:x2]

    # Kleine Zeichen (Höhe < 12 Pixel) werden als Punkt gewertet
    if h < 12:
        recognized_text += "."
        cv2.rectangle(roi_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 1)
        continue

    char_proc = preprocess(char_img)

    best_score = -1
    best_label = None

    # Mit allen Templates vergleichen
    for label, temp_proc in templates:
        result = cv2.matchTemplate(char_proc, temp_proc, cv2.TM_CCOEFF_NORMED)
        score = result[0][0]

        print(f"Label={label}, Score={score:.4f}")

        if score > best_score:
            best_score = score
            best_label = label
    print(f"Gewählt: {best_label} mit score {best_score:.4f}")

    recognized_text += best_label

    # Rechteck zeichnen
    cv2.rectangle(roi_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 1)
    

print("Erkannte Zahl:", recognized_text)

cv2.imshow("Number ROI", number_roi)
cv2.imshow("Threshold", thresh)
cv2.imshow("ROI mit Boxen", roi_with_boxes)
cv2.waitKey(0)

picam2.stop()
cv2.destroyAllWindows()
