import cv2
from picamera2 import Picamera2
import time
import json


#Das programm liest die gespeicherte ROI Daten
with open("display_config.json","r") as f:
    config = json.load(f)

# die Koordination des zahlenbereich
 
nx = config["number_roi"]["x"]  # startpunkt Links 
ny = config["number_roi"]["y"]  # startpunkt oben 
nw = config["number_roi"]["w"]  # Breite
nh = config["number_roi"]["h"]  # Höhe

# Die Kamera starten 
picam2 = Picamera2()    #Ein Objekt wird erstellt 
picam2.configure(picam2.create_preview_configuration()) # wird die Konfiguration gesetzt
picam2.start()    # Die Kammera wird startet

time.sleep(2) # 2 sekunden warten,damit die Kamera stabil wird

# Belichtung setzen
picam2.set_controls({
    "AeEnable":False,
    "ExposureTime":300,
    "AnalogueGain":1.5
})
time.sleep(1) # warten, bis die neue Belichtung im Bild angekommen ist


# wird Frame genommen
frame = picam2.capture_array() # Das Foto wird genommen
frame = cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)   # Das Bildformat wird umgewandelt,da Open cv nur BGR benutzt

# Number ROI ausschneiden 

number_roi = frame[ny:ny+nh,nx:nx+nw]    # Aus dem ganzen Kamerabild wird nur den teil genommen, in dem die Zahl ist. 

# Das roi wird in graustuffenbild
gray = cv2.cvtColor(number_roi,cv2.COLOR_BGR2GRAY)    ## Für Segmentation keine Farbe brauchen 

# Das Bild wird in Schwarz-Weiß umgewandelt
_, thresh = cv2.threshold(gray, 0 , 255 , cv2.THRESH_BINARY + cv2.THRESH_OTSU) # Hintergrund und Zahlen werden klarer getrennt 


contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


boxes = []

for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)

    if w > 2 and h > 5:
        boxes.append((x, y, w, h))


boxes = sorted(boxes, key=lambda b: b[0])

roi_with_boxes = number_roi.copy()

for (x, y, w, h) in boxes:

    cv2.rectangle(roi_with_boxes, (x, y), (x+w, y+h), (0, 255, 0), 1)

print("Gefundene Zeichen:", len(boxes))

cv2.imshow("Number ROI", number_roi)

cv2.imshow("Threshold", thresh)

cv2.imshow("ROI mit Boxen", roi_with_boxes)

cv2.waitKey(0)

picam2.stop()

cv2.destroyAllWindows()
