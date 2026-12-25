from picamera2 import Picamera2
import time
import cv2
import numpy as np 
import json


picam2 = Picamera2()


picam2.set_controls({
    "AeEnable"     : False,
    "ExposureTime" : 300,
    "AnalogueGain" : 1.5
})



picam2.start()
time.sleep(1)


frames = []
for i in range(20):
    frame = picam2.capture_array()
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    frames.append(frame_bgr)
    time.sleep(0.005)


stack = np.stack(frames, axis=0)
stable_frame = np.median(stack,axis=0).astype(np.uint8)


print("Bitte zuerst Zahlenbereich auswählen und Enter drücken")
number_roi = cv2.selectROI("Zahlenbereich",stable_frame, fromCenter = False,  showCrosshair = True)
cv2.destroyAllWindows()


print("Bitte Jetzt den Einheitenbereich auswählen und dann Enter drücken")
unit_roi = cv2.selectROI("Einheitenbereich",stable_frame,fromCenter = False , showCrosshair = True )
cv2.destroyAllWindows()


picam2.stop()


nx, ny , nw, nh = number_roi
ux, uy , uw, uh = unit_roi

config_data = {
    "number_roi" : {
        "x" : int(nx),
        "y" : int(ny),
        "w" : int(nw),
        "h" : int(nh)
    },
    "unit_roi" : {
        "x" : int(ux),
        "y" : int(uy),
        "w" : int(uw),
        "h" : int(uh)
    }
}


with open("display_config.json", "w") as f:
    json.dump(config_data, f, indent = 2)


print("Kalibrierung wurde gespeichert: display_config.json")
