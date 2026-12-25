from picamera2 import Picamera2
import cv2
import time
import numpy as np
import json



with open("display_config.json","r") as f:
    config = json.load(f)

nx = config["number_roi"]["x"]
ny = config["number_roi"]["y"]
nw = config["number_roi"]["w"]
nh = config["number_roi"]["h"]

ux = config["unit_roi"]["x"]
uy = config["unit_roi"]["y"]
uw = config["unit_roi"]["w"]
uh = config["unit_roi"]["h"]

picam2 = Picamera2()

picam2.set_controls({
    "AeEnable": False,
    "ExposureTime" : 800,
    "AnalogueGain" : 1.5

})

picam2.start()
time.sleep(1)

print("Preprocessing started...")

while True :
    frame = picam2.capture_array()
    frame = cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
    

    number_roi = frame[ny:ny+nh , nx:nx+nw]
    unit_roi   = frame[uy : uy+uh, ux : ux+uw]


    gray_number = cv2.cvtColor(number_roi,cv2.COLOR_BGR2GRAY)
    number_thresh = cv2.adaptiveThreshold(
        gray_number,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
        )

    gray_unit = cv2.cvtColor(unit_roi,cv2.COLOR_BGR2GRAY)
    unit_thresh = cv2.adaptiveThreshold(
        gray_unit,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
        )



    cv2.imshow("Number ROI",number_roi)
    cv2.imshow("Number Threshold",number_thresh)
    cv2.imshow("Unit ROI",unit_roi)
    cv2.imshow("Unit Threshold", unit_thresh)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

picam2.stop()
cv2.destroyAllWindows()
