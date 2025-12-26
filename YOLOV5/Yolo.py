import cv2
from ultralytics import YOLO
import numpy as np

cap = cv2.VideoCapture(r"C:\Users\gayup\Downloads\IMG_5924.MOV")
model = YOLO("yolov8m.pt")

import pandas as pd
df = pd.read_csv(r"C:\Users\gayup\Downloads\coco-classes.txt", header = None)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame, device = "mps")
    result = results[0]
    bboxes = np.array(result.boxes.xyxy.cpu(), dtype = "int")
    classes = np.array(result.boxes.cls.cpu(), dtype = "int")
    for bbox, cls in zip(bboxes, classes):
        (x, y, x1, y1) = bbox
        if cls == 0:
            cv2.rectangle(frame, (x, y), (x1, y1), (0, 0, 255), 2)
            cv2.putText(frame, str("Male"), (x, y - 5), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 2)
    cv2.imshow("img", frame)
    key = cv2.waitKey(1)
    if key == 1:
        break
cap.release()
cv2.destroyAllWindows()