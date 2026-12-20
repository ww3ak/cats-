import cv2
import random
from ultralytics import YOLO
from google.colab.patches import cv2_imshow

# nano : fastest, less accurate 
yolo = YOLO("yolov8n.pt")

def getColors(cls_num):
    # generate unique colors for each class ID
    random.seed(cls_num)
    return tuple(random.randint(0,255) for _ in range(3))

video_path = "11988321_2160_3840_60fps.mp4"
videoCap = cv2.VideoCapture(video_path)

frame_count = 0 

while True:
    ret, frame = videoCap.read()
    if not ret:
        break
    results = yolo.track(frame, stream=True)