
import cv2, os, time
from ultralytics import YOLO

SAVE_DIR = "dataset/new_samples"

def save_uncertain(img):
    t = int(time.time())
    cv2.imwrite(f"{SAVE_DIR}/uncertain_{t}.jpg", img)

def auto_retrain():
    new_data = os.listdir(SAVE_DIR)
    if len(new_data) < 5:
        print("Not enough new samples to retrain.")
        return

    print("Starting automatic retraining...")
    model = YOLO('yolov8n.pt')

    model.train(
        data='dataset/data.yaml',
        epochs=40,
        imgsz=640,
        project='results',
        name='autotrain_run'
    )
    print("Retraining complete. Update models/best.pt with new weights.")
