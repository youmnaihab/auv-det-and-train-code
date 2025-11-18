import cv2, os, time
import argparse
from ultralytics import YOLO
from utils.preprocessing import enhance_underwater
from utils.continuous_learning import save_uncertain, auto_retrain

def train_model():
    model = YOLO('yolov8n.pt')
    model.train(data='dataset/data.yaml', epochs=80, imgsz=640,
                project='results', name='train_run')
    print("Training complete.")

def detect_file(path):
    model = YOLO("models/best.pt")
    img = cv2.imread(path)
    img = enhance_underwater(img)

    results = model(img)
    detected = False

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            detected = True

            # save uncertain detections for continuous learning
            if conf < 0.40:
                save_uncertain(img)

            # bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            label = model.names[cls]

            if conf > 0.5:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
                cv2.putText(img, f"{label} {conf:.2f}",
                            (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0,255,0), 2)

    # Display result (resize for viewing only)
    display = cv2.resize(img, (1200, 800), interpolation=cv2.INTER_AREA)
    cv2.imshow("Detection Result", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()



def detect_camera():
    model = YOLO("models/best.pt")
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = enhance_underwater(frame)
        results = model(frame, stream=True)

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                if conf < 0.40:
                    save_uncertain(frame)

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                label = model.names[cls]

                if conf > 0.5:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
                    cv2.putText(frame, f"{label} {conf:.2f}",
                                (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0,255,0), 2)

        # Resize for display
        display = cv2.resize(frame, (1200, 800), interpolation=cv2.INTER_AREA)
        cv2.imshow("AUV Live Detection", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--detect", type=str)
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--autolearn", action="store_true")
    args = parser.parse_args()

    if args.train:
        train_model()
    elif args.detect:
        detect_file(args.detect)
    elif args.camera:
        detect_camera()
    elif args.autolearn:
        auto_retrain()
