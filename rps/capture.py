
import cv2
import time
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset" / "raw"

#DATASET_PATH = Path(f"{ROOT}/dataset/raw")
CAPTURE_COUNT = 100
CAPTURE_INTERVAL = 1.0
ROI_SIZE = 300

CLASSES = {
    ord('1'): "paper",
    ord('2'): "rock",
    ord('3'): "scissors"
}

def run() :
    # 저장 디렉터리 생성
    for label in CLASSES.values():
        (DATASET_PATH / label).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    label = None
    count = 0
    capturing = False
    last_capture_time = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # 화면 중앙에 촬영 영역 설정
        height, width = frame.shape[:2]

        size = min(ROI_SIZE, height, width)

        x = (width - size) // 2
        y = (height - size) // 2

        # 손동작 영역 추출
        roi = frame[y:y + size, x:x + size].copy()

        # 1초마다 이미지 자동 저장
        now = time.monotonic()

        if capturing and now - last_capture_time >= CAPTURE_INTERVAL:

            filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filepath = DATASET_PATH / label / f"{filename}.jpg"

            if cv2.imwrite(str(filepath), roi):

                count += 1
                last_capture_time = now

                print(f"[{label}] {count}/{CAPTURE_COUNT}")

                if count >= CAPTURE_COUNT:
                    capturing = False
                    print(f"[{label}] Capture Complete!")

            else:
                capturing = False
                print("Failed to save image")

        # 촬영 영역 표시
        color = (0, 255, 0) if capturing else (255, 255, 255)

        cv2.rectangle(
            frame, (x, y),
            (x + size, y + size),
            color, 2
        )

        # 촬영 상태 표시
        status = "CAPTURING" if capturing else "READY"

        cv2.putText(
            frame,
            f"{status} | {label or '-'} | {count}/{CAPTURE_COUNT}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, color, 2
        )

        cv2.putText(
            frame,
            "1: Paper | 2: Rock | 3: Scissors",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 1
        )

        cv2.putText(
            frame,
            "SPACE: Stop | Q: Quit",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 1
        )

        cv2.imshow("RPS Dataset Capture", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key in CLASSES and not capturing:
            label = CLASSES[key]
            count = 0
            capturing = True
            last_capture_time = time.monotonic()

        elif key == ord(' '):
            capturing = False

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__" :
    run()