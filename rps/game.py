import argparse
import random
import cv2
from PIL import Image
from .common import load_model, predict
from rps.model import CLASSES

def show_menu():
    print("===== 가위바위보 게임 =====")
    print("1. 가위, 바위, 보 사진 찍기")
    print("2. Train/Test Set 분류")
    print("3. 모델 학습")
    print("4. 가위바위보 게임 시작")
    print("7. 전이 학습 모델로 평가 or 게임")
    print("8. 전이 학습")
    print("9. 모델 평가")
    print("0. 종료")

    return input("메뉴 선택 : ")

def judge(player, computer):
    if player == computer:
        return 'Draw'
    if (player, computer) in [('rock', 'scissors'), ('scissors', 'paper'), ('paper', 'rock')]:
        return 'Win'
    return 'Lose'


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--threshold', type=float, default=0.7)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error('threshold must be between 0 and 1')
    model = load_model()
    cap = cv2.VideoCapture(args.camera)
    wins = losses = draws = 0
    message = 'Place your hand in the box, then press SPACE'
    
    cv2.namedWindow('Rock-Paper-Scissors', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Rock-Paper-Scissors', 1280, 960)
    
    try:
        if not cap.isOpened():
            raise SystemExit('Camera unavailable. Try --camera 1 or check camera permissions.')
        while True:
            ok, frame = cap.read()
            if not ok:
                print('Camera frame unavailable.')
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            side = int(min(h, w) * 0.8)
            x, y = (w - side) // 2, (h - side) // 2
            roi = frame[y:y+side, x:x+side].copy()
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            label, confidence, _ = predict(model, Image.fromarray(rgb))
            cv2.rectangle(frame, (x, y), (x+side, y+side), (0, 255, 0), 2)
            lines = [f'Live: {label} {confidence:.1%}', f'W: {wins}  L: {losses}  D: {draws}', message, 'SPACE: play | R: reset | Q: quit']
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (10, 25 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(frame, line, (10, 25 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1, cv2.LINE_AA)
            cv2.imshow('Rock-Paper-Scissors', frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('r'):
                wins = losses = draws = 0
                message = 'Score reset'
            if key == ord(' '):
                if confidence < args.threshold:
                    message = 'Low confidence. Try again.'
                    continue
                computer = random.choice(CLASSES)
                result = judge(label, computer)
                wins += result == 'Win'
                losses += result == 'Lose'
                draws += result == 'Draw'
                message = f'You: {label} | PC: {computer} | {result}'
                print(message)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    run()
