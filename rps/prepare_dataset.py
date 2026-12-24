
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "dataset" / "raw"
PROCESSED_DIR = ROOT / "dataset" / "processed"

CLASSES = ["paper", "rock", "scissors"]
TRAIN_RATIO = 0.8

def run() :
    random.seed(42)

    for label in CLASSES:

        # 이미지 파일 목록 가져오기
        files = sorted([
            file for file in (RAW_DIR / label).iterdir()
            if file.is_file()
            and file.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

        # 이미지 순서 무작위 섞기
        random.shuffle(files)

        # 학습 데이터 개수 계산
        train_count = int(len(files) * TRAIN_RATIO)

        # 학습 / 테스트 데이터 분리
        train_files = files[:train_count]
        test_files = files[train_count:]

        # 저장 디렉터리 생성
        train_dir = PROCESSED_DIR / "train" / label
        test_dir = PROCESSED_DIR / "test" / label

        train_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

        # 학습 이미지 복사
        for file in train_files:
            shutil.copy2(file, train_dir / file.name)

        # 테스트 이미지 복사
        for file in test_files:
            shutil.copy2(file, test_dir / file.name)

        print(f"{label}: Train={len(train_files)}, Test={len(test_files)}")
        
if __name__ == "__main__" :
    run()