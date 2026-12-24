from pathlib import Path
import torch
from torch import nn
from torchvision import datasets, transforms

# 사전 학습 모델 및 가중치 관련 클래스
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'dataset' / 'processed'
MODEL_PATH = ROOT / 'models' / 'mobilenet.pth'

# 새롭게 분류할 클래스
CLASSES = ['paper', 'rock', 'scissors']

# 모델 입력 이미지 크기
IMAGE_SIZE = 224

# ImageNet 기준 RGB 채널별 정규화 값
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def create_model(pretrained=False, fine_tune=False):

    # ==========================================
    # ① 사전 학습 모델 불러오기
    # ==========================================

    # ImageNet으로 사전 학습된 가중치 지정
    # pretrained=False이면 사전 학습 가중치를 사용하지 않음
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None

    # MobileNetV3-Small 모델 구조 및 가중치 로드
    model = mobilenet_v3_small(weights=weights)

    # ==========================================
    # ② 기존 모델 동결 및 출력 계층 교체
    # ==========================================

    # 기존 모델의 모든 가중치와 편향 동결
    # 기울기를 계산하지 않도록 설정
    for param in model.parameters():
        param.requires_grad = False

    # 기존 최종 출력 계층 교체
    # ImageNet 1000개 클래스 → 가위바위보 3개 클래스
    # 새롭게 생성한 Linear 계층은 학습 가능한 상태
    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        len(CLASSES)
    )

    # ==========================================
    # ④ 미세 조정 (Fine-tuning, 선택 사항)
    # ==========================================

    if fine_tune:

        # 특징 추출부의 마지막 3개 모듈 동결 해제
        for param in model.features[-3:].parameters():
            param.requires_grad = True

        # 분류부 전체 동결 해제
        for param in model.classifier.parameters():
            param.requires_grad = True

    return model

def image_transform(training=False):

    # 모델 입력 이미지 크기로 변경 (224 × 224)
    operations = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    ]

    # 학습용 이미지에만 데이터 증강 적용
    if training:
        operations += [
            transforms.RandomHorizontalFlip(),  # 무작위 좌우 반전
            transforms.RandomRotation(10)        # -10~10도 무작위 회전
        ]

    operations += [
        transforms.ToTensor(),           # Tensor 변환
        transforms.Normalize(MEAN, STD)  # ImageNet 기준 정규화
    ]

    # 이미지 전처리 작업을 순서대로 묶어서 반환
    return transforms.Compose(operations)


def load_dataset(split):

    # train 또는 test 디렉터리에서 이미지 데이터 로드
    # train 데이터에만 데이터 증강 적용
    dataset = datasets.ImageFolder(
        DATA_DIR / split,
        transform=image_transform(split == 'train')
    )

    # 데이터셋 클래스와 모델의 클래스 순서 일치 여부 확인
    if dataset.classes != CLASSES:
        raise ValueError(
            f'Expected {CLASSES}, found {dataset.classes}'
        )

    return dataset

def load_model(path=MODEL_PATH):

    # 학습된 모델 파일 존재 여부 확인
    if not Path(path).is_file():
        raise SystemExit('Run python train_transfer.py first.')

    # 전이학습이 완료된 mobilenet.pth 파일 로드
    checkpoint = torch.load(
        path,
        map_location='cpu',
        weights_only=True
    )

    # 저장된 모델의 설정과 현재 설정 일치 여부 확인
    if checkpoint['classes'] != CLASSES or \
       checkpoint['image_size'] != IMAGE_SIZE or \
       checkpoint['architecture'] != 'mobilenet_v3_small':

        raise ValueError('Incompatible checkpoint')

    # MobileNetV3-Small 모델 구조 생성
    # 이미 학습한 가중치가 있으므로 ImageNet 가중치 다운로드 불필요
    model = create_model()

    # 전이학습을 통해 학습된 가중치와 편향 적용
    model.load_state_dict(checkpoint['state_dict'])

    # 평가 모드로 전환하여 반환
    return model.eval()


# 추론 시 자동 미분 및 기울기 관련 연산 비활성화
@torch.inference_mode()
def predict(model, image):

    # 이미지 RGB 변환 및 전처리
    # unsqueeze(0) : 배치 차원 추가
    x = image_transform()(image.convert('RGB')).unsqueeze(0)

    # 순전파 수행 및 Softmax를 이용한 확률 변환
    probabilities = torch.softmax(model(x), dim=1)[0]

    # 가장 높은 확률을 가진 클래스 인덱스 추출
    index = int(probabilities.argmax())

    # 예측 클래스, 신뢰도, 전체 클래스별 확률 반환
    return (
        CLASSES[index],
        float(probabilities[index]),
        probabilities.tolist()
    )


def run():
    import argparse

    # 실행 모드 및 명령행 매개변수 설정
    parser = argparse.ArgumentParser(
        description='Transfer model evaluation, image inference or game'
    )

    parser.add_argument(
        'mode',
        choices=['evaluate', 'inference', 'game']
    )

    parser.add_argument('image', nargs='?')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--threshold', type=float, default=0.7)

    args = parser.parse_args()

    # ==========================================
    # ⑤ 모델 성능 평가
    # ==========================================

    if args.mode == 'evaluate':

        # 기존 CNN 평가 프로그램 재사용
        from . import evaluate

        # 기존 모델 및 데이터 로드 함수를 전이학습용으로 교체
        evaluate.load_model = load_model
        evaluate.load_dataset = load_dataset

        # 성능 평가 실행
        evaluate.run()

    # ==========================================
    # 이미지 분류 추론
    # ==========================================

    elif args.mode == 'inference':

        from PIL import Image

        if not args.image:
            parser.error('Provide an image path')

        # 이미지 파일을 불러와 분류 수행
        with Image.open(args.image) as image:
            label, confidence, probabilities = predict(load_model(), image)

        print(f'Prediction: {label} ({confidence:.2%})')

        # 클래스별 예측 확률 출력
        for name, probability in zip(CLASSES, probabilities):
            print(f'{name}: {probability:.2%}')

    # ==========================================
    # 실시간 가위바위보 게임
    # ==========================================

    else:
        from . import game
        import sys

        # 기존 CNN 게임의 모델 로드 및 예측 함수 교체
        game.load_model = load_model
        game.predict = predict

        # 기존 게임 프로그램에 실행 매개변수 전달
        sys.argv = [
            sys.argv[0],
            '--camera', str(args.camera),
            '--threshold', str(args.threshold)
        ]

        # 게임 실행
        game.run()


if __name__ == '__main__':
    run()
