"""Train a pretrained MobileNetV3-Small on the existing train dataset."""
import argparse
import random
import torch

from torch import nn
from torch.utils.data import DataLoader

from .model_transfer import (
    create_model,
    load_dataset,
    MODEL_PATH,
    CLASSES,
    IMAGE_SIZE
)


def run():

    # ==========================================
    # 1. 학습 하이퍼파라미터 설정
    # ==========================================

    parser = argparse.ArgumentParser()

    # 전체 학습 데이터 반복 학습 횟수
    parser.add_argument('--epochs', type=int, default=20)

    # 한 번의 가중치 업데이트에 사용할 이미지 개수
    parser.add_argument('--batch-size', type=int, default=16)

    # 학습률 (Learning Rate)
    parser.add_argument('--lr', type=float, default=None)

    # 미세 조정(Fine-tuning) 여부
    parser.add_argument('--fine-tune', action='store_true')

    args = parser.parse_args()

    # 일반 전이학습 : 0.001
    # 미세 조정     : 0.0001
    # 기존 학습 결과를 크게 변경하지 않도록 낮은 학습률 적용
    lr = args.lr if args.lr is not None else (
        0.0001 if args.fine_tune else 0.001
    )

    # 하이퍼파라미터 유효성 검사
    if min(args.epochs, args.batch_size, lr) <= 0:
        parser.error('epochs, batch-size and lr must be positive')

    # 학습 결과의 재현성을 위한 난수 시드 고정
    random.seed(42)
    torch.manual_seed(42)


    # ==========================================
    # 2. 학습 데이터셋 준비
    # ==========================================

    # model_transfer.py의 load_dataset() 호출
    # 이미지 전처리 및 데이터 증강 적용
    train = DataLoader(
        load_dataset('train'),
        batch_size=args.batch_size,
        shuffle=True,       # 매 Epoch마다 데이터 순서 섞기
        num_workers=0       # 별도의 데이터 로딩 프로세스 사용 안 함
    )


    # ==========================================
    # 3. 전이학습 모델 생성
    # ==========================================

    if args.fine_tune:

        # --------------------------------------
        # 미세 조정 (Fine-tuning)
        # --------------------------------------

        from model_transfer import load_model

        # 이전에 전이학습한 mobilenet.pth 모델 로드
        previous = load_model()

        # 특징 추출부의 마지막 3개 모듈 및
        # 분류부 전체를 학습 가능한 상태로 설정
        model = create_model(fine_tune=True)

        # 이전 학습에서 저장한 가중치와 편향 적용
        model.load_state_dict(previous.state_dict())

    else:

        # --------------------------------------
        # 기본 전이학습 (Feature Extraction)
        # --------------------------------------

        # ImageNet으로 사전 학습된 MobileNetV3-Small 로드
        # 기존 모델의 모든 파라미터 동결
        # 최종 출력 계층 교체 (1000개 → 3개)
        # 새롭게 교체한 출력 계층만 학습 가능
        model = create_model(pretrained=True)


    # ==========================================
    # 4. 손실 함수 및 최적화 알고리즘 설정
    # ==========================================

    # 다중 클래스 분류를 위한 교차 엔트로피 손실 함수
    criterion = nn.CrossEntropyLoss()

    # Adam 최적화 알고리즘 사용
    # requires_grad=True인 파라미터만 최적화 대상으로 설정
    # 동결된 가중치와 편향은 수정하지 않음
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )


    # ==========================================
    # 5. 모델 학습
    # ==========================================

    for epoch in range(1, args.epochs + 1):

        # 전체 모델을 평가 모드로 전환
        # BatchNorm의 이동 평균 및 분산 업데이트 방지
        # Dropout 비활성화
        # eval() 상태에서도 역전파 및 파라미터 수정 가능
        model.eval()

        if args.fine_tune:

            # 특징 추출부 마지막 3개 모듈을 학습 모드로 전환
            model.features[-3:].train()

            # BatchNorm은 평가 모드 유지
            # 기존에 학습된 이동 평균 및 분산 유지
            for module in model.features.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

            # 분류부 전체를 학습 모드로 전환
            # Dropout 활성화
            model.classifier.train()


        # Epoch별 손실 및 정확도 계산을 위한 변수
        total_loss = correct = total = 0


        # ======================================
        # 배치 단위 반복 학습
        # ======================================

        for images, labels in train:

            # 이전 배치에서 계산된 기울기 초기화
            optimizer.zero_grad()


            # ----------------------------------
            # ① 순전파 (Forward Propagation)
            # ----------------------------------

            # 특징 추출 및 클래스별 예측 점수 계산
            logits = model(images)


            # ----------------------------------
            # ② 손실 계산 (Loss Calculation)
            # ----------------------------------

            # 예측값과 실제 정답을 비교하여 손실 계산
            loss = criterion(logits, labels)


            # ----------------------------------
            # ③ 역전파 (Backpropagation)
            # ----------------------------------

            # 손실을 줄이기 위한 각 파라미터의 기울기 계산
            # requires_grad=True인 파라미터의 기울기 계산
            loss.backward()


            # ----------------------------------
            # ④ 최적화 (Optimization)
            # ----------------------------------

            # 계산된 기울기를 바탕으로 가중치와 편향 수정
            optimizer.step()


            # ----------------------------------
            # 학습 손실 및 정확도 집계
            # ----------------------------------

            # 배치 평균 손실 × 현재 배치 이미지 개수
            total_loss += loss.item() * labels.size(0)

            # 가장 높은 예측 점수를 가진 클래스와
            # 실제 정답이 일치하는 이미지 개수
            correct += (logits.argmax(1) == labels).sum().item()

            # 전체 학습 이미지 개수 누적
            total += labels.size(0)


        # Epoch별 평균 손실 및 정확도 출력
        print(
            f'Epoch {epoch:02d}/{args.epochs} | '
            f'loss={total_loss/total:.4f} '
            f'acc={correct/total:.2%}',
            flush=True
        )


    # ==========================================
    # 6. 학습된 모델 저장
    # ==========================================

    # 모델 저장 디렉터리가 없으면 생성
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 학습된 파라미터 및 모델 관련 정보 저장
    torch.save({
        'state_dict': model.state_dict(),       # 가중치, 편향 및 버퍼
        'classes': CLASSES,                    # 분류 클래스 목록
        'image_size': IMAGE_SIZE,              # 입력 이미지 크기
        'architecture': 'mobilenet_v3_small'   # 모델 구조 식별 정보
    }, MODEL_PATH)

    print(f'Saved: {MODEL_PATH}')


if __name__ == '__main__':
    run()