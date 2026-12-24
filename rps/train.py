
import argparse
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from rps.model import SimpleCNN, CLASSES, IMAGE_SIZE
from .common import load_dataset, MODEL_PATH


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            if training:
                optimizer.zero_grad()
            logits = model(images)                   # 1. Forward
            loss = criterion(logits, labels)         # 2. Loss
            if training:
                loss.backward()                      # 3. Backpropagation
                optimizer.step()                     # 4. Update weights
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error('epochs, batch-size and lr must be positive')
    random.seed(42)
    torch.manual_seed(42)
    train = DataLoader(load_dataset('train'), batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):

        tl, ta = run_epoch(model, train, criterion, optimizer)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss={tl:.4f} acc={ta:.2%}"
        )

    # 전체 학습 완료 후 모델 저장
    torch.save({
        'state_dict': model.state_dict(),
        'classes': CLASSES,
        'image_size': IMAGE_SIZE
    }, MODEL_PATH)

    print(f"Saved model: {MODEL_PATH}")


if __name__ == '__main__':
    run()
