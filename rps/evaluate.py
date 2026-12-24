
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .common import load_model, load_dataset
from rps.model import CLASSES


@torch.inference_mode()
def run():
    model = load_model()
    loader = DataLoader(load_dataset('test'), batch_size=32, num_workers=0)
    criterion = nn.CrossEntropyLoss(reduction='sum')
    matrix = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.int64)
    total_loss = 0.0
    for images, labels in loader:
        logits = model(images)
        total_loss += criterion(logits, labels).item()
        for actual, predicted in zip(labels.tolist(), logits.argmax(1).tolist()):
            matrix[actual, predicted] += 1
    total = matrix.sum().item()
    print(f'Test loss: {total_loss / total:.4f}')
    print(f'Test accuracy: {matrix.trace().item() / total:.2%}')
    print('Confusion matrix (rows: actual, columns: predicted)')
    print(' ' * 12 + ''.join(f'{c:>12}' for c in CLASSES))
    for name, row in zip(CLASSES, matrix.tolist()):
        print(f'{name:>12}' + ''.join(f'{n:>12}' for n in row))


if __name__ == '__main__':
    run()
