
from pathlib import Path
import torch
from torchvision import datasets, transforms
from rps.model import SimpleCNN, IMAGE_SIZE, CLASSES

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'dataset' / 'processed'
MODEL_PATH = ROOT / 'models' / 'model.pth'


def image_transform(training=False):
    operations = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if training:
        operations += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
    operations += [transforms.ToTensor()]
    return transforms.Compose(operations)


def load_dataset(split):
    path = DATA_DIR / split
    try:
        dataset = datasets.ImageFolder(path, transform=image_transform(split == 'train'))
    except (FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(f'Add images to every class folder in {path}: {exc}') from exc
    if dataset.classes != CLASSES:
        raise SystemExit(f'Expected classes {CLASSES}, found {dataset.classes}')
    return dataset


def load_model(path=MODEL_PATH):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f'Model not found: {path}. Run python train.py first.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['classes'] != CLASSES or checkpoint['image_size'] != IMAGE_SIZE:
        raise ValueError('Checkpoint does not match this model configuration.')
    model = SimpleCNN()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model


@torch.inference_mode()
def predict(model, image):
    x = image_transform()(image.convert('RGB')).unsqueeze(0)
    probabilities = torch.softmax(model(x), dim=1)[0]
    index = int(probabilities.argmax())
    return CLASSES[index], float(probabilities[index]), probabilities.tolist()
