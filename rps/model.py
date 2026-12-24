
import torch.nn as nn

IMAGE_SIZE = 64
CLASSES = ['paper', 'rock', 'scissors']

class SimpleCNN(nn.Module) :
    
    def __init__(self) :
        super().__init__()
        self.features = nn.Sequential (
            nn.Conv2d(3, 16, 3, padding = 1),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding = 1),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding = 1),
            nn.ReLU(), nn.MaxPool2d(2)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8 , 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 3)
        )
        
    def forward(self, x) :
        x = self.features(x)
        return self.classifier(x)        