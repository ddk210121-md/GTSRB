from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

from src.preprocessing import preprocess_image


class TrafficSignDataset(Dataset):
    def __init__(self, table, data_dir, transform=None):
        self.table = table.reset_index(drop=True).copy()
        self.data_dir = Path(data_dir)
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]

        # Общая предобработка этапа 02: RGB, 32×32, float32, [0, 1].
        image = preprocess_image(self.data_dir / row["Path"])
        image = torch.from_numpy(image).permute(2, 0, 1).contiguous()

        if self.transform is not None:
            image = self.transform(image)

        label = int(row["ClassId"])
        return image, label


class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, images):
        return self.classifier(self.features(images))