import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR

# Пути к данным
data_dir = "augmentedd"
num_samples = 145
image_size = (900, 1600)
num_points = 22

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Класс Dataset для PyTorch
class XRayDataset(Dataset):
    def __init__(self, data_dir, num_samples):
        self.images = []
        self.coordinates = []

        for i in range(1, num_samples + 1):
            img_path = os.path.join(data_dir, f"augmented_{i}", f"image.png")
            csv_path = os.path.join(data_dir, f"augmented_{i}", "coordinates.csv")

            if os.path.exists(img_path) and os.path.exists(csv_path):
                image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                image = image.astype(np.float16) / 255.0
                image = np.expand_dims(image, axis=0)

                df = pd.read_csv(csv_path)
                if df.iloc[-1]['x'] == 'scale':
                    pixel_per_mm = float(df.iloc[-1]['y'])
                    df = df.iloc[:-1]
                else:
                    pixel_per_mm = 0.0

                coords = df[["x", "y"]].astype(float).values.flatten()
                coords = np.append(coords, pixel_per_mm)

                self.images.append(image)
                self.coordinates.append(coords)

        self.images = torch.tensor(self.images, dtype=torch.float32)
        self.coordinates = torch.tensor(self.coordinates, dtype=torch.float32)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.coordinates[idx]



dataset = XRayDataset(data_dir, num_samples)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = x.mean(dim=(2, 3))
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class CNNModelAttention(nn.Module):
    def __init__(self, num_points):
        super(CNNModelAttention, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.AvgPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.AvgPool2d(2)
        )
        self.attention = SEBlock(32)
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AvgPool2d(2)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (900 // 16) * (1600 // 16), 256), nn.ReLU(),
            nn.Linear(256, num_points * 2 + 1)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.attention(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.fc_layers(x)
        return x



model = CNNModelAttention(num_points).to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
criterion = nn.SmoothL1Loss()
scheduler = StepLR(optimizer, step_size=5, gamma=0.1)

# Обучение модели
num_epochs = 18
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0
    for images, coords in dataloader:
        images, coords = images.to(device), coords.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, coords)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    scheduler.step()
    print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss / len(dataloader):.4f}")

# Сохранение модели
torch.save(model.state_dict(), "AttentionCNN.pth")
print("Модель сохранена!")