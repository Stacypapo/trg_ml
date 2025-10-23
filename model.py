import torch
import torch.nn as nn
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Параметры
image_size = (900, 1600)
num_points = 22
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Определение модели (должно совпадать с обученной моделью)
class CNNModel(nn.Module):
    def __init__(self, num_points):
        super(CNNModel, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (900 // 16) * (1600 // 16), 256), nn.ReLU(),
            nn.Linear(256, num_points * 2 + 1)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


def preprocess_image(image_path):
    # Исправленный способ загрузки изображения с поддержкой кириллицы
    with open(image_path, 'rb') as f:
        bytes = bytearray(f.read())
    numpyarray = np.asarray(bytes, dtype=np.uint8)
    image = cv2.imdecode(numpyarray, cv2.IMREAD_GRAYSCALE)  # Загружаем как ЧБ

    if image is None:
        raise ValueError(f"Не удалось загрузить изображение по пути: {image_path}")

    image = cv2.resize(image, (image_size[1], image_size[0]))  # Изменяем размер
    image = image.astype(np.float32) / 255.0  # Нормализация
    image = np.expand_dims(image, axis=0)  # Добавляем канал
    image = np.expand_dims(image, axis=0)  # Добавляем batch размерности
    return torch.tensor(image, dtype=torch.float32).to(device)


def predict_coordinates(image_path, model):
    image_tensor = preprocess_image(image_path)
    with torch.no_grad():
        output = model(image_tensor).cpu().numpy().flatten()[:-1]  # Получаем координаты
        scale = model(image_tensor).cpu().numpy().flatten()[-1]
    return output.reshape(num_points, 2), scale  # Преобразуем в (19, 2)


# Загрузка истинных координат из CSV файла
def load_true_coordinates(csv_path):
    df = pd.read_csv(csv_path)
    true_coordinates = df.to_numpy().reshape(num_points, 2)
    return true_coordinates


# Визуализация изображения с нанесенными точками
def visualize_results(image_path, true_coordinates, predicted_coordinates):
    # Исправленный способ загрузки изображения для визуализации
    with open(image_path, 'rb') as f:
        bytes = bytearray(f.read())
    numpyarray = np.asarray(bytes, dtype=np.uint8)
    image = cv2.imdecode(numpyarray, cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (image_size[1], image_size[0]))

    plt.figure(figsize=(10, 5))
    plt.imshow(image, cmap='gray')

    # Истинные точки (круги, серые с белой обводкой)
    plt.scatter(true_coordinates[:, 0], true_coordinates[:, 1], c='black', edgecolor='gray', marker='o',
                label='Истинные точки', s=60)

    # Предсказанные точки (треугольники, серые с белой обводкой)
    plt.scatter(predicted_coordinates[:, 0], predicted_coordinates[:, 1], c='gray', edgecolor='white', marker='^',
                label='Предсказанные точки', s=40)

    plt.legend()
    plt.title("Сравнение истинных и предсказанных точек")
    plt.show()


def plot_scatter_comparison(true_coordinates, predicted_coordinates):
    plt.figure(figsize=(6, 6))
    plt.scatter(true_coordinates[:, 0], true_coordinates[:, 1], c='green', label='Заявленные точки', s=50)
    plt.scatter(predicted_coordinates[:, 0], predicted_coordinates[:, 1], c='red', label='Предсказанные точки', s=30)
    plt.xlabel("X координата")
    plt.ylabel("Y координата")
    plt.legend()
    plt.title("Scatter-график сравнения координат")
    plt.grid()
    plt.gca().invert_yaxis()
    plt.show()


def startup(modelname, image_path):
    # Инициализация и загрузка весов
    model = CNNModel(num_points).to(device)
    model.load_state_dict(torch.load(modelname, map_location=device))
    model.eval()
    predicted_points,scale = predict_coordinates(image_path, model)
    return predicted_points,scale


