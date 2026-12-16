import cv2
import numpy as np
from pathlib import Path

image_path = Path(__file__).parent / "test_images" / "1page_test.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(image_path)

# Переводим изображение в HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Выделяем тёмные малонасыщенные пиксели (чёрный почерк)
mask = cv2.inRange(
    hsv,
    np.array([0, 0, 0]),
    np.array([180, 100, 150])
)

# Считаем количество пикселей почерка в каждой строке изображения
# Считаем плотность тёмных пикселей по строкам
projection = np.sum(mask > 0, axis=1)



# Сглаживаем проекцию
projection = np.convolve(
    projection,
    np.ones(9) / 9,
    mode="same"
)

# Ищем локальные участки с высокой плотностью
# Локальный порог для каждой части страницы
window = 101

local_mean = np.convolve(
    projection,
    np.ones(window) / window,
    mode="same"
)

active = projection > (local_mean * 1.15)

# Находим непрерывные области
regions = []
start = None

for y, value in enumerate(active):
    if value and start is None:
        start = y
    elif not value and start is not None:
        if y - start >= 12:
            regions.append((start, y))
        start = None

if start is not None and len(active) - start >= 12:
    regions.append((start, len(active)))
# Объединяем соседние активные участки
regions = []
start = None

for y, value in enumerate(active):
    if value and start is None:
        start = y
    elif not value and start is not None:
        if y - start >= 5:
            regions.append((start, y))
        start = None

if start is not None and len(active) - start >= 5:
    regions.append((start, len(active)))

# Рисуем найденные области
result = image.copy()

for y1, y2 in regions:
    cv2.rectangle(
        result,
        (0, y1),
        (image.shape[1] - 1, y2),
        (0, 255, 0),
        2
    )

output_path = Path(__file__).parent / "line_detection_result.jpg"
cv2.imwrite(str(output_path), result)

print("Найдено строк:", len(regions))
print("Результат:", output_path)