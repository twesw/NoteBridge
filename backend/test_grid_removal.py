import cv2
from pathlib import Path

image_path = Path(__file__).parent / "test_images" / "1page_test.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(image_path)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Бинаризация: текст и линии становятся чёрными
binary = cv2.threshold(
    gray,
    180,
    255,
    cv2.THRESH_BINARY_INV
)[1]

# Поиск горизонтальных линий сетки
horizontal_kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (max(20, image.shape[1] // 20), 1)
)

horizontal = cv2.morphologyEx(
    binary,
    cv2.MORPH_OPEN,
    horizontal_kernel
)

# Поиск вертикальных линий сетки
vertical_kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (1, max(20, image.shape[0] // 20))
)

vertical = cv2.morphologyEx(
    binary,
    cv2.MORPH_OPEN,
    vertical_kernel
)

# Удаление найденной сетки
grid = cv2.bitwise_or(horizontal, vertical)
cleaned = cv2.subtract(binary, grid)

# Возвращаем привычные чёрные буквы на белом фоне
cleaned = cv2.bitwise_not(cleaned)

output_path = Path(__file__).parent / "grid_removed.jpg"
cv2.imwrite(str(output_path), cleaned)

print("Готово! Результат:", output_path)