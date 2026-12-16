import cv2
from pathlib import Path

image_path = Path(__file__).parent / "test_images" / "page_test.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Не удалось открыть: {image_path}")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

binary = cv2.adaptiveThreshold(
    gray,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    31,
    15
)

# Объединяем символы одной строки
kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (15, 1)
)

dilated = cv2.dilate(binary, kernel, iterations=1)

contours, _ = cv2.findContours(
    dilated,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = image.copy()

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)

    if w > 30 and h > 8:
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)

cv2.imwrite(str(Path(__file__).parent / "segmentation_result.jpg"), result)

print(f"Найдено областей: {len(contours)}")
print("Результат сохранён в segmentation_result.jpg")