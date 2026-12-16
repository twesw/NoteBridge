import json
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "test_images" / "2page_test.jpg"
JSON_PATH = BASE_DIR / "test_outputs" / "2page_test_res.json"
OUTPUT_DIR = BASE_DIR / "test_outputs" / "trocr_crops"

OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "Kansallisarkisto/cyrillic-large-handwritten"

print("Загружаем TrOCR...")
processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
model.eval()

print("Загружаем результаты PaddleOCR...")
with open(JSON_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

image = Image.open(IMAGE_PATH).convert("RGB")
width, height = image.size

boxes = data["rec_boxes"]

print(f"Найдено областей: {len(boxes)}")
print("Начинаем распознавание...\n")

with torch.no_grad():
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)

        # Небольшие отступы вокруг текста
        padding = 10
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(width, x2 + padding)
        y2 = min(height, y2 + padding)

        crop = image.crop((x1, y1, x2, y2))
        crop.save(OUTPUT_DIR / f"line_{i + 1:02d}.jpg")

        pixel_values = processor(
            images=crop,
            return_tensors="pt"
        ).pixel_values

        generated_ids = model.generate(pixel_values)
        text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        print(f"{i + 1:02d}. {text}")

print("\nРаспознавание завершено!")