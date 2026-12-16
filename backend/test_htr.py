from pathlib import Path
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_NAME = "Kansallisarkisto/cyrillic-large-handwritten"

print("Загружаем процессор...")
processor = TrOCRProcessor.from_pretrained(MODEL_NAME)

print("Загружаем модель...")
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

model.eval()

print("Модель успешно загружена!")

print("Начинаем распознавание...")

image_path = Path(__file__).parent / "test_images" / "page_test.jpg"

image = Image.open(image_path).convert("RGB")

pixel_values = processor(
    images=image,
    return_tensors="pt"
).pixel_values

with torch.inference_mode():
    generated_ids = model.generate(pixel_values)

recognized_text = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True
)[0]

print("Результат распознавания:")
print(recognized_text)