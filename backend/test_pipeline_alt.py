from pathlib import Path
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_NAME = "cyrillic-trocr/trocr-handwritten-cyrillic"

BASE_DIR = Path(__file__).resolve().parent
CROPS_DIR = BASE_DIR / "test_outputs" / "trocr_crops"

print("Загружаем процессор...")
processor = TrOCRProcessor.from_pretrained(MODEL_NAME)

print("Загружаем модель...")
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
model.eval()

print("Начинаем распознавание...")

images = sorted(CROPS_DIR.glob("line_*.jpg"))

with torch.no_grad():
    for i, image_path in enumerate(images, start=1):
        image = Image.open(image_path).convert("RGB")

        pixel_values = processor(
            images=image,
            return_tensors="pt"
        ).pixel_values

        generated_ids = model.generate(
            pixel_values,
            num_beams=4,
            no_repeat_ngram_size=0,
            max_length=128
        )

        text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        print(f"{i:02d}. {text}")

print("Распознавание завершено!")