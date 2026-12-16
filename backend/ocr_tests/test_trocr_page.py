
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


MODEL_NAME = "kazars24/trocr-base-handwritten-ru"


def main():
    if len(sys.argv) < 2:
        print("Укажи путь к изображению")
        return

    image_path = Path(sys.argv[1])

    if not image_path.exists():
        print(f"Файл не найден: {image_path}")
        return

    print("Загружаем TrOCR...")

    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    model.eval()

    print("Модель загружена. Распознаём изображение...")

    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(
        images=image,
        return_tensors="pt"
    ).pixel_values

    with torch.no_grad():
        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=256
        )

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    output_path = image_path.with_suffix(".trocr.txt")
    output_path.write_text(text, encoding="utf-8")

    print("\nРЕЗУЛЬТАТ:")
    print(text)
    print(f"\nСохранено: {output_path}")


if __name__ == "__main__":
    main()
