from pathlib import Path
from paddleocr import PaddleOCR

# Пути к файлам
BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "test_images" / "2page_test.jpg"
OUTPUT_DIR = BASE_DIR / "test_outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Создаём OCR
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False,
    engine="paddle"
)
# Распознаём страницу
results = ocr.predict(str(IMAGE_PATH))

# Выводим и сохраняем результаты
for i, result in enumerate(results, start=1):
    print(f"\n--- Результат {i} ---")
    result.print()

    result.save_to_img(save_path=str(OUTPUT_DIR))
    result.save_to_json(save_path=str(OUTPUT_DIR))

print(f"\nРезультаты сохранены в: {OUTPUT_DIR}")