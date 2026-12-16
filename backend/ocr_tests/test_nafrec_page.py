import sys
import multiprocessing
from pathlib import Path
from nafrec import NAFRec


BASE_DIR = Path(__file__).resolve().parent / "models"

DETECTOR = BASE_DIR / "detector" / "checkpoint_best_total.pth"
RECOGNIZER = BASE_DIR / "cyrillic"


def main():
    if len(sys.argv) < 2:
        print("backend/test_images/page_test.jpg")
        sys.exit(1)

    image_path = Path(sys.argv[1])

    if not image_path.exists():
        print(f"Файл не найден: {image_path}")
        sys.exit(1)

    print("Запускаем NAFRec...")

    with NAFRec(
        detection_model_path=str(DETECTOR),
        cyrillic_recognition_model_path=str(RECOGNIZER),
        cyrillic_processor_path=str(RECOGNIZER),
        device="cpu",
        cpu_processes=2
    ) as rec:

        result = rec.process(str(image_path))

        print("Путь к изображению:", image_path.resolve())
        print("Размер изображения:", image_path.stat().st_size, "байт")
        print("Результат детекции:", result)

        if result is None:
            print("Текстовые строки не обнаружены")
            return

        page, xml_input = result

        all_lines = []

        for region in page["regions"]:
            for line in region["lines"]:
                text = line["text"]
                confidence = line["conf"]

                print(f"{confidence:.3f} | {text}")
                all_lines.append(text)

        output = "\n".join(all_lines)

        output_path = image_path.with_suffix(".nafrec.txt")
        output_path.write_text(output, encoding="utf-8")

        print("\nРЕЗУЛЬТАТ:")
        print(output)
        print(f"\nСохранено: {output_path}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()