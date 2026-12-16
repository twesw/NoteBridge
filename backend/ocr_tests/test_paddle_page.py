import sys
from pathlib import Path
from paddleocr import PaddleOCR

if len(sys.argv) < 2:
    print("backend/test_images/page_test.jpg")
    sys.exit(1)

image_path = sys.argv[1]

ocr = PaddleOCR(
    lang="ru",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False,
    engine="paddle"
)

results = ocr.predict(image_path)

all_text = []

for result in results:
    data = result.json

    if callable(data):
        data = data()

    res = data.get("res", {})
    lines = res.get("rec_texts", [])
    scores = res.get("rec_scores", [])

    for line, score in zip(lines, scores):
        print(f"{score:.3f} | {line}")
        all_text.append(line)

output = "\n".join(all_text)

output_path = Path(image_path).with_suffix(".paddle.txt")
output_path.write_text(output, encoding="utf-8")

print("\nРЕЗУЛЬТАТ:")
print(output)
print(f"\nСохранено: {output_path}")