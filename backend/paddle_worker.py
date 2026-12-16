import sys
import json
from paddleocr import PaddleOCR

def main():
    image_path = sys.argv[1]

    ocr = PaddleOCR(
        lang="ru",
        ocr_version="PP-OCRv5",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
        engine="paddle"
    )

    results = ocr.predict(image_path)
    for result in results:
        result.print()

    output = []

    for result in results:
        data = result.json
        if callable(data):
            data = data()

        output.append(data)

    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()