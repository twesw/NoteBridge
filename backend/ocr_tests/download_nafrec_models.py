from pathlib import Path
from huggingface_hub import snapshot_download

BASE_DIR = Path(__file__).resolve().parent / "models"

BASE_DIR.mkdir(parents=True, exist_ok=True)

print("Скачиваем детектор строк...")

snapshot_download(
    repo_id="Kansallisarkisto/rfdetr-textline-textregion-detection-2xl",
    local_dir=str(BASE_DIR / "detector")
)

print("Скачиваем русскую HTR-модель...")

snapshot_download(
    repo_id="Kansallisarkisto/cyrillic-large-handwritten",
    local_dir=str(BASE_DIR / "cyrillic")
)

print("Загрузка завершена!")