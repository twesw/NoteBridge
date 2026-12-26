
import asyncio
import base64
import json
import re
import traceback
import urllib.request
import urllib.error
import uuid

from collections import Counter
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

try:
    from backend.assistant import (
        AssistantRequest,
        AssistantResponse,
        OllamaError,
        AssistantResponseError,
        answer_question,
    )
except ImportError:
    from assistant import (
        AssistantRequest,
        AssistantResponse,
        OllamaError,
        AssistantResponseError,
        answer_question,
    )


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"
DATA_DIR = BASE_DIR / "data"

MATERIALS_DIR = DATA_DIR / "materials"
PHOTOS_DIR = DATA_DIR / "photos"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MATERIALS_DIR.mkdir(parents=True, exist_ok=True)
PHOTOS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# APP
# =========================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/uploads",
    StaticFiles(directory=str(UPLOAD_DIR)),
    name="uploads"
)

print("NOTEBRIDGE VERSION 2026-12-16", flush=True)


# =========================================================
# MODELS
# =========================================================

class MaterialCreate(BaseModel):
    title: str
    subject: str
    period: str = ""
    text: str
    recognized_text: str = ""
    photo_ids: list[str] = Field(default_factory=list)


class MaterialUpdate(BaseModel):
    title: str
    subject: str
    period: str = ""
    text: str
    recognized_text: str = ""
    photo_ids: list[str] = Field(default_factory=list)


# =========================================================
# OLLAMA SETTINGS
# =========================================================

OLLAMA_URL = "http://localhost:11434/api/generate"

VISION_MODEL = "qwen2.5vl:7b"
TEXT_MODEL = "qwen2.5vl:7b"


# =========================================================
# OLLAMA REQUEST
# =========================================================

def ollama_request(payload):
    """Отправляет запрос в Ollama и возвращает JSON-ответ."""

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(
            payload,
            ensure_ascii=False
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=300
        ) as response:
            raw_body = response.read().decode("utf-8")

    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama вернула HTTP {e.code}: {error_body} "
            f"(endpoint: {OLLAMA_URL})"
        ) from e

    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Не удалось подключиться к Ollama: {e}"
        ) from e

    if not raw_body.strip():
        raise RuntimeError("Ollama вернула пустой HTTP-ответ")

    try:
        result = json.loads(raw_body)

    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Ollama вернула некорректный HTTP JSON: {raw_body[:500]}"
        ) from e

    if not isinstance(result, dict):
        raise RuntimeError(
            "Неожиданный формат HTTP-ответа Ollama"
        )

    return result


# =========================================================
# STAGE 1: HANDWRITTEN OCR
# =========================================================
def run_qwen_ocr(image_path):

    with open(image_path, "rb") as image_file:
        image_base64 = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    prompt = """
Ты — система распознавания рукописных учебных материалов.

Твоя задача — максимально точно перенести содержимое
изображения в текстовый формат.

ГЛАВНОЕ ПРАВИЛО:
СНАЧАЛА определи визуальную структуру документа,
ЗАТЕМ распознавай текст.

1. СОХРАНЕНИЕ СТРУКТУРЫ

Определи, какие элементы присутствуют на изображении:
- заголовки;
- обычный текст;
- списки;
- таблицы;
- математические и физические формулы.

Сохраняй исходный порядок элементов.

2. ОСОБОЕ ВНИМАНИЕ ТАБЛИЦАМ

Если на изображении есть таблица:

- распознавай её как таблицу, а не как список;
- определи количество строк и столбцов;
- учитывай расположение текста по горизонтали и вертикали;
- сохраняй соответствие содержимого каждой ячейке;
- не объединяй содержимое разных столбцов;
- не переставляй строки и столбцы;
- сохраняй пустые ячейки, если они различимы.

Представляй таблицу в формате Markdown.

Если у таблицы нет заголовков, используй технические
названия столбцов: Столбец 1, Столбец 2 и так далее.
Не добавляй выдуманные значения в ячейки.

Пример:

| Столбец 1 | Столбец 2 |
|---|---|
| Значение A | Значение B |
| Значение C | Значение D |

Если структура таблицы неразборчива,
не превращай её содержимое в выдуманную таблицу.

3. ФОРМУЛЫ

Особенно внимательно распознавай:
- дроби;
- степени и индексы;
- греческие буквы;
- математические символы;
- физические обозначения;
- знаки операций.

Не заменяй похожие символы догадками.

4. ТОЧНОСТЬ

- Не исправляй содержание.
- Не пересказывай текст.
- Не сокращай записи.
- Не дополняй отсутствующую информацию.
- Не исправляй ошибки автора.
- Нечитаемые фрагменты не угадывай.
- Не повторяй распознанный текст.

Верни только распознанное содержимое.
Без вступления, пояснений и комментариев.
"""

    payload = {
        "model": VISION_MODEL,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 4096,
            "repeat_penalty": 1.05
        }
    }

    result = ollama_request(payload)

    recognized_text = result.get("response", "")

    if not isinstance(recognized_text, str):
        raise RuntimeError(
            "Vision-модель вернула ответ неожиданного типа"
        )

    if not recognized_text.strip():
        raise RuntimeError(
            "Vision-модель вернула пустой текст"
        )

    print(
        "VISION OCR RAW:",
        recognized_text[:4000],
        flush=True
    )

    return recognized_text.strip()


# =========================================================
# OCR QUALITY CHECK
# =========================================================

OCR_PROMPT_INSTRUCTION_PHRASES = (
    "ты — система распознавания рукописных учебных материалов",
    "главное правило",
    "сначала определи визуальную структуру",
    "сохраняй исходный порядок элементов",
    "особое внимание таблицам",
    "если на изображении есть таблица",
    "не исправляй содержание",
    "не пересказывай текст",
    "не сокращай записи",
    "верни только распознанное содержимое",
    "без вступления, пояснений и комментариев",
    "не заменяй похожие символы догадками",
    "не добавляй выдуманные значения",
)

OCR_SERVICE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"к\s+сожалению[,\s]+(?:я|модель|но)\b[^.!?\n]{0,160}",
        r"(?:я\s+)?не\s+могу\s+(?:распознать|прочитать|разобрать|увидеть|определить|обработать)[^.!?\n]{0,160}",
        r"я\s+не\s+могу\s+помочь[^.!?\n]{0,160}",
        r"(?:на\s+)?(?:изображении|фото|фотографии|снимке)\s+(?:нет|не\s+видно|отсутствует)\s+(?:текста|содержимого|записей|рукописного\s+текста)",
        r"изображение\s+не\s+(?:загружено|прикреплено|получено|отображается)",
        r"не\s+вижу\s+(?:изображени|картинк|фото)",
        r"не\s+вижу\s+(?:текста|записей)\s+на\s+(?:изображении|фото)",
        r"на\s+(?:изображении|фото|фотографии|снимке)\s+(?:представлен|изображен|показан|запечатлен)[^.!?\n]{0,160}",
        r"(?:данное|это)\s+изображение\s+(?:содержит|показывает|представляет)[^.!?\n]{0,160}",
        r"я\s+вижу\s+на\s+(?:изображении|фото|фотографии|снимке)[^.!?\n]{0,160}",
        r"(?:предоставьте|прикрепите|загрузите)\s+(?:более\s+четкое\s+|четкое\s+)?(?:изображение|фото|картинку|снимок)",
        r"пожалуйста[,\s]+(?:загрузите|предоставьте|прикрепите)[^.!?\n]{0,100}",
        r"я\s+не\s+имею\s+доступа\s+к\s+(?:изображению|фото)",
        r"я\s*[-—]?\s*(?:искусственный\s+интеллект|языковая\s+модель|ии|ai)\b",
        r"как\s+(?:ии|ai|языковая\s+модель)[,\s]",
        r"вот\s+(?:распознанный|извлеченный)\s+текст[^.!?\n]{0,60}",
        r"результат\s+распознавания\s*:",
        r"надеюсь[,\s]+это\s+поможет",
        r"если\s+вам\s+(?:нужна|потребуется)\s+помощь[^.!?\n]{0,100}",
        r"\bi\s+(?:cannot|can't)\s+(?:read|recognize|recognise|see|process)\b[^.!?\n]{0,120}",
        r"\bi\s+am\s+unable\s+to\b[^.!?\n]{0,120}",
        r"\bas\s+an?\s+(?:ai|language\s+model)\b",
        r"\bplease\s+(?:provide|upload|attach)\b[^.!?\n]{0,120}",
        r"\bi\s+do\s+not\s+have\s+access\s+to\s+the\s+image\b",
        r"\bno\s+text\s+(?:is\s+)?(?:visible|found)\b",
        r"\bi['’]m\s+sorry\b[^.!?\n]{0,120}",
    )
)


def _normalize_ocr_line(line):
    line = line.lower().replace("ё", "е")
    line = re.sub(r"[`*_~#>|]+", " ", line)
    line = re.sub(r"\s+", " ", line)
    return line.strip(" .,:;!?-—–")


def _merge_text_spans(spans):
    merged = []

    for start, end in sorted(spans):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    return merged


def check_ocr_quality(recognized_text, image_path=None):
    """
    Базовая диагностика результата OCR.

    Функция не меняет распознанный текст, а возвращает структурированный
    статус: ok, warning или failed.
    """

    if not isinstance(recognized_text, str) or not recognized_text.strip():
        return {
            "status": "failed",
            "reasons": ["empty_text"],
            "details": {
                "text_chars": len(recognized_text) if isinstance(recognized_text, str) else 0,
                "non_whitespace_chars": 0,
                "line_count": 0,
            },
        }

    non_empty_lines = [
        line.strip()
        for line in recognized_text.splitlines()
        if line.strip()
    ]
    normalized_text = _normalize_ocr_line(recognized_text)
    non_whitespace_chars = len(re.sub(r"\s+", "", recognized_text))
    reason_groups = {"failed": [], "warning": []}
    details = {
        "text_chars": len(recognized_text),
        "non_whitespace_chars": non_whitespace_chars,
        "line_count": len(non_empty_lines),
    }

    # 1. Шаблонные примеры и фразы из OCR-промпта.
    template_rows = []
    template_hit_lines = 0

    for line in non_empty_lines:
        normalized_line = _normalize_ocr_line(line)

        if "столбец 1" in normalized_line and "столбец 2" in normalized_line:
            template_rows.append("column_example")
        elif "значение a" in normalized_line and "значение b" in normalized_line:
            template_rows.append("value_ab_example")
        elif "значение c" in normalized_line and "значение d" in normalized_line:
            template_rows.append("value_cd_example")

        if (
            ("столбец 1" in normalized_line and "столбец 2" in normalized_line)
            or ("значение a" in normalized_line and "значение b" in normalized_line)
            or ("значение c" in normalized_line and "значение d" in normalized_line)
            or any(phrase in normalized_line for phrase in OCR_PROMPT_INSTRUCTION_PHRASES)
        ):
            template_hit_lines += 1

    instruction_hits = [
        phrase
        for phrase in OCR_PROMPT_INSTRUCTION_PHRASES
        if phrase in normalized_text
    ]
    template_line_share = round(
        template_hit_lines / len(non_empty_lines),
        3
    ) if non_empty_lines else 0.0

    details.update({
        "template_example_rows": len(template_rows),
        "template_instruction_phrases": len(instruction_hits),
        "template_line_share": template_line_share,
        "template_matches": template_rows,
        "instruction_matches": instruction_hits,
    })

    if (
        len(template_rows) >= 2
        or len(instruction_hits) >= 2
        or (
            template_hit_lines >= 2
            and template_line_share >= 0.5
        )
    ):
        reason_groups["failed"].append("prompt_template_echo")
    elif template_rows or instruction_hits:
        reason_groups["warning"].append("prompt_template_fragment")

    # 2. Большие повторяющиеся фрагменты текста.
    line_counts = Counter(
        normalized
        for normalized in (_normalize_ocr_line(line) for line in non_empty_lines)
        if len(normalized) >= 20
    )
    max_line_repetitions = max(line_counts.values(), default=0)
    duplicated_line_chars = sum(
        len(line) * count
        for line, count in line_counts.items()
        if count >= 2
    )
    duplicated_line_share = round(
        min(1.0, duplicated_line_chars / max(1, non_whitespace_chars)),
        3
    )

    words = re.findall(r"[a-zа-я0-9]+", normalized_text)
    max_block_repetitions = 0
    repeated_block_share = 0.0
    ngram_size = 5

    if len(words) >= ngram_size * 2:
        gram_counts = Counter(
            tuple(words[index:index + ngram_size])
            for index in range(len(words) - ngram_size + 1)
        )

        for gram, count in gram_counts.items():
            if count < 2:
                continue

            phrase = " ".join(gram)

            if len(phrase) < 30:
                continue

            share = min(
                1.0,
                (len(phrase) * (count - 1)) / max(1, non_whitespace_chars)
            )

            if count > max_block_repetitions:
                max_block_repetitions = count

            if share > repeated_block_share:
                repeated_block_share = share

    repeated_block_share = round(repeated_block_share, 3)

    details.update({
        "max_line_repetitions": max_line_repetitions,
        "duplicated_line_share": duplicated_line_share,
        "max_block_repetitions": max_block_repetitions,
        "repeated_block_share": repeated_block_share,
    })

    if (
        max_line_repetitions >= 4
        or (max_line_repetitions >= 2 and duplicated_line_share >= 0.5)
        or (max_block_repetitions >= 3 and repeated_block_share >= 0.35)
        or (max_block_repetitions >= 2 and repeated_block_share >= 0.6)
    ):
        reason_groups["failed"].append("repetition_detected")
    elif (
        max_line_repetitions >= 2
        or (max_block_repetitions >= 2 and repeated_block_share >= 0.15)
    ):
        reason_groups["warning"].append("repeated_fragments")

    # 3. Служебные пояснения или отказ вместо распознанного текста.
    search_text = recognized_text.lower().replace("ё", "е")
    service_spans = []

    for pattern in OCR_SERVICE_PATTERNS:
        for match in pattern.finditer(search_text):
            service_spans.append(match.span())

    service_spans = _merge_text_spans(service_spans)
    service_matches = len(service_spans)
    service_coverage = 0.0
    residual_alnum_chars = 0

    if service_spans:
        masked = bytearray(len(recognized_text))

        for start, end in service_spans:
            masked[start:end] = b"\x01" * (end - start)

        matched_chars = sum(end - start for start, end in service_spans)
        service_coverage = round(matched_chars / max(1, len(recognized_text)), 3)
        residual_alnum_chars = sum(
            1
            for index, char in enumerate(recognized_text)
            if not masked[index] and char.isalnum()
        )

    details.update({
        "service_phrase_matches": service_matches,
        "service_coverage": service_coverage,
        "residual_alnum_chars": residual_alnum_chars,
    })

    if service_spans and (
        residual_alnum_chars < 20
        or service_coverage >= 0.7
    ):
        reason_groups["failed"].append("service_explanation")
    elif service_spans:
        reason_groups["warning"].append("service_phrases")

    # 4. Подозрительно короткий ответ относительно изображения и промпта.
    # Текущий OCR-промпт подробный и требует полного текста, поэтому порог
    # масштабируется по площади изображения. Это только предупреждение.
    min_expected_chars = None

    if image_path is not None:
        try:
            with Image.open(image_path) as image:
                width, height = image.size

            pixel_count = width * height
            min_expected_chars = max(
                30,
                min(180, round(pixel_count / 8000))
            )
            details.update({
                "image_width": width,
                "image_height": height,
                "image_megapixels": round(pixel_count / 1_000_000, 2),
                "short_text_threshold_chars": min_expected_chars,
            })

            if non_whitespace_chars < min_expected_chars:
                reason_groups["warning"].append("short_text_for_image")
        except Exception:
            details["image_readable"] = False
    else:
        details["image_readable"] = False

    if reason_groups["failed"]:
        status = "failed"
        reasons = reason_groups["failed"] + reason_groups["warning"]
    elif reason_groups["warning"]:
        status = "warning"
        reasons = reason_groups["warning"]
    else:
        status = "ok"
        reasons = []

    return {
        "status": status,
        "reasons": list(dict.fromkeys(reasons)),
        "details": details,
    }


# =========================================================
# SUBJECTS PARSING
# =========================================================

def parse_subjects(subjects):

    try:
        parsed = json.loads(subjects)

    except (json.JSONDecodeError, TypeError):
        parsed = None

    if not isinstance(parsed, list):
        if isinstance(subjects, str):
            parsed = subjects.split(",")
        else:
            parsed = []

    result = []

    for subject in parsed:

        # Поддержка как строк, так и объектов предметов
        if isinstance(subject, dict):
            subject = (
                subject.get("name")
                or subject.get("title")
                or subject.get("subject")
            )

        if isinstance(subject, str):
            subject = subject.strip()

            if subject and subject not in result:
                result.append(subject)

    return result


# =========================================================
# STAGE 2: TEXT PROCESSING + SUBJECT DETECTION
# =========================================================

def run_qwen_processing(recognized_text, subjects):

    print("SECOND MODEL: processing started", flush=True)
    print("AVAILABLE SUBJECTS:", subjects, flush=True)

    subjects = [
        subject.strip()
        for subject in subjects
        if isinstance(subject, str) and subject.strip()
    ]

    # Убираем дубликаты, сохраняя порядок
    subjects = list(dict.fromkeys(subjects))

    subjects_enum = subjects + [None]
    subjects_list = json.dumps(subjects, ensure_ascii=False)

    print("SUBJECT ENUM:", subjects_enum, flush=True)

    schema = {
        "type": "object",
        "properties": {
            "processed_text": {
                "type": "string"
            },
            "suggested_subject": {
                "type": ["string", "null"],
                "enum": subjects_enum
            }
        },
        "required": [
            "processed_text",
            "suggested_subject"
        ],
        "additionalProperties": False
    }

    prompt = f"""
Ты — редактор учебных конспектов и специалист по форматированию OCR-текста.

Тебе передан результат распознавания рукописных записей.
Необходимо подготовить его для сохранения в цифровой библиотеке
учебных материалов.

ТВОЯ ЗАДАЧА 1. ОБРАБОТКА ТЕКСТА

Исправляй только очевидные ошибки распознавания.

Разрешается:
- исправлять очевидные опечатки;
- восстанавливать очевидные окончания слов;
- исправлять явные ошибки пунктуации;
- оформлять заголовки;
- разделять текст на логичные абзацы.

Запрещается:
- придумывать отсутствующую информацию;
- дописывать оборванные предложения;
- пересказывать или сокращать материал;
- менять смысл определений;
- переводить текст;
- удалять важные фрагменты;
- дублировать предложения;
- заменять неоднозначные символы догадками.

Если фрагмент непонятен, оставь его максимально близким к исходному OCR.

ТВОЯ ЗАДАЧА 2. МАТЕМАТИЧЕСКИЕ ФОРМУЛЫ

Подготавливай распознанные математические выражения
для отображения с помощью KaTeX.

Используй LaTeX:

- Для формул внутри предложения используй $...$.
- Для отдельных формул обязательно используй $$...$$.
- Никогда не удаляй математические ограничители.
- Не оставляй отдельные формулы в виде голого LaTeX без ограничителей.
- Сохраняй команды \frac, \sqrt, \cdot и другие LaTeX-команды.

Примеры оформления:

x² + y² = 6

преобразуется в:

$$
x^2 + y^2 = 6
$$

Если в исходном тексте уверенно распознана дробь,
оформляй её через \\frac.

Пример:

a/b

можно оформить как:

$$
\\frac{{a}}{{b}}
$$

Используй LaTeX для:
- дробей;
- степеней;
- индексов;
- греческих букв;
- математических операторов;
- уравнений;
- физических формул.

ВАЖНО:
Не исправляй математическое содержание по собственным знаниям.
Не меняй числа, переменные и знаки.
Если непонятно, является ли символ буквой, индексом
или частью другого обозначения, не угадывай его.
Сохрани исходную запись.

ТВОЯ ЗАДАЧА 3. ТАБЛИЦЫ

Если OCR содержит очевидную таблицу:

- сохрани порядок строк;
- сохрани порядок столбцов;
- оформи её в Markdown;
- используй разделитель столбцов |;
- добавь строку-разделитель Markdown.

Пример:

| Величина | Значение |
|---|---|
| Масса | 5 кг |
| Скорость | 10 м/с |

Не создавай новые столбцы и значения.
Если структура таблицы неясна, сохрани исходный текст
строками, не выдумывая расположение данных.

ТВОЯ ЗАДАЧА 4. СТРУКТУРА ДОКУМЕНТА

Используй Markdown:

- # для основного заголовка;
- ## для разделов;
- ### для подразделов;
- обычные абзацы для основного текста;
- списки для очевидных перечислений;
- LaTeX для математических выражений;
- таблицы Markdown для очевидных таблиц.

Не добавляй собственные заголовки и пояснения,
которых нет в исходном материале.

ТВОЯ ЗАДАЧА 5. ОПРЕДЕЛЕНИЕ УЧЕБНОГО ПРЕДМЕТА

Определи учебный предмет по смыслу и содержанию всего текста.

ВАЖНО: классифицируй материал по изучаемой научной области,
а не по отдельным словам, которые могут встречаться
в нескольких предметах.

УЧИТЫВАЙ СЛЕДУЮЩИЕ РАЗЛИЧИЯ:

МАТЕМАТИКА:
- теория вероятностей;
- случайные величины;
- математическое ожидание;
- дисперсия;
- распределение вероятностей;
- случайные события;
- комбинаторика;
- математические функции и уравнения.

ФИЗИКА:
- механические, тепловые, электрические и оптические явления;
- физические законы;
- взаимодействие тел;
- энергия, сила, давление;
- физические величины и их измерение;
- описание природных процессов с помощью физических моделей.

ХИМИЯ:
- строение атома;
- электронная оболочка атома;
- электронные конфигурации;
- квантовые числа электронов;
- главное, орбитальное, магнитное и спиновое квантовые числа;
- энергетические уровни и подуровни электронов;
- электронные облака и орбитали;
- периодический закон и периодическая система;
- химическая связь;
- свойства химических элементов и веществ.

ВАЖНОЕ РАЗЛИЧИЕ МЕЖДУ ХИМИЕЙ И ФИЗИКОЙ:

Если материал посвящён квантовым числам, электронным
оболочкам, энергетическим уровням и строению атома
в контексте электронной структуры химических элементов,
выбирай «Химия».

Не выбирай «Физика» только из-за упоминания
электронов, энергии, квантовых чисел или физических
закономерностей.

Если материал посвящён физическим законам,
квантовой механике и физическому описанию частиц,
выбирай «Физика».

ИНФОРМАТИКА:
- алгоритмы и программирование;
- структуры данных;
- информационные процессы;
- системы счисления;
- компьютерные технологии.

РУССКИЙ ЯЗЫК:
- орфография;
- пунктуация;
- морфология;
- синтаксис;
- лексика;
- нормы русского языка.

ВАЖНОЕ ПРАВИЛО ДЛЯ ПОГРАНИЧНЫХ ТЕМ:

При классификации учитывай не только научную область понятия,
но и то, в рамках какого учебного предмета обычно изучается тема.

Если текст посвящён строению атома, электронным оболочкам,
электронным уровням и подуровням, орбиталям, электронным
конфигурациям или квантовым числам в контексте строения атома,
выбирай "Химия".

Не выбирай "Физика" только из-за упоминаний электронов,
энергии, квантовых чисел или квантовых состояний.

"Физика" подходит, если основной материал посвящён физическим
законам, физическим моделям и явлениям, а не изучению
электронного строения химических элементов.

Это правило имеет приоритет над общими ассоциациями
с научными терминами.

ПРАВИЛА ПРИНЯТИЯ РЕШЕНИЯ:

1. Оценивай совокупность терминов и определений.
2. Не считай слова «величина», «случайный», «событие»,
   «закон» и наличие формул достаточным основанием
   для выбора физики.
3. Если текст посвящён математическому описанию
   случайных событий и вероятностей, выбирай «Математика»,
   а не «Физика».
4. Не выбирай физику только потому, что в тексте
   присутствуют обозначения или математические формулы.
5. Если материал невозможно уверенно отнести
   к одному предмету, верни null.

Выбирай только точное название из списка пользователя.
Не придумывай новые названия и не изменяй существующие.

СПИСОК ПРЕДМЕТОВ ПОЛЬЗОВАТЕЛЯ:

{subjects_list}

ИСХОДНЫЙ ТЕКСТ OCR:

{recognized_text}

ПРОВЕРКА ПЕРЕД ОТВЕТОМ:

1. Сохранено ли всё исходное содержание?
2. Не появились ли придуманные факты?
3. Не изменены ли числа и обозначения?
4. Правильно ли оформлены уверенно распознанные формулы?
5. Сохранена ли структура таблиц?
6. Выбран ли предмет именно из списка пользователя?
7. Если предмет определить нельзя, возвращён ли null?

Верни только JSON согласно заданной схеме.
"""

    payload = {
        "model": TEXT_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": schema,
        "options": {
            "temperature": 0,
            "num_predict": 4096
        }
    }

    result = ollama_request(payload)

    raw_response = result.get("response")

    print(
        "TEXT MODEL RAW RESULT:",
        str(raw_response)[:3000],
        flush=True
    )

    if not isinstance(raw_response, str) or not raw_response.strip():
        raise RuntimeError(
            "Текстовая модель вернула пустой ответ. "
            f"Данные Ollama: {str(result)[:1000]}"
        )

    try:
        processed = json.loads(raw_response)

    except json.JSONDecodeError as e:
        raise RuntimeError(
            "Текстовая модель вернула некорректный JSON: "
            f"{raw_response[:1000]}"
        ) from e

    if not isinstance(processed, dict):
        raise RuntimeError(
            "Ответ модели не является JSON-объектом"
        )

    processed_text = processed.get("processed_text")

    if not isinstance(processed_text, str) or not processed_text.strip():
        raise RuntimeError(
            "Модель не вернула processed_text"
        )

    suggested_subject = processed.get("suggested_subject")

    if suggested_subject not in subjects:
        suggested_subject = None

    print(
        "FINAL SUGGESTED SUBJECT:",
        suggested_subject,
        flush=True
    )

    print("SECOND MODEL: processing completed", flush=True)

    return {
        "processed_text": processed_text,
        "suggested_subject": suggested_subject
    }
# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():
    return {
        "message": "NoteBridge API is running!"
    }


# =========================================================
# CREATE MATERIAL
# =========================================================

@app.post("/materials")
def create_material(material: MaterialCreate):

    material_id = str(uuid.uuid4())
    now = datetime.now().isoformat()

    photos = []

    for photo_id in material.photo_ids:

        photo_path = PHOTOS_DIR / f"{photo_id}.json"

        if not photo_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Photo {photo_id} not found"
            )

        with open(photo_path, "r", encoding="utf-8") as file:
            photos.append(json.load(file))

    material_data = {
        "id": material_id,
        "title": material.title,
        "subject": material.subject,
        "period": material.period,
        "text": material.text,
        "recognized_text": material.recognized_text,
        "photo_ids": material.photo_ids,
        "created_at": now,
        "updated_at": now
    }

    material_path = MATERIALS_DIR / f"{material_id}.json"

    with open(material_path, "w", encoding="utf-8") as file:
        json.dump(
            material_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    for photo in photos:

        photo["material_id"] = material_id
        photo_path = PHOTOS_DIR / f"{photo['id']}.json"

        with open(photo_path, "w", encoding="utf-8") as file:
            json.dump(
                photo,
                file,
                ensure_ascii=False,
                indent=4
            )

    return material_data


# =========================================================
# GET ALL MATERIALS
# =========================================================

@app.get("/materials")
def get_materials():

    materials = []

    for file_path in MATERIALS_DIR.glob("*.json"):

        with open(file_path, "r", encoding="utf-8") as file:
            materials.append(json.load(file))

    return materials


# =========================================================
# GET ONE MATERIAL
# =========================================================

@app.get("/materials/{material_id}")
def get_material(material_id: str):

    material_path = MATERIALS_DIR / f"{material_id}.json"

    if not material_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Material not found"
        )

    with open(material_path, "r", encoding="utf-8") as file:
        return json.load(file)


# =========================================================
# UPDATE MATERIAL
# =========================================================

@app.put("/materials/{material_id}")
def update_material(
    material_id: str,
    material: MaterialUpdate
):

    material_path = MATERIALS_DIR / f"{material_id}.json"

    if not material_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Material not found"
        )

    with open(material_path, "r", encoding="utf-8") as file:
        old_data = json.load(file)

    for photo_id in material.photo_ids:

        photo_path = PHOTOS_DIR / f"{photo_id}.json"

        if not photo_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Photo {photo_id} not found"
            )

    old_photo_ids = set(old_data.get("photo_ids", []))
    new_photo_ids = set(material.photo_ids)

    for photo_id in old_photo_ids - new_photo_ids:

        photo_path = PHOTOS_DIR / f"{photo_id}.json"

        if photo_path.exists():

            with open(photo_path, "r", encoding="utf-8") as file:
                photo_data = json.load(file)

            photo_data["material_id"] = None

            with open(photo_path, "w", encoding="utf-8") as file:
                json.dump(
                    photo_data,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

    for photo_id in new_photo_ids:

        photo_path = PHOTOS_DIR / f"{photo_id}.json"

        with open(photo_path, "r", encoding="utf-8") as file:
            photo_data = json.load(file)

        photo_data["material_id"] = material_id

        with open(photo_path, "w", encoding="utf-8") as file:
            json.dump(
                photo_data,
                file,
                ensure_ascii=False,
                indent=4
            )

    updated_data = {
        "id": material_id,
        "title": material.title,
        "subject": material.subject,
        "period": material.period,
        "text": material.text,
        "recognized_text": (
            material.recognized_text
            if material.recognized_text
            else old_data.get("recognized_text", "")
        ),
        "photo_ids": material.photo_ids,
        "created_at": old_data["created_at"],
        "updated_at": datetime.now().isoformat()
    }

    with open(material_path, "w", encoding="utf-8") as file:
        json.dump(
            updated_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    return updated_data


# =========================================================
# DELETE MATERIAL
# =========================================================

@app.delete("/materials/{material_id}")
def delete_material(
    material_id: str,
    delete_photos: bool = False
):

    material_path = MATERIALS_DIR / f"{material_id}.json"

    if not material_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Material not found"
        )

    with open(material_path, "r", encoding="utf-8") as file:
        material = json.load(file)

    for photo_id in material.get("photo_ids", []):

        photo_metadata = PHOTOS_DIR / f"{photo_id}.json"

        if not photo_metadata.exists():
            continue

        with open(photo_metadata, "r", encoding="utf-8") as file:
            photo = json.load(file)

        if delete_photos:

            image_path = UPLOAD_DIR / photo["filename"]

            if image_path.exists():
                image_path.unlink()

            photo_metadata.unlink()

        else:

            photo["material_id"] = None

            with open(photo_metadata, "w", encoding="utf-8") as file:
                json.dump(
                    photo,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

    material_path.unlink()

    return {
        "message": "Material deleted",
        "photos_deleted": delete_photos
    }


# =========================================================
# GET PHOTOS
# =========================================================

@app.get("/photos")
def get_photos():

    photos = []

    for file_path in PHOTOS_DIR.glob("*.json"):

        with open(file_path, "r", encoding="utf-8") as file:
            photo = json.load(file)

        photo["url"] = f"/uploads/{photo['filename']}"
        photos.append(photo)

    return photos


# =========================================================
# DELETE PHOTO
# =========================================================

@app.delete("/photos/{photo_id}")
def delete_photo(photo_id: str):

    photo_metadata = PHOTOS_DIR / f"{photo_id}.json"

    if not photo_metadata.exists():
        raise HTTPException(
            status_code=404,
            detail="Photo not found"
        )

    with open(photo_metadata, "r", encoding="utf-8") as file:
        photo = json.load(file)

    material_id = photo.get("material_id")

    if material_id:

        material_path = MATERIALS_DIR / f"{material_id}.json"

        if material_path.exists():

            with open(material_path, "r", encoding="utf-8") as file:
                material = json.load(file)

            material["photo_ids"] = [
                pid
                for pid in material.get("photo_ids", [])
                if pid != photo_id
            ]

            material["updated_at"] = datetime.now().isoformat()

            with open(material_path, "w", encoding="utf-8") as file:
                json.dump(
                    material,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

    image_path = UPLOAD_DIR / photo["filename"]

    if image_path.exists():
        image_path.unlink()

    photo_metadata.unlink()

    return {
        "message": "Photo deleted"
    }


# =========================================================
# UPLOAD PHOTO + TWO-STAGE AI PROCESSING
# =========================================================

@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    subjects: str = Form("[]")
):

    print("UPLOAD ENDPOINT REACHED", flush=True)

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format"
        )

    contents = await file.read()

    max_size = 10 * 1024 * 1024

    if len(contents) > max_size:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum size is 10 MB"
        )

    file_extension = Path(file.filename or "").suffix.lower()

    if file_extension not in [".jpg", ".jpeg", ".png", ".webp"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file extension"
        )

    photo_id = str(uuid.uuid4())
    unique_filename = f"{photo_id}{file_extension}"
    file_path = UPLOAD_DIR / unique_filename

    with open(file_path, "wb") as buffer:
        buffer.write(contents)

    photo_data = {
        "id": photo_id,
        "filename": unique_filename,
        "original_filename": file.filename,
        "uploaded_at": datetime.now().isoformat(),
        "material_id": None
    }

    photo_metadata_path = PHOTOS_DIR / f"{photo_id}.json"

    with open(photo_metadata_path, "w", encoding="utf-8") as json_file:
        json.dump(
            photo_data,
            json_file,
            ensure_ascii=False,
            indent=4
        )

    recognized_text = ""
    processed_text = ""
    suggested_subject = None

    ocr_error = None
    processing_error = None
    paddle_result = None

    # -----------------------------------------------------
    # IMAGE VALIDATION
    # -----------------------------------------------------

    try:
        image = Image.open(file_path)
        image.verify()

    except Exception as e:

        ocr_error = f"Ошибка изображения: {e}"
        ocr_quality = {
            "status": "failed",
            "reasons": ["image_validation_error"],
            "details": {
                "text_chars": 0,
                "non_whitespace_chars": 0,
                "line_count": 0,
            },
        }

        return {
            "photo_id": photo_id,
            "filename": unique_filename,
            "original_filename": file.filename,
            "url": f"/uploads/{unique_filename}",
            "message": "Image uploaded, but image validation failed",
            "recognized_text": "",
            "processed_text": "",
            "suggested_subject": None,
            "processing_error": None,
            "ocr_error": ocr_error,
            "ocr_quality": ocr_quality,
            "paddle_result": None
        }

    # -----------------------------------------------------
    # STAGE 1: OCR
    # -----------------------------------------------------

    try:

        print("STARTING VISION MODEL", flush=True)

        recognized_text = await asyncio.to_thread(
            run_qwen_ocr,
            file_path
        )

        ocr_quality = await asyncio.to_thread(
            check_ocr_quality,
            recognized_text,
            file_path
        )

        print(
            "OCR QUALITY:",
            json.dumps(ocr_quality, ensure_ascii=False),
            flush=True
        )

        processed_text = recognized_text

        print("OCR FINISHED", flush=True)

    except Exception as e:

        ocr_error = str(e)
        ocr_quality = {
            "status": "failed",
            "reasons": ["ocr_error"],
            "details": {
                "text_chars": 0,
                "non_whitespace_chars": 0,
                "line_count": 0,
            },
        }

        print(
            "OCR QUALITY:",
            json.dumps(ocr_quality, ensure_ascii=False),
            flush=True
        )

        print("OCR ERROR:", repr(e), flush=True)
        traceback.print_exc()

    # -----------------------------------------------------
    # STAGE 2: TEXT PROCESSING
    # -----------------------------------------------------

    if recognized_text.strip():

        try:

            subjects_list = parse_subjects(subjects)

            print(
                "AVAILABLE SUBJECTS:",
                subjects_list,
                flush=True
            )

            print(
                "TEXT FOR CLASSIFICATION:",
                recognized_text[:4000],
                flush=True
            )

            print(
                "SUBJECTS RECEIVED FROM FRONTEND:",
                subjects_list,
                flush=True
            )

            print("STARTING TEXT MODEL", flush=True)

            result = await asyncio.to_thread(
                run_qwen_processing,
                recognized_text,
                subjects_list
            )

            processed_text = result["processed_text"]
            suggested_subject = result["suggested_subject"]

        except Exception as e:

            processing_error = str(e)

            # При ошибке второй модели сохраняем исходный OCR.
            processed_text = recognized_text

            print(
                "SECOND MODEL ERROR:",
                repr(e),
                flush=True
            )

            traceback.print_exc()

    # -----------------------------------------------------
    # RESPONSE
    # -----------------------------------------------------

    return {
        "photo_id": photo_id,
        "filename": unique_filename,
        "original_filename": file.filename,
        "url": f"/uploads/{unique_filename}",
        "message": "Image uploaded successfully!",
        "recognized_text": recognized_text,
        "processed_text": processed_text,
        "suggested_subject": suggested_subject,
        "processing_error": processing_error,
        "ocr_error": ocr_error,
        "ocr_quality": ocr_quality,
        "paddle_result": paddle_result
    }


# =========================================================
# AI ASSISTANT
# =========================================================

@app.post("/assistant/chat", response_model=AssistantResponse)
async def assistant_chat(request: AssistantRequest):

    try:

        print("ASSISTANT REQUEST RECEIVED", flush=True)

        return await asyncio.to_thread(answer_question, request)

    except OllamaError as error:

        print("ASSISTANT OLLAMA ERROR:", repr(error), flush=True)
        traceback.print_exc()

        raise HTTPException(
            status_code=503,
            detail=f"AI-ассистент временно недоступен: {error}"
        ) from error

    except AssistantResponseError as error:

        print("ASSISTANT RESPONSE ERROR:", repr(error), flush=True)
        traceback.print_exc()

        raise HTTPException(
            status_code=502,
            detail=f"AI-ассистент вернул некорректный ответ: {error}"
        ) from error

    except Exception as error:

        print("ASSISTANT ERROR:", repr(error), flush=True)
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Внутренняя ошибка AI-ассистента"
        ) from error
