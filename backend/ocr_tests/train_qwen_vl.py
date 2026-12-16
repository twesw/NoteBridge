
import io
import os
import torch
import pyarrow.parquet as pq

from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    prepare_model_for_kbit_training,
    get_peft_model,
)
from qwen_vl_utils import process_vision_info


# ---------------- CONFIG ----------------

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

PARQUET_PATH = (
    "backend/ocr_tests/dataset/"
    "train-00000-of-00030.parquet"
)

OUTPUT_DIR = "backend/ocr_tests/qwen_lora_output"

MAX_SAMPLES = 128
EPOCHS = 1

PROMPT = (
    "Распознай весь рукописный русский текст дословно. "
    "Сохраняй исходные слова, сокращения, формулы и порядок строк. "
    "Не исправляй и не додумывай неразборчивые фрагменты."
)


# ---------------- DATASET ----------------

class HandwritingDataset(Dataset):
    def __init__(self, parquet_path, processor):
        self.processor = processor
        self.rows = []

        parquet = pq.ParquetFile(parquet_path)

        for batch in parquet.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                image_data = row["image"]["bytes"]

                text = ""
                for message in row["messages"]:
                    if message["role"] == "assistant":
                        for item in message["content"]:
                            if item["type"] == "text":
                                text = item["text"]
                                break

                if image_data and text.strip():
                    self.rows.append((image_data, text.strip()))

                if len(self.rows) >= MAX_SAMPLES:
                    break

            if len(self.rows) >= MAX_SAMPLES:
                break

        print(f"Загружено примеров: {len(self.rows)}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_bytes, answer = self.rows[index]

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)

        user_messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT},
            ],
        }]

        full_messages = user_messages + [{
            "role": "assistant",
            "content": answer,
        }]

        prompt_text = self.processor.apply_chat_template(
            user_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        full_text = self.processor.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        image_inputs, video_inputs = process_vision_info(full_messages)

        full_inputs = self.processor(
            text=[full_text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
        )

        prompt_inputs = self.processor(
            text=[prompt_text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
        )

        labels = full_inputs["input_ids"].clone()

        prompt_length = prompt_inputs["input_ids"].shape[1]
        labels[:, :prompt_length] = -100

        if "attention_mask" in full_inputs:
            labels[full_inputs["attention_mask"] == 0] = -100

        return {
            "input_ids": full_inputs["input_ids"].squeeze(0),
            "attention_mask": full_inputs["attention_mask"].squeeze(0),
            "pixel_values": full_inputs["pixel_values"],
            "image_grid_thw": full_inputs["image_grid_thw"],
            "labels": labels.squeeze(0),
        }


# ---------------- COLLATOR ----------------

def collate_fn(batch):
    max_length = max(x["input_ids"].shape[0] for x in batch)

    input_ids = torch.full(
        (len(batch), max_length),
        0,
        dtype=torch.long,
    )

    attention_mask = torch.zeros(
        (len(batch), max_length),
        dtype=torch.long,
    )

    labels = torch.full(
        (len(batch), max_length),
        -100,
        dtype=torch.long,
    )

    for i, item in enumerate(batch):
        length = item["input_ids"].shape[0]
        input_ids[i, :length] = item["input_ids"]
        attention_mask[i, :length] = item["attention_mask"]
        labels[i, :length] = item["labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": torch.cat(
            [x["pixel_values"] for x in batch], dim=0
        ),
        "image_grid_thw": torch.cat(
            [x["image_grid_thw"] for x in batch], dim=0
        ),
        "labels": labels,
    }


# ---------------- MODEL ----------------

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Обучение остановлено.")

    print("Загружаем процессор...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    print("Загружаем Qwen2.5-VL-7B в 4-bit...")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config,
        torch_dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa",
        use_kernels=False,
    )

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("Подготавливаем датасет...")
    dataset = HandwritingDataset(PARQUET_PATH, processor)

    if len(dataset) == 0:
        raise RuntimeError("В датасете нет подходящих примеров.")

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate_fn,
    )

    print("НАЧИНАЕМ ОБУЧЕНИЕ!")
    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print(f"Обучение завершено. Адаптер сохранён: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
