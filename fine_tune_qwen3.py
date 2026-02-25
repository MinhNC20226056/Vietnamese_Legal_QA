import os
import torch
import pandas as pd
from datasets import load_dataset, Dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported
from config import SFT_ADAPTER_PATH, SFT_DATA_PATH, HF_DATASET, MAX_SEQ_LENGTH
from model_utils import load_base_model, apply_lora
from unsloth.chat_templates import train_on_responses_only

# ── Config ────────────────────────────────────────────────────────────────────
MAX_TOKENS_QUESTION = 600
MAX_TOKENS_ANSWER = 3000
SEED = 3407

PROMPT_TEMPLATE = (
    "<|im_start|>user\n"
    "### Câu hỏi:\n{question}\n"
    "CHỈ sử dụng thông tin được cung cấp trong tài liệu, hãy trả lời câu hỏi\n"
    "### Tài liệu\n{context}\n"
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
    "{answer}"
)


# Data loading & filtering
def _count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(str(text), add_special_tokens=False)["input_ids"])


def load_and_filter_data(tokenizer) -> pd.DataFrame:
    raw_ds = load_dataset(HF_DATASET)
    df = raw_ds["train"].to_pandas()

    df = df.drop_duplicates(subset=["question", "answer"], keep="first").reset_index(drop=True)

    df["num_tokens_question"] = df["question"].map(lambda x: _count_tokens(tokenizer, x))
    df["num_tokens_answer"] = df["answer"].map(lambda x: _count_tokens(tokenizer, x))
    df["num_tokens_context"] = df["citation_text"].map(lambda x: _count_tokens(tokenizer, x))

    df = df[df["num_tokens_question"] > df["num_tokens_question"].min()].reset_index(drop=True)
    df = df[df["num_tokens_question"] <= MAX_TOKENS_QUESTION].reset_index(drop=True)
    df = df[df["num_tokens_context"] < df["num_tokens_context"].max()].reset_index(drop=True)
    df = df[df["num_tokens_answer"] < MAX_TOKENS_ANSWER].reset_index(drop=True)

    print(f"Filtered dataset size: {len(df)}")
    os.makedirs("data", exist_ok=True)
    df.to_csv(SFT_DATA_PATH, index=False, encoding="utf-16")
    print(f"Saved filtered dataset to {SFT_DATA_PATH}")
    return df


# Dataset formatting
def format_dataset(df: pd.DataFrame, tokenizer):
    eos = tokenizer.eos_token

    def _format_batch(examples):
        return {
            "text": [
                PROMPT_TEMPLATE.format(question=q, context=c, answer=a) + eos
                for q, c, a in zip(
                    examples["question"],
                    examples["citation_text"],
                    examples["answer"],
                )
            ]
        }

    ds = Dataset.from_pandas(df)
    ds = ds.map(_format_batch, batched=True)
    splits = ds.train_test_split(test_size=0.2, seed=SEED)
    return splits["train"], splits["test"]

# Training
def train(model, tokenizer, train_ds, val_ds):
    model.config.use_cache = False
    model.config._attn_implementation = "sdpa"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    _orig_forward = model.forward

    def _safe_forward(*args, **kwargs):
        kwargs.pop("num_items_in_batch", None)
        kwargs.pop("n_items", None)
        return _orig_forward(*args, **kwargs)

    model.forward = _safe_forward

    FastLanguageModel.for_training(model)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=True,
        args=TrainingArguments(
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            warmup_steps=10,
            num_train_epochs=1,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=20,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=SEED,
            output_dir="outputs",
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    torch.cuda.empty_cache()
    return trainer.train()


# Main
def main():
    model, tokenizer = load_base_model()
    df = load_and_filter_data(tokenizer)
    train_ds, val_ds = format_dataset(df, tokenizer)
    model = apply_lora(model, rank=4, alpha=8, seed=SEED)
    stats = train(model, tokenizer, train_ds, val_ds)
    print(stats)
    model.save_pretrained(SFT_ADAPTER_PATH)
    print(f"\nAdapter saved to {SFT_ADAPTER_PATH}")


if __name__ == "__main__":
    main()
