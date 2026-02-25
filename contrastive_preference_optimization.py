import os
import pandas as pd
import torch
from datasets import Dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import CPOTrainer, CPOConfig

from config import SFT_ADAPTER_PATH, CPO_ADAPTER_PATH, CHES_SCORED_DATA_PATH
from model_utils import load_model_with_adapter

# -- CPO hyper-parameters ------------------------------------------------------
FILTER_EDIT_SCORE_THRESHOLD = 0.95
FILTER_OUT_RATIO = 0.2
CPO_BETA = 0.07
CPO_ALPHA = 1.25
NUM_EPOCHS = 1


# -- Data loading & filtering --------------------------------------------------
def load_and_filter_data(csv_path: str = CHES_SCORED_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-16")
    df = df[df["normalized_edit_score"] < FILTER_EDIT_SCORE_THRESHOLD].reset_index(drop=True)
    df = df.sort_values("ln_ches_scores", ascending=True).reset_index(drop=True)
    keep_n = int(len(df) * (1 - FILTER_OUT_RATIO))
    df = df.iloc[:keep_n].reset_index(drop=True)
    df = df.drop_duplicates(subset=["query", "chosen"], keep="first").reset_index(drop=True)
    print(f"Dataset size after filtering: {len(df)}")
    print(df["normalized_edit_score"].describe())
    print(df["ln_ches_scores"].describe())
    return df


# -- Build HuggingFace Dataset -------------------------------------------------
def build_dataset(df: pd.DataFrame, tokenizer):
    eos = tokenizer.eos_token
    dataset_df = (
        df[["query", "chosen", "rejected"]]
        .copy()
        .rename(columns={"query": "prompt"})
    )
    dataset_df["chosen"] = dataset_df["chosen"] + eos
    dataset_df["rejected"] = dataset_df["rejected"] + eos
    ds = Dataset.from_pandas(dataset_df, preserve_index=False)
    splits = ds.train_test_split(test_size=0.1, seed=42)
    return splits["train"], splits["test"]


# -- CPO training --------------------------------------------------------------
def train(model, tokenizer, train_ds, val_ds):
    model.config.use_cache = False
    model.config._attn_implementation = "sdpa"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    cpo_config = CPOConfig(
        output_dir="./cpo_results",
        loss_type="sigmoid",
        beta=CPO_BETA,
        cpo_alpha=CPO_ALPHA,
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=2,
        per_device_eval_batch_size=1,
        num_train_epochs=NUM_EPOCHS,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        load_best_model_at_end=False,
        report_to="none",
    )
    trainer = CPOTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        args=cpo_config,
    )
    model.gradient_checkpointing_enable()
    FastLanguageModel.for_training(model)
    return trainer.train(resume_from_checkpoint=None)


# -- Main ----------------------------------------------------------------------
def main():
    df = load_and_filter_data()
    model, tokenizer = load_model_with_adapter(
        adapter_path=SFT_ADAPTER_PATH,
        device_map="auto",
        dtype=torch.float16,
        cast_lora_fp32=True,
    )
    train_ds, val_ds = build_dataset(df, tokenizer)
    stats = train(model, tokenizer, train_ds, val_ds)
    print(stats)
    model.save_pretrained(CPO_ADAPTER_PATH)
    print(f"\\nAdapter saved to {CPO_ADAPTER_PATH}")


if __name__ == "__main__":
    main()