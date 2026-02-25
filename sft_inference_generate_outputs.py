import os
import pandas as pd
import torch
from tqdm import tqdm

from config import SFT_ADAPTER_PATH, SFT_DATA_PATH, MAX_SEQ_LENGTH
from model_utils import load_model_with_adapter


INPUT_CSV_PATH = SFT_DATA_PATH
OUTPUT_CSV_PATH = "data/sft_generated_outputs.csv"

MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9
DO_SAMPLE = True

PROMPT_TEMPLATE = (
    "### Câu hỏi:\n{question}\n"
    "CHỈ sử dụng thông tin được cung cấp trong tài liệu, hãy trả lời câu hỏi.\n"
    "### Tài liệu:\n{context}\n"
)


def _build_user_prompt(question: str, context: str) -> str:
    return PROMPT_TEMPLATE.format(question=str(question), context=str(context))


def _generate_one(model, tokenizer, question: str, context: str) -> str:
    messages = [{"role": "user", "content": _build_user_prompt(question, context)}]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt_text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    df = pd.read_csv(INPUT_CSV_PATH, encoding="utf-16")
    required_cols = {"question", "citation_text"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    model, tokenizer = load_model_with_adapter(
        adapter_path=SFT_ADAPTER_PATH,
        device_map="auto",
        dtype=torch.float16,
    )

    model.eval()
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("sdpa")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    outputs = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Generating"):
        pred = _generate_one(model, tokenizer, row.question, row.citation_text)
        outputs.append(pred)

    result_df = df.copy()
    result_df["model_output"] = outputs

    os.makedirs("data", exist_ok=True)
    result_df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-16")
    print(f"Saved generated outputs to {OUTPUT_CSV_PATH}")
    print(f"Rows: {len(result_df)}")


if __name__ == "__main__":
    main()
