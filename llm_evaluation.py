import argparse
import json
import os
import re
import time
from typing import Optional

import pandas as pd
from openai import OpenAI
from tqdm import tqdm


DEFAULT_INPUT_CSV = "data/sft_generated_outputs.csv"
DEFAULT_OUTPUT_CSV = "data/filtered_cpo_dataset.csv"


def build_client(api_key: str, base_url: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url, max_retries=3)


def ask_judge(prompt_text: str, client: OpenAI, model_name: str) -> str:
    completion = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt_text}],
        temperature=0.2,
        top_p=0.7,
        max_tokens=2048,
        extra_body={"chat_template_kwargs": {"thinking": False}},
        stream=False,
    )
    message = completion.choices[0].message
    return (message.content or "").strip()


def clean_json_output(text: str) -> str:
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())
    return cleaned.strip()


def parse_decision(raw_output: str) -> Optional[dict]:
    if not raw_output:
        return None

    try:
        parsed = json.loads(clean_json_output(raw_output))
    except json.JSONDecodeError:
        return None

    better = parsed.get("better")
    reason = parsed.get("reason", "")
    if better not in {-1, 0, 1, 2}:
        return None
    return {"better": int(better), "reason": str(reason)}


def build_eval_prompt(query: str, answer_1: str, answer_2: str) -> str:
    return (
        f"{query}\n"
        "Dựa trên tài liệu và câu hỏi đã cho, hãy so sánh chất lượng của 2 câu trả lời theo các tiêu chí sau (ưu tiên từ trên xuống dưới):\n"
       "1. Tính ổn định: Câu trả lời phải có ý nghĩa, không lặp lại vô lý.\n"
       "2. Tính chính xác: Trả lời đúng hoặc ít nhất đáp ứng được câu hỏi dựa trên tài liệu.\n"
        "3. Tính trung thực: Hoàn toàn dựa vào tài liệu, không bịa đặt thông tin ngoài.\n"
       "4. Tính mạch lạc: Với câu hỏi đòi hỏi khả năng suy luận mở rộng thay vì chỉ trích xuất từ tài liệu. Ưu tiên câu trả lời có lập luận logic, các bước phân tích rõ ràng, liên kết chặt chẽ với nhau và với nội dung trong tài liệu.\n"
        "5. Dẫn chứng đầy đủ: Có trích dẫn cụ thể (tên điều luật, nội dung), không tính dẫn chứng ngoài tài liệu.\n"
        "6. Tính rõ ràng: Trả lời trực tiếp, chi tiết, không cụt lủn hoặc lan man.\n"
       "7. Tính tự nhiên: Ngôn ngữ tự nhiên, dễ hiểu, gần gũi với con người.\n\n"
        "Chỉ trả lời với JSON **thuần túy** (không được thêm ```json hoặc bất kỳ ký tự nào khác ngoài JSON hợp lệ).\n"
        '{"better": x, "reason": "..."}\n'
        "- x = 1 nếu câu trả lời 1 tốt hơn\n"
        "- x = 2 nếu câu trả lời 2 tốt hơn\n"
        "- x = 0 nếu hai câu trả lời tương đương và chính xác\n"
        "- x = -1 nếu cả hai câu trả lời đều hallucination hoặc lạc đề\n\n"
        f"### Câu trả lời 1:\n{answer_1}\n\n"
        f"### Câu trả lời 2:\n{answer_2}\n"
    )


def main():
    parser = argparse.ArgumentParser(description="LLM judge to create chosen/rejected pairs.")
    parser.add_argument("--input_csv", default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output_csv", default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--model", default="deepseek-ai/deepseek-v3.1")
    parser.add_argument("--sleep_sec", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows.")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key:
        raise EnvironmentError("Missing OPENAI_API_KEY.")
    if not base_url:
        raise EnvironmentError("Missing OPENAI_BASE_URL.")

    df = pd.read_csv(args.input_csv, encoding="utf-16")
    required = {"prompt", "answer", "model_output"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if args.limit > 0:
        df = df.head(args.limit).copy()

    client = build_client(api_key=api_key, base_url=base_url)

    selected_rows = []
    better_values = []
    reasons = []
    chosen_list = []
    rejected_list = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="LLM evaluation"):
        prompt = str(row["prompt"]).strip()
        gold_answer = str(row["answer"]).strip()
        model_answer = str(row["model_output"]).strip()

        if not prompt or not gold_answer or not model_answer:
            continue

        eval_prompt = build_eval_prompt(prompt, gold_answer, model_answer)

        try:
            raw = ask_judge(eval_prompt, client, args.model)
            decision = parse_decision(raw)
            if decision is None:
                continue
        except Exception:
            continue

        better = decision["better"]
        reason = decision["reason"]

        if better == 1:
            chosen, rejected = gold_answer, model_answer
        elif better == 2:
            chosen, rejected = model_answer, gold_answer
        elif better == 0:
            continue
        else:
            continue

        selected_rows.append(idx)
        better_values.append(better)
        reasons.append(reason)
        chosen_list.append(chosen)
        rejected_list.append(rejected)

        if args.sleep_sec > 0:
            time.sleep(args.sleep_sec)

    result_df = df.loc[selected_rows].copy()
    result_df["better"] = better_values
    result_df["reason"] = reasons
    result_df["chosen"] = chosen_list
    result_df["rejected"] = rejected_list

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    result_df.to_csv(args.output_csv, index=False, encoding="utf-16")
    print(f"Saved {len(result_df)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
