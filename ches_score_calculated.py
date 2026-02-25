import os
import pandas as pd
import torch
from torch.backends.cuda import sdp_kernel
from tqdm import tqdm
from datasets import Dataset

from config import MAX_SEQ_LENGTH, SFT_ADAPTER_PATH, FILTERED_CPO_DATA_PATH, CHES_SCORED_DATA_PATH
from model_utils import load_model_with_adapter, setup_tokenizer


# -- Dataset preparation -------------------------------------------------------
def load_and_prepare_dataset(tokenizer, csv_path: str = FILTERED_CPO_DATA_PATH):
    df = pd.read_csv(csv_path, encoding="utf-16")
    result_df = df[["prompt", "chosen", "rejected"]].rename(columns={"prompt": "query"})
    ds = Dataset.from_pandas(result_df, preserve_index=False)

    def _format(example):
        query_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["query"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return {
            "query": query_text,
            "text_w": query_text + example["chosen"],
            "text_l": query_text + example["rejected"],
        }

    def _tokenize(example):
        kwargs = dict(
            padding=False,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
            add_special_tokens=not tokenizer.chat_template,
        )
        return {
            "query": tokenizer(example["query"], **kwargs).input_ids,
            "text_w": tokenizer(example["text_w"], **kwargs).input_ids,
            "text_l": tokenizer(example["text_l"], **kwargs).input_ids,
        }

    ds = ds.map(_format).map(_tokenize)
    ds.set_format(type="torch")
    valid = [
        i for i, ex in enumerate(ds)
        if ex["query"][0].shape[0] > 0
        and ex["text_w"][0][ex["query"][0].shape[0]:].shape[0] > 0
        and ex["text_l"][0][ex["query"][0].shape[0]:].shape[0] > 0
    ]
    return ds.select(valid), result_df


# -- Edit distance -------------------------------------------------------------
def _normalized_edit_distance(seq1, seq2) -> float:
    len2 = len(seq2)
    dold = list(range(len2 + 1))
    dnew = [0] * (len2 + 1)
    for i in range(1, len(seq1) + 1):
        dnew[0] = i
        for j in range(1, len2 + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dnew[j] = dold[j - 1]
            else:
                dnew[j] = min(dold[j - 1] + 1, dnew[j - 1] + 1, dold[j] + 1)
        dnew, dold = dold, dnew
    return int(dold[-1]) / max(len(seq1), len(seq2))


def compute_normalized_edit_distances(dataset) -> torch.Tensor:
    distances = []
    for example in tqdm(dataset, desc="Edit distance"):
        query_len = example["query"][0].shape[0]
        pref = example["text_w"][0][query_len:]
        dispref = example["text_l"][0][query_len:]
        if pref.shape[0] == 0 or dispref.shape[0] == 0:
            raise ValueError("Preferred/dispreferred output is empty after truncation.")
        distances.append(_normalized_edit_distance(pref, dispref))

    t = torch.tensor(distances, dtype=torch.float)
    print(
        f"\\n[Edit Distance]  mean={t.mean():.4f}  min={t.min():.4f}  "
        f"p25={torch.quantile(t, 0.25):.4f}  median={t.median():.4f}  "
        f"p75={torch.quantile(t, 0.75):.4f}  max={t.max():.4f}"
    )
    return t


# -- CHES scores ---------------------------------------------------------------
def _trim_padding(input_ids, tokenizer):
    mask = (input_ids != tokenizer.vocab[tokenizer.eos_token]).to(torch.int)
    return input_ids[torch.argmax(mask):]


def compute_ches_scores(dataset, model, tokenizer):
    def _model_device(m):
        for p in m.parameters():
            return p.device
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_device = _model_device(model)
    ches_list, ln_ches_list, last_ip_list = [], [], []

    model.eval()
    with torch.no_grad():
        with sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
            for example in tqdm(dataset, desc="CHES scores"):
                query_len = _trim_padding(example["query"][0], tokenizer).shape[0]
                pref = _trim_padding(example["text_w"][0], tokenizer).to(run_device)
                dispref = _trim_padding(example["text_l"][0], tokenizer).to(run_device)

                if query_len == 0 or query_len == pref.shape[0] or query_len == dispref.shape[0]:
                    continue

                pref_h = (
                    model(input_ids=pref.unsqueeze(0), output_hidden_states=True)
                    .hidden_states[-1][0][query_len - 1:].to(torch.float32)
                )
                disp_h = (
                    model(input_ids=dispref.unsqueeze(0), output_hidden_states=True)
                    .hidden_states[-1][0][query_len - 1:].to(torch.float32)
                )

                sp, sd = pref_h.sum(dim=0), disp_h.sum(dim=0)
                ches_list.append(((sp * sd).sum() - torch.norm(sp) ** 2).float().cpu())

                pl, dl = pref_h.shape[0], disp_h.shape[0]
                ln_ches_list.append(
                    ((sp * sd).sum() / (pl * dl) - torch.norm(sp) ** 2 / pl ** 2).float().cpu()
                )
                last_ip_list.append(torch.inner(pref_h[-1], disp_h[-1]).float().cpu())

    if not ches_list:
        print("No valid examples were processed.")
        return torch.tensor([]), torch.tensor([]), torch.tensor([])

    ches_t = torch.stack(ches_list)
    ln_ches_t = torch.stack(ln_ches_list)
    last_ip_t = torch.stack(last_ip_list)

    for label, t in [("CHES", ches_t), ("LN-CHES", ln_ches_t), ("Last Hidden IP", last_ip_t)]:
        print(
            f"\\n[{label}]  mean={t.mean():.4f}  min={t.min():.4f}  "
            f"p25={torch.quantile(t, 0.25):.4f}  median={t.median():.4f}  "
            f"p75={torch.quantile(t, 0.75):.4f}  max={t.max():.4f}"
        )
    return ches_t, ln_ches_t, last_ip_t


# -- Main ----------------------------------------------------------------------
def main():
    model, tokenizer = load_model_with_adapter(
        adapter_path=SFT_ADAPTER_PATH,
        use_sdpa_math=True,
    )
    setup_tokenizer(tokenizer, model)

    ds, result_df = load_and_prepare_dataset(tokenizer)
    edit_distances = compute_normalized_edit_distances(ds)
    ches_scores, ln_ches_scores, _ = compute_ches_scores(ds, model, tokenizer)

    result_df["ches_scores"] = ches_scores.numpy()
    result_df["ln_ches_scores"] = ln_ches_scores.numpy()
    result_df["normalized_edit_score"] = edit_distances.numpy()

    os.makedirs("data", exist_ok=True)
    result_df.to_csv(CHES_SCORED_DATA_PATH, encoding="utf-16", index=False)
    print(f"\\nSaved results to {CHES_SCORED_DATA_PATH}")


if __name__ == "__main__":
    main()