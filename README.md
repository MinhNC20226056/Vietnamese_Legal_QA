# Vietnamese Legal QA Fine-Tuning (Qwen3 + Unsloth)

This project fine-tunes a Vietnamese legal question-answering model using a 5-stage pipeline:

1. Supervised Fine-Tuning (SFT) with LoRA.
2. Inference with the SFT adapter to generate model answers.
3. LLM-as-a-judge to create preference pairs (`y+`, `y-`).
4. CHES-based scoring and filtering for preference data quality.
5. Contrastive Preference Optimization (CPO) on the filtered pairs.

The base model is `unsloth/Qwen3-1.7B-unsloth-bnb-4bit`, and all key paths are centralized in `config.py`.

## What I implemented

- Built an SFT training pipeline on `nqdhocai/naverhust-legalqa-citation`.
- Added dataset filtering by token lengths for question/answer/context.
- Formatted instruction data with a Vietnamese prompt template and chat-style tags.
- Trained LoRA adapter and saved it to `./adapters/qa-based-document`.
- Computed quality signals for CPO data:
- Normalized edit distance between chosen/rejected completions.
- CHES, LN-CHES, and last hidden-state inner product.
- Filtered CPO pairs by edit-distance threshold + CHES ranking.
- Trained CPO from the SFT adapter and saved the final adapter to `./adapters/qa-based-document-with-cpo`.

## Project structure

- `config.py`: shared constants (model name, max length, data/adapters paths).
- `model_utils.py`: model/tokenizer loading, tokenizer setup, and LoRA helper.
- `fine_tune_qwen3.py`: Stage 1 SFT pipeline.
- `sft_inference_generate_outputs.py`: Stage 2 SFT inference generation.
- `llm_evaluation.py`: Stage 3 LLM judging and pair construction (`chosen`/`rejected`).
- `ches_score_calculated.py`: Stage 4 CHES score computation.
- `contrastive_preference_optimization.py`: Stage 5 CPO training.
- `data/`: intermediate CSV artifacts.

## Data artifacts

Generated files:

- `data/filtering_training_dataset.csv`: filtered SFT dataset.
- `data/sft_generated_outputs.csv`: SFT model generations.
- `data/filtered_cpo_dataset.csv`: judged preference dataset (`prompt`, `chosen`, `rejected`).
- `data/cpo_with_ches_score.csv`: preference dataset with CHES and edit-distance scores.

Note: CSV files are saved with `utf-16` encoding in this project.

## Environment setup

Recommended: Python 3.10+ with CUDA-enabled PyTorch.

Install dependencies:

```bash
pip install torch pandas tqdm datasets transformers trl unsloth
```

If your environment needs pinned versions, freeze them in `requirements.txt` after validating your GPU/CUDA combination.

## Configuration

Edit `config.py` to adjust:

- `MODEL_NAME`
- `MAX_SEQ_LENGTH`
- `SFT_ADAPTER_PATH`, `CPO_ADAPTER_PATH`
- dataset and CSV paths

Useful training/filter settings inside scripts:

- `fine_tune_qwen3.py`
- `MAX_TOKENS_QUESTION = 600`
- `MAX_TOKENS_ANSWER = 3000`
- `contrastive_preference_optimization.py`
- `FILTER_EDIT_SCORE_THRESHOLD = 0.95`
- `FILTER_OUT_RATIO = 0.2`
- `CPO_BETA = 0.07`
- `CPO_ALPHA = 1.25`

## Training pipeline

Run each stage in order:

1. SFT

```bash
python fine_tune_qwen3.py
```

Output:

- Adapter saved at `SFT_ADAPTER_PATH` (`./adapters/qa-based-document`).
- Filtered training CSV at `data/filtering_training_dataset.csv`.

2. Inference generation (from SFT adapter)

```bash
python sft_inference_generate_outputs.py
```

Output:

- `data/sft_generated_outputs.csv` with `model_output`.

3. LLM evaluation to build `chosen/rejected`

```bash
python llm_evaluation.py --input_csv data/sft_generated_outputs.csv --output_csv data/filtered_cpo_dataset.csv
```

Output:

- `data/filtered_cpo_dataset.csv` for CHES.

4. CHES scoring

```bash
python ches_score_calculated.py
```

Output:

- Scored CPO CSV at `CHES_SCORED_DATA_PATH` (`data/cpo_with_ches_score.csv`).

5. CPO training

```bash
python contrastive_preference_optimization.py
```

Output:

- Final CPO adapter at `CPO_ADAPTER_PATH` (`./adapters/qa-based-document-with-cpo`).

## Notes and implementation details

- Uses Unsloth utilities for memory-efficient fine-tuning.
- LoRA target modules include attention and MLP projections:
- `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Training uses `adamw_8bit`, mixed precision (`fp16`/`bf16` depending on support), and SDPA attention.
- Some forward-pass keys (`num_items_in_batch`, `n_items`) are stripped to avoid trainer/model arg mismatches.

## Reproducibility

- SFT seed: `3407`.
- Dataset split seeds are fixed in scripts (`train_test_split(..., seed=...)`).
- For exact reproducibility, keep:
- same model checkpoint
- same library versions
- same GPU type / CUDA / driver

## Evaluation results

Model comparison was evaluated with `GPT-OSS-120B` as the judge on 998 benchmark samples:

| Metric | Value |
|---|---:|
| Number of benchmark performance | 998 |
| Number of CPO winning | 418 |
| Number of non-CPO winning | 128 |
| Number of similar performance | 452 |
| CPO winning ratio (%) | 41.8838 |
| non-CPO winning ratio (%) | 12.8257 |
| Similar performance ratio (%) | 45.2906 |
| CPO / non-CPO winning ratio (%) | 326.562 |

Interpretation:
- CPO wins 3.27x more often than non-CPO SFT (418 vs 128 wins).
- This indicates clear quality gains from adding CPO on top of SFT.
- A large tie rate (45.29%) suggests both models are similar on many easier or less discriminative samples.