# Shared configuration for all training and evaluation scripts.

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_NAME = "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"
MAX_SEQ_LENGTH = 5500
LOAD_IN_4BIT = True

# ── Adapter paths ─────────────────────────────────────────────────────────────
SFT_ADAPTER_PATH = "./adapters/qa-based-document"
CPO_ADAPTER_PATH = "./adapters/qa-based-document-with-cpo"

# ── Data paths ────────────────────────────────────────────────────────────────
HF_DATASET = "nqdhocai/naverhust-legalqa-citation"
SFT_DATA_PATH = "data/filtering_training_dataset.csv"
FILTERED_CPO_DATA_PATH = "data/filtered_cpo_dataset.csv"
CHES_SCORED_DATA_PATH = "data/cpo_with_ches_score.csv"
