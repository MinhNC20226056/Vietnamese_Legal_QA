"""
Shared model and tokenizer utilities reused across all scripts.
"""

import os
import torch
from unsloth import FastLanguageModel

from config import MODEL_NAME, MAX_SEQ_LENGTH, LOAD_IN_4BIT

# ── Environment (set once on import) ─────────────────────────────────────────
os.environ["XFORMERS_DISABLED"] = "1"
os.environ["UNSLOTH_DISABLE_FAST_GENERATION"] = "1"
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

# Special tokens used when the tokenizer has no built-in chat template
_PADDING_TOKEN = "<pad>"
_PROMPT_TOKEN = "<|prompt|>"
_ASSISTANT_TOKEN = "<|assistant|>"


def load_base_model(device_map=None, dtype=None):
    """Load the base Qwen3 model without any adapter.

    Used by: fine_tune_qwen3.py (SFT stage — LoRA is applied afterwards).

    Args:
        device_map: passed to FastLanguageModel.from_pretrained (e.g. ``"auto"``).
        dtype: torch dtype override (e.g. ``torch.float16``).

    Returns:
        (model, tokenizer) tuple.
    """
    kwargs = dict(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=LOAD_IN_4BIT,
        load_in_8bit=False,
        full_finetuning=False,
    )
    if device_map is not None:
        kwargs["device_map"] = device_map
    if dtype is not None:
        kwargs["dtype"] = dtype

    model, tokenizer = FastLanguageModel.from_pretrained(**kwargs)
    return model, tokenizer


def load_model_with_adapter(
    adapter_path: str,
    device_map=None,
    dtype=None,
    use_sdpa_math: bool = False,
    cast_lora_fp32: bool = False,
):
    """Load the base model and attach a saved LoRA adapter for inference or CPO.

    Used by: ches_score_calculated.py, contrastive_preference_optimization.py.

    Args:
        adapter_path: path to the saved adapter directory.
        device_map: device map override (e.g. ``"auto"``).
        dtype: torch dtype override.
        use_sdpa_math: when ``True``, forces math-kernel SDP and disables flash/mem-eff.
            needed on T4 GPUs for CHES scoring.
        cast_lora_fp32: when ``True``, up-casts all LoRA parameters to float32.
            Needed during CPO training for numerical stability.

    Returns:
        (model, tokenizer) tuple.
    """
    if use_sdpa_math:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    model, tokenizer = load_base_model(device_map=device_map, dtype=dtype)

    model.load_adapter(adapter_path, adapter_name="default", is_trainable=False)
    model.set_adapter("default")
    model.set_attn_implementation("sdpa")

    if cast_lora_fp32:
        for name, param in model.named_parameters():
            if "lora_" in name and param.dtype != torch.float32:
                param.data = param.data.float()

    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def setup_tokenizer(tokenizer, model):
    """Configure padding/truncation sides and add special tokens when needed.

    Used by: ches_score_calculated.py (CPO dataset preparation requires
    left-padded queries and explicit prompt/assistant tokens).

    Args:
        tokenizer: the HuggingFace tokenizer to configure.
        model: the model whose embedding table may need resizing.
    """
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "right"

    if not tokenizer.chat_template:
        if not tokenizer.pad_token:
            tokenizer.add_special_tokens({"pad_token": _PADDING_TOKEN})
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [_PROMPT_TOKEN, _ASSISTANT_TOKEN]}
        )
    else:
        if not tokenizer.pad_token:
            tokenizer.pad_token = (
                tokenizer.unk_token if tokenizer.unk_token else tokenizer.eos_token
            )

    model.resize_token_embeddings(len(tokenizer))


def apply_lora(model, rank: int = 4, alpha: int = 8, seed: int = 3407):
    """Wrap the model with LoRA PEFT adapters for supervised fine-tuning.

    Used by: fine_tune_qwen3.py.

    Args:
        model: base model returned by ``load_base_model``.
        rank: LoRA rank ``r``.
        alpha: LoRA scaling factor.
        seed: random seed for reproducibility.

    Returns:
        PEFT-wrapped model.
    """
    return FastLanguageModel.get_peft_model(
        model,
        r=rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
        use_rslora=False,
        loftq_config=None,
    )
