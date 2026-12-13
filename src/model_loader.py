"""Model and tokenizer loading for the thesis evaluations.

The loader supports 4-bit NF4 quantization so the 7B/8B causal language models
can be evaluated on limited GPU memory while using the same scoring pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(
    model_name: str,
    load_in_4bit: bool = True,
    trust_remote_code: bool = True,
):
    """Load a Hugging Face causal LM and tokenizer for log-likelihood scoring."""
    print(f"Loading model: {model_name}")
    print(f"4-bit quantization: {load_in_4bit}")

    quantization_config = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )

    model_kwargs = {
        "device_map": "auto",
        "torch_dtype": torch.float16,
        "trust_remote_code": trust_remote_code,
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def get_model_name_from_config(config_path: str | Path, model_key: str) -> str:
    """Read config.yaml and return config['models'][model_key]['name']."""
    with Path(config_path).open("r", encoding="utf-8") as file:
        config: dict[str, Any] = yaml.safe_load(file) or {}

    models = config.get("models")
    if not isinstance(models, dict):
        raise KeyError(f"No 'models' section found in config file: {config_path}")

    if model_key not in models:
        available = ", ".join(sorted(models)) or "none"
        raise KeyError(
            f"Model key {model_key!r} not found in {config_path}. "
            f"Available model keys: {available}"
        )

    model_config = models[model_key]
    if not isinstance(model_config, dict) or "name" not in model_config:
        raise KeyError(
            f"Model key {model_key!r} must map to a dictionary containing a 'name' field."
        )

    return str(model_config["name"])
