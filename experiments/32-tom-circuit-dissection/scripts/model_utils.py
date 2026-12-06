"""Shared utilities for mechanistic circuit dissection on Qwen/Qwen3.8-27B (NF4) and Qwen3.5 models.

Provides model loading, exact dequantization of 4-bit projection matrices (`o_proj`, `out_proj`,
`down_proj`, `lm_head`), and clean helpers for per-component and per-head residual stream attribution.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import numpy as np
import torch

MAIN_REPO = Path("/home/peter-wang/Desktop/REPOS/off-policy-private")
EXP32_DIR = Path(__file__).resolve().parents[1]
TOM_DIR = Path(__file__).resolve().parents[3]
WORKTREE_ROOT = Path(__file__).resolve().parents[5]

for _script_dir in (EXP32_DIR / "scripts", EXP32_DIR / "training" / "scripts"):
    if str(_script_dir) not in sys.path:
        sys.path.insert(0, str(_script_dir))


def find_model_snapshot(repo_name: str = "Qwen--Qwen3.8-27B") -> str:
    """Return the local HuggingFace cache snapshot path for `repo_name`."""
    pattern = f"/home/peter-wang/.cache/huggingface/hub/models--{repo_name}/snapshots/*"
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No local HF snapshot found for {repo_name} ({pattern})")
    return matches[-1]


def load_qwen27b_nf4(attn_implementation: str = "sdpa"):
    """Load Qwen/Qwen3.8-27B in 4-bit NF4 on CUDA with bf16 compute and return `(model, tokenizer)`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    snap = find_model_snapshot("Qwen--Qwen3.8-27B")
    tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        snap,
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
        device_map="cuda",
        attn_implementation=attn_implementation,
        local_files_only=True,
    )
    model.eval()
    return model, tokenizer


def get_text_layers(model):
    """Return `(layers, final_norm, lm_head)` for Qwen3.5 / Qwen3.8 models."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        return lm.layers, lm.norm, model.lm_head
    return model.model.layers, model.model.norm, model.lm_head


def dequantize_linear_weight(linear_mod: torch.nn.Module) -> torch.Tensor:
    """Return the float32 `[out_features, in_features]` weight matrix of a Linear or Linear4bit layer."""
    if isinstance(linear_mod, bnb.nn.Linear4bit):
        w = bnb.functional.dequantize_4bit(
            linear_mod.weight.data,
            linear_mod.weight.quant_state,
        )
        return w.to(torch.float32)
    return linear_mod.weight.detach().to(torch.float32)


def project_linear_per_head(
    pre_proj: torch.Tensor,
    linear_mod: torch.nn.Module,
    n_heads: int,
    head_dim: int,
    target_vec: torch.Tensor,
) -> torch.Tensor:
    """Compute exact per-head dot product `<W_h x_h, target_vec>` without materializing `[H, d_model]`.

    Uses `W^T target_vec` (shape `[n_heads * head_dim]`) dotted with `pre_proj` (shape `[..., n_heads * head_dim]`),
    reshaped to `[..., n_heads]` and summed over `head_dim`. Returns float32 tensor of shape `[..., n_heads]`.
    """
    w = dequantize_linear_weight(linear_mod)  # [d_model, n_heads * head_dim]
    v = target_vec.to(device=w.device, dtype=torch.float32)
    wt_v = torch.matmul(w.t(), v)  # [n_heads * head_dim]
    x = pre_proj.to(device=w.device, dtype=torch.float32)
    prod = x * wt_v  # [..., n_heads * head_dim]
    return prod.view(*x.shape[:-1], n_heads, head_dim).sum(dim=-1)


def save_json(path: Path, data: Any) -> None:
    """Write JSON with indentation, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def unit_np(v: np.ndarray) -> np.ndarray:
    """L2-normalize along the last axis."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)
