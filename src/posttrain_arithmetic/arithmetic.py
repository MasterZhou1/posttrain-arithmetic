"""Checkpoint arithmetic and structural controls (Sections 3.2, 4.1, 4.2, 5.1, 6.3, Appendix H).

All operations accumulate updates in FP32 and cast back to the target checkpoint's
storage precision (typically BF16), respecting tied input/output embeddings when
reading and writing Hugging Face safetensors directories.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

_CONTROL_SEED_BASE = "posttrain-arithmetic.structural-controls.v1"
_SIGN_CHUNK = 1 << 20
_EMBEDDING_KEY = "model.embed_tokens.weight"
_LM_HEAD_KEY = "lm_head.weight"
_SINGLE_SHARD = "model.safetensors"
_INDEX_FILE = "model.safetensors.index.json"


# ------------------------------------------------------------------ tensor-level kernels


def project_lowrank_energy(
    delta: torch.Tensor, energy_threshold: float = 0.90
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Project a 2D+ weight update onto the leading singular directions capturing
    ``energy_threshold`` of squared singular values (Appendix H).

    1D parameters (e.g., LayerNorm scales or biases) are returned unchanged.
    """
    if not 0.0 < energy_threshold <= 1.0:
        raise ValueError(f"energy_threshold must be in (0, 1], got {energy_threshold}")
    if delta.ndim < 2:
        return delta.clone(), {"applicable": False, "policy": "retain_1d"}
    matrix = delta.to(torch.float32).reshape(delta.shape[0], -1)
    max_rank = min(matrix.shape)
    if torch.count_nonzero(matrix).item() == 0:
        return torch.zeros_like(delta, dtype=torch.float32), {
            "applicable": True,
            "rank": 0,
            "max_rank": max_rank,
            "retained_energy_fraction": 0.0,
        }
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    energy = s.to(torch.float64).square()
    cumulative = torch.cumsum(energy, dim=0) / energy.sum()
    rank = int(torch.searchsorted(cumulative, torch.tensor(energy_threshold, dtype=torch.float64)).item()) + 1
    rank = min(rank, max_rank)
    approx = ((u[:, :rank] * s[:rank]) @ vh[:rank, :]).reshape(delta.shape)
    return approx, {
        "applicable": True,
        "rank": rank,
        "max_rank": max_rank,
        "retained_energy_fraction": float(cumulative[rank - 1].item()),
    }


def _derived_seed(seed: int, tensor_name: str, family: str) -> int:
    payload = f"{_CONTROL_SEED_BASE}\0{seed}\0{tensor_name}\0{family}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def sign_shuffle_delta(
    delta: torch.Tensor, *, tensor_name: str, seed: int = 0
) -> torch.Tensor:
    """Multiply every coordinate by an independent Rademacher (+1/-1) sign.

    Preserves exact L2 norm and coordinate magnitudes while destroying direction.
    """
    gen = torch.Generator(device="cpu").manual_seed(_derived_seed(seed, tensor_name, "sign_shuffle"))
    out = delta.to(torch.float32).clone()
    flat = out.reshape(-1)
    for start in range(0, flat.numel(), _SIGN_CHUNK):
        stop = min(start + _SIGN_CHUNK, flat.numel())
        signs = torch.randint(0, 2, (stop - start,), generator=gen, dtype=torch.int8).to(flat.dtype)
        signs.mul_(2).sub_(1)
        flat[start:stop].mul_(signs)
    return out


def negate_delta(delta: torch.Tensor) -> torch.Tensor:
    """Return ``-delta`` in FP32."""
    return -delta.to(torch.float32)


def compose_updates(
    anchor: Mapping[str, torch.Tensor],
    own_update: Mapping[str, torch.Tensor],
    source_update: Mapping[str, torch.Tensor],
    *,
    a: float,
    b: float,
    target_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Compute ``anchor + a * own_update + b * source_update`` in FP32 (Section 5.1)."""
    out: dict[str, torch.Tensor] = {}
    for name, base in anchor.items():
        dtype = target_dtype or base.dtype
        val = base.to(torch.float32) + a * own_update[name].to(torch.float32) + b * source_update[name].to(torch.float32)
        out[name] = val.to(dtype)
    return out


def weight_average(
    sft_anchor: Mapping[str, torch.Tensor],
    recipient: Mapping[str, torch.Tensor],
    source_delta: Mapping[str, torch.Tensor],
    *,
    target_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Anchored weight average ``A_K = S_t + 0.5 * (R_t[K] - S_t) + 0.5 * Delta`` (Def. 1)."""
    own = {k: recipient[k].to(torch.float32) - sft_anchor[k].to(torch.float32) for k in sft_anchor}
    return compose_updates(sft_anchor, own, source_delta, a=0.5, b=0.5, target_dtype=target_dtype)


def own_direction_extension(
    recipient: Mapping[str, torch.Tensor],
    own_update: Mapping[str, torch.Tensor],
    source_update: Mapping[str, torch.Tensor],
    *,
    alpha: float,
    target_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Extend ``recipient`` along its own update by norm ``alpha * ||source_update||`` (Table 10)."""
    own_sq = sum(float(t.to(torch.float64).square().sum().item()) for t in own_update.values())
    src_sq = sum(float(t.to(torch.float64).square().sum().item()) for t in source_update.values())
    if own_sq == 0.0:
        raise ValueError("own_update has zero norm; cannot normalize own direction")
    factor = alpha * math.sqrt(src_sq / own_sq)
    out: dict[str, torch.Tensor] = {}
    for name, base in recipient.items():
        dtype = target_dtype or base.dtype
        val = base.to(torch.float32) + factor * own_update[name].to(torch.float32)
        out[name] = val.to(dtype)
    return out


def two_run_soup(
    ckpt_a: Mapping[str, torch.Tensor],
    ckpt_b: Mapping[str, torch.Tensor],
    *,
    weight_a: float = 0.5,
    target_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Direct checkpoint average ``w * R_a[K] + (1 - w) * R_b[K]`` (Section 6.3)."""
    weight_b = 1.0 - weight_a
    out: dict[str, torch.Tensor] = {}
    for name, ta in ckpt_a.items():
        dtype = target_dtype or ta.dtype
        val = weight_a * ta.to(torch.float32) + weight_b * ckpt_b[name].to(torch.float32)
        out[name] = val.to(dtype)
    return out


# ------------------------------------------------------------------ HF safetensors I/O


def load_safetensors_dir(model_dir: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load all weights and ``config.json`` from a local Hugging Face safetensors directory."""
    from safetensors import safe_open

    path = Path(model_dir)
    config = json.loads((path / "config.json").read_text()) if (path / "config.json").is_file() else {}
    single = path / _SINGLE_SHARD
    index = path / _INDEX_FILE
    weights: dict[str, torch.Tensor] = {}
    if single.is_file():
        with safe_open(single, framework="pt", device="cpu") as f:
            for key in f.keys():
                weights[key] = f.get_tensor(key)
    elif index.is_file():
        wmap = json.loads(index.read_text())["weight_map"]
        for shard in sorted(set(wmap.values())):
            with safe_open(path / shard, framework="pt", device="cpu") as f:
                for key in f.keys():
                    weights[key] = f.get_tensor(key)
    else:
        raise FileNotFoundError(f"No {_SINGLE_SHARD} or {_INDEX_FILE} under {path}")
    return weights, config


def save_safetensors_dir(
    weights: Mapping[str, torch.Tensor],
    template_dir: str | Path,
    output_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save weights as safetensors while copying tokenizer/config assets from ``template_dir``."""
    from safetensors.torch import save_file

    src = Path(template_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name != _INDEX_FILE:
            shutil.copy2(item, dst / item.name)

    tensors = dict(weights)
    if config and config.get("tie_word_embeddings") and _EMBEDDING_KEY in tensors and _LM_HEAD_KEY in tensors:
        tensors[_LM_HEAD_KEY] = tensors[_EMBEDDING_KEY].clone()

    save_file(tensors, str(dst / _SINGLE_SHARD))
    if metadata is not None:
        (dst / "merge_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dst
