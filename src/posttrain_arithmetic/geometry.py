"""Parameter-space update geometry (Appendix H, Tables 22–24).

Computes effective support ``P_eff / N = (sum delta^2)^2 / (N * sum delta^4)``,
RMS magnitude, embedding energy share, pairwise and per-layer cosines, and
three-vector least-squares basis coordinates ``(a_k, b_k, c_k)`` with normalized
distances ``D_Q(k)`` and residual energy in FP64 accumulation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .arithmetic import load_safetensors_dir

_EMBED_KEYS = frozenset({"model.embed_tokens.weight", "lm_head.weight"})
_LAYER_RE = re.compile(r"model\.layers\.(\d+)\.")


def _canonical_keys(
    weights: Mapping[str, torch.Tensor], *, tied_embeddings: bool = True
) -> tuple[str, ...]:
    keys = sorted(weights.keys())
    if tied_embeddings and "model.embed_tokens.weight" in weights and "lm_head.weight" in weights:
        keys = [k for k in keys if k != "lm_head.weight"]
    return tuple(keys)


def effective_support(
    deltas: Mapping[str, torch.Tensor], *, tied_embeddings: bool = True
) -> float:
    """Normalized coordinate effective support ``P_eff / N`` in ``[0, 1]``."""
    keys = _canonical_keys(deltas, tied_embeddings=tied_embeddings)
    n_total = 0
    s2_parts: list[float] = []
    s4_parts: list[float] = []
    for k in keys:
        d = deltas[k].to(torch.float64)
        n_total += d.numel()
        sq = d.square()
        s2_parts.append(float(sq.sum().item()))
        s4_parts.append(float(sq.square().sum().item()))
    s2 = math.fsum(s2_parts)
    s4 = math.fsum(s4_parts)
    if n_total == 0 or s4 == 0.0:
        return 0.0
    return (s2 * s2) / (n_total * s4)


def delta_cosine(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    *,
    tied_embeddings: bool = True,
) -> float | None:
    """Global cosine similarity between two update state-dicts in FP64."""
    keys = _canonical_keys(left, tied_embeddings=tied_embeddings)
    dot_parts: list[float] = []
    l2_parts: list[float] = []
    r2_parts: list[float] = []
    for k in keys:
        lv = left[k].to(torch.float64)
        rv = right[k].to(torch.float64)
        dot_parts.append(float((lv * rv).sum().item()))
        l2_parts.append(float(lv.square().sum().item()))
        r2_parts.append(float(rv.square().sum().item()))
    l2 = math.fsum(l2_parts)
    r2 = math.fsum(r2_parts)
    if l2 == 0.0 or r2 == 0.0:
        return None
    return max(-1.0, min(1.0, math.fsum(dot_parts) / math.sqrt(l2 * r2)))


def per_layer_cosines(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
) -> dict[int, float]:
    """Cosine similarity grouped by transformer layer index ``model.layers.{i}.*``."""
    dots: dict[int, list[float]] = {}
    l2s: dict[int, list[float]] = {}
    r2s: dict[int, list[float]] = {}
    for k in sorted(left.keys()):
        m = _LAYER_RE.search(k)
        if not m:
            continue
        layer = int(m.group(1))
        lv = left[k].to(torch.float64)
        rv = right[k].to(torch.float64)
        dots.setdefault(layer, []).append(float((lv * rv).sum().item()))
        l2s.setdefault(layer, []).append(float(lv.square().sum().item()))
        r2s.setdefault(layer, []).append(float(rv.square().sum().item()))
    out: dict[int, float] = {}
    for layer in sorted(dots):
        l2 = math.fsum(l2s[layer])
        r2 = math.fsum(r2s[layer])
        if l2 > 0.0 and r2 > 0.0:
            out[layer] = max(-1.0, min(1.0, math.fsum(dots[layer]) / math.sqrt(l2 * r2)))
    return out


def update_summary(
    deltas: Mapping[str, torch.Tensor], *, tied_embeddings: bool = True
) -> dict[str, float]:
    """Return L2 norm, RMS, effective support (%), and embedding energy share (Table 23)."""
    keys = _canonical_keys(deltas, tied_embeddings=tied_embeddings)
    n_total = 0
    s2_parts: list[float] = []
    s4_parts: list[float] = []
    emb_parts: list[float] = []
    for k in keys:
        d = deltas[k].to(torch.float64)
        n_total += d.numel()
        sq = d.square()
        e = float(sq.sum().item())
        s2_parts.append(e)
        s4_parts.append(float(sq.square().sum().item()))
        if k in _EMBED_KEYS:
            emb_parts.append(e)
    s2 = math.fsum(s2_parts)
    s4 = math.fsum(s4_parts)
    p_eff_pct = 0.0 if (n_total == 0 or s4 == 0.0) else 100.0 * (s2 * s2) / (n_total * s4)
    rms = 0.0 if n_total == 0 else math.sqrt(s2 / n_total)
    emb_share = 0.0 if s2 == 0.0 else math.fsum(emb_parts) / s2
    return {
        "n_params": float(n_total),
        "l2_norm": math.sqrt(s2),
        "rms": rms,
        "effective_support_pct": p_eff_pct,
        "embedding_share": emb_share,
    }


def basis_coordinates(
    offset_y: Mapping[str, torch.Tensor],
    own_delta: Mapping[str, torch.Tensor],
    source_delta: Mapping[str, torch.Tensor],
    sft_diff: Mapping[str, torch.Tensor],
    *,
    tied_embeddings: bool = True,
) -> dict[str, Any]:
    """Project ``y = theta - S_t`` onto ``span(Delta^R_t, Delta^R_s, S_s - S_t)`` (Appendix H).

    Returns least-squares coefficients ``(a, b, c)``, residual energy fraction,
    Gram condition number, and normalized distances ``D_sum``, ``D_transferred``, ``D_teacher``.
    """
    keys = _canonical_keys(offset_y, tied_embeddings=tied_embeddings)
    vecs = (own_delta, source_delta, sft_diff)
    G = np.zeros((3, 3), dtype=np.float64)
    rhs = np.zeros(3, dtype=np.float64)
    y_sq = 0.0

    for k in keys:
        yv = offset_y[k].to(torch.float64)
        y_sq += float(yv.square().sum().item())
        bv = [v[k].to(torch.float64) for v in vecs]
        for i in range(3):
            rhs[i] += float((bv[i] * yv).sum().item())
            for j in range(i, 3):
                val = float((bv[i] * bv[j]).sum().item())
                G[i, j] += val
                if i != j:
                    G[j, i] += val

    coords = np.linalg.solve(G, rhs)
    proj_sq = float(coords @ G @ coords)
    res_sq = max(0.0, y_sq - proj_sq)
    residual_energy = 0.0 if y_sq == 0.0 else res_sq / y_sq
    cond = float(np.linalg.cond(G))

    # Normalized Euclidean distances D_Q = ||theta - Q|| / ||Q - R_t||
    # In basis coordinates: R_t=(1,0,0), sum=(1,1,0), transferred=(0,1,0), teacher=(0,1,1).
    start = np.array([1.0, 0.0, 0.0])
    refs = {
        "D_sum": np.array([1.0, 1.0, 0.0]),
        "D_transferred": np.array([0.0, 1.0, 0.0]),
        "D_teacher": np.array([0.0, 1.0, 1.0]),
    }
    distances: dict[str, float] = {}
    for name, q in refs.items():
        diff_q = coords - q
        num_sq = max(0.0, float(diff_q @ G @ diff_q) + res_sq)
        den_sq = float((q - start) @ G @ (q - start))
        distances[name] = math.sqrt(num_sq / den_sq) if den_sq > 0.0 else float("nan")

    return {
        "a_own": float(coords[0]),
        "b_source": float(coords[1]),
        "c_sft_diff": float(coords[2]),
        "residual_energy": residual_energy,
        "basis_condition_number": cond,
        **distances,
    }


def load_delta_from_dirs(
    anchor_dir: str | Path, endpoint_dir: str | Path
) -> tuple[dict[str, torch.Tensor], bool]:
    """Compute ``endpoint - anchor`` in FP32 from two local safetensors directories."""
    anchor, cfg_a = load_safetensors_dir(anchor_dir)
    end, _ = load_safetensors_dir(endpoint_dir)
    tied = bool(cfg_a.get("tie_word_embeddings", False))
    deltas = {k: end[k].to(torch.float32) - anchor[k].to(torch.float32) for k in anchor}
    return deltas, tied
