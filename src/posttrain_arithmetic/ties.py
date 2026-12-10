"""TIES-Merging on FP32 updates anchored at S_t (Section 5.2, Appendix H).

Implements the exact operator used in the paper: per-tensor magnitude trimming
at density ``0.2`` (or ``0.5`` sensitivity check), sign election by summed
magnitude, disjoint mean over matching signs, and unit scaling (``lambda = 1.0``,
``normalize = True``, ``rescale = False``), matching ``mergekit==0.1.4``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


def _trim_tensor_by_density(tensor: torch.Tensor, density: float) -> torch.Tensor:
    """Keep the top-``density`` fraction of coordinates by magnitude (zero the rest)."""
    if density >= 1.0:
        return tensor.clone()
    flat = tensor.reshape(-1)
    k = int(density * flat.numel())
    if k < 1:
        raise ValueError(f"TIES density={density} retains zero coordinates for shape {tuple(tensor.shape)}")
    abs_flat = flat.abs()
    # Match mergekit's kthvalue / quantile threshold: keep top-k coordinates by magnitude.
    threshold = torch.kthvalue(abs_flat, flat.numel() - k).values
    mask = abs_flat > threshold
    # Break exact ties if more than k elements equal threshold.
    if int(mask.sum().item()) < k:
        eq_idx = torch.nonzero(abs_flat == threshold, as_tuple=False).flatten()
        need = k - int(mask.sum().item())
        mask[eq_idx[:need]] = True
    return torch.where(mask.reshape_as(tensor), tensor, torch.zeros_like(tensor))


def ties_merge_tensor(
    updates: Sequence[torch.Tensor],
    *,
    density: float = 0.2,
    weights: Sequence[float] | None = None,
    lambda_scale: float = 1.0,
    normalize: bool = True,
) -> torch.Tensor:
    """Apply TIES-Merging to a sequence of aligned FP32 update tensors."""
    if not updates:
        raise ValueError("TIES requires at least one update tensor")
    if not 0.0 < density <= 1.0:
        raise ValueError(f"density must be in (0, 1], got {density}")
    ref = updates[0]
    fp32_updates = [u.to(torch.float32) for u in updates]
    if any(u.shape != ref.shape or not torch.isfinite(u).all() for u in fp32_updates):
        raise ValueError("TIES updates must be finite and share the same shape")
    w = [1.0] * len(fp32_updates) if weights is None else [float(x) for x in weights]
    if len(w) != len(fp32_updates):
        raise ValueError("weights length must match updates length")

    trimmed = torch.stack([_trim_tensor_by_density(u, density) for u in fp32_updates], dim=0)
    w_vec = torch.tensor(w, dtype=torch.float32, device=ref.device).view(-1, *([1] * ref.ndim))

    # Elect consensus sign by weighted summed magnitude (sum consensus).
    weighted = trimmed * w_vec
    consensus_sign = torch.sign(weighted.sum(dim=0))
    # For ties where sum == 0, retain zero.
    agree = (torch.sign(trimmed) == consensus_sign.unsqueeze(0)) & (consensus_sign.unsqueeze(0) != 0)
    numerator = (weighted * agree).sum(dim=0)
    if normalize:
        denom = (w_vec * agree).sum(dim=0)
        merged = torch.where(denom > 0, numerator / denom, torch.zeros_like(numerator))
    else:
        merged = numerator
    return lambda_scale * merged


def ties_merge_deltas(
    anchor: Mapping[str, torch.Tensor],
    updates: Sequence[Mapping[str, torch.Tensor]],
    *,
    density: float = 0.2,
    weights: Sequence[float] | None = None,
    lambda_scale: float = 1.0,
    normalize: bool = True,
    target_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Merge a sequence of update state-dicts onto ``anchor`` using TIES (FP32 -> target dtype)."""
    out: dict[str, torch.Tensor] = {}
    for name, base in anchor.items():
        dtype = target_dtype or base.dtype
        merged_delta = ties_merge_tensor(
            [u[name] for u in updates],
            density=density,
            weights=weights,
            lambda_scale=lambda_scale,
            normalize=normalize,
        )
        out[name] = (base.to(torch.float32) + merged_delta).to(dtype)
    return out
