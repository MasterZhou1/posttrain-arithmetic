"""Problem-level stratum decomposition, bootstrap inference, and pass@k statistics.

Implements Definition 2, Proposition 1 (Equations 4–5), paired problem-level
bootstrap intervals (Appendix H), direction-clustered fixed-margin OLS regression
(Section 6.1), and unbiased pass@k / p_x(1 - p_x) estimators (Section 6.2).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

STRATA_NAMES = ("teacher_only", "recipient_only", "both", "neither")


@dataclass(frozen=True)
class StratumDecomposition:
    """Exact four-stratum accounting of ``Y(after) - Y(recipient)`` (Proposition 1)."""

    n_problems: int
    recipient_acc_pp: float
    teacher_acc_pp: float
    after_acc_pp: float
    gain_pp: float
    weights: dict[str, float]
    counts: dict[str, int]
    rates_pp: dict[str, float]
    shares_pp: dict[str, float]
    after_acc_by_stratum_pp: dict[str, float]


def _as_binary(values: Sequence[int | bool]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int8)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("correctness vectors must be non-empty 1D sequences")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("correctness vectors must contain only 0 and 1")
    return arr


def decompose_strata(
    recipient_correct: Sequence[int | bool],
    teacher_correct: Sequence[int | bool],
    after_correct: Sequence[int | bool],
) -> StratumDecomposition:
    """Partition problems into ``U_T, U_R, U_B, U_N`` and verify ``g = sum_s w_s * r_s``."""
    r = _as_binary(recipient_correct)
    t = _as_binary(teacher_correct)
    a = _as_binary(after_correct)
    if not (r.size == t.size == a.size):
        raise ValueError("recipient, teacher, and after vectors must have equal length")

    n = int(r.size)
    masks = {
        "teacher_only": (t == 1) & (r == 0),
        "recipient_only": (t == 0) & (r == 1),
        "both": (t == 1) & (r == 1),
        "neither": (t == 0) & (r == 0),
    }

    weights: dict[str, float] = {}
    counts: dict[str, int] = {}
    rates_pp: dict[str, float] = {}
    shares_pp: dict[str, float] = {}
    after_acc_by_stratum_pp: dict[str, float] = {}

    for name, mask in masks.items():
        cnt = int(mask.sum())
        counts[name] = cnt
        weights[name] = cnt / n
        if cnt == 0:
            rates_pp[name] = 0.0
            shares_pp[name] = 0.0
            after_acc_by_stratum_pp[name] = float("nan")
        else:
            rate = 100.0 * float((a[mask] - r[mask]).mean())
            rates_pp[name] = rate
            shares_pp[name] = weights[name] * rate
            after_acc_by_stratum_pp[name] = 100.0 * float(a[mask].mean())

    r_acc = 100.0 * float(r.mean())
    t_acc = 100.0 * float(t.mean())
    a_acc = 100.0 * float(a.mean())
    return StratumDecomposition(
        n_problems=n,
        recipient_acc_pp=r_acc,
        teacher_acc_pp=t_acc,
        after_acc_pp=a_acc,
        gain_pp=a_acc - r_acc,
        weights=weights,
        counts=counts,
        rates_pp=rates_pp,
        shares_pp=shares_pp,
        after_acc_by_stratum_pp=after_acc_by_stratum_pp,
    )


def stratum_step_shift(
    early: StratumDecomposition, late: StratumDecomposition
) -> dict[str, float]:
    """Exact three-term shift ``g' - g`` across two recipient steps (Equation 5)."""
    weights_shift = sum((late.weights[s] - early.weights[s]) * early.rates_pp[s] for s in STRATA_NAMES)
    rates_shift = sum(early.weights[s] * (late.rates_pp[s] - early.rates_pp[s]) for s in STRATA_NAMES)
    interaction = sum(
        (late.weights[s] - early.weights[s]) * (late.rates_pp[s] - early.rates_pp[s])
        for s in STRATA_NAMES
    )
    return {
        "total_shift_pp": late.gain_pp - early.gain_pp,
        "weights_shift_pp": weights_shift,
        "rates_shift_pp": rates_shift,
        "interaction_pp": interaction,
    }


def paired_bootstrap_ci(
    before_correct: Sequence[int | bool],
    after_correct: Sequence[int | bool],
    *,
    n_draws: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, tuple[float, float]]:
    """Paired problem-level percentile bootstrap CI for ``Y(after) - Y(before)`` in pp."""
    b = _as_binary(before_correct).astype(np.float64)
    a = _as_binary(after_correct).astype(np.float64)
    if b.size != a.size:
        raise ValueError("before and after vectors must have equal length")
    diff = 100.0 * (a - b)
    estimate = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_draws, diff.size))
    samples = diff[idx].mean(axis=1)
    lo, hi = np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0])
    return estimate, (float(lo), float(hi))


def cluster_bootstrap_ols(
    gains_pp: Sequence[float],
    late_indicator: Sequence[int | float],
    margins_pp: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    n_draws: int = 2000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Regress addition gain on late-recipient indicator and margin with direction-cluster bootstrap (Table 4)."""
    y = np.asarray(gains_pp, dtype=np.float64)
    x_late = np.asarray(late_indicator, dtype=np.float64)
    x_margin = np.asarray(margins_pp, dtype=np.float64)
    clusters = np.asarray(cluster_ids)
    if not (y.size == x_late.size == x_margin.size == clusters.size):
        raise ValueError("all regression inputs must have equal length")

    X = np.column_stack([np.ones_like(y), x_late, x_margin])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    unique_clusters = np.unique(clusters)
    cluster_indices = [np.flatnonzero(clusters == c) for c in unique_clusters]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_draws):
        chosen = rng.integers(0, len(cluster_indices), size=len(cluster_indices))
        idx = np.concatenate([cluster_indices[c] for c in chosen])
        Xb, yb = X[idx], y[idx]
        if np.linalg.matrix_rank(Xb) < 3:
            continue
        b_hat, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
        boot.append(b_hat)
    boot_arr = np.asarray(boot, dtype=np.float64)

    names = ("intercept", "late_minus_early_pp", "gain_per_margin_point")
    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names):
        lo, hi = np.quantile(boot_arr[:, j], [0.025, 0.975])
        out[name] = {"coef": float(beta[j]), "ci_low": float(lo), "ci_high": float(hi)}
    return out


def estimate_pass_at_k(n_samples: int, n_correct: int, k: int) -> float:
    """Unbiased Chen et al. estimator of ``pass@k`` from ``n_samples`` rollouts."""
    if not (0 <= n_correct <= n_samples) or not (1 <= k <= n_samples):
        raise ValueError(f"invalid pass@k arguments: n={n_samples}, c={n_correct}, k={k}")
    if n_samples - n_correct < k:
        return 1.0
    return 1.0 - math.comb(n_samples - n_correct, k) / math.comb(n_samples, k)


def unbiased_p_one_minus_p(n_samples: int, n_correct: int) -> float:
    """Unbiased estimator of ``p_x (1 - p_x)`` from ``n >= 2`` i.i.d. rollouts (Table 6)."""
    if n_samples < 2 or not (0 <= n_correct <= n_samples):
        raise ValueError(f"invalid arguments: n={n_samples}, c={n_correct}")
    return (n_correct * (n_samples - n_correct)) / (n_samples * (n_samples - 1))
