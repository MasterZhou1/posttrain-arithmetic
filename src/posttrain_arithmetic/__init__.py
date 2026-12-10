"""Core primitives for *The Arithmetic of LLM Post-Training*."""

from __future__ import annotations

from typing import Any

from .strata import (
    STRATA_NAMES,
    cluster_bootstrap_ols,
    decompose_strata,
    estimate_pass_at_k,
    paired_bootstrap_ci,
    stratum_step_shift,
    unbiased_p_one_minus_p,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "compose_updates": (".arithmetic", "compose_updates"),
    "negate_delta": (".arithmetic", "negate_delta"),
    "own_direction_extension": (".arithmetic", "own_direction_extension"),
    "project_lowrank_energy": (".arithmetic", "project_lowrank_energy"),
    "sign_shuffle_delta": (".arithmetic", "sign_shuffle_delta"),
    "two_run_soup": (".arithmetic", "two_run_soup"),
    "weight_average": (".arithmetic", "weight_average"),
    "ties_merge_deltas": (".ties", "ties_merge_deltas"),
    "basis_coordinates": (".geometry", "basis_coordinates"),
    "delta_cosine": (".geometry", "delta_cosine"),
    "effective_support": (".geometry", "effective_support"),
    "update_summary": (".geometry", "update_summary"),
    "transform_opd_advantages": (".opd_patches", "transform_opd_advantages"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "STRATA_NAMES",
    "basis_coordinates",
    "cluster_bootstrap_ols",
    "compose_updates",
    "decompose_strata",
    "delta_cosine",
    "effective_support",
    "estimate_pass_at_k",
    "negate_delta",
    "own_direction_extension",
    "paired_bootstrap_ci",
    "project_lowrank_energy",
    "sign_shuffle_delta",
    "stratum_step_shift",
    "ties_merge_deltas",
    "transform_opd_advantages",
    "two_run_soup",
    "unbiased_p_one_minus_p",
    "update_summary",
    "weight_average",
]
