"""verl==0.8.0 OPD patches: current-batch normalization & token-advantage variants.

Implements the two OPD interventions described in Appendix A and Appendix H:
1. ``install_normalization_patch()`` refreshes ``config.global_batch_info`` on
   every microbatch so the first microbatch on each actor rank uses current-step
   token normalization rather than stale statistics from the previous step.
2. ``transform_opd_advantages()`` / ``install_signal_patch()`` implements the
   three distillation variants of Section 4.3 and Appendix F:
   - ``"full"``: standard sampled-token OPD advantage ``log pi_T - log pi_theta``;
   - ``"positive"``: zeroes negative token advantages (positive-only variant);
   - ``"matched_random"``: drops tokens at random within 16 magnitude-rank bins
     matching the positive-only token count per bin (random-deletion control).
"""

from __future__ import annotations

import functools
import os
import sys
import threading

import torch

VALID_SIGNAL_MODES = frozenset({"full", "positive", "matched_random"})
MAX_MAGNITUDE_BINS = 16
DEFAULT_SIGNAL_SEED = 47047
_LOSS_MODULE = "verl.trainer.distillation.losses"
_PACKAGE_MODULE = "verl.trainer.distillation"
_ENGINE_MODULE = "verl.workers.engine_workers"
_NORM_MARK = "_posttrain_arithmetic_norm_patch"
_SIG_MARK = "_posttrain_arithmetic_signal_patch"


def transform_opd_advantages(
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    mode: str = "full",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Transform detached OPD token advantages while preserving ``response_mask``."""
    if mode not in VALID_SIGNAL_MODES:
        raise ValueError(f"Unsupported OPD signal mode {mode!r}; expected {sorted(VALID_SIGNAL_MODES)}")
    if advantages.shape != response_mask.shape:
        raise ValueError(f"Shape mismatch: {advantages.shape} vs {response_mask.shape}")

    valid = response_mask.bool()
    if mode == "full":
        transformed = advantages
    elif mode == "positive":
        transformed = advantages.where(valid & advantages.gt(0), advantages.new_zeros(()))
    else:
        if generator is None:
            generator = torch.Generator(device=advantages.device).manual_seed(DEFAULT_SIGNAL_SEED)
        flat_adv = advantages.reshape(-1)
        flat_valid = valid.reshape(-1)
        nz = torch.nonzero(flat_valid & flat_adv.ne(0), as_tuple=False).flatten()
        flat_keep = torch.zeros_like(flat_valid)
        if nz.numel():
            sorted_idx = nz[torch.sort(flat_adv[nz].abs(), stable=True).indices]
            n_bins = min(MAX_MAGNITUDE_BINS, int(sorted_idx.numel()))
            for rbin in torch.tensor_split(sorted_idx, n_bins):
                n_pos = int(flat_adv[rbin].gt(0).sum().item())
                if n_pos:
                    perm = torch.randperm(rbin.numel(), generator=generator, device=advantages.device)
                    flat_keep[rbin[perm[:n_pos]]] = True
        transformed = torch.where(flat_keep.reshape_as(advantages), advantages, advantages.new_zeros(()))

    positive = valid & advantages.gt(0)
    kept = valid & transformed.ne(0)
    valid_cnt = int(valid.sum().item())
    denom = float(valid_cnt) if valid_cnt else 1.0
    pos_abs = float(advantages[positive].detach().float().abs().sum().item())
    kept_abs = float(transformed[kept].detach().float().abs().sum().item())
    metrics = {
        "valid_token_count": float(valid_cnt),
        "positive_fraction": float(positive.sum().item()) / denom,
        "kept_fraction": float(kept.sum().item()) / denom,
        "abs_ratio_to_positive": (1.0 if kept_abs == 0.0 else 0.0) if pos_abs == 0.0 else kept_abs / pos_abs,
    }
    return transformed, metrics


def _wrap_normalization(original):
    @functools.wraps(original)
    def distillation_ppo_loss(
        config,
        distillation_config,
        model_output=None,
        data=None,
        dp_group=None,
        student_logits=None,
        data_format="thd",
    ):
        if student_logits is None:
            config.global_batch_info.update(
                {
                    "dp_size": data["dp_size"],
                    "batch_num_tokens": data["batch_num_tokens"],
                    "global_batch_size": data["global_batch_size"],
                    "loss_scale_factor": config.loss_scale_factor,
                }
            )
        return original(
            config,
            distillation_config,
            model_output=model_output,
            data=data,
            dp_group=dp_group,
            student_logits=student_logits,
            data_format=data_format,
        )

    setattr(distillation_ppo_loss, _NORM_MARK, True)
    return distillation_ppo_loss


def _wrap_signal_getter(original_getter, mode: str, seed: int):
    lock = threading.Lock()
    generators: dict[str, torch.Generator] = {}
    wrappers: dict[object, object] = {}
    rank = int(os.environ.get("RANK", "0"))

    def _gen(device) -> torch.Generator:
        key = str(device)
        with lock:
            if key not in generators:
                generators[key] = torch.Generator(device=device).manual_seed(seed + rank)
            return generators[key]

    @functools.wraps(original_getter)
    def get_policy_loss_fn(name):
        orig_loss = original_getter(name)
        if orig_loss in wrappers:
            return wrappers[orig_loss]

        @functools.wraps(orig_loss)
        def policy_loss_fn(
            old_log_prob,
            log_prob,
            advantages,
            response_mask,
            loss_agg_mode="token-mean",
            config=None,
            rollout_is_weights=None,
        ):
            transformed, sig_metrics = transform_opd_advantages(
                advantages, response_mask, mode=mode, generator=_gen(advantages.device)
            )
            loss, metrics = orig_loss(
                old_log_prob=old_log_prob,
                log_prob=log_prob,
                advantages=transformed,
                response_mask=response_mask,
                loss_agg_mode=loss_agg_mode,
                config=config,
                rollout_is_weights=rollout_is_weights,
            )
            metrics.update({f"actor/opd_signal_{k}": v for k, v in sig_metrics.items()})
            return loss, metrics

        wrappers[orig_loss] = policy_loss_fn
        return policy_loss_fn

    setattr(get_policy_loss_fn, _SIG_MARK, mode)
    return get_policy_loss_fn


def patch_verl_opd_module(losses_module, *, signal_mode: str = "full", seed: int = DEFAULT_SIGNAL_SEED) -> None:
    """Apply normalization and optional signal-intervention patches to ``verl.trainer.distillation.losses``."""
    if not getattr(losses_module.distillation_ppo_loss, _NORM_MARK, False):
        wrapped = _wrap_normalization(losses_module.distillation_ppo_loss)
        losses_module.distillation_ppo_loss = wrapped
        for mod_name in (_PACKAGE_MODULE, _ENGINE_MODULE):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "distillation_ppo_loss"):
                mod.distillation_ppo_loss = wrapped

    if signal_mode != "full":
        cur = losses_module.get_policy_loss_fn
        if getattr(cur, _SIG_MARK, None) != signal_mode:
            base = getattr(cur, "__wrapped__", cur)
            losses_module.get_policy_loss_fn = _wrap_signal_getter(base, signal_mode, seed)
