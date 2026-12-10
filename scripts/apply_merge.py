#!/usr/bin/env python3
"""Apply post-training checkpoint arithmetic, TIES merging, or structural controls.

Examples:
  # Direct addition R_t[K] + alpha * (R_s - S_s)
  python scripts/apply_merge.py --op add --recipient R_t --source-anchor S_s --source-endpoint R_s --alpha 1.0 --out merged/

  # Anchored weight average A_K = S_t + 0.5*u_t + 0.5*Delta
  python scripts/apply_merge.py --op average --anchor S_t --recipient R_t --source-anchor S_s --source-endpoint R_s --out avg/

  # General (a, b) composition S_t + a*u_t + b*Delta (Table 2)
  python scripts/apply_merge.py --op compose --anchor S_t --recipient R_t --source-anchor S_s --source-endpoint R_s --a 0.5 --b 1.0 --out comp/

  # TIES merging of u_t and Delta on S_t (density 0.2)
  python scripts/apply_merge.py --op ties --anchor S_t --recipient R_t --source-anchor S_s --source-endpoint R_s --density 0.2 --out ties/

  # Structural controls (lowrank90 / sign_shuffle / negate) on target checkpoint
  python scripts/apply_merge.py --op sign_shuffle --recipient S_t --source-anchor S_s --source-endpoint R_s --seed 0 --out shuffled/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from posttrain_arithmetic.arithmetic import (
    compose_updates,
    load_safetensors_dir,
    negate_delta,
    own_direction_extension,
    project_lowrank_energy,
    save_safetensors_dir,
    sign_shuffle_delta,
    two_run_soup,
    weight_average,
)
from posttrain_arithmetic.ties import ties_merge_deltas


def _delta(anchor: dict[str, torch.Tensor], end: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: end[k].to(torch.float32) - anchor[k].to(torch.float32) for k in anchor}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--op",
        required=True,
        choices=["add", "average", "half_own", "compose", "ties", "own_extend", "soup", "lowrank90", "sign_shuffle", "negate"],
    )
    p.add_argument("--recipient", type=Path, required=True, help="Recipient checkpoint R_t[K] (or first run R_a[K] for soup)")
    p.add_argument("--anchor", type=Path, default=None, help="Recipient SFT anchor S_t (required for average/half_own/compose/ties/own_extend)")
    p.add_argument("--source-anchor", type=Path, default=None, help="Source anchor S_s")
    p.add_argument("--source-endpoint", type=Path, default=None, help="Source endpoint R_s or O_{r->s} (or second run R_b[K] for soup)")
    p.add_argument("--alpha", type=float, default=1.0, help="Scale alpha for add / own_extend")
    p.add_argument("--a", type=float, default=0.5, help="Own-update scale a for compose")
    p.add_argument("--b", type=float, default=0.5, help="Source-update scale b for compose")
    p.add_argument("--density", type=float, default=0.2, help="Trimming density for TIES (0.2 or 0.5)")
    p.add_argument("--energy", type=float, default=0.90, help="Squared singular-value energy for lowrank90")
    p.add_argument("--seed", type=int, default=0, help="Seed for sign_shuffle")
    p.add_argument("--out", type=Path, required=True, help="Output Hugging Face checkpoint directory")
    args = p.parse_args()

    recip, cfg = load_safetensors_dir(args.recipient)

    if args.op == "soup":
        if args.source_endpoint is None:
            p.error("--source-endpoint is required for soup")
        other, _ = load_safetensors_dir(args.source_endpoint)
        merged = two_run_soup(recip, other, weight_a=0.5)
    elif args.op == "half_own":
        if args.anchor is None:
            p.error("--anchor is required for half_own")
        anc, _ = load_safetensors_dir(args.anchor)
        own = _delta(anc, recip)
        zeros = {k: torch.zeros_like(v) for k, v in own.items()}
        merged = compose_updates(anc, own, zeros, a=0.5, b=0.0)
    else:
        if args.source_anchor is None or args.source_endpoint is None:
            p.error("--source-anchor and --source-endpoint are required")
        src_a, _ = load_safetensors_dir(args.source_anchor)
        src_e, _ = load_safetensors_dir(args.source_endpoint)
        src_delta = _delta(src_a, src_e)

        if args.op == "add":
            zeros = {k: torch.zeros_like(v) for k, v in src_delta.items()}
            merged = compose_updates(recip, zeros, src_delta, a=0.0, b=args.alpha)
        elif args.op == "lowrank90":
            proj = {k: project_lowrank_energy(v, args.energy)[0] for k, v in src_delta.items()}
            merged = {k: (recip[k].to(torch.float32) + proj[k]).to(recip[k].dtype) for k in recip}
        elif args.op == "sign_shuffle":
            shuf = {k: sign_shuffle_delta(v, tensor_name=k, seed=args.seed) for k, v in src_delta.items()}
            merged = {k: (recip[k].to(torch.float32) + shuf[k]).to(recip[k].dtype) for k in recip}
        elif args.op == "negate":
            merged = {k: (recip[k].to(torch.float32) + negate_delta(src_delta[k])).to(recip[k].dtype) for k in recip}
        else:
            if args.anchor is None:
                p.error(f"--anchor is required for --op {args.op}")
            anc, _ = load_safetensors_dir(args.anchor)
            own = _delta(anc, recip)
            if args.op == "average":
                merged = weight_average(anc, recip, src_delta)
            elif args.op == "compose":
                merged = compose_updates(anc, own, src_delta, a=args.a, b=args.b)
            elif args.op == "ties":
                merged = ties_merge_deltas(anc, [own, src_delta], density=args.density)
            elif args.op == "own_extend":
                merged = own_direction_extension(recip, own, src_delta, alpha=args.alpha)
            else:
                raise AssertionError(args.op)

    save_safetensors_dir(
        merged,
        template_dir=args.recipient,
        output_dir=args.out,
        config=cfg,
        metadata={"op": args.op, "alpha": args.alpha, "a": args.a, "b": args.b, "density": args.density},
    )
    print(f"wrote {args.op} checkpoint to {args.out}")


if __name__ == "__main__":
    main()
