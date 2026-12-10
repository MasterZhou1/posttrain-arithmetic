#!/usr/bin/env python3
"""Compute parameter-space update geometry for Hugging Face checkpoints (Appendix H)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from posttrain_arithmetic.geometry import (
    basis_coordinates,
    delta_cosine,
    load_delta_from_dirs,
    per_layer_cosines,
    update_summary,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor", type=Path, required=True, help="Anchor checkpoint (e.g., S_t or R_t)")
    p.add_argument("--endpoint", type=Path, required=True, help="Endpoint checkpoint (e.g., R_t or O_K)")
    p.add_argument("--ref-anchor", type=Path, default=None, help="Optional reference anchor for cosine comparison")
    p.add_argument("--ref-endpoint", type=Path, default=None, help="Optional reference endpoint for cosine comparison")
    p.add_argument("--sft-source", type=Path, default=None, help="Optional S_s for 3-vector basis projection")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = p.parse_args()

    delta, tied = load_delta_from_dirs(args.anchor, args.endpoint)
    result: dict[str, object] = {"summary": update_summary(delta, tied_embeddings=tied)}

    if args.ref_anchor is not None and args.ref_endpoint is not None:
        ref_delta, _ = load_delta_from_dirs(args.ref_anchor, args.ref_endpoint)
        result["global_cosine"] = delta_cosine(delta, ref_delta, tied_embeddings=tied)
        result["per_layer_cosine"] = per_layer_cosines(delta, ref_delta)

        if args.sft_source is not None:
            sft_diff, _ = load_delta_from_dirs(args.anchor, args.sft_source)
            result["basis_projection"] = basis_coordinates(
                delta, ref_delta, delta, sft_diff, tied_embeddings=tied
            )

    text = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
