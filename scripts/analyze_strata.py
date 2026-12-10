#!/usr/bin/env python3
"""Run four-stratum decomposition and paired bootstrap CI on binary correctness banks.

Each input JSON or JSONL file must contain either a list of ``0/1`` correctness
values or records with a boolean/integer ``correct`` field (aligned by problem order).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from posttrain_arithmetic.strata import decompose_strata, paired_bootstrap_ci


def _load_correctness(path: Path) -> list[int]:
    raw = path.read_text().strip()
    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        items = parsed["correct"] if isinstance(parsed, dict) and "correct" in parsed else parsed
    return [int(x["correct"] if isinstance(x, dict) else x) for x in items]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipient", type=Path, required=True, help="Correctness file for recipient R_t[K]")
    p.add_argument("--teacher", type=Path, required=True, help="Correctness file for source teacher R_s")
    p.add_argument("--after", type=Path, required=True, help="Correctness file for merged/distilled checkpoint")
    p.add_argument("--n-draws", type=int, default=2000, help="Bootstrap draws")
    p.add_argument("--seed", type=int, default=0, help="Bootstrap seed")
    args = p.parse_args()

    r = _load_correctness(args.recipient)
    t = _load_correctness(args.teacher)
    a = _load_correctness(args.after)
    decomp = decompose_strata(r, t, a)
    est, ci = paired_bootstrap_ci(r, a, n_draws=args.n_draws, seed=args.seed)
    out = {
        **dataclasses.asdict(decomp),
        "bootstrap_gain_pp": est,
        "bootstrap_ci_95_pp": [ci[0], ci[1]],
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
