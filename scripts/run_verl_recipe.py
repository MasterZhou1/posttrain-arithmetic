#!/usr/bin/env python3
"""Print or execute clean ``verl==0.8.0`` commands for SFT, RLVR, and OPD (Table 9)."""

from __future__ import annotations

import argparse
import shlex
import subprocess

from posttrain_arithmetic.recipes import (
    build_opd_command,
    build_rlvr_command,
    build_sft_command,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=["sft", "rlvr", "opd"])
    p.add_argument("--model", required=True, help="Base or initial HF model path / ID (e.g. Qwen/Qwen3-0.6B)")
    p.add_argument("--teacher", default=None, help="Frozen teacher checkpoint (required for opd)")
    p.add_argument("--train-parquet", required=True, help="verl-formatted training parquet")
    p.add_argument("--output-dir", required=True, help="Checkpoint output directory")
    p.add_argument("--seed", type=int, default=1, help="Lineage random seed")
    p.add_argument("--protocol", choices=["protocol_1", "protocol_2"], default="protocol_2")
    p.add_argument("--signal-mode", choices=["full", "positive", "matched_random"], default="full")
    p.add_argument("--domain", choices=["math", "code"], default="math")
    p.add_argument("--n-gpus", type=int, default=8)
    p.add_argument("--execute", action="store_true", help="Run the command instead of only printing it")
    args = p.parse_args()

    if args.stage == "sft":
        cmd = build_sft_command(
            base_model=args.model,
            train_parquet=args.train_parquet,
            output_dir=args.output_dir,
            seed=args.seed,
            n_gpus=args.n_gpus,
        )
    elif args.stage == "rlvr":
        cmd = build_rlvr_command(
            init_model=args.model,
            train_parquet=args.train_parquet,
            output_dir=args.output_dir,
            seed=args.seed,
            domain=args.domain,
            n_gpus=args.n_gpus,
        )
    else:
        if not args.teacher:
            p.error("--teacher is required for --stage opd")
        cmd = build_opd_command(
            student_model=args.model,
            teacher_model=args.teacher,
            train_parquet=args.train_parquet,
            output_dir=args.output_dir,
            seed=args.seed,
            protocol=args.protocol,
            signal_mode=args.signal_mode,
            n_gpus=args.n_gpus,
        )

    print(" ".join(shlex.quote(c) for c in cmd))
    if args.execute:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
