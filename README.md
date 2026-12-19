<div align="center">

# The Arithmetic of LLM Post-Training:<br>Merging and Distillation on a Moving Recipient

**Yufa Zhou**<sup>1</sup> · **Yu Li**<sup>2</sup>

<sup>1</sup>Duke University · <sup>2</sup>George Washington University

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://openreview.net/forum?id=0g60hSLIgX)
[![arXiv](https://img.shields.io/badge/arXiv-2612.17722-b31b1b.svg)](https://arxiv.org/abs/2612.17722)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)

*ICLR 2027*

</div>

<p align="center"><img src="assets/fig1_teaser.png" width="90%" alt="Transfer of an RLVR update onto a moving peer lineage"></p>



**TL;DR.** Post-training pipelines chain SFT, RLVR, and on-policy distillation (OPD), yet how a fixed update learned along one lineage composes with a peer model advancing along its own RLVR trajectory has remained open. Across Qwen3 models from 0.6B to 8B parameters, RLVR and OPD updates transfer their teacher's problem-level signature cleanly to early checkpoints, but direct addition turns harmful on mature recipients as the recipient's retained own update suppresses further gains. Once direct addition flips sign, zero-cost weight averaging overtakes same-size peer distillation and matches or exceeds TIES merging across 0.6B, 1.7B, and 8B models—because peer distillation continuously forfeits recipient-only problems that weight averaging preserves.

## Main Findings

**1. Post-training updates carry their teacher's problem-level signature, but direct addition flips from helpful to harmful as the recipient matures.** Across a 3×3 student-by-teacher OPD matrix, the teacher accounts for 96%–98% of endpoint variance, and transferring an update onto an independent lineage reproduces both gained and lost items of that teacher's distilled students. Along a recipient's RLVR trajectory, however, full-scale addition drops monotonically and degrades every mature 0.6B, 1.7B, and 8B recipient (including at fixed teacher margin across three independent lineages per size). Scaling down $\alpha \in \{0.25, 0.5\}$ and own-direction controls rule out simple overshooting, whereas halving the recipient's own update restores large positive gains in every mature 1.7B and 8B pair (interaction $I(1)$ from −6.2 to −15.1 pp).

<p align="center"><img src="assets/fig2_state.png" width="92%" alt="Recipient-dependent sign reversal and controls"></p>

**2. Weight averaging overtakes same-size peer distillation once recipient-only capability grows.** On early recipients ($K \in \{0, 516\}$), weight averaging $A_K$ and one-pass peer OPD track closely. From $K=2064$ onward, weight averaging leads peer distillation in every cell by 3.0–7.9 pp at 0.6B (reaching 21.8% / 21.1% on $\mathcal{E}_{\mathrm{in}}$ vs. 16.4% / 13.2%) and outperforms peer distillation across every mature 1.7B and 8B recipient. Four-stratum decomposition shows that peer OPD continually trades teacher-only gains (14–34 pp) against recipient-only losses (27–35 pp)—even when negative token advantages are zeroed—while weight averaging retains recipient-only capability through its half-weight on the recipient's own update.

<p align="center"><img src="assets/fig3_stage.png" width="92%" alt="Weight averaging vs peer distillation along recipient checkpoints"></p>

**3. The transition replicates across 1.7B and 8B models, TIES merging, and larger teachers.** TIES merging eliminates nearly all of direct addition's degradation and beats peer distillation on every mature recipient, while equal-weight averaging $A_{4128}$ still matches or exceeds TIES in 14 of 16 mature 1.7B and 8B cells. Only distilling from a strictly larger teacher (1.7B into 0.6B) cuts recipient-only forfeiture roughly in half—matching or exceeding weight averaging across steps.

<p align="center"><img src="assets/fig4_replication.png" width="92%" alt="Replication across 1.7B/8B, TIES merging, and a larger 1.7B teacher"></p>

## Quick Start

### 1. Reproduce all paper figures and tables (CPU, ~5 seconds)

```bash
pip install -e ".[dev]"
make all
```

`make all` runs the pure-CPU unit test suite (`make test`), regenerates all main and appendix LaTeX tables (`make tables` → `out/tables/`), and regenerates all 7 publication vector PDF figures (`make figures` → `out/figures/`).

### 2. Run stratum decomposition, checkpoint arithmetic, or geometry analysis in Python

```python
from posttrain_arithmetic import (
    compose_updates,
    decompose_strata,
    effective_support,
    ties_merge_deltas,
    transform_opd_advantages,
    weight_average,
)

# Exact four-stratum accounting of any transfer operation (Proposition 1)
decomp = decompose_strata(recipient_correct, teacher_correct, after_correct)
print(decomp.weights, decomp.rates_pp, decomp.shares_pp)

# Linear composition S_t + a * u_t + b * Delta in FP32 -> BF16 (Section 5.1)
merged = compose_updates(sft_anchor, own_delta, source_delta, a=0.5, b=0.5)

# TIES merging (density=0.2, sum consensus, disjoint mean)
ties_ckpt = ties_merge_deltas(sft_anchor, [own_delta, source_delta], density=0.2)

# Positive-only / rank-binned matched-random OPD advantage intervention (Appendix F)
transformed_adv, metrics = transform_opd_advantages(advantages, response_mask, mode="positive")
```

### 3. CLI tools for checkpoints, evaluation banks, and `verl==0.8.0` training recipes

```bash
# Apply checkpoint addition, anchored average A_K, (a,b) composition, TIES, or structural controls
python scripts/apply_merge.py --op average \
  --anchor ckpts/L1_SFT --recipient ckpts/L1_R4128 \
  --source-anchor ckpts/L2_SFT --source-endpoint ckpts/L2_R4128 \
  --out runs/L1_avg_4128

# Compute streaming parameter-space geometry (P_eff/N, RMS, embedding share, cosines)
python scripts/analyze_geometry.py \
  --anchor ckpts/L1_SFT --endpoint ckpts/L1_R4128 \
  --ref-anchor ckpts/L2_SFT --ref-endpoint ckpts/L2_R4128

# Run four-stratum decomposition + paired bootstrap CI on binary correctness banks
python scripts/analyze_strata.py \
  --recipient eval/L1_R4128.jsonl --teacher eval/L2_R4128.jsonl --after eval/L1_avg.jsonl

# Print (or pass --execute to run) clean verl==0.8.0 commands for SFT, RLVR, Math/Code OPD
python scripts/run_verl_recipe.py --stage opd --protocol protocol_2 \
  --model ckpts/L1_R4128 --teacher ckpts/L2_R4128 \
  --train-parquet data/math_prompts.parquet --output-dir runs/opd_L1 --seed 1
```

For GPU training and strict math/code verification, install optional training dependencies:

```bash
pip install -e ".[train]"
```

## Paper ↔ Code

| Paper Component | Implementation / Data |
|---|---|
| Checkpoint arithmetic, $(a,b)$ composition, $A_K$, $H_K$, own-direction extension, two-run soup, SVD-90 / sign-shuffle / negation controls (Sec. 3.2, 4.1–4.2, 5.1, 6.3, App. H) | [`src/posttrain_arithmetic/arithmetic.py`](src/posttrain_arithmetic/arithmetic.py), [`scripts/apply_merge.py`](scripts/apply_merge.py) |
| TIES merging on FP32 updates anchored at $S_t$ (Sec. 5.2, App. A) | [`src/posttrain_arithmetic/ties.py`](src/posttrain_arithmetic/ties.py) |
| Four-stratum decomposition, Proposition 1 identities, paired & cluster bootstrap, fixed-margin OLS, `pass@k` & unbiased $p_x(1-p_x)$ (Sec. 3.3, 6.1–6.2, App. H) | [`src/posttrain_arithmetic/strata.py`](src/posttrain_arithmetic/strata.py), [`scripts/analyze_strata.py`](scripts/analyze_strata.py) |
| Parameter-space geometry: $P_{\mathrm{eff}}/N$, RMS, embedding share, per-layer cosines, 3-vector basis coordinates & distances (App. H) | [`src/posttrain_arithmetic/geometry.py`](src/posttrain_arithmetic/geometry.py), [`scripts/analyze_geometry.py`](scripts/analyze_geometry.py) |
| Strict `math-verify` scorer & binary code unit-test reward (Sec. 3.1, 6.3) | [`src/posttrain_arithmetic/scoring.py`](src/posttrain_arithmetic/scoring.py) |
| `verl==0.8.0` OPD current-batch normalization & positive-only / matched-random signal patches (App. A, F, H) | [`src/posttrain_arithmetic/opd_patches.py`](src/posttrain_arithmetic/opd_patches.py) |
| Clean `verl==0.8.0` SFT / RLVR / OPD / Code-RLVR training recipes (Sec. 6.3, Table 9, App. A) | [`src/posttrain_arithmetic/recipes.py`](src/posttrain_arithmetic/recipes.py), [`scripts/run_verl_recipe.py`](scripts/run_verl_recipe.py) |
| Sanitized aggregate results (~460 KB total) | [`data/paper_results.json`](data/paper_results.json), [`data/generality_checks.json`](data/generality_checks.json) ([`DATA_SCHEMA.md`](data/DATA_SCHEMA.md)) |
| Publication table & vector figure generators | [`scripts/reproduce_tables.py`](scripts/reproduce_tables.py), [`scripts/reproduce_figures.py`](scripts/reproduce_figures.py) |

## Citation

```bibtex
@inproceedings{zhou2027posttrainarithmetic,
  title     = {The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving Recipient},
  author    = {Zhou, Yufa and Li, Yu},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=0g60hSLIgX}
}
```

## License

Released under the [MIT License](LICENSE).
