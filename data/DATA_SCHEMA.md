# Sanitized Analysis Data Schema

All files under `data/` contain aggregate accuracy, stratum, contrast, and
bootstrap statistics exported from the paper's evaluation runs using the
paper's notation (`L1`/`L2`/`L3` for peer lineages, `E_in` for the 1,024
in-distribution prompts, and `E_ext` for the 2,960 external competition
problems).

## `paper_results.json`

Top-level keys:

| Key | Paper Objects | Contents |
|---|---|---|
| `scale_controls_0p6b` | Fig. 2(c, d), Fig. 7(d), Tables 14–16 | 0.6B scale sweep ($\alpha \in \{0.25, 0.5\}$), own-direction extensions, and mature average controls with gained/lost counts and mature-stratum accuracies. |
| `trajectory_0p6b` | Fig. 1(b), Fig. 2(a, b), Fig. 3, Fig. 6, Fig. 7(a–c), Tables 2, 18, 19 | 0.6B recipient RLVR trajectories ($K \in \{0, 516, 1032, 2064, 4128\}$) for direct addition, $H_K$, $A_K$, Peer OPD, Self OPD, four-stratum counts/rates, bootstrap intervals, and within-pass saves ($J \in \{129, 258, 387, 516\}$). |
| `mature_distillation_variants_0p6b` | Fig. 5, Table 20 | Within-pass curves of the four mature-recipient distillation variants (`peer`, `self`, `positive_only`, `random_deletion`) on overall, `recipient_only`, and `teacher_only` accuracy. |
| `ties_0p6b` | Fig. 4(e), Table 2 | TIES merging (density $0.2$) along $K$ on 0.6B and contrasts against addition, Peer OPD, and $A_K$. |
| `larger_teacher_1p7b_to_0p6b` | Fig. 4(f), Fig. 7(h), Table 2 | 1.7B mature teacher distilled into 0.6B recipients across $K$, with overall and stratum peer-minus-self contrasts. |
| `trajectory_1p7b`, `trajectory_8b` | Fig. 4(a–d), Fig. 7(e–g), Table 3 | Matched 1.7B and 8B lineage RLVR trajectories along $K$. |
| `composition_mature` | Table 3 (1.7B, 8B), Table 21 (4B) | Mature ($K=4128$) scaling combinations $S_t + a u_t + b \Delta$, TIES, Peer OPD, and bootstrap interaction contrasts $I(\tfrac12)$ and $I(1)$ for both RLVR and OPD updates. |

## `generality_checks.json`

Covers all analyses in Section 6 (Tables 4–8):

| Key | Paper Object | Contents |
|---|---|---|
| `fixed_margin_regression` | Table 4 (Sec. 6.1) | Direction-clustered OLS regression of addition gain on late-recipient indicator ($K_t \ge 2064$ vs. $K_t \le 516$) and teacher margin across 3 lineages (6 directions at 0.6B & 1.7B; 2 at 8B). |
| `fixed_margin_mean16_0p6b` | Sec. 6.2 | Fixed-margin regression on 16-sample mean accuracy (`mean@16`) at 0.6B. |
| `logistic_slopes_p_1_minus_p` | Sec. 6.2 | Logistic slopes predicting teacher-only acquisition from recipient $p_x(1-p_x)$. |
| `full_source_spread` | Table 5 (Sec. 6.1) | Addition gains of the mature source update across all directed lineage pairs and steps $K$. |
| `diagonal_same_step_gains` | Sec. 6.1 | Zero-mean-margin diagonal $K_s = K_t$ addition gains. |
| `sampled_pass_probabilities` | Table 6 (Sec. 6.2) | 16-sample `pass@1`, `pass@16`, and unbiased mean $p_x(1-p_x)$ along $K$. |
| `equal_compute_soups` | Table 7 (Sec. 6.3) | Two-run model soups $\tfrac12(R_a[K]+R_b[K])$ vs. single runs at $2K$ and $K$. |
| `cross_domain_code_1p7b` | Table 8 (Sec. 6.3) | 1.7B code RLVR update added to math recipients: held-out code pass rate (500 problems) vs. math $\mathcal{E}_{\mathrm{in}}$ accuracy alongside same-task math updates. |
