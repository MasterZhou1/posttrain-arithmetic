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
| `scale_controls_0p6b` | Fig. 2(c, d), Fig. 7(d), Tables 9–11 | 0.6B scale sweep ($\alpha \in \{0.25, 0.5\}$), own-direction extensions, and mature average controls with gained/lost counts and mature-stratum accuracies. |
| `trajectory_0p6b` | Fig. 1(b), Fig. 2(a, b), Fig. 3, Fig. 5, Fig. 7(a–c), Tables 1, 13, 16 | 0.6B recipient trajectories ($K \in \{0, 516, 1032, 2064, 4128\}$) for direct addition, $H_K$, $A_K$, Peer OPD, Self OPD, four-stratum counts/rates, bootstrap intervals, and within-pass saves ($J \in \{129, 258, 387, 516\}$). |
| `mature_distillation_arms_0p6b` | Fig. 6, Table 15 | Within-pass trajectories of the four mature-recipient distillation arms (`peer`, `self`, `positive_only`, `random_deletion`) on overall, `recipient_only`, and `teacher_only` accuracy. |
| `ties_0p6b` | Fig. 4(e), Table 1 | TIES merging (density $0.2$) along $K$ on 0.6B and contrasts against addition, Peer OPD, and $A_K$. |
| `larger_teacher_1p7b_to_0p6b` | Fig. 4(f), Fig. 7(h), Table 1 | 1.7B mature teacher distilled into 0.6B recipients across $K$, with overall and stratum peer-minus-self contrasts. |
| `trajectory_1p7b`, `trajectory_8b` | Fig. 4(a–d), Fig. 7(e–g), Table 2 | Matched 1.7B and 8B lineage trajectories along $K$. |
| `composition_mature` | Table 2 (1.7B, 8B), Table 17 (4B) | Mature ($K=4128$) scaling combinations $S_t + a u_t + b \Delta$, TIES, Peer OPD, and bootstrap interaction contrasts $I(\tfrac12)$ and $I(1)$ for both RLVR and OPD updates. |

## `rebuttal_checks.json`

Covers all analyses in Appendix K (Tables 18–22):

| Key | Paper Object | Contents |
|---|---|---|
| `fixed_margin_regression` | Table 18 | Direction-clustered OLS regression of addition gain on late-recipient indicator ($K_t \ge 2064$ vs. $K_t \le 516$) and teacher margin across 3 lineages (6 directions at 0.6B & 1.7B; 2 at 8B). |
| `fixed_margin_mean16_0p6b` | Appendix K | Fixed-margin regression on 16-sample mean accuracy (`mean@16`) at 0.6B. |
| `logistic_slopes_p_1_minus_p` | Appendix K | Logistic slopes predicting teacher-only acquisition from recipient $p_x(1-p_x)$. |
| `full_source_spread` | Table 19 | Addition gains of the mature source update across all directed lineage pairs and steps $K$. |
| `diagonal_same_step_gains` | Appendix K | Zero-mean-margin diagonal $K_s = K_t$ addition gains. |
| `sampled_pass_probabilities` | Table 20 | 16-sample `pass@1`, `pass@16`, and unbiased mean $p_x(1-p_x)$ along $K$. |
| `equal_compute_soups` | Table 21 | Two-run model soups $\tfrac12(R_a[K]+R_b[K])$ vs. single runs at $2K$ and $K$. |
| `cross_domain_code_1p7b` | Table 22 | 1.7B code RLVR update added to math recipients: held-out code pass rate (500 problems) vs. math $\mathcal{E}_{\mathrm{in}}$ accuracy alongside same-task math updates. |
