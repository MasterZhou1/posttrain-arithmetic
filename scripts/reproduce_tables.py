#!/usr/bin/env python3
"""Reproduce the paper's main and appendix LaTeX tables from sanitized JSON data.

Emits Table 2 (0.6B RLVR trajectory), Table 3 (1.7B & 8B composition),
Section 6 Tables 4–8 (fixed-margin regression, multi-lineage spread,
sampled pass probabilities, equal-compute soups, cross-domain code update),
Table 18 (stratum weights/acquisition/retention), and Table 21 (4B boundary
case) into ``out/tables/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAPER = ROOT / "data" / "paper_results.json"
DEFAULT_GEN = ROOT / "data" / "generality_checks.json"
DEFAULT_OUT = ROOT / "out" / "tables"


def _fmt1(x: float | None) -> str:
    return r"\textendash" if x is None else f"{x:.1f}"


def _bold_max_same_size(vals: list[float | None]) -> list[str]:
    valid = [v for v in vals if v is not None]
    best = max(round(v, 1) for v in valid)
    out = []
    for v in vals:
        if v is None:
            out.append(r"\textendash")
        elif round(v, 1) == best:
            out.append(rf"\textbf{{{v:.1f}}}")
        else:
            out.append(f"{v:.1f}")
    return out


def build_table2_main_stage(paper: dict) -> str:
    t06 = paper["trajectory_0p6b"]
    ties = paper["ties_0p6b"]
    big = paper["larger_teacher_1p7b_to_0p6b"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular}{@{}ll cc ccc cc c@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Baselines} & \multicolumn{3}{c}{Weight Merging} & \multicolumn{2}{c}{Same-Size OPD} & Larger \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(l){10-10}",
        r"Recip. & Step $K$ & $R_t[K]$ & $H_K$ & Add & TIES & Avg $A_K$ & Self & Peer & 1.7B OPD \\",
        r"\midrule",
    ]
    for bi, (pn, title) in enumerate((("E_in", r"$\mathcal{E}_{\mathrm{in}}$ (1{,}024 problems)"), ("E_ext", r"$\mathcal{E}_{\mathrm{ext}}$ (2{,}960 problems)"))):
        if bi:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for li, lin in enumerate(("L1", "L2")):
            if li:
                lines.append(r"\cmidrule(l){2-10}")
            for ki, K in enumerate(("0", "516", "2064", "4128")):
                roles = t06[pn][lin]["steps"][K]["roles"]
                r_acc = roles["recipient"]["accuracy_pp"]
                h_acc = roles.get("H_K", roles["recipient"])["accuracy_pp"]
                add_acc = r_acc + t06[pn][lin]["addition_gain"][K]["estimate_pp"]
                ties_acc = ties[pn][lin][K]["accuracy_pp"]
                avg_acc = roles["A_K"]["accuracy_pp"]
                self_acc = roles["self_opd"]["accuracy_pp"] if "self_opd" in roles else None
                peer_acc = roles["peer_opd"]["accuracy_pp"]
                big_acc = big[pn][lin][K]["large_teacher_opd_accuracy_pp"]
                same = _bold_max_same_size([r_acc, h_acc, add_acc, ties_acc, avg_acc, self_acc, peer_acc])
                lead = rf"\multirow{{4}}{{*}}{{{lin}}}" if ki == 0 else ""
                lines.append(f"{lead} & ${K}$ & " + " & ".join(same) + f" & {big_acc:.1f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def build_table3_composition(paper: dict, sizes: tuple[str, ...]) -> str:
    comp = paper["composition_mature"]
    has_peer = "4B" not in sizes
    cols = "@{}ll cc ccccc c@{}" if has_peer else "@{}ll cc ccccc@{}"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
    ]
    if has_peer:
        lines.append(r" & & \multicolumn{2}{c}{Baselines} & \multicolumn{5}{c}{Weight Merging $(a,b)$} & Distill. \\")
        lines.append(r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}\cmidrule(l){10-10}")
        lines.append(r"Size & Update (Recip.) & $R_t$ & $H_K$ & $(1,1)$ & $(1,\tfrac12)$ & $(\tfrac12,1)$ & TIES & Avg $(\tfrac12,\tfrac12)$ & Peer OPD \\")
    else:
        lines.append(r" & & \multicolumn{2}{c}{Baselines} & \multicolumn{5}{c}{Weight Merging $(a,b)$} \\")
        lines.append(r"\cmidrule(lr){3-4}\cmidrule(l){5-9}")
        lines.append(r"Eval Set & Update (Recip.) & $R_t$ & $H_K$ & $(1,1)$ & $(1,\tfrac12)$ & $(\tfrac12,1)$ & TIES & Avg $(\tfrac12,\tfrac12)$ \\")
    lines.append(r"\midrule")

    for bi, (pn, title) in enumerate((("E_in", r"$\mathcal{E}_{\mathrm{in}}$"), ("E_ext", r"$\mathcal{E}_{\mathrm{ext}}$"))):
        if bi:
            lines.append(r"\midrule")
        if has_peer:
            lines.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for si, sz in enumerate(sizes):
            if si:
                lines.append(r"\cmidrule(l){2-10}")
            row_idx = 0
            for dk, dname in (("rlvr", "RLVR"), ("opd", "OPD")):
                for lin in ("L1", "L2"):
                    c = comp[sz][pn][dk][lin]
                    vals = [c["R_t"], c["H_K"], c["a1_b1"], c["a1_b05"], c["a05_b1"], c["ties"], c["avg"]]
                    if has_peer:
                        vals.append(c["peer_opd"])
                    fmt = _bold_max_same_size(vals)
                    lead = rf"\multirow{{4}}{{*}}{{{sz if has_peer else title}}}" if row_idx == 0 else ""
                    row_idx += 1
                    lines.append(f"{lead} & {dname} ({lin}) & " + " & ".join(fmt) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def build_table18_strata(paper: dict) -> str:
    t06 = paper["trajectory_0p6b"]
    cols = [(K, lin, pn) for K in ("516", "2064", "4128") for lin in ("L1", "L2") for pn in ("E_in", "E_ext")]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{@{}l *{12}{r}@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{$K=516$} & \multicolumn{4}{c}{$K=2064$} & \multicolumn{4}{c}{$K=4128$} \\",
        r"Quantity (\%) & \multicolumn{2}{c}{L1} & \multicolumn{2}{c}{L2} & \multicolumn{2}{c}{L1} & \multicolumn{2}{c}{L2} & \multicolumn{2}{c}{L1} & \multicolumn{2}{c}{L2} \\",
        r"\midrule",
    ]

    def row(label: str, values: list[float]) -> str:
        return f"{label} & " + " & ".join(f"{v:.1f}" for v in values) + r" \\"

    lines.append(r"\multicolumn{13}{@{}l}{\emph{Stratum weights}} \\")
    for st, name in (("teacher_only", r"\quad Teacher-only $w_T$"), ("recipient_only", r"\quad Recipient-only $w_R$")):
        vals = [100.0 * t06[pn][lin]["addition_gain"][K]["strata"][st]["count"] / t06[pn][lin]["addition_gain"][K]["count"] for K, lin, pn in cols]
        lines.append(row(name, vals))

    lines.append(r"\multicolumn{13}{@{}l}{\emph{Teacher-only acquisition} (accuracy on $\mathcal{U}_T$)} \\")
    lines.append(row(r"\quad Addition", [t06[pn][lin]["addition_gain"][K]["strata"]["teacher_only"]["estimate_pp"] for K, lin, pn in cols]))
    for role, name in (("A_K", r"\quad Weight average $A_K$"), ("peer_opd", r"\quad Peer OPD"), ("self_opd", r"\quad Self OPD")):
        lines.append(row(name, [t06[pn][lin]["steps"][K]["roles"][role]["strata"]["teacher_only"]["accuracy_pp"] for K, lin, pn in cols]))

    lines.append(r"\multicolumn{13}{@{}l}{\emph{Recipient-only retention} (accuracy on $\mathcal{U}_R$)} \\")
    lines.append(row(r"\quad Addition", [100.0 + t06[pn][lin]["addition_gain"][K]["strata"]["recipient_only"]["estimate_pp"] for K, lin, pn in cols]))
    for role, name in (("A_K", r"\quad Weight average $A_K$"), ("peer_opd", r"\quad Peer OPD"), ("self_opd", r"\quad Self OPD")):
        lines.append(row(name, [t06[pn][lin]["steps"][K]["roles"][role]["strata"]["recipient_only"]["accuracy_pp"] for K, lin, pn in cols]))

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def build_section6_tables(gen: dict) -> dict[str, str]:
    out: dict[str, str] = {}

    # Table 4: fixed-margin regression (Sec. 6.1)
    t4 = [
        r"\begin{table}[htbp]",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Size & Directions & Late $-$ early ($\mathcal{E}_{\mathrm{in}}$) & Late $-$ early ($\mathcal{E}_{\mathrm{ext}}$) & Margin ($\mathcal{E}_{\mathrm{in}}$) & Margin ($\mathcal{E}_{\mathrm{ext}}$) \\",
        r"\midrule",
    ]
    for sz in ("0.6B", "1.7B", "8B"):
        a = gen["fixed_margin_regression"][sz]["E_in"]
        b = gen["fixed_margin_regression"][sz]["E_ext"]
        t4.append(
            f"{sz} & {a['n_directions']} & "
            f"${a['late_minus_early_pp']:.1f}$ [${a['late_ci_95_pp'][0]:.1f}$, ${a['late_ci_95_pp'][1]:.1f}$] & "
            f"${b['late_minus_early_pp']:.1f}$ [${b['late_ci_95_pp'][0]:.1f}$, ${b['late_ci_95_pp'][1]:.1f}$] & "
            f"${a['gain_per_margin_point']:.2f}$ & ${b['gain_per_margin_point']:.2f}$ \\\\"
        )
    t4 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out["tab_gen_margin.tex"] = "\n".join(t4) + "\n"

    # Table 5: spread across lineages (Sec. 6.1)
    t5 = [
        r"\begin{table}[htbp]",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"Size & Set & $K=0$ & $K=516$ & $K=1032$ & $K=2064$ & $K=4128$ \\",
        r"\midrule",
    ]
    for sz in ("0.6B", "1.7B", "8B"):
        for pn, plab in (("E_in", r"$\mathcal{E}_{\mathrm{in}}$"), ("E_ext", r"$\mathcal{E}_{\mathrm{ext}}$")):
            cells = []
            for K in ("0", "516", "1032", "2064", "4128"):
                gs = [r["gain_pp"] for r in gen["full_source_spread"][sz][pn][K]]
                cells.append(f"${np.mean(gs):.1f}$ [${min(gs):.1f}$, ${max(gs):.1f}$]")
            t5.append(f"{sz if pn == 'E_in' else ''} & {plab} & " + " & ".join(cells) + r" \\")
    t5 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out["tab_gen_spread.tex"] = "\n".join(t5) + "\n"

    # Table 6: pass@1, pass@16, mean p(1-p) for L1 on E_in (Sec. 6.2)
    t6 = [
        r"\begin{table}[htbp]",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"Size & Quantity & $K=0$ & $K=516$ & $K=1032$ & $K=2064$ & $K=4128$ \\",
        r"\midrule",
    ]
    for sz in ("0.6B", "1.7B"):
        d = gen["sampled_pass_probabilities"][sz]["E_in"]["L1"]
        t6.append(f"{sz} & pass@1 & " + " & ".join(f"${d[K]['pass_at_1_pp']:.1f}$" for K in ("0", "516", "1032", "2064", "4128")) + r" \\")
        t6.append(" & pass@16 & " + " & ".join(f"${d[K]['pass_at_16_pp']:.1f}$" for K in ("0", "516", "1032", "2064", "4128")) + r" \\")
        t6.append(r" & mean $p_x(1-p_x)$ & " + " & ".join(f"${d[K]['mean_p_1_minus_p']:.3f}$" for K in ("0", "516", "1032", "2064", "4128")) + r" \\")
    t6 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out["tab_gen_passk.tex"] = "\n".join(t6) + "\n"

    # Table 7: equal-compute two-run model soups (K=2064 vs single K=4128; Sec. 6.3)
    t7 = [
        r"\begin{table}[htbp]",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"Size & Comparisons & $\mathcal{E}_{\mathrm{in}}$ & $\mathcal{E}_{\mathrm{ext}}$ \\",
        r"\midrule",
    ]
    for sz in ("0.6B", "1.7B", "8B"):
        vals = {}
        for pn in ("E_in", "E_ext"):
            vals[pn] = [
                r["gain_pp"]
                for r in gen["equal_compute_soups"]
                if r["size"] == sz and r["K"] == 2064 and r["eval_set"] == pn and "@" not in r["comparator"]
            ]
        t7.append(
            f"{sz} & {len(vals['E_in'])} & "
            f"${np.mean(vals['E_in']):.1f}$ [${min(vals['E_in']):.1f}$, ${max(vals['E_in']):.1f}$] & "
            f"${np.mean(vals['E_ext']):.1f}$ [${min(vals['E_ext']):.1f}$, ${max(vals['E_ext']):.1f}$] \\\\"
        )
    t7 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out["tab_gen_soup.tex"] = "\n".join(t7) + "\n"

    # Table 8: cross-domain code update (Sec. 6.3)
    cd = gen["cross_domain_code_1p7b"]
    t8 = [
        r"\begin{table}[htbp]",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Gain & $K=0$ & $K=516$ & $K=1032$ & $K=2064$ & $K=4128$ \\",
        r"\midrule",
    ]
    t8.append(
        "Code pass rate, code update & "
        + " & ".join(f"${cd['code_pass_rate']['L1'][K]['gain_pp']:.1f}$\\,/\\,${cd['code_pass_rate']['L2'][K]['gain_pp']:.1f}$" for K in ("0", "516", "1032", "2064", "4128"))
        + r" \\"
    )
    t8.append(
        r"$\mathcal{E}_{\mathrm{in}}$, code update & "
        + " & ".join(f"${cd['math_E_in']['L1'][K]['gain_pp']:.1f}$\\,/\\,${cd['math_E_in']['L2'][K]['gain_pp']:.1f}$" for K in ("0", "516", "1032", "2064", "4128"))
        + r" \\"
    )
    t8.append(
        r"$\mathcal{E}_{\mathrm{in}}$, same-task update & "
        + " & ".join(f"${cd['same_task_math_E_in']['L1'][K]:.1f}$\\,/\\,${cd['same_task_math_E_in']['L2'][K]:.1f}$" for K in ("0", "516", "1032", "2064", "4128"))
        + r" \\"
    )
    t8 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out["tab_gen_code.tex"] = "\n".join(t8) + "\n"
    return out


def generate_all(paper_path: Path, gen_path: Path, out_dir: Path) -> list[Path]:
    paper = json.loads(paper_path.read_text())
    gen = json.loads(gen_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "tab_main_stage.tex": build_table2_main_stage(paper),
        "tab_composition.tex": build_table3_composition(paper, ("1.7B", "8B")),
        "tab_composition_4b.tex": build_table3_composition(paper, ("4B",)),
        "tab_stages.tex": build_table18_strata(paper),
        **build_section6_tables(gen),
    }
    written: list[Path] = []
    for name, body in tables.items():
        p = out_dir / name
        p.write_text(body)
        written.append(p)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-data", type=Path, default=DEFAULT_PAPER)
    parser.add_argument("--generality-data", type=Path, default=DEFAULT_GEN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    written = generate_all(args.paper_data, args.generality_data, args.out_dir)
    for p in written:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
