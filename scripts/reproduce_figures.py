#!/usr/bin/env python3
"""Reproduce all publication vector PDF figures from ``data/paper_results.json``.

Generates Figures 1(b), 2, 3, 4 (main text) and Figures 5, 6, 7 (appendix)
with built-in text/curve/legend overlap checks.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.text import Text as _Text
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "paper_results.json"
DEFAULT_OUT = ROOT / "out" / "figures"

BLUE, ORANGE, INK, GREY = "#35729A", "#C86B3E", "#263848", "#909BA3"
GREEN, PURPLE, MUTED = "#2a9478", "#7d5ba6", "#627482"
LIN = {"L1": dict(color=BLUE, name="Lineage 1"), "L2": dict(color=ORANGE, name="Lineage 2")}
S1 = dict(ls="-", marker="o", ms=3.4, lw=1.6)
S2 = dict(ls="--", marker="s", ms=3.2, lw=1.6)
S3 = dict(ls=":", marker="^", ms=2.8, lw=1.2)
LEG = dict(fontsize=7.2, labelspacing=0.22, handletextpad=0.45, borderaxespad=0.35)
LIN_H = [Line2D([], [], color=BLUE, **S1, label="Lineage 1"), Line2D([], [], color=ORANGE, **S2, label="Lineage 2")]
REF = {
    "L1": dict(ls="-", marker="o", ms=2.2, lw=1.0, color="#B4BEC6"),
    "L2": dict(ls="--", marker="s", ms=2.2, lw=1.0, color="#B4BEC6"),
}
STRATA4 = (
    ("teacher_only", GREEN, "teacher-only"),
    ("recipient_only", PURPLE, "recipient-only"),
    ("both", "#5b6b7a", "solved by both"),
    ("neither", "#c3cbd3", "solved by neither"),
)
STAGES = [516, 1032, 2064, 4128]
KS = [0, 516, 2064, 4128]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.edgecolor": "#B8C0C6",
        "axes.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#D5DBE0",
        "legend.fancybox": False,
        "legend.borderpad": 0.35,
        "legend.handlelength": 1.8,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    }
)


def _tbox(t, r):
    return _Text.get_window_extent(t, r)


def setup(ax):
    ax.grid(True, color="#E4E8EB", lw=0.6, ls=(0, (3, 3)))
    ax.set_axisbelow(True)


def panel(ax, letter: str, title: str):
    setup(ax)
    ax.set_title(f"{letter}  {title}", loc="left", pad=7)


def zero(ax):
    ax.axhline(0, color=GREY, lw=0.7, zorder=1, label="_zero")


def kaxis(ax, ks, labels=None):
    ax.set_xticks(ks)
    ax.set_xticklabels(labels or [str(k) for k in ks])
    ax.set_xlabel("Recipient checkpoint $K$", labelpad=3)


def label_at(ax, x, y, text, color, ha="left", va="center", fs=7.8):
    ax.text(x, y, text, color=color, fontsize=fs, ha=ha, va=va)


def errline(ax, xs, ys, ci, color, style):
    ax.fill_between(xs, [c[0] for c in ci], [c[1] for c in ci], color=color, alpha=0.16, lw=0, label="_band")
    ax.plot(xs, ys, color=color, mec="white", mew=0.6, **style)


def bottom_legend(fig, handles, x=0.5, y=0.0, ncol=None):
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(x, y),
        ncol=ncol or len(handles),
        frameon=False,
        fontsize=7.6,
        handlelength=2,
        columnspacing=1.2,
        handletextpad=0.5,
    )


def check_no_overlaps(fig, name: str):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = []
    for ax in fig.axes:
        axbb = ax.get_window_extent(r)
        for t in ax.texts:
            bb = _tbox(t, r)
            if not axbb.overlaps(bb) or bb.x1 <= axbb.x0 or bb.y0 >= axbb.y1:
                continue
            bb = Bbox.from_extents(bb.x0 - 5, bb.y0 - 5, bb.x1 + 5, bb.y1 + 5)
            for ln in ax.lines:
                if str(ln.get_label()).startswith("_"):
                    continue
                xy = ax.transData.transform(np.column_stack([ln.get_xdata(orig=False), ln.get_ydata(orig=False)]).astype(float))
                if len(xy) < 2:
                    continue
                for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
                    ts = np.linspace(0, 1, 60)
                    px, py = x0 + (x1 - x0) * ts, y0 + (y1 - y0) * ts
                    if np.any((px >= bb.x0) & (px <= bb.x1) & (py >= bb.y0) & (py <= bb.y1)):
                        bad.append((name, t.get_text(), "line"))
                        break
            for p in ax.patches:
                if p.get_label() in ("_band", "_tile"):
                    continue
                if p.get_window_extent(r).overlaps(bb):
                    bad.append((name, t.get_text(), "bar"))
        inside = [t for t in ax.texts if t.get_text() and t.get_fontweight() != "bold" and axbb.overlaps(_tbox(t, r))]
        for i in range(len(inside)):
            for j in range(i + 1, len(inside)):
                if _tbox(inside[i], r).overlaps(_tbox(inside[j], r)):
                    bad.append((name, inside[i].get_text() + " / " + inside[j].get_text(), "text"))
        lg = ax.get_legend()
        if lg is not None:
            lb = lg.get_window_extent(r)
            lb = Bbox.from_extents(lb.x0 - 2, lb.y0 - 2, lb.x1 + 2, lb.y1 + 2)
            for ln in ax.lines:
                if str(ln.get_label()).startswith("_"):
                    continue
                xy = ax.transData.transform(np.column_stack([ln.get_xdata(orig=False), ln.get_ydata(orig=False)]).astype(float))
                for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
                    ts = np.linspace(0, 1, 60)
                    px, py = x0 + (x1 - x0) * ts, y0 + (y1 - y0) * ts
                    if np.any((px >= lb.x0) & (px <= lb.x1) & (py >= lb.y0) & (py <= lb.y1)):
                        bad.append((name, "legend", "line"))
                        break
    if bad:
        raise RuntimeError(f"Visual overlap detected in {name}: {sorted(set(bad))}")


def strata_lines(ax, get, ks=(516, 2064, 4128), styles=None, ylim=(-48, 100)):
    styles = styles or {"L1": S1, "L2": S2}
    for key, sty in styles.items():
        for st_, col in (("teacher_only", GREEN), ("recipient_only", PURPLE)):
            vals = [get(key, K, st_) for K in ks]
            errline(ax, list(ks), [v[0] for v in vals], [v[1] for v in vals], col, sty)
    zero(ax)
    kaxis(ax, list(ks))
    ax.set_xlim(300, 7400)
    ax.set_ylim(*ylim)
    ax.set_yticks([-25, 0, 25, 50])
    ax.set_ylabel("Peer $-$ self (pp)")
    for name, st_, col in (("teacher-only", "teacher_only", GREEN), ("recipient-only", "recipient_only", PURPLE)):
        label_at(ax, 4320, float(np.mean([get(k, ks[-1], st_)[0] for k in styles])), name, col, fs=7.2)


def generate_all(data_path: Path, out_dir: Path, png_dir: Path | None = None) -> list[Path]:
    data = json.loads(data_path.read_text())
    t06 = data["trajectory_0p6b"]
    t17 = data["trajectory_1p7b"]
    t8 = data["trajectory_8b"]
    ctrl = data["scale_controls_0p6b"]
    ties = data["ties_0p6b"]
    big = data["larger_teacher_1p7b_to_0p6b"]
    variants = data["mature_distillation_variants_0p6b"]

    out_dir.mkdir(parents=True, exist_ok=True)
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(fig, name: str):
        check_no_overlaps(fig, name)
        pdf = out_dir / f"{name}.pdf"
        fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
        if png_dir is not None:
            fig.savefig(png_dir / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        written.append(pdf)

    def G06(pn: str, lin: str, K: int):
        return t06[pn][lin]["addition_gain"][str(K)]

    def C06(pn: str, lin: str, K: int, key: str, st: str | None = None):
        node = t06[pn][lin]["steps"][str(K)]["contrasts"][key]
        if st is not None:
            node = node["strata"][st]
        return node["estimate_pp"], node["ci_95_pp"], node["count"]

    def stratum_share(key: str, st: str, K: int) -> float:
        val = 0.0
        for lin in ("L1", "L2"):
            node = G06("E_in", lin, K) if key == "addition" else t06["E_in"][lin]["steps"][str(K)]["contrasts"][key]
            w = node["strata"][st]
            val += 0.5 * (w["count"] / node["count"]) * w["estimate_pp"]
        return val

    def contributions(ax, key: str, ks: list[int]):
        xs = np.arange(len(ks))
        tot = np.zeros(len(ks))
        ends = {}
        for st, col, name in STRATA4:
            v = np.array([stratum_share(key, st, K) for K in ks])
            tot += v
            if st in ("teacher_only", "recipient_only"):
                ax.plot(xs, v, color=col, **S1)
                ends[name] = (col, v[-1])
        ax.plot(xs, tot, color=INK, ls="--", lw=1.0, marker="D", ms=2.6, mfc="white", mec=INK, mew=0.8)
        ends["total"] = (INK, tot[-1])
        zero(ax)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Recipient checkpoint $K$", labelpad=3)
        ax.set_xlim(-0.3, len(ks) - 1 + 2.45)
        return ends

    def end_labels(ax, ends, sep: float):
        items = sorted(ends.items(), key=lambda kv: kv[1][1])
        ys = [v[1] for _, v in items]
        for k in range(1, len(ys)):
            if ys[k] - ys[k - 1] < sep:
                ys[k] = ys[k - 1] + sep
        x = ax.get_xlim()[1] - 2.45
        for (name, (col, _)), y in zip(items, ys):
            label_at(ax, x + 0.22, y, name, col, fs=7.2)

    def op_gain(pn: str, lin: str, K: int, op: str) -> float:
        if op == "add":
            return G06(pn, lin, K)["estimate_pp"]
        roles = t06[pn][lin]["steps"][str(K)]["roles"]
        role = "A_K" if op == "avg" else "peer_opd"
        return 100.0 * (roles[role]["correct"] - roles["recipient"]["correct"]) / roles["recipient"]["count"]

    # ---- Fig. 1(b): teaser curve
    TA_INK, TA_MUTED, TA_BAND = "#404040", "#7F7F7F", "#F2F2F2"
    TA = {
        "add": ("#EE9A6C", "#C04F15", (0, (5, 1.6, 1.2, 1.6)), "Add"),
        "avg": ("#46B1E1", "#1F86B8", "-", "Average"),
        "dist": ("#7ACC5C", "#4F9E33", (0, (3.2, 1.6)), "Distill"),
    }
    teaser_rc = {
        "text.color": TA_INK,
        "axes.labelcolor": TA_INK,
        "xtick.color": TA_MUTED,
        "ytick.color": TA_MUTED,
        "axes.edgecolor": "#BFBFBF",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 8.6,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
    }
    with plt.rc_context(teaser_rc):
        xs = np.arange(len(KS))
        fig, ax = plt.subplots(1, 1, figsize=(2.72, 1.75))
        ax.grid(True, axis="y", color="#EDEDED", lw=0.6)
        ax.set_axisbelow(True)
        ax.axvspan(1.5, 3.35, color=TA_BAND, lw=0, zorder=0, label="_band")
        ax.text(0.55, 12.3, "agree", ha="center", va="top", fontsize=7.4, color=TA_MUTED)
        ax.text(2.42, 12.3, "separate", ha="center", va="top", fontsize=7.4, color=TA_MUTED)
        means = {}
        for op in ("add", "avg", "dist"):
            col, _, ls, _ = TA[op]
            vals = np.array([[op_gain(pn, lin, K, op) for K in KS] for lin in ("L1", "L2") for pn in ("E_in", "E_ext")])
            means[op] = vals.mean(0)
            ax.fill_between(xs, vals.min(0), vals.max(0), color=col, alpha=0.12, lw=0, label="_band")
            ax.plot(xs, means[op], color=col, ls=ls, lw=1.8, marker="o", ms=4.6, mfc=col, mec="white", mew=0.9, zorder=4)
        for op in ("add", "avg", "dist"):
            _, tc, _, name = TA[op]
            label_at(ax, 3.27, means[op][-1], f"{name} {means[op][-1]:+.1f}".replace("-", "\u2212"), tc, fs=8.0)
        top, bot = means["avg"][-1], means["add"][-1]
        ax.annotate("", xy=(3.13, top - 0.3), xytext=(3.13, bot + 0.3), arrowprops=dict(arrowstyle="<->", color=TA_MUTED, lw=0.8, shrinkA=0, shrinkB=0))
        ax.text(3.06, 1.6, f"{top - bot:.0f} pp", ha="right", va="center", fontsize=7.6, color=TA_INK)
        ax.axhline(0, color="#BFBFBF", lw=0.8, zorder=1, label="_zero")
        ax.text(-0.18, 0.55, "recipient", ha="left", va="bottom", fontsize=6.8, color=TA_MUTED)
        ax.set_xlim(-0.25, 4.55)
        ax.set_ylim(-9.5, 13)
        ax.set_yticks([-5, 0, 5, 10])
        ax.set_xticks(xs)
        ax.set_xticklabels(["SFT", "516", "2064", "4128"])
        for lab in ax.get_xticklabels()[1:]:
            lab.set_color("#4E95D9")
        ax.set_xlabel("RLVR step of the recipient", labelpad=3)
        ax.set_ylabel("Accuracy gain (pp)")
        ax.set_title("b  Gain over the recipient", loc="left", pad=7, color=TA_INK)
        fig.tight_layout()
        save(fig, "fig1_teaser")

    # ---- Fig. 2: recipient-dependent sign reversal (E_in)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9), gridspec_kw={"width_ratios": [1, 1.25, 0.85, 1.45]})
    ax = axes[0]
    for lin in ("L1", "L2"):
        ys = [G06("E_in", lin, K)["estimate_pp"] for K in STAGES]
        ci = [G06("E_in", lin, K)["ci_95_pp"] for K in STAGES]
        errline(ax, STAGES, ys, ci, LIN[lin]["color"], S1 if lin == "L1" else S2)
    zero(ax)
    ax.axvline(1290, color=GREY, ls=":", lw=0.7, zorder=0)
    ax.set_xlim(300, 4500)
    ax.set_ylim(-13, 21)
    ax.set_yticks([-10, 0, 10])
    kaxis(ax, [516, 2064, 4128])
    ax.set_ylabel("Gain (pp)")
    panel(ax, "a", "Full update")
    ax.legend(handles=LIN_H, loc="upper right", **LEG)

    ax = axes[1]
    contributions(ax, "addition", KS)
    ax.set_ylabel("Share (pp)")
    ax.set_ylim(-13, 14)
    ax.set_xlim(-0.3, 3.45)
    panel(ax, "b", "Gain by stratum")
    label_at(ax, 3.32, 7.2, "teacher-only", GREEN, ha="right", fs=7.3)
    label_at(ax, 3.32, -10.4, "recipient-only", PURPLE, ha="right", fs=7.3)
    label_at(ax, 0.55, 10.4, "total", INK, fs=7.3)

    ax = axes[2]
    xd = [0, 1, 2]
    for lin in ("L1", "L2"):
        early = [ctrl[f"source_{lin}_K516_a025"]["E_in"]["net_pp"], ctrl[f"source_{lin}_K516_a050"]["E_in"]["net_pp"], G06("E_in", lin, 516)["estimate_pp"]]
        mature = [ctrl[f"source_{lin}_K4128_a025"]["E_in"]["net_pp"], ctrl[f"source_{lin}_K4128_a050"]["E_in"]["net_pp"], G06("E_in", lin, 4128)["estimate_pp"]]
        ax.plot(xd, early, color=LIN[lin]["color"], **S1)
        ax.plot(xd, mature, color=LIN[lin]["color"], **S2)
    zero(ax)
    ax.set_xticks(xd)
    ax.set_xticklabels(["0.25", "0.5", "1"])
    ax.set_xlabel("Scale $\\alpha$", labelpad=3)
    ax.set_ylabel("Gain (pp)")
    ax.set_xlim(-0.25, 2.3)
    ax.set_ylim(-11, 24)
    ax.set_yticks([-10, 0, 10])
    ax.legend(handles=[Line2D([], [], color=INK, **S1, label="$K$=516"), Line2D([], [], color=INK, **S2, label="$K$=4128")], loc="upper left", **LEG)
    panel(ax, "c", "Scale")

    ax = axes[3]
    bar_ids = ["source_L1_K4128_a025", "source_L1_K4128_a050", None, "own_ext_L1_a025", "own_ext_L1_a050", "avg_L1_K4128"]
    ret, acq = [], []
    for cid in bar_ids:
        if cid is None:
            ref = ctrl["source_L1_K4128_a100_fig2d_ref"]
            ret.append(ref["recipient_only_kept_pp"])
            acq.append(ref["teacher_only_gained_pp"])
        else:
            s1 = ctrl[cid]["E_in"]["mature_strata_acc_pp"]
            s2 = ctrl[cid]["E_ext"]["mature_strata_acc_pp"]
            ret.append(0.5 * (s1["recipient_only"] + s2["recipient_only"]))
            acq.append(0.5 * (s1["teacher_only"] + s2["teacher_only"]))
    xb = np.array([0, 1, 2, 3.5, 4.5, 6.0])
    ax.bar(xb - 0.2, ret, 0.38, color=PURPLE, label="recipient-only kept")
    ax.bar(xb + 0.2, acq, 0.38, color=GREEN, label="teacher-only gained")
    setup(ax)
    ax.set_xticks(xb)
    ax.set_xticklabels([".25", ".5", "1", ".25", ".5", ".5"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlim(-0.6, 6.6)
    for xc, g in ((1, "source"), (4.0, "own dir."), (6.0, "avg.")):
        ax.text(xc, -0.28, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.2, color=MUTED)
    ax.legend(loc="upper left", **LEG)
    panel(ax, "d", "Mature recipient")
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig2_state")

    # ---- Fig. 3: weight averaging vs peer distillation (E_in)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    axes = axes.ravel()
    ax = axes[0]
    for lin in ("L1", "L2"):
        ys = [C06("E_in", lin, K, "avg_minus_peer")[0] for K in KS]
        ci = [C06("E_in", lin, K, "avg_minus_peer")[1] for K in KS]
        errline(ax, KS, ys, ci, LIN[lin]["color"], S1 if lin == "L1" else S2)
    zero(ax)
    kaxis(ax, KS, ["0", "516", "2064", "4128"])
    ax.get_xticklabels()[0].set_ha("right")
    ax.set_xlim(-150, 4500)
    ax.set_ylabel("Lead (pp)")
    ax.set_ylim(-4, 14.5)
    panel(ax, "a", "Average over distillation")
    ax.legend(handles=LIN_H, loc="upper left", **LEG)

    ax = axes[1]
    for lin in ("L1", "L2"):
        ks = [516, 2064, 4128]
        ys = [C06("E_in", lin, K, "peer_minus_self")[0] for K in ks]
        ci = [C06("E_in", lin, K, "peer_minus_self")[1] for K in ks]
        errline(ax, ks, ys, ci, LIN[lin]["color"], S1 if lin == "L1" else S2)
    zero(ax)
    kaxis(ax, [516, 2064, 4128])
    ax.set_ylabel("Peer $-$ self (pp)")
    ax.set_xlim(300, 4500)
    ax.set_ylim(-8, 11)
    panel(ax, "b", "Peer over self-teacher")

    ax = axes[2]
    strata_lines(ax, lambda lin, K, st: C06("E_in", lin, K, "peer_minus_self", st)[:2])
    panel(ax, "c", "Rate on each stratum")
    ax.legend(handles=[Line2D([], [], color=INK, **S1, label="Lineage 1"), Line2D([], [], color=INK, **S2, label="Lineage 2")], loc="upper left", ncol=2, columnspacing=0.8, **LEG)

    ax = axes[3]
    W = np.array(
        [[np.mean([C06("E_in", lin, K, "avg_minus_peer", st)[2] / 1024.0 * 100.0 for lin in ("L1", "L2")]) for K in KS] for st, *_ in STRATA4]
    )
    ax.plot(KS, W[1], color=PURPLE, **S1)
    ax.plot(KS, W[0], color=GREEN, **S2, zorder=5)
    ax.set_xlim(-150, 4500)
    ax.set_ylim(0, 14)
    ax.set_yticks([0, 4, 8, 12])
    kaxis(ax, KS, ["0", "516", "2064", "4128"])
    ax.get_xticklabels()[0].set_ha("right")
    label_at(ax, 900, W[0][1] + 1.6, "teacher-only", GREEN, fs=7.3)
    label_at(ax, 4350, W[1][2] - 1.9, "recipient-only", PURPLE, ha="right", fs=7.3)
    ax.set_ylabel("Weight (%)")
    ax.grid(False)
    ax.set_title("d  Stratum weights", loc="left", pad=7)

    ax = axes[4]
    ends = contributions(ax, "peer_minus_self", [516, 2064, 4128])
    ax.set_ylabel("Share (pp)")
    ax.set_ylim(-4.5, 6)
    panel(ax, "e", "Share of peer over self")
    end_labels(ax, ends, 1.3)

    ax = axes[5]
    ends = contributions(ax, "avg_minus_peer", KS)
    ax.set_ylim(-3, 9)
    ax.set_ylabel("Share (pp)")
    panel(ax, "f", "Average over distillation, by stratum")
    ends = {k: (c, (y - 1.0 if abs(y) < 0.8 else y)) for k, (c, y) in ends.items()}
    end_labels(ax, ends, 1.5)
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    save(fig, "fig3_stage")

    # ---- Fig. 4: replication at 1.7B & 8B, TIES, larger 1.7B teacher
    size_col = {"1.7B": BLUE, "8B": INK}
    size_src = {"1.7B": t17, "8B": t8}

    def size_band(ax, ks, get, col):
        v = np.array([[get(lin, K) for K in ks] for lin in ("L1", "L2")])
        ax.fill_between(ks, v.min(0), v.max(0), color=col, alpha=0.14, lw=0, label="_band")
        ax.plot(ks, v.mean(0), color=col, mec="white", mew=0.6, **S1)

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 2.72))
    axes = axes.ravel()
    kf = [0] + STAGES
    ax = axes[0]
    ax.plot(kf, np.mean([[G06("E_in", lin, K)["estimate_pp"] for K in kf] for lin in ("L1", "L2")], 0), zorder=2, **REF["L1"])
    for sz, col in size_col.items():
        size_band(ax, kf, lambda lin, K, s_=sz: size_src[s_]["E_in"][lin]["addition_gain"][str(K)]["estimate_pp"], col)
    zero(ax)
    kaxis(ax, kf, ["0", "516", "", "2064", "4128"])
    ax.get_xticklabels()[0].set_ha("right")
    ax.set_xlim(-150, 4500)
    ax.set_ylabel("Gain (pp)")
    ax.set_ylim(-17, 36)
    panel(ax, "a", "Full update")
    ax.legend(handles=[Line2D([], [], color="#B4BEC6", lw=1.0, marker="o", ms=2.2, label="0.6B")] + [Line2D([], [], color=c, **S1, label=n) for n, c in size_col.items()], loc="upper right", **LEG)

    ax = axes[1]
    ax.plot(KS, np.mean([[C06("E_in", lin, K, "avg_minus_peer")[0] for K in KS] for lin in ("L1", "L2")], 0), zorder=2, **REF["L1"])
    for sz, col in size_col.items():
        size_band(ax, KS, lambda lin, K, s_=sz: size_src[s_]["E_in"][lin]["steps"][str(K)]["contrasts"]["avg_minus_peer"]["estimate_pp"], col)
    zero(ax)
    kaxis(ax, KS, ["0", "516", "2064", "4128"])
    ax.get_xticklabels()[0].set_ha("right")
    ax.set_xlim(-150, 4500)
    ax.set_ylabel("Lead (pp)")
    ax.set_ylim(-9, 14)
    panel(ax, "b", "Average over distillation")

    ax = axes[2]
    ke = [516, 2064, 4128]
    for sz, col in size_col.items():
        for lin in ("L1", "L2"):
            ax.plot(ke, [size_src[sz]["E_in"][lin]["steps"][str(K)]["contrasts"]["peer_minus_self"]["estimate_pp"] for K in ke], color=col, mec="white", mew=0.6, **(S1 if lin == "L1" else S2))
    zero(ax)
    kaxis(ax, ke)
    ax.set_xlim(300, 4500)
    ax.set_ylim(-9, 20)
    ax.set_ylabel("Peer $-$ self (pp)")
    panel(ax, "c", "Peer over self")
    ax.legend(handles=[Line2D([], [], color=INK, **S1, label="Lineage 1"), Line2D([], [], color=INK, **S2, label="Lineage 2")], loc="upper right", ncol=2, columnspacing=0.8, **LEG)

    ax = axes[3]
    strata_lines(
        ax,
        lambda lin, K, st: (
            t17["E_in"][lin]["steps"][str(K)]["contrasts"]["peer_minus_self"]["strata"][st]["estimate_pp"],
            t17["E_in"][lin]["steps"][str(K)]["contrasts"]["peer_minus_self"]["strata"][st]["ci_95_pp"],
        ),
    )
    panel(ax, "d", "Rate on each stratum, 1.7B")
    ax.legend(handles=[Line2D([], [], color=INK, **S1, label="Lineage 1"), Line2D([], [], color=INK, **S2, label="Lineage 2")], loc="upper left", ncol=2, columnspacing=0.8, **LEG)

    ax = axes[4]
    for key, col, name, ks_ in (
        ("minus_addition", "#8A959D", "addition", [0, 516, 1032, 2064, 4128]),
        ("minus_peer_opd", GREEN, "distillation", [0, 516, 2064, 4128]),
        ("minus_average", ORANGE, "average", [516, 2064, 4128]),
    ):
        vals = np.array([[ties["E_in"][lin][str(K)]["comparisons"][key] for K in ks_] for lin in ("L1", "L2")], dtype=float)
        ax.fill_between(ks_, vals.min(0), vals.max(0), color=col, alpha=0.15, lw=0, label="_band")
        ax.plot(ks_, vals.mean(0), color=col, lw=1.6, marker="o", ms=2.8, mec="white", mew=0.6)
        label_at(ax, 4320, float(vals.mean(0)[-1]), name, col, fs=7.2)
    zero(ax)
    kaxis(ax, KS)
    ax.get_xticklabels()[0].set_ha("right")
    ax.set_xlim(-150, 6650)
    ax.set_ylim(-4, 13)
    ax.set_yticks([0, 5, 10])
    ax.set_ylabel("TIES minus (pp)")
    panel(ax, "e", "TIES merging on 0.6B")

    ax = axes[5]

    def big_mean(key: str, K: int, st: str):
        v = [big["E_in"][lin][str(K)][key]["strata"][st] for lin in ("L1", "L2")]
        return float(np.mean(v)), (min(v), max(v))

    strata_lines(ax, big_mean, styles={"large_minus_self": S1, "same_minus_self": S2})
    panel(ax, "f", "Larger teacher on 0.6B")
    ax.legend(handles=[Line2D([], [], color=INK, **S1, label="1.7B teacher"), Line2D([], [], color=INK, **S2, label="0.6B teacher")], loc="upper left", ncol=2, columnspacing=0.8, **LEG)
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    save(fig, "fig6_replication")

    # ---- Fig. 5 (appendix): within-pass dynamics
    JS = [129, 258, 387, 516]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.05))
    specs = (
        (axes[0], "avg_minus_peer", None, "Average lead", "Lead (pp)"),
        (axes[1], "peer_minus_self", None, "Peer over self", "Lead (pp)"),
        (axes[2], "peer_minus_self", "teacher_only", "Teacher-only", "Peer $-$ self (pp)"),
        (axes[3], "peer_minus_self", "recipient_only", "Recipient-only", "Peer $-$ self (pp)"),
    )
    for lab, (ax, key, st, title, yl) in zip("abcd", specs):
        for lin in ("L1", "L2"):
            for K, style in (("516", S1), ("2064", S2), ("0", S3)):
                pts = {p["collection"]: p["contrasts"].get(key) for p in t06["E_in"][lin]["within_pass"][K]}
                if all(pts.get(J) is not None for J in JS):
                    vals = [pts[J]["strata"][st]["estimate_pp"] if st else pts[J]["estimate_pp"] for J in JS]
                    ax.plot(JS, vals, color=LIN[lin]["color"], **style)
        zero(ax)
        ax.set_xticks(JS)
        ax.set_xlabel("Distillation collection", labelpad=3)
        ax.set_ylabel(yl)
        ax.axvline(129, color=GREY, ls=":", lw=0.7, zorder=0)
        ax.set_xlim(60, 580)
        panel(ax, lab, title)
    axes[0].set_ylim(-5, 10)
    axes[1].set_ylim(-6, 10)
    axes[2].set_ylim(0, 62)
    axes[2].set_yticks([0, 20, 40, 60])
    axes[3].set_ylim(-48, 0)
    fig.legend(
        handles=[
            Line2D([], [], color=BLUE, lw=1.4, label="Lineage 1"),
            Line2D([], [], color=ORANGE, lw=1.4, label="Lineage 2"),
            Line2D([], [], color=INK, **S1, label="from $K$=516"),
            Line2D([], [], color=INK, **S2, label="from $K$=2064"),
            Line2D([], [], color=INK, **S3, label="from $K$=0"),
        ],
        loc="center right",
        bbox_to_anchor=(1.0, 0.56),
        **LEG,
    )
    fig.tight_layout(w_pad=0.7, rect=(0, 0, 0.875, 1))
    save(fig, "fig5_dynamics")

    # ---- Fig. 5 (appendix F): four distillation variants on mature 0.6B recipients
    variant_specs = (("peer", BLUE, "peer teacher"), ("self", GREY, "self-teacher"), ("positive_only", PURPLE, "positive-only"), ("random_deletion", ORANGE, "random deletion"))
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 2.9), sharex=True)
    for r_, lin in enumerate(("L1", "L2")):
        for c_, (m, yl) in enumerate([("overall", "overall"), ("recipient_only", "recipient-only"), ("teacher_only", "teacher-only")]):
            ax = axes[r_, c_]
            for variant, col, _ in variant_specs:
                for pn, sty in (("E_in", S1), ("E_ext", S2)):
                    pts = variants[lin][pn][variant][m]
                    ax.plot([p["collection"] for p in pts], [p["accuracy_pp"] for p in pts], color=col, **sty)
            ax.set_ylabel("Accuracy (%)")
            ax.set_xticks([0, 129, 258, 387, 516])
            if r_ == 1:
                ax.set_xlabel("Distillation collection", labelpad=3)
            panel(ax, "abcdef"[r_ * 3 + c_], f"Lin. {r_ + 1} recipient, {yl}")
    bottom_legend(
        fig,
        [Line2D([], [], color=c, lw=1.6, label=l) for _, c, l in variant_specs]
        + [Line2D([], [], color=INK, **S1, label="$\\mathcal{E}_{\\mathrm{in}}$"), Line2D([], [], color=INK, **S2, label="$\\mathcal{E}_{\\mathrm{ext}}$")],
        y=-0.01,
        ncol=6,
    )
    fig.tight_layout(h_pad=0.8, w_pad=1.0, rect=(0, 0.07, 1, 1))
    save(fig, "fig3_online")

    # ---- Fig. 7 (appendix): E_ext counterparts
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.5))
    axes = axes.ravel()
    ax = axes[0]
    for lin in ("L1", "L2"):
        errline(ax, STAGES, [G06("E_ext", lin, K)["estimate_pp"] for K in STAGES], [G06("E_ext", lin, K)["ci_95_pp"] for K in STAGES], LIN[lin]["color"], S1 if lin == "L1" else S2)
    zero(ax); kaxis(ax, [516, 2064, 4128]); ax.set_xlim(300, 4500); ax.set_ylabel("Gain (pp)"); panel(ax, "a", "Full update, 0.6B")

    ax = axes[1]
    for lin in ("L1", "L2"):
        errline(ax, KS, [C06("E_ext", lin, K, "avg_minus_peer")[0] for K in KS], [C06("E_ext", lin, K, "avg_minus_peer")[1] for K in KS], LIN[lin]["color"], S1 if lin == "L1" else S2)
    zero(ax); kaxis(ax, KS, ["0", "516", "2064", "4128"]); ax.get_xticklabels()[0].set_ha("right"); ax.set_xlim(-150, 4500); ax.set_ylabel("Lead (pp)"); panel(ax, "b", "Average lead, 0.6B")

    ax = axes[2]
    for lin in ("L1", "L2"):
        ks = [516, 2064, 4128]
        errline(ax, ks, [C06("E_ext", lin, K, "peer_minus_self")[0] for K in ks], [C06("E_ext", lin, K, "peer_minus_self")[1] for K in ks], LIN[lin]["color"], S1 if lin == "L1" else S2)
    zero(ax); kaxis(ax, [516, 2064, 4128]); ax.set_xlim(300, 4500); ax.set_ylabel("Peer $-$ self (pp)"); panel(ax, "c", "Peer $-$ self, 0.6B")

    ax = axes[3]
    for lin in ("L1", "L2"):
        early = [ctrl[f"source_{lin}_K516_a025"]["E_ext"]["net_pp"], ctrl[f"source_{lin}_K516_a050"]["E_ext"]["net_pp"], G06("E_ext", lin, 516)["estimate_pp"]]
        mature = [ctrl[f"source_{lin}_K4128_a025"]["E_ext"]["net_pp"], ctrl[f"source_{lin}_K4128_a050"]["E_ext"]["net_pp"], G06("E_ext", lin, 4128)["estimate_pp"]]
        ax.plot(xd, early, color=LIN[lin]["color"], **S1)
        ax.plot(xd, mature, color=LIN[lin]["color"], **S2)
    zero(ax); ax.set_xticks(xd); ax.set_xticklabels(["0.25", "0.5", "1"]); ax.set_xlabel("Scale $\\alpha$", labelpad=3); ax.set_xlim(-0.25, 2.4); ax.set_ylabel("Gain (pp)"); panel(ax, "d", "Scale, 0.6B")

    ax = axes[4]
    for lin in ("L1", "L2"):
        errline(ax, kf, [t17["E_ext"][lin]["addition_gain"][str(K)]["estimate_pp"] for K in kf], [t17["E_ext"][lin]["addition_gain"][str(K)]["ci_95_pp"] for K in kf], LIN[lin]["color"], S1 if lin == "L1" else S2)
    zero(ax); kaxis(ax, kf, ["0", "516", "", "2064", "4128"]); ax.get_xticklabels()[0].set_ha("right"); ax.set_xlim(-150, 4500); ax.set_ylabel("Gain (pp)"); panel(ax, "e", "Full update, 1.7B")

    ax = axes[5]
    for lin in ("L1", "L2"):
        errline(ax, KS, [t17["E_ext"][lin]["steps"][str(K)]["contrasts"]["avg_minus_peer"]["estimate_pp"] for K in KS], [t17["E_ext"][lin]["steps"][str(K)]["contrasts"]["avg_minus_peer"]["ci_95_pp"] for K in KS], LIN[lin]["color"], S1 if lin == "L1" else S2)
    zero(ax); kaxis(ax, KS, ["0", "516", "2064", "4128"]); ax.get_xticklabels()[0].set_ha("right"); ax.set_xlim(-150, 4500); ax.set_ylabel("Lead (pp)"); panel(ax, "f", "Average lead, 1.7B")

    ax = axes[6]
    for lin in ("L1", "L2"):
        ks = [516, 2064, 4128]
        errline(ax, ks, [t17["E_ext"][lin]["steps"][str(K)]["contrasts"]["peer_minus_self"]["estimate_pp"] for K in ks], [t17["E_ext"][lin]["steps"][str(K)]["contrasts"]["peer_minus_self"]["ci_95_pp"] for K in ks], LIN[lin]["color"], S1 if lin == "L1" else S2)
    zero(ax); kaxis(ax, [516, 2064, 4128]); ax.set_xlim(300, 4500); ax.set_ylabel("Peer $-$ self (pp)"); panel(ax, "g", "Peer $-$ self, 1.7B")

    ax = axes[7]
    for lin in ("L1", "L2"):
        ks = [516, 2064, 4128]
        ax.plot(ks, [big["E_ext"][lin][str(K)]["large_minus_self"]["overall"]["estimate_pp"] for K in ks], color=LIN[lin]["color"], **S1)
        ax.plot(ks, [big["E_ext"][lin][str(K)]["same_minus_self"]["overall"]["estimate_pp"] for K in ks], color=LIN[lin]["color"], **S2)
    zero(ax); kaxis(ax, [516, 2064, 4128]); ax.set_xlim(300, 4500); ax.set_ylabel("Lead over self (pp)"); panel(ax, "h", "Larger teacher")

    bottom_legend(
        fig,
        [
            Line2D([], [], color=BLUE, lw=1.4, label="Lineage 1"),
            Line2D([], [], color=ORANGE, lw=1.4, label="Lineage 2"),
            Line2D([], [], color=INK, **S1, label="solid: lineage 1 / early checkpoint / 1.7B teacher"),
            Line2D([], [], color=INK, **S2, label="dashed: lineage 2 / mature checkpoint / 0.6B teacher"),
        ],
        y=-0.01,
        ncol=4,
    )
    fig.tight_layout(w_pad=0.7, h_pad=1.0, rect=(0, 0.06, 1, 1))
    save(fig, "figA_ext")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--png-dir", type=Path, default=None)
    args = parser.parse_args()
    written = generate_all(args.data, args.out_dir, args.png_dir)
    for p in written:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
