"""
visualize_v4.py — Hatch v4 Analysis Visualization
====================================================

4-panel figure:
  1. v1→v4 F1 progression bar chart (all 4 versions side by side)
  2. Feature weight heatmap (AUC-normalized weights vs binary equal weights)
  3. K-expansion curve (mean F1 vs K for best T_fill=1.5 config)
  4. Weighted score trace: hemoglobin vs p53 TAD (v4 cup dynamics)
"""

import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict

from training_engine import load_thresholds
from inference_engine_v4 import HatchClassifierV4, DEFAULT_WEIGHTS

# ─── Style ─────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#21262d",
    "grid.linewidth":   0.5,
    "font.family":      "monospace",
    "font.size":        10,
})

ACCENT_GREEN  = "#3fb950"
ACCENT_ORANGE = "#f0883e"
ACCENT_RED    = "#f85149"
ACCENT_BLUE   = "#58a6ff"
ACCENT_PURPLE = "#bc8cff"
ACCENT_TEAL   = "#39d353"

OUTPUT_PNG = "hatch_v4_analysis.png"

# ─── Version Comparison Data ───────────────────────────────────────────────────

VERSIONS = {
    "v1": {"f1_folded": 0.349, "f1_disordered": 0.355, "mean_f1": 0.352,
           "label": "v1\nFull-Forgiveness\n(baseline)"},
    "v2": {"f1_folded": 0.318, "f1_disordered": 0.619, "mean_f1": 0.469,
           "label": "v2\nConsensus Drain\n(N=2)"},
    "v3": {"f1_folded": 0.643, "f1_disordered": 0.662, "mean_f1": 0.652,
           "label": "v3\nHysteresis\n(T_fill=3)"},
    "v4": {"f1_folded": 0.739, "f1_disordered": 0.661, "mean_f1": 0.700,
           "label": "v4\nWeighted Score\n(T_fill=1.5, K=15)"},
}

FEATURE_NAMES_SHORT = [
    "Hydrophobicity",
    "Flexibility",
    "H-Bond",
    "Net Charge",
    "Shannon\nEntropy",
    "Proline\nFreq",
    "Bulky\nHydrophobic",
]

# ─── Load v4 grid search results ──────────────────────────────────────────────

def load_v4_results(csv_path: str) -> list[dict]:
    results = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append({
                "T_fill":      float(row["T_fill"]),
                "T_drain":     float(row["T_drain"]),
                "K":           int(row["K"]),
                "D":           int(row["D"]),
                "super_hatch": row["super_hatch"] == "True",
                "accuracy":    float(row["accuracy"]),
                "f1_folded":   float(row["f1_folded"]),
                "f1_disordered": float(row["f1_disordered"]),
                "mean_f1":     float(row["mean_f1"]),
            })
    return results


# ─── Main Visualization ────────────────────────────────────────────────────────

def visualize():
    results = load_v4_results("optimization_report_v4.csv")
    thresholds, train_means, _ = load_thresholds("hatch_thresholds_W30.json")

    fig = plt.figure(figsize=(20, 13), facecolor="#0d1117")
    fig.suptitle(
        "Hatch v4 — Weighted Feature Scoring Analysis\n"
        "AUC-Normalized Weights + K-Expansion: v1→v4 Progression",
        fontsize=14, color="#e6edf3", fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32,
                           left=0.07, right=0.97, top=0.91, bottom=0.07)

    # ── Panel 1: v1→v4 F1 Progression ────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])

    ver_keys = ["v1", "v2", "v3", "v4"]
    x = np.arange(len(ver_keys))
    width = 0.26

    f1_fold = [VERSIONS[v]["f1_folded"]     for v in ver_keys]
    f1_dis  = [VERSIONS[v]["f1_disordered"] for v in ver_keys]
    f1_mean = [VERSIONS[v]["mean_f1"]       for v in ver_keys]

    bars_fold = ax1.bar(x - width, f1_fold, width, label="F1 Folded",
                        color=ACCENT_BLUE, alpha=0.85)
    bars_dis  = ax1.bar(x,         f1_dis,  width, label="F1 Disordered",
                        color=ACCENT_ORANGE, alpha=0.85)
    bars_mean = ax1.bar(x + width, f1_mean, width, label="Mean F1",
                        color=ACCENT_GREEN, alpha=0.85)

    for bars in [bars_fold, bars_dis, bars_mean]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.008,
                     f"{h:.3f}", ha="center", va="bottom", fontsize=7.5,
                     color="#e6edf3")

    ax1.axhline(0.5, color="#8b949e", linestyle="--", linewidth=0.8, alpha=0.5)
    ax1.axhline(0.7, color=ACCENT_GREEN, linestyle=":", linewidth=0.8, alpha=0.4,
                label="70% milestone")
    ax1.axhline(0.8, color=ACCENT_PURPLE, linestyle=":", linewidth=0.8, alpha=0.4,
                label="80% Famous Tier")

    ax1.set_xticks(x)
    ax1.set_xticklabels([VERSIONS[v]["label"] for v in ver_keys], fontsize=8)
    ax1.set_ylim(0, 0.95)
    ax1.set_ylabel("F1 Score", fontsize=9)
    ax1.set_title("v1 → v4 F1 Progression", color="#e6edf3", fontsize=11)
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    # Annotate deltas
    for i, v in enumerate(ver_keys[1:], start=1):
        prev = ver_keys[i-1]
        delta = VERSIONS[v]["mean_f1"] - VERSIONS[prev]["mean_f1"]
        color = ACCENT_GREEN if delta > 0 else ACCENT_RED
        ax1.annotate(
            f"{delta:+.3f}",
            xy=(x[i] + width, VERSIONS[v]["mean_f1"] + 0.04),
            ha="center", fontsize=8, color=color, fontweight="bold"
        )

    # ── Panel 2: Feature Weight Comparison ───────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])

    equal_weights = np.ones(7) / 7.0 * (7.0 / DEFAULT_WEIGHTS.sum()) * DEFAULT_WEIGHTS.sum()
    # Normalize both to same scale for fair comparison
    v4_weights = DEFAULT_WEIGHTS.copy()
    eq_weights = np.ones(7)  # binary: each feature = 1 vote

    feature_idx = np.arange(7)
    w2 = 0.35

    bars_v4 = ax2.bar(feature_idx - w2/2, v4_weights, w2,
                      label="v4 AUC Weights", color=ACCENT_GREEN, alpha=0.85)
    bars_eq  = ax2.bar(feature_idx + w2/2, eq_weights, w2,
                       label="v3 Equal Weights (=1.0)", color=ACCENT_BLUE, alpha=0.55)

    for bar, w in zip(bars_v4, v4_weights):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f"{w:.3f}", ha="center", va="bottom", fontsize=7.5, color="#e6edf3")

    ax2.axhline(1.0, color=ACCENT_BLUE, linestyle="--", linewidth=0.8, alpha=0.5,
                label="v3 baseline (equal=1.0)")

    ax2.set_xticks(feature_idx)
    ax2.set_xticklabels(FEATURE_NAMES_SHORT, fontsize=8)
    ax2.set_ylim(0, 1.35)
    ax2.set_ylabel("Feature Weight", fontsize=9)
    ax2.set_title("v4 AUC Weights vs v3 Equal Weights\n(Bulky Hydrophobic is 3.45× H-Bond)",
                  color="#e6edf3", fontsize=11)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    # ── Panel 3: K-Expansion Curve ────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])

    # For T_fill=1.5, T_drain=1.0, D=4, SH=True: mean_f1 vs K
    k_curve = defaultdict(list)
    for r in results:
        if r["T_fill"] == 1.5 and r["T_drain"] == 1.0 and r["D"] == 4 and r["super_hatch"]:
            k_curve[r["K"]].append(r["mean_f1"])

    k_vals  = sorted(k_curve.keys())
    mf1_vals = [np.mean(k_curve[k]) for k in k_vals]
    f1f_vals = []
    f1d_vals = []
    for k in k_vals:
        matching = [r for r in results
                    if r["T_fill"] == 1.5 and r["T_drain"] == 1.0
                    and r["D"] == 4 and r["super_hatch"] and r["K"] == k]
        if matching:
            f1f_vals.append(np.mean([r["f1_folded"] for r in matching]))
            f1d_vals.append(np.mean([r["f1_disordered"] for r in matching]))
        else:
            f1f_vals.append(0)
            f1d_vals.append(0)

    ax3.plot(k_vals, mf1_vals, "o-", color=ACCENT_GREEN, linewidth=2.0,
             markersize=8, label="Mean F1", zorder=5)
    ax3.plot(k_vals, f1f_vals, "s--", color=ACCENT_BLUE, linewidth=1.5,
             markersize=6, label="F1 Folded", alpha=0.85)
    ax3.plot(k_vals, f1d_vals, "^--", color=ACCENT_ORANGE, linewidth=1.5,
             markersize=6, label="F1 Disordered", alpha=0.85)

    # Mark best K
    best_k_idx = int(np.argmax(mf1_vals))
    best_k = k_vals[best_k_idx]
    ax3.axvline(best_k, color=ACCENT_GREEN, linestyle=":", linewidth=1.0, alpha=0.6)
    ax3.annotate(f"Best K={best_k}\n({mf1_vals[best_k_idx]:.3f})",
                 xy=(best_k, mf1_vals[best_k_idx]),
                 xytext=(best_k + 0.5, mf1_vals[best_k_idx] - 0.025),
                 fontsize=8.5, color=ACCENT_GREEN,
                 arrowprops=dict(arrowstyle="->", color=ACCENT_GREEN, lw=1.2))

    # v3 baseline
    ax3.axhline(0.6522, color=ACCENT_PURPLE, linestyle="--", linewidth=1.0,
                alpha=0.7, label="v3 baseline (0.652)")
    ax3.axhline(0.70, color=ACCENT_TEAL, linestyle=":", linewidth=0.8,
                alpha=0.5, label="70% milestone")
    ax3.axhline(0.80, color=ACCENT_RED, linestyle=":", linewidth=0.8,
                alpha=0.4, label="80% Famous Tier")

    ax3.set_xlabel("Cup Overflow Depth (K)", fontsize=9)
    ax3.set_ylabel("F1 Score", fontsize=9)
    ax3.set_title("K-Expansion Curve\n(T_fill=1.5, T_drain=1.0, D=4, SH=True)",
                  color="#e6edf3", fontsize=11)
    ax3.legend(fontsize=8, loc="lower right")
    ax3.set_xticks(k_vals)
    ax3.grid(alpha=0.3)

    # ── Panel 4: Weighted Score Trace ─────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])

    clf = HatchClassifierV4(
        thresholds, train_means,
        window_size=30, K=15,
        T_fill=1.5, T_drain=1.0,
        N=2, D=4, super_hatch=True,
    )

    SEQ_FOLDED = (
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALT"
        "NAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
    )
    SEQ_DISORDERED = (
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPE"
        "AAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYPQGLNGTVNLFGRNSFEV"
    )

    t_fold = clf.trace(SEQ_FOLDED)
    t_dis  = clf.trace(SEQ_DISORDERED)

    pos_f = t_fold["positions"]
    pos_d = t_dis["positions"]
    cup_f = t_fold["entropy_levels"]
    cup_d = t_dis["entropy_levels"]
    sw_f  = t_fold["scores_w"]
    sw_d  = t_dis["scores_w"]

    ax4_twin = ax4.twinx()

    # Cup levels (primary axis)
    ax4.plot(pos_f, cup_f, "-", color=ACCENT_BLUE, linewidth=1.8, alpha=0.9,
             label="Cup: Hemoglobin (FOLDED)")
    ax4.plot(pos_d, cup_d, "-", color=ACCENT_RED, linewidth=1.8, alpha=0.9,
             label="Cup: p53 TAD (DISORDERED)")
    ax4.axhline(15, color="#8b949e", linestyle="--", linewidth=1.0, alpha=0.7,
                label=f"Overflow (K=15)")

    # Mark overflow
    if t_dis["overflow_at"] is not None:
        ov_pos = t_dis["overflow_at"] * clf.step
        ax4.axvline(ov_pos, color=ACCENT_RED, linestyle=":", linewidth=1.0, alpha=0.6)
        ax4.annotate(f"Overflow\n@pos {ov_pos}",
                     xy=(ov_pos, 15),
                     xytext=(ov_pos + 3, 12),
                     fontsize=8, color=ACCENT_RED,
                     arrowprops=dict(arrowstyle="->", color=ACCENT_RED, lw=1.0))

    # Weighted scores (secondary axis)
    ax4_twin.plot(pos_f, sw_f, "-", color=ACCENT_BLUE, linewidth=0.8, alpha=0.35)
    ax4_twin.plot(pos_d, sw_d, "-", color=ACCENT_RED, linewidth=0.8, alpha=0.35)
    ax4_twin.axhline(1.5, color=ACCENT_ORANGE, linestyle=":", linewidth=0.8, alpha=0.5,
                     label=f"T_fill=1.5")
    ax4_twin.set_ylabel("Weighted Score (W)", fontsize=8, color="#8b949e")
    ax4_twin.tick_params(axis="y", colors="#8b949e")
    ax4_twin.set_ylim(0, clf._max_score + 0.5)

    # Super-hatch events
    sh_positions = [pos_f[i] for i, v in enumerate(t_fold["super_hatch_events"]) if v]
    if sh_positions:
        ax4.scatter(sh_positions, [0.3] * len(sh_positions),
                    marker="*", color=ACCENT_GREEN, s=60, zorder=6,
                    label=f"Super-Hatch ({len(sh_positions)} events)")

    ax4.set_xlabel("Residue Position", fontsize=9)
    ax4.set_ylabel("Cup Level", fontsize=9)
    ax4.set_title(
        "v4 Cup Dynamics: Hemoglobin vs p53 TAD\n"
        f"T_fill=1.5, T_drain=1.0, K=15, D=4  |  "
        f"Hemoglobin: {('FOLDED' if t_fold['prediction']==1 else 'DISORDERED')}  "
        f"p53 TAD: {('DISORDERED' if t_dis['prediction']==0 else 'FOLDED')}",
        color="#e6edf3", fontsize=10
    )
    ax4.legend(fontsize=8, loc="upper left")
    ax4.grid(alpha=0.3)

    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    print(f"Saved: {OUTPUT_PNG}")
    plt.close()


if __name__ == "__main__":
    visualize()
    print("Done.")
