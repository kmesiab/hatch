"""
visualize_v2.py — Hatch v2 Comparison Visualizations
======================================================
Generates 4 diagnostic plots comparing v1 (full-forgiveness) vs v2
(consecutive window consensus) results.

Plots:
  1. Mean F1 heatmap: N × K for best D and score_threshold (v2)
  2. v1 vs v2 bar chart: F1 folded, F1 disordered, mean F1
  3. Top-10 scatter: F1 folded vs F1 disordered (v2 combos)
  4. Entropy trace comparison: one folded + one disordered sequence
     showing v1 cup behavior vs v2 cup behavior side by side
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

from training_engine import load_thresholds, train
from inference_engine import HatchClassifier
from inference_engine_v2 import HatchClassifierV2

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

ACCENT_BLUE   = "#58a6ff"
ACCENT_GREEN  = "#3fb950"
ACCENT_ORANGE = "#f0883e"
ACCENT_RED    = "#f85149"
ACCENT_PURPLE = "#bc8cff"

# ─── Load results ──────────────────────────────────────────────────────────────

df_v2 = pd.read_csv("optimization_report_v2.csv")
with open("best_config_v2.json") as f:
    best_v2 = json.load(f)

# v1 baseline values (from optimization_report.csv best row)
v1_best = {
    "W": 40, "K": 6, "score_threshold": 4,
    "accuracy": 0.3521,
    "f1_folded": 0.3491,
    "f1_disordered": 0.3551,
    "mean_f1": 0.3521,
}

print(f"v1 best: mean_f1={v1_best['mean_f1']:.4f}")
print(f"v2 best: N={best_v2['N']} D={best_v2['D']} K={best_v2['K']} "
      f"score≥{best_v2['score_threshold']} mean_f1={best_v2['mean_f1']:.4f}")

# ─── Figure layout ─────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(18, 14), facecolor="#0d1117")
fig.suptitle(
    "Hatch Protein Classifier — v1 vs v2 Analysis\n"
    "Consecutive Window Consensus vs Full-Forgiveness Drain",
    fontsize=14, color="#e6edf3", fontweight="bold", y=0.98
)

gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32,
                       left=0.07, right=0.97, top=0.92, bottom=0.06)

# ─── Plot 1: Mean F1 Heatmap (N × K) ──────────────────────────────────────────

ax1 = fig.add_subplot(gs[0, 0])

# Use best D and score_threshold from v2 best config
best_D   = best_v2["D"]
best_scr = best_v2["score_threshold"]
sub = df_v2[(df_v2["D"] == best_D) & (df_v2["score_threshold"] == best_scr)]
pivot = sub.pivot(index="N", columns="K", values="mean_f1")

cmap = LinearSegmentedColormap.from_list(
    "hatch", ["#161b22", "#1f6feb", "#58a6ff", "#3fb950"], N=256
)
im = ax1.imshow(pivot.values, cmap=cmap, aspect="auto",
                vmin=df_v2["mean_f1"].min(), vmax=df_v2["mean_f1"].max())

ax1.set_xticks(range(len(pivot.columns)))
ax1.set_xticklabels([f"K={k}" for k in pivot.columns], fontsize=9)
ax1.set_yticks(range(len(pivot.index)))
ax1.set_yticklabels([f"N={n}" for n in pivot.index], fontsize=9)
ax1.set_title(f"Mean F1 Heatmap (D={best_D}, score≥{best_scr})", color="#e6edf3", fontsize=11)
ax1.set_xlabel("Cup Depth K", fontsize=9)
ax1.set_ylabel("Consecutive Windows N", fontsize=9)

for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        val = pivot.values[i, j]
        ax1.text(j, i, f"{val:.3f}", ha="center", va="center",
                 fontsize=8, color="#e6edf3" if val > 0.40 else "#8b949e")

plt.colorbar(im, ax=ax1, label="Mean F1", fraction=0.046, pad=0.04)

# ─── Plot 2: v1 vs v2 Bar Chart ────────────────────────────────────────────────

ax2 = fig.add_subplot(gs[0, 1])

metrics = ["F1 Folded", "F1 Disordered", "Mean F1"]
v1_vals = [v1_best["f1_folded"], v1_best["f1_disordered"], v1_best["mean_f1"]]
v2_vals = [best_v2["f1_folded"], best_v2["f1_disordered"], best_v2["mean_f1"]]

x = np.arange(len(metrics))
w = 0.35
bars1 = ax2.bar(x - w/2, v1_vals, w, label="v1 (full-forgiveness)", color=ACCENT_RED, alpha=0.85)
bars2 = ax2.bar(x + w/2, v2_vals, w, label="v2 (consensus drain)", color=ACCENT_GREEN, alpha=0.85)

for bar, val in zip(bars1, v1_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
             f"{val:.3f}", ha="center", va="bottom", fontsize=9, color=ACCENT_RED)
for bar, val in zip(bars2, v2_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
             f"{val:.3f}", ha="center", va="bottom", fontsize=9, color=ACCENT_GREEN)

ax2.set_xticks(x)
ax2.set_xticklabels(metrics, fontsize=10)
ax2.set_ylim(0, 0.80)
ax2.set_ylabel("Score", fontsize=9)
ax2.set_title("v1 vs v2 Best Configuration", color="#e6edf3", fontsize=11)
ax2.legend(fontsize=9, loc="upper left")
ax2.axhline(0.5, color="#30363d", linestyle="--", linewidth=0.8, label="0.5 baseline")
ax2.grid(axis="y", alpha=0.3)

# Annotate improvement
delta = best_v2["mean_f1"] - v1_best["mean_f1"]
ax2.annotate(
    f"+{delta:.3f}\nmean F1",
    xy=(2 + w/2, best_v2["mean_f1"]),
    xytext=(2 + w/2 + 0.3, best_v2["mean_f1"] + 0.06),
    fontsize=9, color=ACCENT_GREEN,
    arrowprops=dict(arrowstyle="->", color=ACCENT_GREEN, lw=1.2),
)

# ─── Plot 3: Top-10 Scatter (v2) ───────────────────────────────────────────────

ax3 = fig.add_subplot(gs[1, 0])

top10 = df_v2.nlargest(10, "mean_f1")
scatter = ax3.scatter(
    top10["f1_folded"], top10["f1_disordered"],
    c=top10["mean_f1"], cmap=cmap,
    s=120, zorder=5, edgecolors="#30363d", linewidths=0.8,
    vmin=df_v2["mean_f1"].min(), vmax=df_v2["mean_f1"].max()
)

# Label each point
for _, row in top10.iterrows():
    ax3.annotate(
        f"N={int(row['N'])} D={int(row['D'])}\nK={int(row['K'])} s≥{int(row['score_threshold'])}",
        xy=(row["f1_folded"], row["f1_disordered"]),
        xytext=(row["f1_folded"] + 0.003, row["f1_disordered"] + 0.003),
        fontsize=7, color="#8b949e",
    )

# Plot all v2 results as background
ax3.scatter(df_v2["f1_folded"], df_v2["f1_disordered"],
            c="#21262d", s=20, zorder=2, alpha=0.6)

# v1 best as red X
ax3.scatter([v1_best["f1_folded"]], [v1_best["f1_disordered"]],
            marker="X", s=200, c=ACCENT_RED, zorder=6, label="v1 best")

ax3.set_xlabel("F1 (Folded)", fontsize=9)
ax3.set_ylabel("F1 (Disordered)", fontsize=9)
ax3.set_title("F1 Trade-off: Top 10 v2 Configs", color="#e6edf3", fontsize=11)
ax3.legend(fontsize=9)
ax3.grid(alpha=0.3)
plt.colorbar(scatter, ax=ax3, label="Mean F1", fraction=0.046, pad=0.04)

# ─── Plot 4: Entropy Trace Comparison ─────────────────────────────────────────

ax4 = fig.add_subplot(gs[1, 1])

# Load thresholds for both versions
thresholds, train_means, _ = load_thresholds("hatch_thresholds_W30.json")

# Use K=20 to prevent early overflow and show the full cup dynamics
# This reveals the key mechanistic difference between v1 and v2
TRACE_K = 20
clf_v1 = HatchClassifier(
    thresholds, train_means,
    K=TRACE_K,
    score_threshold=4,
    window_size=30,
)
clf_v2 = HatchClassifierV2(
    thresholds, train_means,
    K=TRACE_K,
    score_threshold=4,
    window_size=30,
    N=best_v2["N"],
    D=best_v2["D"],
)

# Human p53 (has disordered TAD at N-terminus, then structured DNA-binding domain)
# This shows v1 full-reset vs v2 gradual drain on a sequence with mixed character
disordered_seq = (
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDP"
    "GPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYPQGLNGTVNLFGRNSFEV"
    "SVVVRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIH"
    "YNYMCNSSCMGQMNRRPILTIITLEDSSGKLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPVH"
    "GQWLDSPRTFMYVPQHFQESVNKLFNHSSSVLNMFCQLAKTCPVQLWVDSTPPPGTRVRAMAI"
)

t1 = clf_v1.trace(disordered_seq)
t2 = clf_v2.trace(disordered_seq)

pos1 = t1["positions"]
pos2 = t2["positions"]

ax4.plot(pos1, t1["entropy_levels"], color=ACCENT_RED, linewidth=1.5,
         label=f"v1 (full-forgiveness, K={v1_best['K']})", alpha=0.9)
ax4.plot(pos2, t2["entropy_levels"], color=ACCENT_GREEN, linewidth=1.5,
         label=f"v2 (N={best_v2['N']} D={best_v2['D']} K={best_v2['K']})", alpha=0.9)

# Mark overflow events
if t1["overflow_at"] is not None:
    ov1_pos = t1["positions"][t1["overflow_at"]]
    ax4.axvline(ov1_pos, color=ACCENT_RED, linestyle=":", linewidth=1, alpha=0.7)
    ax4.annotate(f"v1 overflow\n@pos {ov1_pos}",
                 xy=(ov1_pos, TRACE_K),
                 xytext=(ov1_pos + 5, TRACE_K - 3),
                 fontsize=8, color=ACCENT_RED,
                 arrowprops=dict(arrowstyle="->", color=ACCENT_RED, lw=0.8))

if t2["overflow_at"] is not None:
    ov2_pos = t2["positions"][t2["overflow_at"]]
    ax4.axvline(ov2_pos, color=ACCENT_GREEN, linestyle=":", linewidth=1, alpha=0.7)
    ax4.annotate(f"v2 overflow\n@pos {ov2_pos}",
                 xy=(ov2_pos, TRACE_K),
                 xytext=(ov2_pos + 5, TRACE_K - 3),
                 fontsize=8, color=ACCENT_GREEN,
                 arrowprops=dict(arrowstyle="->", color=ACCENT_GREEN, lw=0.8))

# Mark drain events for v2
drain_positions = [pos2[i] for i, d in enumerate(t2["drain_events"]) if d]
drain_levels    = [t2["entropy_levels"][i] for i, d in enumerate(t2["drain_events"]) if d]
if drain_positions:
    ax4.scatter(drain_positions, drain_levels, marker="v", color=ACCENT_BLUE,
                s=40, zorder=5, alpha=0.7, label=f"v2 drain events ({len(drain_positions)})")

# Mark hatch events for v1
hatch_positions = [pos1[i] for i, h in enumerate(t1["hatch_events"]) if h]
hatch_levels    = [t1["entropy_levels"][i] for i, h in enumerate(t1["hatch_events"]) if h]
if hatch_positions:
    ax4.scatter(hatch_positions, hatch_levels, marker="^", color=ACCENT_ORANGE,
                s=30, zorder=5, alpha=0.6, label=f"v1 hatch resets ({len(hatch_positions)})")

ax4.axhline(TRACE_K, color="#8b949e", linestyle="--", linewidth=1.0, alpha=0.6,
            label=f"Overflow threshold (K={TRACE_K}, both versions)")

ax4.set_xlabel("Sequence Position (residue)", fontsize=9)
ax4.set_ylabel("Entropy Level (cup fill)", fontsize=9)
ax4.set_title("Cup Fill Trace: Disordered Sequence\n(v1 full-forgiveness vs v2 consensus drain)",
              color="#e6edf3", fontsize=11)
ax4.legend(fontsize=7, loc="upper left", ncol=1)
ax4.grid(alpha=0.3)

# ─── Save ──────────────────────────────────────────────────────────────────────

plt.savefig("hatch_v2_analysis.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117")
print("Saved: hatch_v2_analysis.png")
plt.close()
