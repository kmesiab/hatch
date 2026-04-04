"""
visualize_overflow.py — Hatch Classifier (v2)
==============================================
Produces four diagnostic visualizations:

1. overflow_trace.png     — entropy_level curve for a single sequence, with
                            hatch events (green) and overflow point (red) marked
2. grid_heatmap.png       — F1 (Folded) heatmap over K × score_threshold for each W
3. f1_tradeoff.png        — F1 (Folded) vs F1 (Disordered) scatter for all 60 combos
4. feature_separation.png — Box plots showing folded vs disordered window distributions
                            for each of the 7 features (using best W)

Usage:
    python3 visualize_overflow.py                      # uses best_config.json + optimization_report.csv
    python3 visualize_overflow.py --sequence MKTAY...  # also plots a custom sequence trace
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from training_engine import load_thresholds, train, window_generator, compute_features, CANONICAL
from inference_engine import HatchClassifier


# ─── Style ─────────────────────────────────────────────────────────────────────

DARK_BG   = "#0d1117"
AMBER     = "#f0a500"
CYAN      = "#00c8ff"
GREEN     = "#3fb950"
RED       = "#f85149"
GREY      = "#8b949e"
LIGHT     = "#e6edf3"

def _apply_dark_style(ax, fig):
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.spines[:].set_color(GREY)
    ax.tick_params(colors=LIGHT)
    ax.xaxis.label.set_color(LIGHT)
    ax.yaxis.label.set_color(LIGHT)
    ax.title.set_color(AMBER)


# ─── Plot 1: Overflow Trace ────────────────────────────────────────────────────

def plot_overflow_trace(
    sequence: str,
    classifier: HatchClassifier,
    title: str = "",
    output: str = "overflow_trace.png",
):
    trace = classifier.trace(sequence)
    if not trace["positions"]:
        print("  Sequence too short to trace.")
        return

    positions = trace["positions"]
    entropy   = trace["entropy_levels"]
    scores    = trace["scores"]
    hatch_ev  = trace["hatch_events"]
    overflow  = trace["overflow_at"]
    pred      = trace["prediction"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor(DARK_BG)

    # ── Entropy level curve ──
    ax1.set_facecolor(DARK_BG)
    ax1.plot(positions, entropy, color=CYAN, linewidth=1.5, label="entropy_level", zorder=3)
    ax1.axhline(y=classifier.K, color=RED, linestyle="--", linewidth=1.2, label=f"K={classifier.K} (overflow threshold)")

    # Shade hatch events
    for i, (pos, is_hatch) in enumerate(zip(positions, hatch_ev)):
        if is_hatch:
            ax1.axvline(x=pos, color=GREEN, alpha=0.12, linewidth=1)

    # Mark overflow
    if overflow is not None:
        ax1.axvline(x=positions[overflow], color=RED, linewidth=2, linestyle="-", label="Overflow (Disordered)", zorder=5)
        ax1.scatter([positions[overflow]], [entropy[overflow]], color=RED, s=80, zorder=6)

    ax1.set_ylabel("entropy_level", color=LIGHT)
    ax1.set_ylim(bottom=-0.3)
    ax1.legend(facecolor="#161b22", edgecolor=GREY, labelcolor=LIGHT, fontsize=9)
    ax1.spines[:].set_color(GREY)
    ax1.tick_params(colors=LIGHT)
    pred_str = "FOLDED" if pred == 1 else "DISORDERED"
    pred_color = GREEN if pred == 1 else RED
    ax1.set_title(
        f"Hatch Trace — {title or 'Sequence'}  →  {pred_str}",
        color=pred_color, fontsize=13, fontweight="bold", pad=10
    )

    # ── Score bar chart ──
    ax2.set_facecolor(DARK_BG)
    colors = [GREEN if s >= classifier.score_threshold else RED for s in scores]
    ax2.bar(positions, scores, color=colors, width=max(1, len(positions) // 500), alpha=0.8)
    ax2.axhline(y=classifier.score_threshold, color=AMBER, linestyle="--", linewidth=1,
                label=f"score_threshold={classifier.score_threshold}")
    ax2.set_ylabel("window score", color=LIGHT)
    ax2.set_xlabel("sequence position", color=LIGHT)
    ax2.legend(facecolor="#161b22", edgecolor=GREY, labelcolor=LIGHT, fontsize=9)
    ax2.spines[:].set_color(GREY)
    ax2.tick_params(colors=LIGHT)

    # Legend patches
    green_patch = mpatches.Patch(color=GREEN, alpha=0.4, label="Hatch event (reset)")
    ax1.legend(handles=ax1.get_legend_handles_labels()[0] + [green_patch],
               facecolor="#161b22", edgecolor=GREY, labelcolor=LIGHT, fontsize=9)

    plt.tight_layout(pad=1.5)
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output}")


# ─── Plot 2: Grid Heatmap ──────────────────────────────────────────────────────

def plot_grid_heatmap(df: pd.DataFrame, output: str = "grid_heatmap.png"):
    window_sizes = sorted(df["W"].unique())
    n = len(window_sizes)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    fig.patch.set_facecolor(DARK_BG)
    if n == 1:
        axes = [axes]

    for ax, W in zip(axes, window_sizes):
        sub = df[df["W"] == W]
        pivot = sub.pivot(index="K", columns="score_threshold", values="f1_folded")
        im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto",
                       vmin=df["f1_folded"].min(), vmax=df["f1_folded"].max())
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, color=LIGHT)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, color=LIGHT)
        ax.set_xlabel("score_threshold", color=LIGHT)
        ax.set_ylabel("K (cup depth)", color=LIGHT)
        ax.set_title(f"W = {W}", color=AMBER, fontsize=12, fontweight="bold")
        ax.set_facecolor(DARK_BG)
        ax.spines[:].set_color(GREY)
        ax.tick_params(colors=LIGHT)

        # Annotate cells
        for r in range(pivot.shape[0]):
            for c in range(pivot.shape[1]):
                val = pivot.values[r, c]
                ax.text(c, r, f"{val:.3f}", ha="center", va="center",
                        color="black" if val > 0.75 else LIGHT, fontsize=9)

    fig.suptitle("F1 (Folded) — Hatch Grid Search", color=AMBER, fontsize=14,
                 fontweight="bold", y=1.02)
    plt.colorbar(im, ax=axes[-1], label="F1 (Folded)")
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output}")


# ─── Plot 3: F1 Trade-off Scatter ─────────────────────────────────────────────

def plot_f1_tradeoff(df: pd.DataFrame, output: str = "f1_tradeoff.png"):
    fig, ax = plt.subplots(figsize=(9, 7))
    _apply_dark_style(ax, fig)

    cmap = plt.cm.plasma
    colors = cmap(np.linspace(0.2, 0.9, len(df["W"].unique())))
    w_color = {W: c for W, c in zip(sorted(df["W"].unique()), colors)}

    for _, row in df.iterrows():
        ax.scatter(row["f1_disordered"], row["f1_folded"],
                   color=w_color[row["W"]], alpha=0.7, s=60, edgecolors="none")
        ax.annotate(
            f"K={int(row['K'])},s={int(row['score_threshold'])}",
            (row["f1_disordered"], row["f1_folded"]),
            fontsize=6, color=GREY, alpha=0.8,
        )

    # Best point
    best = df.iloc[0]
    ax.scatter(best["f1_disordered"], best["f1_folded"],
               color=AMBER, s=150, zorder=5, marker="*", label="Best (F1 Folded)")

    # Legend for W
    for W, c in w_color.items():
        ax.scatter([], [], color=c, label=f"W={W}", s=60)
    ax.scatter([], [], color=AMBER, marker="*", s=100, label="Best config")
    ax.legend(facecolor="#161b22", edgecolor=GREY, labelcolor=LIGHT, fontsize=9)

    ax.set_xlabel("F1 (Disordered)", fontsize=11)
    ax.set_ylabel("F1 (Folded)", fontsize=11)
    ax.set_title("Hatch — F1 Trade-off: Folded vs Disordered", fontsize=13, fontweight="bold")
    ax.axline((0, 0), slope=1, color=GREY, linestyle="--", linewidth=0.8, alpha=0.5)

    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output}")


# ─── Plot 4: Feature Separation ───────────────────────────────────────────────

def plot_feature_separation(
    best_W: int,
    thresholds: np.ndarray,
    train_means: np.ndarray,
    meta: dict,
    output: str = "feature_separation.png",
    max_windows: int = 20_000,
):
    """Sample windows from training sequences and plot feature distributions per class."""
    from training_engine import _load_fasta, PDB_FASTA_FILE, DISPROT_FASTA_FILE

    feature_names = meta.get("feature_names", [
        "hydrophobicity", "flexibility", "h_bond_potential",
        "net_charge", "shannon_entropy", "proline_freq", "bulky_hydrophobic_freq"
    ])
    n_features = len(feature_names)

    # Sample windows
    folded_feats, dis_feats = [], []
    for filepath, label, bucket in [
        (PDB_FASTA_FILE, 1, folded_feats),
        (DISPROT_FASTA_FILE, 0, dis_feats),
    ]:
        records = _load_fasta(filepath, label, max_seqs=500)
        for rec in records:
            for window in window_generator(rec["sequence"], best_W, step=5):
                bucket.append(compute_features(window))
                if len(bucket) >= max_windows:
                    break
            if len(bucket) >= max_windows:
                break

    folded_arr = np.array(folded_feats)
    dis_arr    = np.array(dis_feats)

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.patch.set_facecolor(DARK_BG)
    axes_flat = axes.flatten()

    for i in range(n_features):
        ax = axes_flat[i]
        ax.set_facecolor(DARK_BG)
        ax.spines[:].set_color(GREY)
        ax.tick_params(colors=LIGHT)

        f_data = folded_arr[:, i]
        d_data = dis_arr[:, i]

        ax.hist(f_data, bins=60, color=CYAN, alpha=0.5, density=True, label="Folded (PDB)")
        ax.hist(d_data, bins=60, color=AMBER, alpha=0.5, density=True, label="Disordered")
        ax.axvline(thresholds[i], color=RED, linestyle="--", linewidth=1.5, label=f"θ={thresholds[i]:.3f}")

        ax.set_title(feature_names[i], color=LIGHT, fontsize=10)
        ax.set_xlabel("value", color=GREY, fontsize=8)
        ax.set_ylabel("density", color=GREY, fontsize=8)
        if i == 0:
            ax.legend(facecolor="#161b22", edgecolor=GREY, labelcolor=LIGHT, fontsize=8)

    # Hide unused subplot
    axes_flat[-1].set_visible(False)

    fig.suptitle(f"Feature Separation — W={best_W} Windows (Folded vs Disordered)",
                 color=AMBER, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output}")


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Hatch Visualizer")
    parser.add_argument("--sequence", type=str, default=None,
                        help="Protein sequence to trace (optional)")
    parser.add_argument("--report", default="optimization_report.csv")
    parser.add_argument("--best-config", default="best_config.json")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load best config
    if not os.path.exists(args.best_config):
        print(f"  best_config.json not found. Run grid_search.py first.")
        return

    with open(args.best_config) as f:
        best = json.load(f)

    W  = best["W"]
    K  = best["K"]
    ST = best["score_threshold"]

    thresh_file = f"hatch_thresholds_W{W}.json"
    if not os.path.exists(thresh_file):
        print(f"  Thresholds file {thresh_file} not found. Run grid_search.py first.")
        return

    thresholds, train_means, meta = load_thresholds(thresh_file)
    clf = HatchClassifier(thresholds, train_means, K=K, score_threshold=ST, window_size=W)

    print(f"\n[Hatch Visualizer] Best config: W={W} K={K} score≥{ST}")
    print(f"  Accuracy: {best['accuracy']:.2%}  F1(Folded): {best['f1_folded']:.2%}  F1(Disorder): {best['f1_disordered']:.2%}\n")

    # Plot 1: Overflow trace
    seq = args.sequence
    if seq is None:
        # Use a known disordered protein (human tau) for demo
        seq = (
            "MAEPRQEFEVMEDHAGTYGLGDRKDQGGYTMHQDQEGDTDAGLKESPLQTPTEDGSEEPGSETSDAKSTPTAEDVTAPLVDEGAPGKQAAAQPHTEIPEGTTAEEAGIGDTPSLEDEAAGHVTQARMVSKSKDGTGSDDKKAKGADGKTKIATPRGAAPPGQKGQANATRIPAKTPPAPKTPPSSGEPPKSGDRSGYSSPGSPGTPGSRSRTPSLPTPPTREPKKVAVVRTPPKSPSSAKSRLQTAPVPMPDLKNVKSKIGSTENLKHQPGGGKVQIINKKLDLSNVQSKCGSLGNIHHKPGGGQVEVKSEKLDFKDRVQSKIGSLDNITHVPGGGNKKIETHKLTFRENAKAKTDHGAEIVYKSPVVSGDTSPRHLSNVSSTGSIDMVDSPQLATLADEVSASLAKQGL"
        )
        seq_label = "Human Tau (disordered)"
    else:
        seq_label = "Custom sequence"

    plot_overflow_trace(
        seq, clf, title=seq_label,
        output=os.path.join(args.output_dir, "overflow_trace.png")
    )

    # Plot 2–3: Grid search results
    if os.path.exists(args.report):
        df = pd.read_csv(args.report)
        plot_grid_heatmap(df, output=os.path.join(args.output_dir, "grid_heatmap.png"))
        plot_f1_tradeoff(df, output=os.path.join(args.output_dir, "f1_tradeoff.png"))
    else:
        print(f"  {args.report} not found — skipping heatmap and trade-off plots.")

    # Plot 4: Feature separation
    plot_feature_separation(
        W, thresholds, train_means, meta,
        output=os.path.join(args.output_dir, "feature_separation.png")
    )

    print("\nAll plots saved.")


if __name__ == "__main__":
    main()
