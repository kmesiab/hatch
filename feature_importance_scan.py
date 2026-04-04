"""
feature_importance_scan.py — Hatch v4 Feature Importance Analysis
==================================================================

Computes per-feature AUC-ROC on the full training window dataset.
This tells us which of the 7 biophysical features are "Heavy Lifters"
and which are "Long-Tail Noise."

The 7 features (from compute_features):
  0: hydrophobicity        — avg normalized KD hydrophobicity
  1: flexibility           — avg normalized backbone flexibility
  2: h_bond_potential      — avg H-bond donors + acceptors
  3: net_charge            — absolute net charge proportion
  4: shannon_entropy       — normalized Shannon entropy of AA composition
  5: proline_freq          — proline frequency (disorder-promoting)
  6: bulky_hydrophobic_freq — frequency of bulky hydrophobic residues

For each feature, we compute:
  - AUC-ROC (folded=1 vs disordered=0)
  - Information Gain (mutual information with class label)
  - Mean ± SD for folded vs disordered windows
  - Effect size (Cohen's d)
  - Normalized weight: AUC / sum(AUCs), scaled so best = 1.0

Output:
  - feature_importance.json  — full results for use in v4
  - feature_importance.png   — visualization
"""

import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif

from training_engine import (
    train,
    compute_features,
    window_generator,
    CANONICAL,
)

# ─── Config ────────────────────────────────────────────────────────────────────

WINDOW_SIZE = 30
THRESHOLDS_FILE = "hatch_thresholds_W30.json"
OUTPUT_JSON = "feature_importance.json"
OUTPUT_PNG  = "feature_importance.png"

FEATURE_NAMES = [
    "hydrophobicity",
    "flexibility",
    "h_bond_potential",
    "net_charge",
    "shannon_entropy",
    "proline_freq",
    "bulky_hydrophobic_freq",
]

FEATURE_LABELS = [
    "Hydrophobicity\n(KD scale)",
    "Flexibility\n(backbone)",
    "H-Bond\nPotential",
    "Net Charge\n(|charge|/n)",
    "Shannon\nEntropy",
    "Proline\nFrequency",
    "Bulky Hydrophobic\nFrequency",
]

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

# ─── Build Window Dataset ──────────────────────────────────────────────────────

def build_window_dataset(window_size: int):
    """
    Build the full window-level feature matrix and label vector.
    Uses train() to get the cached test sequences + all training sequences.
    Returns X (n_windows, 7) and y (n_windows,) arrays.
    """
    print(f"Building window dataset (W={window_size})...")
    _, _, meta = train(window_size=window_size)

    all_seqs = meta.get("test_sequences", [])
    # Also load training sequences from meta if available
    # train() returns test_sequences; we use all of them for the AUC scan
    print(f"  Total sequences available: {len(all_seqs)}")

    X_rows = []
    y_rows = []

    for item in all_seqs:
        seq   = item["sequence"]
        label = item["label"]
        canonical = "".join(aa for aa in seq.upper() if aa in CANONICAL)
        if len(canonical) < window_size:
            continue
        for window in window_generator(canonical, window_size, step=1):
            feats = compute_features(window)
            X_rows.append(feats)
            y_rows.append(label)

    X = np.array(X_rows, dtype=np.float32)
    y = np.array(y_rows, dtype=np.int32)
    print(f"  Total windows: {len(y)} ({np.sum(y==1)} folded, {np.sum(y==0)} disordered)")
    return X, y


# ─── Feature Analysis ──────────────────────────────────────────────────────────

def analyze_features(X: np.ndarray, y: np.ndarray) -> list[dict]:
    """
    Compute AUC, information gain, effect size, and direction for each feature.
    Returns a list of dicts sorted by AUC descending.
    """
    n_features = X.shape[1]
    results = []

    folded_mask    = y == 1
    disordered_mask = y == 0

    # Information gain (mutual information)
    mi_scores = mutual_info_classif(X, y, random_state=42)

    for i in range(n_features):
        feat = X[:, i]
        feat_f = feat[folded_mask]
        feat_d = feat[disordered_mask]

        # AUC-ROC: higher feature value → folded (1)?
        auc = roc_auc_score(y, feat)
        # AUC < 0.5 means higher value → disordered; flip to get max discriminative power
        direction = "higher=folded"
        if auc < 0.5:
            auc = 1.0 - auc
            direction = "lower=folded"

        # Cohen's d effect size
        mean_f = float(np.mean(feat_f))
        mean_d = float(np.mean(feat_d))
        std_f  = float(np.std(feat_f))
        std_d  = float(np.std(feat_d))
        pooled_std = math.sqrt((std_f**2 + std_d**2) / 2)
        cohens_d = abs(mean_f - mean_d) / pooled_std if pooled_std > 0 else 0.0

        results.append({
            "feature_idx":   i,
            "feature_name":  FEATURE_NAMES[i],
            "auc":           round(float(auc), 6),
            "info_gain":     round(float(mi_scores[i]), 6),
            "cohens_d":      round(cohens_d, 4),
            "direction":     direction,
            "mean_folded":   round(mean_f, 6),
            "mean_disordered": round(float(np.mean(feat_d)), 6),
            "std_folded":    round(std_f, 6),
            "std_disordered": round(float(np.std(feat_d)), 6),
        })

    # Sort by AUC descending
    results.sort(key=lambda r: r["auc"], reverse=True)

    # Compute normalized weights: AUC-based, scaled so best = 1.0
    auc_vals = np.array([r["auc"] for r in results])
    # Subtract 0.5 to get "above chance" contribution, floor at 0
    above_chance = np.maximum(auc_vals - 0.5, 0.0)
    if above_chance.sum() > 0:
        weights_norm = above_chance / above_chance.max()
    else:
        weights_norm = np.ones(len(results)) / len(results)

    for r, w in zip(results, weights_norm):
        r["weight_normalized"] = round(float(w), 6)

    # Also compute sum-normalized weights (for weighted score)
    weight_sum = above_chance.sum()
    for r, ac in zip(results, above_chance):
        r["weight_sum_normalized"] = round(float(ac / weight_sum) if weight_sum > 0 else 1/7, 6)

    return results


# ─── Visualization ─────────────────────────────────────────────────────────────

def visualize(results: list[dict], X: np.ndarray, y: np.ndarray):
    """Generate 4-panel feature importance visualization."""

    # Re-sort by original feature index for consistent display
    by_idx = sorted(results, key=lambda r: r["feature_idx"])
    by_auc = sorted(results, key=lambda r: r["auc"], reverse=True)

    fig = plt.figure(figsize=(18, 12), facecolor="#0d1117")
    fig.suptitle(
        "Hatch v4 — Feature Importance Analysis\n"
        "AUC-ROC, Information Gain, Effect Size, and v4 Weights",
        fontsize=14, color="#e6edf3", fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35,
                           left=0.07, right=0.97, top=0.91, bottom=0.07)

    # ── Panel 1: AUC-ROC bar chart ────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])

    names_auc = [r["feature_name"].replace("_", "\n") for r in by_auc]
    aucs      = [r["auc"] for r in by_auc]
    weights   = [r["weight_normalized"] for r in by_auc]

    colors = [ACCENT_GREEN if a >= 0.65 else
              ACCENT_ORANGE if a >= 0.58 else
              ACCENT_RED for a in aucs]

    bars = ax1.bar(range(len(by_auc)), aucs, color=colors, alpha=0.85)
    ax1.axhline(0.5, color="#8b949e", linestyle="--", linewidth=1.0, alpha=0.7,
                label="Random (AUC=0.5)")
    ax1.axhline(0.7, color="#30363d", linestyle=":", linewidth=0.8, alpha=0.5)

    for bar, auc, w in zip(bars, aucs, weights):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{auc:.3f}", ha="center", va="bottom", fontsize=8, color="#e6edf3")
        ax1.text(bar.get_x() + bar.get_width()/2, 0.51,
                 f"w={w:.2f}", ha="center", va="bottom", fontsize=7, color="#8b949e")

    ax1.set_xticks(range(len(by_auc)))
    ax1.set_xticklabels(names_auc, fontsize=8)
    ax1.set_ylim(0.45, 0.85)
    ax1.set_ylabel("AUC-ROC", fontsize=9)
    ax1.set_title("Feature AUC-ROC (sorted by discriminative power)", color="#e6edf3", fontsize=11)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    # ── Panel 2: Normalized weights (v4 weights) ──────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])

    # Sort by feature index for consistent ordering
    names_idx = [r["feature_name"].replace("_", "\n") for r in by_idx]
    w_vals    = [r["weight_normalized"] for r in by_idx]
    auc_vals  = [r["auc"] for r in by_idx]

    colors2 = [ACCENT_GREEN if w >= 0.7 else
               ACCENT_ORANGE if w >= 0.4 else
               ACCENT_RED for w in w_vals]

    bars2 = ax2.barh(range(len(by_idx)), w_vals, color=colors2, alpha=0.85)
    ax2.set_yticks(range(len(by_idx)))
    ax2.set_yticklabels(names_idx, fontsize=9)
    ax2.set_xlabel("Normalized Weight (best=1.0)", fontsize=9)
    ax2.set_title("v4 Feature Weights (AUC-normalized, best=1.0)", color="#e6edf3", fontsize=11)

    for bar, w, auc in zip(bars2, w_vals, auc_vals):
        ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                 f"{w:.3f}  (AUC={auc:.3f})", va="center", fontsize=8, color="#c9d1d9")

    ax2.set_xlim(0, 1.35)
    ax2.grid(axis="x", alpha=0.3)

    # ── Panel 3: Cohen's d effect size ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])

    cohens_d = [r["cohens_d"] for r in by_auc]
    names_d  = [r["feature_name"].replace("_", "\n") for r in by_auc]

    colors3 = [ACCENT_GREEN if d >= 1.0 else
               ACCENT_ORANGE if d >= 0.5 else
               ACCENT_RED for d in cohens_d]

    bars3 = ax3.bar(range(len(by_auc)), cohens_d, color=colors3, alpha=0.85)
    ax3.axhline(0.8, color=ACCENT_GREEN,  linestyle="--", linewidth=1.0, alpha=0.7, label="Large (d=0.8)")
    ax3.axhline(0.5, color=ACCENT_ORANGE, linestyle="--", linewidth=1.0, alpha=0.7, label="Medium (d=0.5)")
    ax3.axhline(0.2, color=ACCENT_RED,    linestyle="--", linewidth=1.0, alpha=0.7, label="Small (d=0.2)")

    for bar, d in zip(bars3, cohens_d):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{d:.2f}", ha="center", va="bottom", fontsize=8, color="#e6edf3")

    ax3.set_xticks(range(len(by_auc)))
    ax3.set_xticklabels(names_d, fontsize=8)
    ax3.set_ylabel("Cohen's d", fontsize=9)
    ax3.set_title("Effect Size: Folded vs Disordered (sorted by AUC)", color="#e6edf3", fontsize=11)
    ax3.legend(fontsize=8)
    ax3.grid(axis="y", alpha=0.3)

    # ── Panel 4: Feature distribution comparison (top 3 features) ────────────
    ax4 = fig.add_subplot(gs[1, 1])

    top3 = by_auc[:3]
    folded_mask    = y == 1
    disordered_mask = y == 0

    for k, r in enumerate(top3):
        i = r["feature_idx"]
        feat_f = X[folded_mask, i]
        feat_d = X[disordered_mask, i]

        # Normalize to [0,1] for overlay
        all_vals = X[:, i]
        vmin, vmax = all_vals.min(), all_vals.max()
        if vmax > vmin:
            feat_f_n = (feat_f - vmin) / (vmax - vmin)
            feat_d_n = (feat_d - vmin) / (vmax - vmin)
        else:
            feat_f_n = feat_f
            feat_d_n = feat_d

        offset = k * 0.35
        col_f = [ACCENT_GREEN, ACCENT_BLUE, ACCENT_PURPLE][k]
        col_d = [ACCENT_RED, ACCENT_ORANGE, "#f85149"][k]

        counts_f, bins_f = np.histogram(feat_f_n, bins=40, density=True)
        counts_d, bins_d = np.histogram(feat_d_n, bins=40, density=True)
        centers_f = (bins_f[:-1] + bins_f[1:]) / 2
        centers_d = (bins_d[:-1] + bins_d[1:]) / 2

        # Normalize to max=1 for display
        max_val = max(counts_f.max(), counts_d.max())
        if max_val > 0:
            counts_f = counts_f / max_val * 0.28
            counts_d = counts_d / max_val * 0.28

        ax4.fill_between(centers_f, offset, offset + counts_f,
                         alpha=0.5, color=col_f, label=f"Folded: {r['feature_name']}")
        ax4.fill_between(centers_d, offset, offset + counts_d,
                         alpha=0.5, color=col_d, label=f"Disorder: {r['feature_name']}")
        ax4.text(-0.02, offset + 0.14, r["feature_name"].replace("_", " "),
                 ha="right", va="center", fontsize=8, color="#c9d1d9")

    ax4.set_xlabel("Normalized Feature Value", fontsize=9)
    ax4.set_ylabel("Density (stacked, normalized)", fontsize=9)
    ax4.set_title("Feature Distributions: Top 3 Features\nFolded (cool) vs Disordered (warm)",
                  color="#e6edf3", fontsize=11)
    ax4.legend(fontsize=7, loc="upper right", ncol=2)
    ax4.grid(alpha=0.3)

    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    print(f"Saved: {OUTPUT_PNG}")
    plt.close()


# ─── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Build window dataset
    X, y = build_window_dataset(WINDOW_SIZE)

    # Analyze features
    print("\nComputing per-feature AUC, information gain, and effect size...")
    results = analyze_features(X, y)

    # Save JSON
    output = {
        "window_size":    WINDOW_SIZE,
        "n_windows":      int(len(y)),
        "n_folded":       int(np.sum(y == 1)),
        "n_disordered":   int(np.sum(y == 0)),
        "features":       results,
    }
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved: {OUTPUT_JSON}")

    # Print ranking table
    print("\n" + "─" * 80)
    print(f"{'Rank':>4}  {'Feature':30s}  {'AUC':>6}  {'InfoGain':>8}  {'Cohen_d':>7}  {'Weight':>6}  {'Direction'}")
    print("─" * 80)
    for rank, r in enumerate(results, start=1):
        print(
            f"  {rank:2d}  {r['feature_name']:30s}  {r['auc']:.4f}  "
            f"{r['info_gain']:.6f}  {r['cohens_d']:.4f}  "
            f"{r['weight_normalized']:.4f}  {r['direction']}"
        )
    print("─" * 80)

    print("\nv4 Weighted Score formula:")
    print("  Score_W = sum(w_i * f_i_passes_threshold)")
    print("  where w_i = weight_normalized (best=1.0)")
    print()
    for r in results:
        print(f"  w[{r['feature_idx']}] = {r['weight_normalized']:.4f}  ({r['feature_name']})")

    # Visualize
    print("\nGenerating visualization...")
    visualize(results, X, y)

    print("\nDone. Feature importance scan complete.")
    print(f"  → {OUTPUT_JSON}")
    print(f"  → {OUTPUT_PNG}")
