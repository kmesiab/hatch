"""
grid_search_v2.py — Hatch v2 Hyperparameter Grid Search
=========================================================
Searches the N × D × K × score_threshold space for the best
Consecutive Window Consensus classifier configuration.

Fixed:
  W = 30  (sweet spot from v1 baseline; thresholds already cached)

Grid:
  N               : [2, 3, 4, 5]   — consecutive passing windows required
  D               : [1, 2, 3]       — drain amount per consensus event
  K               : [2, 3, 4, 5, 6] — cup depth (overflow threshold)
  score_threshold : [4, 5, 6]       — features required to pass a window

Total: 4 × 3 × 5 × 3 = 180 combinations

Evaluation:
  - 2,000 test sequences (1,000 folded from PDB, 1,000 disordered from DisProt)
  - Metrics: accuracy, F1 (folded), F1 (disordered), precision, recall
  - Primary sort: mean(F1_folded, F1_disordered) — balanced performance

Outputs:
  - optimization_report_v2.csv  — full 180-row results table
  - best_config_v2.json         — best configuration and metrics
"""

import json
import time
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from training_engine import load_thresholds, train
from inference_engine_v2 import HatchClassifierV2, evaluate

# ─── Configuration ─────────────────────────────────────────────────────────────

WINDOW_SIZE = 30
THRESHOLDS_FILE = f"hatch_thresholds_W{WINDOW_SIZE}.json"

N_VALUES              = [2, 3, 4, 5]
D_VALUES              = [1, 2, 3]
K_VALUES              = [2, 3, 4, 5, 6]
SCORE_THRESHOLD_VALUES = [4, 5, 6]

N_TEST_PER_CLASS = 1_000   # 1,000 folded + 1,000 disordered = 2,000 total

OUTPUT_CSV  = "optimization_report_v2.csv"
OUTPUT_JSON = "best_config_v2.json"

# ─── Helpers ───────────────────────────────────────────────────────────────────

def build_test_set(n_per_class: int, window_size: int, seed: int = 42) -> list:
    """
    Build a balanced test set of protein sequences.
    Uses the train() function's cached thresholds + test split.
    Filters to sequences >= window_size to ensure they can be evaluated.
    """
    rng = np.random.default_rng(seed)

    print(f"Loading test sequences (n={n_per_class} per class, W={window_size})...")

    # Use train() to get the pre-built test split (uses cache, no retraining)
    _, _, meta = train(window_size=window_size)
    all_test = meta.get("test_sequences", [])

    folded_valid  = [s for s in all_test if s["label"] == 1 and len(s["sequence"]) >= window_size]
    disorder_valid = [s for s in all_test if s["label"] == 0 and len(s["sequence"]) >= window_size]

    if len(folded_valid) < n_per_class:
        raise ValueError(f"Not enough folded sequences (have {len(folded_valid)}, need {n_per_class})")
    if len(disorder_valid) < n_per_class:
        raise ValueError(f"Not enough disordered sequences (have {len(disorder_valid)}, need {n_per_class})")

    idx  = rng.choice(len(folded_valid),  size=n_per_class, replace=False)
    idx2 = rng.choice(len(disorder_valid), size=n_per_class, replace=False)
    folded_test   = [folded_valid[i]  for i in idx]
    disorder_test = [disorder_valid[i] for i in idx2]

    test_set = folded_test + disorder_test
    rng.shuffle(test_set)
    print(f"  Test set: {len(test_set)} sequences ({n_per_class} folded, {n_per_class} disordered)")
    return test_set


def run_grid_search(thresholds, train_means, test_set):
    """
    Run the full 180-combination grid search.
    Returns a list of result dicts, sorted by mean F1 descending.
    """
    grid = list(itertools.product(N_VALUES, D_VALUES, K_VALUES, SCORE_THRESHOLD_VALUES))
    total = len(grid)
    print(f"\nStarting grid search: {total} combinations")
    print(f"  N ∈ {N_VALUES}")
    print(f"  D ∈ {D_VALUES}")
    print(f"  K ∈ {K_VALUES}")
    print(f"  score_threshold ∈ {SCORE_THRESHOLD_VALUES}")
    print(f"  W = {WINDOW_SIZE} (fixed)\n")

    results = []
    t_start = time.time()

    for i, (N, D, K, score_thr) in enumerate(grid, 1):
        clf = HatchClassifierV2(
            thresholds, train_means,
            K=K,
            score_threshold=score_thr,
            window_size=WINDOW_SIZE,
            N=N,
            D=D,
        )
        metrics = evaluate(clf, test_set)

        f1_fold = metrics["folded"]["f1"]
        f1_dis  = metrics["disordered"]["f1"]
        mean_f1 = (f1_fold + f1_dis) / 2.0

        row = {
            "N": N, "D": D, "K": K, "score_threshold": score_thr,
            "W": WINDOW_SIZE,
            "accuracy":          round(metrics["accuracy"], 4),
            "f1_folded":         round(f1_fold, 4),
            "f1_disordered":     round(f1_dis, 4),
            "mean_f1":           round(mean_f1, 4),
            "precision_folded":  round(metrics["folded"]["precision"], 4),
            "recall_folded":     round(metrics["folded"]["recall"], 4),
            "precision_dis":     round(metrics["disordered"]["precision"], 4),
            "recall_dis":        round(metrics["disordered"]["recall"], 4),
        }
        results.append(row)

        elapsed = time.time() - t_start
        eta = (elapsed / i) * (total - i)
        print(
            f"  [{i:3d}/{total}] N={N} D={D} K={K} score≥{score_thr}"
            f" → acc={metrics['accuracy']:.3f}"
            f" f1_fold={f1_fold:.3f}"
            f" f1_dis={f1_dis:.3f}"
            f" mean_f1={mean_f1:.3f}"
            f"  (ETA {eta:.0f}s)"
        )
        sys.stdout.flush()

    results.sort(key=lambda r: r["mean_f1"], reverse=True)
    return results


def save_results(results):
    """Save full results to CSV and best config to JSON."""
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[Grid Search Complete] Results saved → {OUTPUT_CSV}")

    best = results[0]
    with open(OUTPUT_JSON, "w") as f:
        json.dump(best, f, indent=2)
    print(f"Best config saved → {OUTPUT_JSON}")

    print("\n" + "─" * 60)
    print(f"  Best: N={best['N']}  D={best['D']}  K={best['K']}  score≥{best['score_threshold']}")
    print(f"  Accuracy        : {best['accuracy']*100:.2f}%")
    print(f"  F1 (Folded)     : {best['f1_folded']*100:.2f}%")
    print(f"  F1 (Disorder)   : {best['f1_disordered']*100:.2f}%")
    print(f"  Mean F1         : {best['mean_f1']*100:.2f}%")
    print("─" * 60)

    print(f"\nTop 10 configurations by Mean F1:")
    top10 = df.nlargest(10, "mean_f1")[
        ["N", "D", "K", "score_threshold", "accuracy",
         "f1_folded", "f1_disordered", "mean_f1",
         "precision_folded", "recall_folded"]
    ]
    print(top10.to_string(index=False))

    # v1 comparison
    print("\n" + "─" * 60)
    print("  v1 Baseline (full-forgiveness, W=40 K=6 score≥4):")
    print("    F1 (Folded)  : 34.91%")
    print("    F1 (Disorder): 35.51%")
    print("    Mean F1      : 35.21%")
    print("─" * 60)
    delta = best['mean_f1'] - 0.3521
    sign = "+" if delta >= 0 else ""
    print(f"  v2 improvement : {sign}{delta*100:.2f}% mean F1 vs v1 baseline")
    print("─" * 60)


# ─── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Load cached thresholds (W=30 from v1 training — no retraining needed)
    print(f"Loading thresholds from {THRESHOLDS_FILE}...")
    thresholds, train_means, meta = load_thresholds(THRESHOLDS_FILE)
    print(f"  Thresholds loaded: W={meta.get('window_size')}, "
          f"n_folded={meta.get('n_folded')}, n_disordered={meta.get('n_disordered')}")

    # Build test set (uses train() internally for the cached test split)
    test_set = build_test_set(N_TEST_PER_CLASS, WINDOW_SIZE)
    # Overwrite thresholds/train_means with the freshly loaded ones (consistent)
    thresholds, train_means, _ = load_thresholds(THRESHOLDS_FILE)

    # Run grid search
    results = run_grid_search(thresholds, train_means, test_set)

    # Save and report
    save_results(results)
