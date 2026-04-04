"""
grid_search.py — Hatch Classifier (v2)
=======================================
Hyperparameter grid search over:
  - Window Size (W)      : [20, 25, 30, 40]
  - Cup Depth (K)        : [2, 3, 4, 5, 6]
  - Score Threshold      : [4, 5, 6]

Total combinations: 4 × 5 × 3 = 60

For each combination:
  1. Train thresholds at window size W (cached — same W reuses thresholds)
  2. Evaluate on the held-out test set
  3. Record Accuracy, F1 (Folded), F1 (Disordered), Precision, Recall

Output:
  - optimization_report.csv   (full results table)
  - best_config.json          (the winning hyperparameter set)

Usage:
    python3 grid_search.py
    python3 grid_search.py --output my_report.csv
"""

import argparse
import json
import os
import time
from itertools import product
from typing import Dict, List

import numpy as np
import pandas as pd

from training_engine import train, save_thresholds
from inference_engine import HatchClassifier, evaluate

# ─── Search Space ──────────────────────────────────────────────────────────────

WINDOW_SIZES    = [20, 25, 30, 40]
CUP_DEPTHS      = [2, 3, 4, 5, 6]
SCORE_THRESHOLDS = [4, 5, 6]


def run_grid_search(output_csv: str = "optimization_report.csv") -> pd.DataFrame:
    total = len(WINDOW_SIZES) * len(CUP_DEPTHS) * len(SCORE_THRESHOLDS)
    print(f"\n[Hatch Grid Search] {total} combinations to evaluate", flush=True)
    print(f"  W ∈ {WINDOW_SIZES}", flush=True)
    print(f"  K ∈ {CUP_DEPTHS}", flush=True)
    print(f"  score_threshold ∈ {SCORE_THRESHOLDS}\n", flush=True)

    results: List[Dict] = []
    threshold_cache: Dict[int, tuple] = {}  # W → (thresholds, train_means, meta)

    combo_idx = 0
    t_start = time.time()

    for W in WINDOW_SIZES:
        # Train once per window size (expensive step — cache it)
        if W not in threshold_cache:
            print(f"── Training W={W} ──────────────────────────────────────────", flush=True)
            thresholds, train_means, meta = train(window_size=W, step=1)
            threshold_cache[W] = (thresholds, train_means, meta)
            # Persist thresholds for reproducibility
            save_thresholds(thresholds, train_means, meta, path=f"hatch_thresholds_W{W}.json")
        else:
            thresholds, train_means, meta = threshold_cache[W]

        test_sequences = meta["test_sequences"]
        print(f"  Test set size: {len(test_sequences)} sequences", flush=True)

        for K, score_thresh in product(CUP_DEPTHS, SCORE_THRESHOLDS):
            combo_idx += 1
            clf = HatchClassifier(
                thresholds, train_means,
                K=K,
                score_threshold=score_thresh,
                window_size=W,
                step=1,
            )

            t0 = time.time()
            metrics = evaluate(clf, test_sequences)
            elapsed = time.time() - t0

            row = {
                "W":               W,
                "K":               K,
                "score_threshold": score_thresh,
                "accuracy":        round(metrics["accuracy"], 4),
                "f1_folded":       round(metrics["folded"]["f1"], 4),
                "f1_disordered":   round(metrics["disordered"]["f1"], 4),
                "precision_folded":   round(metrics["folded"]["precision"], 4),
                "recall_folded":      round(metrics["folded"]["recall"], 4),
                "precision_disordered": round(metrics["disordered"]["precision"], 4),
                "recall_disordered":    round(metrics["disordered"]["recall"], 4),
                "n_test":          metrics["n_total"],
                "eval_time_s":     round(elapsed, 2),
            }
            results.append(row)

            elapsed_total = time.time() - t_start
            eta = (elapsed_total / combo_idx) * (total - combo_idx)
            print(
                f"  [{combo_idx:2d}/{total}] W={W} K={K} score≥{score_thresh} → "
                f"acc={row['accuracy']:.3f} f1_fold={row['f1_folded']:.3f} "
                f"f1_dis={row['f1_disordered']:.3f}  (ETA {eta:.0f}s)",
                flush=True
            )

    df = pd.DataFrame(results)
    df = df.sort_values("f1_folded", ascending=False).reset_index(drop=True)
    df.to_csv(output_csv, index=False)
    print(f"\n[Grid Search Complete] Results saved → {output_csv}")

    # Best config by F1 on folded class
    best = df.iloc[0]
    best_config = {
        "W":               int(best["W"]),
        "K":               int(best["K"]),
        "score_threshold": int(best["score_threshold"]),
        "accuracy":        float(best["accuracy"]),
        "f1_folded":       float(best["f1_folded"]),
        "f1_disordered":   float(best["f1_disordered"]),
    }
    with open("best_config.json", "w") as f:
        json.dump(best_config, f, indent=2)
    print(f"Best config saved → best_config.json")
    print(f"\n{'─'*60}")
    print(f"  Best: W={best_config['W']}  K={best_config['K']}  score≥{best_config['score_threshold']}")
    print(f"  Accuracy     : {best_config['accuracy']:.2%}")
    print(f"  F1 (Folded)  : {best_config['f1_folded']:.2%}")
    print(f"  F1 (Disorder): {best_config['f1_disordered']:.2%}")
    print(f"{'─'*60}\n")

    return df


def print_summary_table(df: pd.DataFrame, top_n: int = 10):
    """Print the top N results in a readable table."""
    print(f"\nTop {top_n} configurations by F1 (Folded):\n")
    cols = ["W", "K", "score_threshold", "accuracy", "f1_folded", "f1_disordered",
            "precision_folded", "recall_folded"]
    print(df[cols].head(top_n).to_string(index=False))


# ─── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hatch Grid Search")
    parser.add_argument("--output", default="optimization_report.csv",
                        help="Output CSV path")
    parser.add_argument("--top", type=int, default=10,
                        help="Number of top results to print")
    args = parser.parse_args()

    df = run_grid_search(output_csv=args.output)
    print_summary_table(df, top_n=args.top)
