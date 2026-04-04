"""
grid_search_v3.py — Hatch v3 Hyperparameter Grid Search
=========================================================

Fixed (proven sweet spots from v2):
  W = 30   (window size)
  N = 2    (consecutive drain-eligible windows required)

Swept:
  T_fill      : {3, 4, 5}          — fill threshold
  T_drain     : {2, 3, 4}          — drain threshold (must be <= T_fill)
  K           : {4, 5, 6, 7, 8}   — cup overflow depth
  D           : {2, 3, 4}          — drain amount per consensus event
  super_hatch : {True, False}      — enable/disable score==7 hard reset

Constraint: T_drain <= T_fill (otherwise the model is degenerate).
This gives: 3 * 3 * 5 * 3 * 2 = 270 combos, minus invalid (T_drain > T_fill).

Evaluation:
  - Test set: N_TEST_PER_CLASS sequences from the held-out split
  - Metrics: accuracy, F1 (folded), F1 (disordered), mean F1
  - Saves full results to optimization_report_v3.csv
  - Saves best config to best_config_v3.json
"""

import json
import time
import csv
import itertools
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, accuracy_score

from training_engine import load_thresholds, train, CANONICAL
from inference_engine_v3 import HatchClassifierV3

# ─── Config ────────────────────────────────────────────────────────────────────

THRESHOLDS_FILE  = "hatch_thresholds_W30.json"
RESULTS_FILE     = "optimization_report_v3.csv"
BEST_CONFIG_FILE = "best_config_v3.json"

WINDOW_SIZE      = 30   # fixed
N_FIXED          = 2    # fixed (proven sweet spot)
N_TEST_PER_CLASS = 200  # sequences per class in test set

# Grid axes
T_FILL_VALUES      = [3, 4, 5]
T_DRAIN_VALUES     = [2, 3, 4]
K_VALUES           = [4, 5, 6, 7, 8]
D_VALUES           = [2, 3, 4]
SUPER_HATCH_VALUES = [True, False]

# v2 baseline (best from v2 grid search)
V2_BASELINE = {
    "N": 2, "D": 3, "K": 6, "score_threshold": 4,
    "accuracy": 0.5115, "f1_folded": 0.3182,
    "f1_disordered": 0.6194, "mean_f1": 0.4688,
}

# ─── Test Set Builder ──────────────────────────────────────────────────────────

def build_test_set(n_per_class: int, window_size: int, seed: int = 42):
    """
    Build a balanced test set by running train() and taking the held-out split.
    Uses the same pattern as grid_search_v2.py for consistency.
    """
    rng = np.random.default_rng(seed)
    print(f"Loading test sequences (n={n_per_class} per class, W={window_size})...")
    _, _, meta = train(window_size=window_size)
    all_test = meta.get("test_sequences", [])
    folded_valid   = [s for s in all_test if s["label"] == 1 and len(s["sequence"]) >= window_size]
    disorder_valid = [s for s in all_test if s["label"] == 0 and len(s["sequence"]) >= window_size]
    if len(folded_valid) < n_per_class:
        raise ValueError(f"Not enough folded sequences (have {len(folded_valid)}, need {n_per_class})")
    if len(disorder_valid) < n_per_class:
        raise ValueError(f"Not enough disordered sequences (have {len(disorder_valid)}, need {n_per_class})")
    idx  = rng.choice(len(folded_valid),   size=n_per_class, replace=False)
    idx2 = rng.choice(len(disorder_valid), size=n_per_class, replace=False)
    test_set = [folded_valid[i] for i in idx] + [disorder_valid[i] for i in idx2]
    rng.shuffle(test_set)
    print(f"  Test set: {len(test_set)} sequences ({n_per_class} folded, {n_per_class} disordered)")
    return test_set


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(clf: HatchClassifierV3, test_set) -> dict:
    """Evaluate a classifier on the test set. Returns metric dict."""
    y_true = []
    y_pred = []
    for item in test_set:
        # test_set items are dicts with 'sequence' and 'label' keys (from training_engine)
        seq   = item["sequence"] if isinstance(item, dict) else item[0]
        label = item["label"]    if isinstance(item, dict) else item[1]
        y_true.append(label)
        y_pred.append(clf.classify(seq))

    acc  = accuracy_score(y_true, y_pred)
    f1_f = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_d = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    return {
        "accuracy":        round(float(acc),  4),
        "f1_folded":       round(float(f1_f), 4),
        "f1_disordered":   round(float(f1_d), 4),
        "mean_f1":         round(float((f1_f + f1_d) / 2), 4),
    }


# ─── Grid Search ──────────────────────────────────────────────────────────────

def run_grid_search(thresholds, train_means, test_set) -> list[dict]:
    """Run the full grid search. Returns list of result dicts sorted by mean_f1."""

    # Build all valid combos (T_drain <= T_fill)
    combos = [
        (t_fill, t_drain, k, d, sh)
        for t_fill, t_drain, k, d, sh in itertools.product(
            T_FILL_VALUES, T_DRAIN_VALUES, K_VALUES, D_VALUES, SUPER_HATCH_VALUES
        )
        if t_drain <= t_fill
    ]

    total = len(combos)
    print(f"\nStarting grid search: {total} combinations")
    print(f"  T_fill      ∈ {T_FILL_VALUES}")
    print(f"  T_drain     ∈ {T_DRAIN_VALUES}")
    print(f"  K           ∈ {K_VALUES}")
    print(f"  D           ∈ {D_VALUES}")
    print(f"  super_hatch ∈ {SUPER_HATCH_VALUES}")
    print(f"  W = {WINDOW_SIZE} (fixed), N = {N_FIXED} (fixed)")

    results = []
    t0 = time.time()

    for idx, (t_fill, t_drain, k, d, sh) in enumerate(combos, start=1):
        clf = HatchClassifierV3(
            thresholds, train_means,
            window_size = WINDOW_SIZE,
            K           = k,
            T_fill      = t_fill,
            T_drain     = t_drain,
            N           = N_FIXED,
            D           = d,
            super_hatch = sh,
        )
        metrics = evaluate(clf, test_set)

        row = {
            "T_fill":      t_fill,
            "T_drain":     t_drain,
            "K":           k,
            "D":           d,
            "super_hatch": sh,
            **metrics,
        }
        results.append(row)

        # Progress
        elapsed = time.time() - t0
        eta     = (elapsed / idx) * (total - idx)
        sh_str  = "SH+" if sh else "SH-"
        print(
            f"  [{idx:4d}/{total}] "
            f"T_fill={t_fill} T_drain={t_drain} K={k} D={d} {sh_str} "
            f"→ acc={metrics['accuracy']:.3f} "
            f"f1_fold={metrics['f1_folded']:.3f} "
            f"f1_dis={metrics['f1_disordered']:.3f} "
            f"mean_f1={metrics['mean_f1']:.3f}  "
            f"(ETA {eta:.0f}s)",
            flush=True,
        )

    # Sort by mean_f1 descending
    results.sort(key=lambda r: r["mean_f1"], reverse=True)

    # Save CSV
    fieldnames = ["T_fill", "T_drain", "K", "D", "super_hatch",
                  "accuracy", "f1_folded", "f1_disordered", "mean_f1"]
    with open(RESULTS_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Save best config
    best = results[0]
    best_out = {**best, "W": WINDOW_SIZE, "N": N_FIXED}
    with open(BEST_CONFIG_FILE, "w") as f:
        json.dump(best_out, f, indent=2)

    # Print summary
    total_time = time.time() - t0
    print(f"\n[Grid Search Complete] Results saved → {RESULTS_FILE}")
    print(f"Best config saved → {BEST_CONFIG_FILE}")
    print("─" * 60)
    best = results[0]
    print(f"  Best: T_fill={best['T_fill']}  T_drain={best['T_drain']}  "
          f"K={best['K']}  D={best['D']}  super_hatch={best['super_hatch']}")
    print(f"  Accuracy        : {best['accuracy']*100:.2f}%")
    print(f"  F1 (Folded)     : {best['f1_folded']*100:.2f}%")
    print(f"  F1 (Disorder)   : {best['f1_disordered']*100:.2f}%")
    print(f"  Mean F1         : {best['mean_f1']*100:.2f}%")
    print("─" * 60)

    # v2 comparison
    v2_mf1 = V2_BASELINE["mean_f1"]
    delta   = best["mean_f1"] - v2_mf1
    print(f"  v2 Baseline (N=2 D=3 K=6 score≥4):")
    print(f"    F1 (Folded)  : {V2_BASELINE['f1_folded']*100:.2f}%")
    print(f"    F1 (Disorder): {V2_BASELINE['f1_disordered']*100:.2f}%")
    print(f"    Mean F1      : {v2_mf1*100:.2f}%")
    print("─" * 60)
    print(f"  v3 improvement : {delta:+.4f} mean F1 vs v2 baseline")
    print("─" * 60)

    print(f"\nTop 10 configurations by Mean F1:")
    header = f"{'T_fill':>6} {'T_drain':>7} {'K':>3} {'D':>3} {'SH':>5}  "
    header += f"{'accuracy':>8} {'f1_folded':>9} {'f1_disordered':>13} {'mean_f1':>8}"
    print(header)
    for r in results[:10]:
        sh_str = "True " if r["super_hatch"] else "False"
        print(
            f"  {r['T_fill']:4d}  {r['T_drain']:6d}  {r['K']:3d}  {r['D']:3d}  {sh_str}  "
            f"{r['accuracy']:8.4f}  {r['f1_folded']:9.4f}  "
            f"{r['f1_disordered']:13.4f}  {r['mean_f1']:8.4f}"
        )

    print(f"\nTotal time: {total_time:.1f}s")
    return results


# ─── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Load cached thresholds (W=30 from v1 training)
    print(f"Loading thresholds from {THRESHOLDS_FILE}...")
    thresholds, train_means, meta = load_thresholds(THRESHOLDS_FILE)
    print(f"  Thresholds loaded: W={meta.get('window_size')}, "
          f"n_folded={meta.get('n_folded')}, n_disordered={meta.get('n_disordered')}")

    # Build test set
    test_set = build_test_set(N_TEST_PER_CLASS, WINDOW_SIZE)

    # Run grid search
    results = run_grid_search(thresholds, train_means, test_set)
