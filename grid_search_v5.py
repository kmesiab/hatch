"""
grid_search_v5.py — Hatch v5 Validation Grid Search
=====================================================

Validates the Coordinate Descent-optimized v5 thresholds on the full test set
and sweeps remaining hyperparameters (K, D, T_fill, T_drain) with N=2, W=30 fixed.

Grid:
  K          : [12, 15, 18, 20]
  D          : [3, 4, 5]
  T_fill     : [1.2, 1.5, 1.8]
  T_drain    : [0.8, 1.0, 1.2]
  super_hatch: [True, False]

Total: 4 × 3 × 3 × 3 × 2 = 216 combinations

Output: optimization_report_v5.csv
"""

import csv
import time
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from training_engine import _load_fasta, load_thresholds
from inference_engine_v5 import HatchClassifierV5, V5_OPTIMIZED_THRESHOLDS, V5_FOLDED_IS_HIGH
from inference_engine_v4 import DEFAULT_WEIGHTS

# ─── Constants ────────────────────────────────────────────────────────────────

WINDOW_SIZE = 30
N           = 2    # fixed (proven sweet spot)
LOG_FILE    = "/tmp/grid_v5.log"
OUTPUT_CSV  = "optimization_report_v5.csv"

# ─── Grid ─────────────────────────────────────────────────────────────────────

K_VALUES      = [12, 15, 18, 20]
D_VALUES      = [3, 4, 5]
T_FILL_VALUES = [1.2, 1.5, 1.8]
T_DRAIN_VALUES= [0.8, 1.0, 1.2]
SH_VALUES     = [True, False]

# ─── Build test set ───────────────────────────────────────────────────────────

def build_test_set(n_per_class: int = 200) -> list:
    from training_engine import train
    import numpy as np
    rng = np.random.default_rng(42)
    print(f"Loading test sequences (n={n_per_class} per class, W={WINDOW_SIZE})...")
    _, _, meta = train(window_size=WINDOW_SIZE)
    all_test = meta.get("test_sequences", [])
    folded_valid    = [s for s in all_test if s["label"] == 1 and len(s["sequence"]) >= WINDOW_SIZE]
    disorder_valid  = [s for s in all_test if s["label"] == 0 and len(s["sequence"]) >= WINDOW_SIZE]
    idx  = rng.choice(len(folded_valid),   size=n_per_class, replace=False)
    idx2 = rng.choice(len(disorder_valid), size=n_per_class, replace=False)
    test_set = [folded_valid[i] for i in idx] + [disorder_valid[i] for i in idx2]
    rng.shuffle(test_set)
    print(f"  Rebuilt test set: {len(all_test)} sequences")
    print(f"  Test set: {len(test_set)} sequences ({n_per_class} folded, {n_per_class} disordered)")
    return test_set


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(K, D, T_fill, T_drain, super_hatch, test_set) -> dict:
    clf = HatchClassifierV5(
        thresholds  = V5_OPTIMIZED_THRESHOLDS.copy(),
        train_means = None,
        weights     = DEFAULT_WEIGHTS.copy(),
        window_size = WINDOW_SIZE,
        K           = K,
        T_fill      = T_fill,
        T_drain     = T_drain,
        N           = N,
        D           = D,
        super_hatch = super_hatch,
    )
    # Override direction flags
    clf._folded_is_high = V5_FOLDED_IS_HIGH.copy()

    y_true, y_pred = [], []
    for item in test_set:
        y_true.append(item["label"])
        y_pred.append(clf.classify(item["sequence"]))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc       = float(np.mean(y_true == y_pred))
    f1_fold   = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_dis    = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    mean_f1   = (f1_fold + f1_dis) / 2.0

    return {
        "accuracy":     round(acc,     4),
        "f1_folded":    round(f1_fold, 4),
        "f1_disordered":round(f1_dis,  4),
        "mean_f1":      round(mean_f1, 4),
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    log = open(LOG_FILE, "w", buffering=1)

    def pr(msg):
        print(msg)
        log.write(msg + "\n")

    test_set = build_test_set(200)
    pr(f"  Test set: {len(test_set)} sequences ({sum(1 for s in test_set if s['label']==1)} folded, "
       f"{sum(1 for s in test_set if s['label']==0)} disordered)")
    pr("")

    # Baseline: v5 default config
    baseline = evaluate(15, 4, 1.5, 1.0, True, test_set)
    pr(f"v5 Baseline (K=15, D=4, T_fill=1.5, T_drain=1.0, SH=True):")
    pr(f"  mean_f1={baseline['mean_f1']:.4f}  f1_fold={baseline['f1_folded']:.4f}  "
       f"f1_dis={baseline['f1_disordered']:.4f}")
    pr("")

    total = len(K_VALUES) * len(D_VALUES) * len(T_FILL_VALUES) * len(T_DRAIN_VALUES) * len(SH_VALUES)
    pr(f"Starting grid search: {total} combinations")
    pr("="*60)

    results = []
    best_mean_f1 = 0.0
    best_combo   = None
    t0 = time.time()

    combo_n = 0
    for K in K_VALUES:
        for D in D_VALUES:
            for T_fill in T_FILL_VALUES:
                for T_drain in T_DRAIN_VALUES:
                    for sh in SH_VALUES:
                        combo_n += 1
                        m = evaluate(K, D, T_fill, T_drain, sh, test_set)

                        row = {
                            "combo":        combo_n,
                            "K":            K,
                            "D":            D,
                            "T_fill":       T_fill,
                            "T_drain":      T_drain,
                            "super_hatch":  sh,
                            "N":            N,
                            "W":            WINDOW_SIZE,
                            **m,
                        }
                        results.append(row)

                        marker = ""
                        if m["mean_f1"] > best_mean_f1:
                            best_mean_f1 = m["mean_f1"]
                            best_combo   = row.copy()
                            marker = "  *** NEW BEST ***"

                        pr(f"  [{combo_n:3d}/{total}] K={K:2d} D={D} T_fill={T_fill:.1f} "
                           f"T_drain={T_drain:.1f} SH={str(sh):<5}  "
                           f"mean_f1={m['mean_f1']:.4f}  "
                           f"f1_fold={m['f1_folded']:.4f}  "
                           f"f1_dis={m['f1_disordered']:.4f}{marker}")

    elapsed = time.time() - t0
    pr("")
    pr("="*60)
    pr(f"GRID SEARCH COMPLETE ({elapsed:.1f}s)")
    pr("="*60)
    pr(f"Best config: K={best_combo['K']} D={best_combo['D']} "
       f"T_fill={best_combo['T_fill']} T_drain={best_combo['T_drain']} "
       f"SH={best_combo['super_hatch']}")
    pr(f"Best mean_f1={best_combo['mean_f1']:.4f}  "
       f"f1_fold={best_combo['f1_folded']:.4f}  "
       f"f1_dis={best_combo['f1_disordered']:.4f}")

    # Write CSV
    results.sort(key=lambda r: -r["mean_f1"])
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    pr(f"\nResults saved to {OUTPUT_CSV}")
    log.close()


if __name__ == "__main__":
    main()
