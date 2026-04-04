"""
grid_search_v6_final.py — Hatch v6 Positional Weighting Validation
===================================================================

Sweeps alpha (de-weighting strength) and terminal_fraction to find the
optimal positional weighting configuration. Also tests alpha=0.0 (v5 baseline)
to confirm whether positional weighting helps or hurts.

Output: optimization_report_v6_final.csv
"""

import csv
import time

import numpy as np
from sklearn.metrics import f1_score

from training_engine import train as _train
from inference_engine_v6 import HatchClassifierV6


LOG_FILE   = "/tmp/grid_v6_final.log"
OUTPUT_CSV = "optimization_report_v6_final.csv"


def build_test_set(n_per_class: int = 200) -> list:
    rng = np.random.default_rng(42)
    _, _, meta = _train(window_size=30)
    all_test = meta.get("test_sequences", [])
    folded   = [s for s in all_test if s["label"] == 1 and len(s["sequence"]) >= 40]
    disorder = [s for s in all_test if s["label"] == 0 and len(s["sequence"]) >= 40]
    idx1 = rng.choice(len(folded),   size=n_per_class, replace=False)
    idx2 = rng.choice(len(disorder), size=n_per_class, replace=False)
    test_set = [folded[i] for i in idx1] + [disorder[i] for i in idx2]
    rng.shuffle(test_set)
    return test_set


def evaluate(clf: HatchClassifierV6, test_set: list) -> dict:
    y_true, y_pred = [], []
    for item in test_set:
        y_true.append(item["label"])
        y_pred.append(clf.classify(item["sequence"]))
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc     = float(np.mean(y_true == y_pred))
    f1_fold = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_dis  = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    mean_f1 = (f1_fold + f1_dis) / 2.0
    return {
        "accuracy":      round(acc,     4),
        "f1_folded":     round(f1_fold, 4),
        "f1_disordered": round(f1_dis,  4),
        "mean_f1":       round(mean_f1, 4),
    }


def main():
    log = open(LOG_FILE, "w", buffering=1)

    def pr(msg):
        print(msg)
        log.write(msg + "\n")

    pr("Loading test set...")
    test_set = build_test_set(200)
    pr(f"  {len(test_set)} sequences ready")
    pr("")

    results = []
    best_mean_f1 = 0.0
    best_combo   = None
    combo_n      = 0
    t0           = time.time()

    # Alpha=0.0 is the v5 baseline (no positional weighting)
    alpha_values     = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    term_frac_values = [0.10, 0.15, 0.20, 0.25]

    pr("=== Positional Weighting Grid Search ===")
    pr(f"{'Combo':>5} {'alpha':>6} {'term_frac':>10} {'mean_f1':>8} {'f1_fold':>8} {'f1_dis':>8}")
    pr("-" * 55)

    for alpha in alpha_values:
        for term_frac in term_frac_values:
            # alpha=0.0 is the same regardless of term_frac — only run once
            if alpha == 0.0 and term_frac != term_frac_values[0]:
                continue

            combo_n += 1
            clf = HatchClassifierV6(alpha=alpha, terminal_fraction=term_frac)
            m   = evaluate(clf, test_set)

            marker = ""
            if m["mean_f1"] > best_mean_f1:
                best_mean_f1 = m["mean_f1"]
                best_combo   = {"combo": combo_n, "alpha": alpha,
                                "terminal_fraction": term_frac, **m}
                marker = "  *** NEW BEST ***"

            label = "v5 baseline" if alpha == 0.0 else ""
            pr(f"{combo_n:>5} {alpha:>6.2f} {term_frac:>10.2f} "
               f"{m['mean_f1']:>8.4f} {m['f1_folded']:>8.4f} {m['f1_disordered']:>8.4f}"
               f"  {label}{marker}")

            row = {"combo": combo_n, "alpha": alpha,
                   "terminal_fraction": term_frac, **m}
            results.append(row)

    elapsed = time.time() - t0
    pr("")
    pr("=" * 55)
    pr(f"COMPLETE ({elapsed:.1f}s)")
    pr("=" * 55)
    if best_combo:
        pr(f"Best: alpha={best_combo['alpha']:.2f}  term_frac={best_combo['terminal_fraction']:.2f}")
        pr(f"  mean_f1={best_combo['mean_f1']:.4f}  "
           f"f1_fold={best_combo['f1_folded']:.4f}  "
           f"f1_dis={best_combo['f1_disordered']:.4f}")

    results.sort(key=lambda r: -r["mean_f1"])
    if results:
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        pr(f"\nResults saved to {OUTPUT_CSV}")
    log.close()


if __name__ == "__main__":
    main()
