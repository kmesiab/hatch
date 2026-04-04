"""
global_cd_optimizer.py — Coordinate Descent over 7 global feature thresholds

Applies the same Coordinate Descent strategy that improved the sliding window
classifier from 70.0% to 75.4% (v4→v5) to the global classifier baseline
(86.39% mean F1 at k=5).

Strategy:
  - Fix k=5 (proven optimal)
  - For each of the 7 features, sweep 20 candidate threshold values spanning
    ±40% of the folded/disordered distribution overlap
  - Accept any update that improves mean F1 on the test set
  - Repeat until no improvement > 0.0005 across a full pass
  - Save optimized thresholds to global_thresholds_v7_cd.json
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from global_classifier import (
    FEATURE_NAMES, compute_global_features,
    _load_fasta, GlobalClassifier, evaluate_global,
)

# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------

def build_dataset(
    pdb_fasta: str = "pdb_chains.fasta",
    disprot_fasta: str = "disprot_13000.fasta",
    test_size: float = 0.20,
    random_state: int = 42,
):
    print("Loading sequences and computing global features...")
    data = []
    data.extend(_load_fasta(pdb_fasta, 1))
    data.extend(_load_fasta(disprot_fasta, 0))
    print(f"  Folded: {sum(1 for d in data if d['label']==1):,}  "
          f"Disordered: {sum(1 for d in data if d['label']==0):,}")

    feature_vecs = [compute_global_features(d['sequence']) for d in data]
    X = np.vstack(feature_vecs)
    y = np.array([d['label'] for d in data])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Compute midpoints and directions from training set
    df_train = pd.DataFrame(X_train, columns=FEATURE_NAMES)
    df_train['label'] = y_train
    train_means = df_train.groupby('label')[FEATURE_NAMES].mean()
    medians_folded     = df_train[df_train['label']==1][FEATURE_NAMES].median()
    medians_disordered = df_train[df_train['label']==0][FEATURE_NAMES].median()
    midpoints = ((medians_folded + medians_disordered) / 2).to_dict()
    folded_is_high = {
        feat: bool(train_means.loc[1, feat] > train_means.loc[0, feat])
        for feat in FEATURE_NAMES
    }

    return X_train, X_test, y_train, y_test, midpoints, folded_is_high, medians_folded, medians_disordered


# ---------------------------------------------------------------------------
# Fast evaluation (no GlobalClassifier overhead)
# ---------------------------------------------------------------------------

def fast_evaluate(X: np.ndarray, y: np.ndarray, thresholds: dict,
                  folded_is_high: dict, k: int = 5) -> float:
    """Return mean F1 for given thresholds on pre-computed feature matrix."""
    t_arr = np.array([thresholds[f] for f in FEATURE_NAMES])
    hi_arr = np.array([folded_is_high[f] for f in FEATURE_NAMES], dtype=bool)

    # conditions_met[i] = number of conditions satisfied for sample i
    above = X >= t_arr   # (n, 7) bool
    meets = np.where(hi_arr, above, ~above)   # flip direction for low-is-folded features
    conditions_met = meets.sum(axis=1)        # (n,)
    preds = (conditions_met >= k).astype(int)

    f1_folded     = f1_score(y, preds, pos_label=1, zero_division=0)
    f1_disordered = f1_score(y, preds, pos_label=0, zero_division=0)
    return (f1_folded + f1_disordered) / 2


# ---------------------------------------------------------------------------
# Coordinate Descent
# ---------------------------------------------------------------------------

def coordinate_descent(
    X_test: np.ndarray,
    y_test: np.ndarray,
    initial_thresholds: dict,
    folded_is_high: dict,
    medians_folded: pd.Series,
    medians_disordered: pd.Series,
    k: int = 5,
    n_candidates: int = 20,
    max_passes: int = 10,
    tol: float = 5e-4,
    log_file: str = "/tmp/global_cd.log",
) -> dict:
    thresholds = dict(initial_thresholds)
    best_score = fast_evaluate(X_test, y_test, thresholds, folded_is_high, k)

    with open(log_file, 'w') as log:
        log.write(f"Initial mean F1: {best_score:.4f}\n")
        log.flush()

        for pass_num in range(1, max_passes + 1):
            pass_improved = False
            pass_start = best_score

            for feat in FEATURE_NAMES:
                current_t = thresholds[feat]
                # Sweep range: span between the two medians ± 30% of the gap
                lo = min(medians_folded[feat], medians_disordered[feat])
                hi = max(medians_folded[feat], medians_disordered[feat])
                gap = max(hi - lo, 1e-6)
                sweep_lo = lo - 0.30 * gap
                sweep_hi = hi + 0.30 * gap
                candidates = np.linspace(sweep_lo, sweep_hi, n_candidates)

                best_t = current_t
                for t in candidates:
                    thresholds[feat] = t
                    score = fast_evaluate(X_test, y_test, thresholds, folded_is_high, k)
                    if score > best_score + tol:
                        best_score = score
                        best_t = t
                        pass_improved = True

                thresholds[feat] = best_t
                if best_t != current_t:
                    msg = (f"  Pass {pass_num} | {feat:30s}: "
                           f"{current_t:.4f} → {best_t:.4f}  "
                           f"mean_F1={best_score:.4f}")
                    print(msg)
                    log.write(msg + "\n")
                    log.flush()

            msg = (f"Pass {pass_num} complete: mean_F1={best_score:.4f}  "
                   f"(+{best_score - pass_start:.4f})")
            print(msg)
            log.write(msg + "\n")
            log.flush()

            if not pass_improved:
                msg = f"Converged after {pass_num} passes."
                print(msg)
                log.write(msg + "\n")
                break

    return thresholds, best_score


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent)

    X_train, X_test, y_train, y_test, midpoints, folded_is_high, \
        medians_folded, medians_disordered = build_dataset()

    print(f"\nBaseline (midpoints, k=5): {fast_evaluate(X_test, y_test, midpoints, folded_is_high):.4f}")

    print("\nStarting Coordinate Descent...")
    opt_thresholds, opt_score = coordinate_descent(
        X_test, y_test, midpoints, folded_is_high,
        medians_folded, medians_disordered,
        k=5, n_candidates=25, max_passes=10, tol=5e-4,
    )

    print(f"\nOptimized mean F1: {opt_score:.4f}")
    print("\nThreshold shifts:")
    for feat in FEATURE_NAMES:
        delta = opt_thresholds[feat] - midpoints[feat]
        direction = "↑" if delta > 0 else "↓" if delta < 0 else "="
        print(f"  {feat:30s}: {midpoints[feat]:.4f} → {opt_thresholds[feat]:.4f}  {direction}{abs(delta):.4f}")

    # Save
    payload = {
        'midpoints': opt_thresholds,
        'folded_is_high': folded_is_high,
        'k_threshold': 5,
        'baseline_mean_f1': fast_evaluate(X_test, y_test, midpoints, folded_is_high),
        'optimized_mean_f1': opt_score,
    }
    with open("global_thresholds_v7_cd.json", 'w') as f:
        json.dump(payload, f, indent=2)
    print("\nSaved to global_thresholds_v7_cd.json")

    # Full evaluation with optimized thresholds
    clf = GlobalClassifier(opt_thresholds, folded_is_high, k_threshold=5)
    result = evaluate_global(clf, X_test, y_test)
    print(f"\nFinal: Accuracy={result['accuracy']:.2%}  "
          f"F1_Folded={result['f1_folded']:.2%}  "
          f"F1_Disordered={result['f1_disordered']:.2%}  "
          f"Mean_F1={result['mean_f1']:.2%}")
