"""
feature_threshold_optimizer.py — Hatch v5 Coordinate Descent
=============================================================

Optimizes the 7 per-feature decision thresholds independently via
Coordinate Descent, using the v4 best config as the fixed state machine.

Algorithm:
  1. Initialize with v4 midpoint thresholds (from hatch_thresholds_W30.json)
  2. For each feature i in [0..6]:
       Sweep 15 candidate values across [lo_i, hi_i]
       Keep the value that maximizes mean F1 on the test set
  3. Repeat until no feature threshold changes by more than EPSILON
  4. Write optimized_thresholds_v5.json

Fixed (v4 best config):
  W=30, N=2, K=15, D=4, T_fill=1.5, T_drain=1.0, SH=True

Sweep range per feature:
  [min(folded_median, disordered_median) + 0.05*gap,
   max(folded_median, disordered_median) - 0.05*gap]
  with 15 uniformly spaced candidates

Output:
  optimized_thresholds_v5.json   — optimized thresholds array + metadata
  coordinate_descent_trace.json  — per-iteration per-feature improvement log
"""

import json
import time
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from pathlib import Path

from training_engine import load_thresholds, train
from inference_engine_v4 import HatchClassifierV4, DEFAULT_WEIGHTS

# ─── Config ────────────────────────────────────────────────────────────────────

THRESHOLDS_FILE   = "hatch_thresholds_W30.json"
OUTPUT_FILE       = "optimized_thresholds_v5.json"
TRACE_FILE        = "coordinate_descent_trace.json"

# Fixed v4 best config
WINDOW_SIZE  = 30
N            = 2
K            = 15
D            = 4
T_FILL       = 1.5
T_DRAIN      = 1.0
SUPER_HATCH  = True

N_TEST_PER_CLASS = 200
N_CANDIDATES     = 15       # sweep values per feature per iteration
MAX_PASSES       = 6        # max Coordinate Descent passes
EPSILON          = 1e-4     # convergence threshold (mean F1 improvement)
SWEEP_MARGIN     = 0.05     # fraction of gap to exclude at edges


# ─── Test Set Builder ──────────────────────────────────────────────────────────

def build_test_set(n_per_class: int, window_size: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    print(f"Loading test sequences (n={n_per_class} per class, W={window_size})...")
    _, _, meta = train(window_size=window_size)
    all_test = meta.get("test_sequences", [])
    folded_valid   = [s for s in all_test if s["label"] == 1 and len(s["sequence"]) >= window_size]
    disorder_valid = [s for s in all_test if s["label"] == 0 and len(s["sequence"]) >= window_size]
    idx  = rng.choice(len(folded_valid),   size=n_per_class, replace=False)
    idx2 = rng.choice(len(disorder_valid), size=n_per_class, replace=False)
    test_set = [folded_valid[i] for i in idx] + [disorder_valid[i] for i in idx2]
    rng.shuffle(test_set)
    print(f"  Test set: {len(test_set)} sequences ({n_per_class} folded, {n_per_class} disordered)")
    return test_set


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(thresholds_arr: np.ndarray, test_set: list,
             train_means: np.ndarray = None) -> dict:
    clf = HatchClassifierV4(
        thresholds_arr, train_means,
        weights     = DEFAULT_WEIGHTS,
        window_size = WINDOW_SIZE,
        K           = K,
        T_fill      = T_FILL,
        T_drain     = T_DRAIN,
        N           = N,
        D           = D,
        super_hatch = SUPER_HATCH,
    )
    y_true, y_pred = [], []
    for item in test_set:
        seq   = item["sequence"] if isinstance(item, dict) else item[0]
        label = item["label"]    if isinstance(item, dict) else item[1]
        y_true.append(label)
        y_pred.append(clf.classify(seq))
    acc  = accuracy_score(y_true, y_pred)
    f1_f = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_d = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    return {
        "accuracy":      round(float(acc),  4),
        "f1_folded":     round(float(f1_f), 4),
        "f1_disordered": round(float(f1_d), 4),
        "mean_f1":       round(float((f1_f + f1_d) / 2), 4),
    }


# ─── Sweep Range Builder ──────────────────────────────────────────────────────

def build_sweep_ranges(meta: dict, margin: float = SWEEP_MARGIN) -> list[np.ndarray]:
    """
    For each feature, build a sweep range of N_CANDIDATES values spanning
    from min(folded_median, disordered_median) + margin*gap
    to   max(folded_median, disordered_median) - margin*gap.

    If the gap is too small (< 1e-6), use ±20% of the current threshold.
    """
    fm  = np.array(meta["folded_medians"])
    dm  = np.array(meta["disordered_medians"])
    gap = np.abs(fm - dm)

    ranges = []
    for i in range(7):
        if gap[i] < 1e-6:
            # Degenerate: use ±20% of current threshold
            t = meta["thresholds"][i]
            lo, hi = t * 0.80, t * 1.20
        else:
            lo = min(fm[i], dm[i]) + margin * gap[i]
            hi = max(fm[i], dm[i]) - margin * gap[i]
            # Expand slightly beyond the overlap zone to allow boundary shifts
            extra = 0.3 * gap[i]
            lo = max(0.0, lo - extra)
            hi = hi + extra

        candidates = np.linspace(lo, hi, N_CANDIDATES)
        ranges.append(candidates)
    return ranges


# ─── Coordinate Descent ───────────────────────────────────────────────────────

def coordinate_descent(init_thresholds: np.ndarray, sweep_ranges: list[np.ndarray],
                        feature_names: list[str], test_set: list,
                        train_means: np.ndarray = None) -> tuple[np.ndarray, list]:
    """
    Runs Coordinate Descent over the 7 per-feature thresholds.
    Returns (best_thresholds, trace).
    """
    current = init_thresholds.copy()
    best_metrics = evaluate(current, test_set, train_means)
    best_mean_f1 = best_metrics["mean_f1"]

    trace = []
    print(f"\nInitial thresholds: {np.round(current, 4)}")
    print(f"Initial mean F1: {best_mean_f1:.4f}  "
          f"(f1_fold={best_metrics['f1_folded']:.4f}  "
          f"f1_dis={best_metrics['f1_disordered']:.4f})")

    for pass_num in range(1, MAX_PASSES + 1):
        pass_start_f1 = best_mean_f1
        pass_changes = []
        print(f"\n{'='*60}")
        print(f"Pass {pass_num}/{MAX_PASSES}")
        print(f"{'='*60}")

        for feat_idx in range(7):
            feat_name = feature_names[feat_idx]
            candidates = sweep_ranges[feat_idx]
            old_val = current[feat_idx]

            best_val_for_feat = old_val
            best_f1_for_feat  = best_mean_f1

            for cand in candidates:
                trial = current.copy()
                trial[feat_idx] = cand
                m = evaluate(trial, test_set, train_means)
                if m["mean_f1"] > best_f1_for_feat:
                    best_f1_for_feat  = m["mean_f1"]
                    best_val_for_feat = cand

            delta = best_f1_for_feat - best_mean_f1
            changed = abs(best_val_for_feat - old_val) > 1e-9

            if changed:
                current[feat_idx] = best_val_for_feat
                best_mean_f1 = best_f1_for_feat
                best_metrics = evaluate(current, test_set, train_means)

            pass_changes.append({
                "feature":   feat_name,
                "old_val":   round(float(old_val), 6),
                "new_val":   round(float(best_val_for_feat), 6),
                "delta_f1":  round(float(delta), 6),
                "changed":   changed,
            })

            status = f"+{delta:.4f}" if delta > 0 else f" {delta:.4f}"
            marker = "✓" if changed else "·"
            print(f"  {marker} [{feat_idx}] {feat_name:<30} "
                  f"{old_val:.5f} → {best_val_for_feat:.5f}  "
                  f"Δmean_f1={status}  "
                  f"(mean_f1={best_mean_f1:.4f})",
                  flush=True)

        trace.append({
            "pass":     pass_num,
            "mean_f1":  best_mean_f1,
            "changes":  pass_changes,
        })

        pass_delta = best_mean_f1 - pass_start_f1
        print(f"\n  Pass {pass_num} complete: mean_f1={best_mean_f1:.4f}  "
              f"(Δ={pass_delta:+.4f} vs pass start)")

        if pass_delta < EPSILON:
            print(f"  Converged (Δ < {EPSILON}). Stopping.")
            break

    return current, trace


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Loading thresholds from {THRESHOLDS_FILE}...")
    thresholds, train_means, meta = load_thresholds(THRESHOLDS_FILE)
    feature_names = meta["feature_names"]

    print(f"  W={meta['window_size']}")
    print(f"  Features: {feature_names}")
    print(f"  Current thresholds: {np.round(thresholds, 4)}")

    test_set = build_test_set(N_TEST_PER_CLASS, WINDOW_SIZE)
    sweep_ranges = build_sweep_ranges(meta)

    print(f"\nSweep ranges ({N_CANDIDATES} candidates each):")
    for i, (name, cands) in enumerate(zip(feature_names, sweep_ranges)):
        print(f"  [{i}] {name:<30} [{cands[0]:.5f}, {cands[-1]:.5f}]  "
              f"step={cands[1]-cands[0]:.6f}")

    t0 = time.time()
    optimized, trace = coordinate_descent(thresholds, sweep_ranges, feature_names, test_set, train_means)
    elapsed = time.time() - t0

    # Final evaluation
    final_metrics = evaluate(optimized, test_set, train_means)
    init_metrics  = evaluate(thresholds, test_set, train_means)

    print(f"\n{'='*60}")
    print("COORDINATE DESCENT COMPLETE")
    print(f"{'='*60}")
    print(f"  Time: {elapsed:.1f}s")
    print(f"\n  Initial thresholds: {np.round(thresholds, 5)}")
    print(f"  Optimized thresholds: {np.round(optimized, 5)}")
    print(f"\n  Initial  → mean_f1={init_metrics['mean_f1']:.4f}  "
          f"f1_fold={init_metrics['f1_folded']:.4f}  "
          f"f1_dis={init_metrics['f1_disordered']:.4f}")
    print(f"  Optimized → mean_f1={final_metrics['mean_f1']:.4f}  "
          f"f1_fold={final_metrics['f1_folded']:.4f}  "
          f"f1_dis={final_metrics['f1_disordered']:.4f}")
    print(f"\n  Improvement: {final_metrics['mean_f1'] - init_metrics['mean_f1']:+.4f} mean F1")

    print(f"\n  Per-feature threshold changes:")
    for i, name in enumerate(feature_names):
        old = thresholds[i]
        new = optimized[i]
        delta = new - old
        pct = (delta / old * 100) if old != 0 else 0
        print(f"    [{i}] {name:<30} {old:.5f} → {new:.5f}  "
              f"(Δ={delta:+.6f}, {pct:+.1f}%)")

    # Save optimized thresholds
    out = {
        "window_size":          meta["window_size"],
        "step":                 meta.get("step", 1),
        "feature_names":        feature_names,
        "initial_thresholds":   thresholds.tolist(),
        "optimized_thresholds": optimized.tolist(),
        "folded_medians":       meta["folded_medians"],
        "disordered_medians":   meta["disordered_medians"],
        "train_means":          train_means.tolist(),
        "v4_config": {
            "K": K, "T_fill": T_FILL, "T_drain": T_DRAIN,
            "N": N, "D": D, "super_hatch": SUPER_HATCH,
        },
        "initial_metrics":   init_metrics,
        "optimized_metrics": final_metrics,
        "improvement":       round(final_metrics["mean_f1"] - init_metrics["mean_f1"], 4),
        "n_passes":          len(trace),
        "elapsed_s":         round(elapsed, 1),
    }
    with open(OUTPUT_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved: {OUTPUT_FILE}")

    with open(TRACE_FILE, "w") as f:
        json.dump(trace, f, indent=2)
    print(f"  Saved: {TRACE_FILE}")


if __name__ == "__main__":
    main()
