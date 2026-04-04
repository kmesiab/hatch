"""
inference_engine_v2.py — Hatch Classifier v2 (Consecutive Window Consensus)
=============================================================================
Implements the Water-in-the-Cup state machine with a stricter drain mechanism.

The Hatch Algorithm v2 (Consecutive Window Consensus):
  - entropy_level starts at 0
  - A sliding buffer of the last N window results is maintained
  - For each window w_i:
      score = number of features meeting the folded condition (out of 7)
      IF score >= score_threshold  →  window is "passing"
      ELSE                         →  window is "failing"

      IF window is failing         →  entropy_level += 1
      IF last N consecutive windows ALL passed
                                   →  entropy_level -= D  (partial drain, floor 0)
      IF entropy_level > K         →  return 0 (Disordered)  [overflow]

  - If loop completes without overflow  →  return 1 (Folded)

Key difference from v1:
  v1: A single passing window resets entropy_level to 0 (full forgiveness).
  v2: Only N consecutive passing windows drain entropy by D (partial, guarded).
      A single passing window has NO effect on entropy_level.

Biological rationale:
  N consecutive windows at W=30 ≈ N * 30 residues of sustained order.
  N=3 → ~32 residues of uninterrupted order, roughly the minimum length
  of a stable alpha-helix or beta-strand. Single ordered windows are
  likely noise; sustained order indicates a real folded domain.

New hyperparameters:
  N : int — consecutive passing windows required before drain fires (default 3)
  D : int — amount to drain entropy_level per consensus event (default 2)

Constraints:
  - <0.05s per sequence (deque-based buffer, O(1) per window)
  - Uses local thresholds only (theta_local from training_engine)

Usage:
    from inference_engine_v2 import HatchClassifierV2
    clf = HatchClassifierV2(thresholds, train_means, K=3, score_threshold=5,
                            window_size=30, N=3, D=2)
    label = clf.classify(sequence)
    trace = clf.trace(sequence)
"""

import time
from collections import deque
from typing import List, Dict

import numpy as np

from training_engine import (
    CANONICAL,
    compute_features,
    window_generator,
)


class HatchClassifierV2:
    """
    Hatch v2 state-machine classifier with Consecutive Window Consensus drain.

    Parameters
    ----------
    thresholds      : np.ndarray (7,) — local midpoint thresholds from training_engine
    train_means     : np.ndarray (7,) — folded-class means; determines which side of
                      each threshold is "folded" (handles features where higher = disordered)
    K               : int — cup depth; if entropy_level exceeds K, protein is Disordered
    score_threshold : int — number of features a window must satisfy to be "passing"
    window_size     : int — window width in amino acids
    N               : int — number of consecutive passing windows required to trigger drain
    D               : int — amount to reduce entropy_level per consensus drain event
    step            : int — sliding step (default 1)
    """

    def __init__(
        self,
        thresholds: np.ndarray,
        train_means: np.ndarray,
        K: int = 3,
        score_threshold: int = 5,
        window_size: int = 30,
        N: int = 3,
        D: int = 2,
        step: int = 1,
    ):
        self.thresholds = thresholds
        self.train_means = train_means
        self.K = K
        self.score_threshold = score_threshold
        self.window_size = window_size
        self.N = N
        self.D = D
        self.step = step

        # Precompute direction flags: True if folded mean > threshold (higher = folded)
        self._folded_is_high = train_means > thresholds  # shape (7,)

    def _score_window(self, features: np.ndarray) -> int:
        """
        Count how many of the 7 features satisfy the folded condition.
        For each feature, the folded condition is:
          - feature > threshold  if folded_mean > threshold (higher = folded)
          - feature < threshold  if folded_mean < threshold (lower = folded)
        """
        folded_conditions = np.where(
            self._folded_is_high,
            features > self.thresholds,
            features < self.thresholds,
        )
        return int(np.sum(folded_conditions))

    def classify(self, sequence: str) -> int:
        """
        Classify a protein sequence.
        Returns 1 (Folded) or 0 (Disordered).
        Designed for speed: <0.05s per sequence.
        """
        canonical = "".join(aa for aa in sequence if aa in CANONICAL)
        if not canonical or len(canonical) < self.window_size:
            # Sequence too short to evaluate — default to Folded (conservative)
            return 1

        entropy_level = 0
        # Circular buffer of the last N pass/fail results (True = passing)
        recent = deque(maxlen=self.N)

        for window in window_generator(canonical, self.window_size, self.step):
            features = compute_features(window)
            score = self._score_window(features)
            passing = score >= self.score_threshold

            if not passing:
                entropy_level += 1
            # Note: a single passing window does NOT drain; only consensus drains.

            recent.append(passing)

            # Consensus drain: if we have N results and all are passing, drain
            if len(recent) == self.N and all(recent):
                entropy_level = max(0, entropy_level - self.D)

            if entropy_level > self.K:
                return 0  # Overflow — Disordered

        return 1  # No overflow — Folded

    def trace(self, sequence: str) -> Dict:
        """
        Run the state machine and return a full trace for visualization.
        Returns a dict with:
          - 'positions'       : list of window start indices
          - 'scores'          : list of per-window feature scores
          - 'entropy_levels'  : list of entropy_level after each window
          - 'passing_windows' : list of booleans (True = window passed threshold)
          - 'drain_events'    : list of booleans (True = consensus drain fired here)
          - 'overflow_at'     : index where overflow occurred, or None
          - 'prediction'      : final label (0 or 1)
        """
        canonical = "".join(aa for aa in sequence if aa in CANONICAL)
        if not canonical or len(canonical) < self.window_size:
            return {
                "positions": [], "scores": [], "entropy_levels": [],
                "passing_windows": [], "drain_events": [],
                "overflow_at": None, "prediction": 1,
            }

        positions, scores, entropy_levels = [], [], []
        passing_windows, drain_events = [], []
        entropy_level = 0
        overflow_at = None
        prediction = 1
        recent = deque(maxlen=self.N)

        for i, window in enumerate(window_generator(canonical, self.window_size, self.step)):
            features = compute_features(window)
            score = self._score_window(features)
            passing = score >= self.score_threshold

            if not passing:
                entropy_level += 1

            recent.append(passing)

            drained = False
            if len(recent) == self.N and all(recent):
                entropy_level = max(0, entropy_level - self.D)
                drained = True

            positions.append(i * self.step)
            scores.append(score)
            entropy_levels.append(entropy_level)
            passing_windows.append(passing)
            drain_events.append(drained)

            if entropy_level > self.K:
                overflow_at = i
                prediction = 0
                break

        return {
            "positions": positions,
            "scores": scores,
            "entropy_levels": entropy_levels,
            "passing_windows": passing_windows,
            "drain_events": drain_events,
            "overflow_at": overflow_at,
            "prediction": prediction,
        }

    def benchmark(self, sequences: List[str], n_warmup: int = 5) -> Dict:
        """
        Measure average inference time per sequence.
        Returns dict with mean_ms, max_ms, and whether <50ms constraint is met.
        """
        for seq in sequences[:n_warmup]:
            self.classify(seq)

        times = []
        for seq in sequences:
            t0 = time.perf_counter()
            self.classify(seq)
            times.append((time.perf_counter() - t0) * 1000)  # ms

        mean_ms = float(np.mean(times))
        max_ms = float(np.max(times))
        return {
            "mean_ms": mean_ms,
            "max_ms": max_ms,
            "constraint_met": max_ms < 50.0,
            "n_sequences": len(sequences),
        }


def evaluate(
    classifier: HatchClassifierV2,
    test_sequences: List[Dict],
) -> Dict:
    """
    Evaluate the classifier on a list of {'sequence': str, 'label': int} dicts.
    Returns accuracy, precision, recall, F1 for both classes.
    """
    y_true, y_pred = [], []
    for record in test_sequences:
        y_true.append(record["label"])
        y_pred.append(classifier.classify(record["sequence"]))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    def _metrics(pos_label):
        tp = int(np.sum((y_pred == pos_label) & (y_true == pos_label)))
        fp = int(np.sum((y_pred == pos_label) & (y_true != pos_label)))
        fn = int(np.sum((y_pred != pos_label) & (y_true == pos_label)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    acc = float(np.mean(y_true == y_pred))
    folded_metrics = _metrics(1)
    disordered_metrics = _metrics(0)

    return {
        "accuracy": acc,
        "folded": folded_metrics,
        "disordered": disordered_metrics,
        "n_total": len(y_true),
        "n_folded": int(np.sum(y_true == 1)),
        "n_disordered": int(np.sum(y_true == 0)),
    }


# ─── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from training_engine import load_thresholds

    parser = argparse.ArgumentParser(description="Hatch Inference Engine v2")
    parser.add_argument("--thresholds", default="hatch_thresholds_W30.json",
                        help="Path to saved thresholds JSON (use W=30 file for v2)")
    parser.add_argument("--sequence", type=str, default=None,
                        help="Single sequence to classify")
    parser.add_argument("--K", type=int, default=3)
    parser.add_argument("--score-threshold", type=int, default=5)
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--N", type=int, default=3,
                        help="Consecutive passing windows required for drain")
    parser.add_argument("--D", type=int, default=2,
                        help="Drain amount per consensus event")
    args = parser.parse_args()

    thresholds, train_means, meta = load_thresholds(args.thresholds)
    clf = HatchClassifierV2(
        thresholds, train_means,
        K=args.K,
        score_threshold=args.score_threshold,
        window_size=args.window_size,
        N=args.N,
        D=args.D,
    )

    if args.sequence:
        result = clf.trace(args.sequence)
        label_str = "FOLDED (1)" if result["prediction"] == 1 else "DISORDERED (0)"
        print(f"\nSequence length  : {len(args.sequence)}")
        print(f"Prediction       : {label_str}")
        if result["overflow_at"] is not None:
            print(f"Overflow at      : window {result['overflow_at']} "
                  f"(position {result['positions'][result['overflow_at']]})")
        print(f"Windows scored   : {len(result['positions'])}")
        print(f"Passing windows  : {sum(result['passing_windows'])}")
        print(f"Drain events     : {sum(result['drain_events'])}")
    else:
        print("No sequence provided. Use --sequence 'YOUR_SEQUENCE_HERE'")
        print("Example: python3 inference_engine_v2.py --sequence 'MKTAYIAKQRQ...'")
