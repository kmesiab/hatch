"""
inference_engine.py — Hatch Classifier (v2)
============================================
Implements the Water-in-the-Cup state machine for protein disorder classification.

The Hatch Algorithm (full-forgiveness variant):
  - entropy_level starts at 0
  - For each window w_i:
      score = number of features meeting the folded condition (out of 7)
      IF score >= score_threshold  →  entropy_level = 0   (The Hatch opens: full reset)
      ELSE                         →  entropy_level += 1
      IF entropy_level > K         →  return 0 (Disordered)  [overflow]
  - If loop completes without overflow  →  return 1 (Folded)

Constraints:
  - <0.05s per sequence (no per-window allocation; pure scalar arithmetic)
  - Uses local thresholds only (theta_local from training_engine)

Usage:
    from inference_engine import HatchClassifier
    clf = HatchClassifier(thresholds, train_means, K=3, score_threshold=5, window_size=25)
    label = clf.classify(sequence)
    trace = clf.trace(sequence)   # returns entropy_level at each window position
"""

import time
from typing import List, Tuple, Dict, Optional

import numpy as np

from training_engine import (
    CANONICAL,
    compute_features,
    window_generator,
)


class HatchClassifier:
    """
    The Hatch state-machine classifier.

    Parameters
    ----------
    thresholds      : np.ndarray (7,) — local midpoint thresholds from training_engine
    train_means     : np.ndarray (7,) — folded-class means; determines which side of
                      each threshold is "folded" (handles features where higher = disordered)
    K               : int — cup depth; if entropy_level exceeds K, protein is Disordered
    score_threshold : int — number of features a window must satisfy to open the Hatch
    window_size     : int — window width in amino acids
    step            : int — sliding step (default 1)
    """

    def __init__(
        self,
        thresholds: np.ndarray,
        train_means: np.ndarray,
        K: int = 3,
        score_threshold: int = 5,
        window_size: int = 25,
        step: int = 1,
    ):
        self.thresholds = thresholds
        self.train_means = train_means
        self.K = K
        self.score_threshold = score_threshold
        self.window_size = window_size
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

        for window in window_generator(canonical, self.window_size, self.step):
            features = compute_features(window)
            score = self._score_window(features)

            if score >= self.score_threshold:
                entropy_level = 0          # Hatch opens — full forgiveness
            else:
                entropy_level += 1

            if entropy_level > self.K:
                return 0                   # Overflow — Disordered

        return 1                           # No overflow — Folded

    def trace(self, sequence: str) -> Dict:
        """
        Run the state machine and return a full trace for visualization.
        Returns a dict with:
          - 'positions'     : list of window start indices
          - 'scores'        : list of per-window feature scores
          - 'entropy_levels': list of entropy_level after each window
          - 'hatch_events'  : list of booleans (True = hatch opened at this window)
          - 'overflow_at'   : index where overflow occurred, or None
          - 'prediction'    : final label (0 or 1)
        """
        canonical = "".join(aa for aa in sequence if aa in CANONICAL)
        if not canonical or len(canonical) < self.window_size:
            return {
                "positions": [], "scores": [], "entropy_levels": [],
                "hatch_events": [], "overflow_at": None, "prediction": 1,
            }

        positions, scores, entropy_levels, hatch_events = [], [], [], []
        entropy_level = 0
        overflow_at = None
        prediction = 1

        for i, window in enumerate(window_generator(canonical, self.window_size, self.step)):
            features = compute_features(window)
            score = self._score_window(features)

            hatch_opened = score >= self.score_threshold
            if hatch_opened:
                entropy_level = 0
            else:
                entropy_level += 1

            positions.append(i * self.step)
            scores.append(score)
            entropy_levels.append(entropy_level)
            hatch_events.append(hatch_opened)

            if entropy_level > self.K:
                overflow_at = i
                prediction = 0
                break

        return {
            "positions": positions,
            "scores": scores,
            "entropy_levels": entropy_levels,
            "hatch_events": hatch_events,
            "overflow_at": overflow_at,
            "prediction": prediction,
        }

    def benchmark(self, sequences: List[str], n_warmup: int = 5) -> Dict:
        """
        Measure average inference time per sequence.
        Returns dict with mean_ms, max_ms, and whether <50ms constraint is met.
        """
        # Warmup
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
    classifier: HatchClassifier,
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

    # Per-class metrics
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
    from training_engine import train, load_thresholds

    parser = argparse.ArgumentParser(description="Hatch Inference Engine")
    parser.add_argument("--thresholds", default="hatch_thresholds.json",
                        help="Path to saved thresholds JSON")
    parser.add_argument("--sequence", type=str, default=None,
                        help="Single sequence to classify")
    parser.add_argument("--K", type=int, default=3)
    parser.add_argument("--score-threshold", type=int, default=5)
    parser.add_argument("--window-size", type=int, default=25)
    args = parser.parse_args()

    thresholds, train_means, meta = load_thresholds(args.thresholds)
    clf = HatchClassifier(
        thresholds, train_means,
        K=args.K,
        score_threshold=args.score_threshold,
        window_size=args.window_size,
    )

    if args.sequence:
        result = clf.trace(args.sequence)
        label_str = "FOLDED (1)" if result["prediction"] == 1 else "DISORDERED (0)"
        print(f"\nSequence length : {len(args.sequence)}")
        print(f"Prediction      : {label_str}")
        if result["overflow_at"] is not None:
            print(f"Overflow at     : window {result['overflow_at']} (position {result['positions'][result['overflow_at']]})")
        print(f"Windows scored  : {len(result['positions'])}")
        print(f"Hatch events    : {sum(result['hatch_events'])}")
    else:
        print("No sequence provided. Use --sequence 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPSVKELFQNPVIVLNKKTGGWRPQVLKGGYKKLGSKTGPGKKLEIINTEYLFLS'")
        print("Run python3 inference_engine.py --sequence 'YOUR_SEQUENCE_HERE'")
