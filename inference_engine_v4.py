"""
inference_engine_v4.py — Hatch v4: Weighted Feature Scoring
=============================================================

Key change from v3: Replace the binary feature sum with an AUC-weighted sum.

v3 score:
    score = sum(feature_i passes threshold)    # integer 0–7, all features equal

v4 score:
    score_W = sum(w_i * (feature_i passes threshold))   # float, features weighted by AUC

Feature weights (from feature_importance_scan.py, AUC-normalized, best=1.0):
    w[6] = 1.0000  bulky_hydrophobic_freq   (AUC=0.838)  ← "Hydrophobic Core"
    w[4] = 0.8415  shannon_entropy          (AUC=0.785)  ← "Sequence Complexity"
    w[1] = 0.8212  flexibility              (AUC=0.778)  ← "Backbone Rigidity"
    w[0] = 0.7807  hydrophobicity           (AUC=0.764)  ← "KD Hydropathy"
    w[5] = 0.3462  proline_freq             (AUC=0.617)  ← "Disorder Promoter"
    w[3] = 0.2933  net_charge               (AUC=0.599)  ← "Charge Density"
    w[2] = 0.2895  h_bond_potential         (AUC=0.598)  ← "H-Bond Capacity"

Maximum possible weighted score:
    max_W = 1.0000 + 0.8415 + 0.8212 + 0.7807 + 0.3462 + 0.2933 + 0.2895
          = 4.3724

The Hysteresis thresholds (T_fill, T_drain) now operate on the weighted score:
    score_W < T_fill   → cup fills
    score_W >= T_drain → counts toward N-consensus drain
    score_W == max_W   → Super-Hatch hard reset (optional)

This replaces the integer 0–7 range with a float 0–4.37 range, so T_fill
and T_drain must be re-tuned via grid search. The grid search sweeps:
    T_fill  ∈ {1.5, 2.0, 2.5, 3.0}    (was {3, 4, 5} in v3)
    T_drain ∈ {1.0, 1.5, 2.0, 2.5}    (was {2, 3, 4} in v3)
    K       ∈ {8, 10, 12, 15, 20}      (expanded from v3's max of 8)
    D       ∈ {2, 3, 4}
    N       = 2 (fixed)
    W       = 30 (fixed)

Backward compatibility:
    HatchClassifierV4 accepts the same constructor signature as V3,
    with the addition of `weights` (optional np.ndarray of shape (7,)).
    If weights is None, uses the AUC-normalized weights from the scan.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from training_engine import (
    CANONICAL,
    compute_features,
    window_generator,
)

# ─── Default AUC-normalized weights (from feature_importance_scan.py) ─────────
# Index order matches compute_features output:
#   [0] hydrophobicity, [1] flexibility, [2] h_bond_potential,
#   [3] net_charge, [4] shannon_entropy, [5] proline_freq, [6] bulky_hydrophobic_freq

DEFAULT_WEIGHTS = np.array([
    0.7807,   # [0] hydrophobicity
    0.8212,   # [1] flexibility
    0.2895,   # [2] h_bond_potential
    0.2933,   # [3] net_charge
    0.8415,   # [4] shannon_entropy
    0.3462,   # [5] proline_freq
    1.0000,   # [6] bulky_hydrophobic_freq
], dtype=np.float64)

MAX_WEIGHTED_SCORE = float(DEFAULT_WEIGHTS.sum())   # 4.3724


# ─── v4 Classifier ────────────────────────────────────────────────────────────

class HatchClassifierV4:
    """
    Hatch v4 — AUC-Weighted Feature Scoring + Hysteresis + Super-Hatch.

    Replaces the binary feature sum with an AUC-weighted sum, so that
    high-discriminative features (Bulky Hydrophobic, Shannon Entropy,
    Flexibility, Hydrophobicity) contribute proportionally more to the
    score than low-discriminative features (H-Bond, Net Charge, Proline).

    Parameters
    ----------
    thresholds    : np.ndarray (7,) — local midpoint thresholds from training_engine
    train_means   : np.ndarray (7,) — folded-class means; determines which side of
                    each threshold is "folded"
    weights       : np.ndarray (7,) | None — AUC-normalized feature weights.
                    If None, uses DEFAULT_WEIGHTS from feature_importance_scan.py.
    window_size   : W — sliding window length in residues (default 30)
    K             : cup overflow depth (default 10)
    T_fill        : score_W < T_fill → cup fills (default 2.5)
    T_drain       : score_W >= T_drain → counts toward N-consensus drain (default 2.0)
    N             : consecutive drain-eligible windows required to drain (default 2)
    D             : drain amount per consensus event (default 3)
    super_hatch   : bool — enable score_W == max_W hard reset (default True)
    step          : sliding step (default 1)
    """

    FOLDED     = 1
    DISORDERED = 0

    def __init__(
        self,
        thresholds:  np.ndarray,
        train_means: np.ndarray,
        weights:     Optional[np.ndarray] = None,
        window_size: int   = 30,
        K:           int   = 10,
        T_fill:      float = 2.5,
        T_drain:     float = 2.0,
        N:           int   = 2,
        D:           int   = 3,
        super_hatch: bool  = True,
        step:        int   = 1,
    ):
        self.thresholds  = thresholds
        self.train_means = train_means
        self.weights     = weights if weights is not None else DEFAULT_WEIGHTS.copy()
        self.window_size = window_size
        self.K           = K
        self.T_fill      = T_fill
        self.T_drain     = T_drain
        self.N           = N
        self.D           = D
        self.super_hatch = super_hatch
        self.step        = step

        # Precompute direction flags: True if folded mean > threshold (higher = folded)
        self._folded_is_high = train_means > thresholds  # shape (7,)

        # Max weighted score (for Super-Hatch trigger)
        self._max_score = float(self.weights.sum())

    # ── Weighted scoring ──────────────────────────────────────────────────────

    def _score_window(self, features: np.ndarray) -> float:
        """
        Compute the weighted feature score for a window.

        For each feature i:
          - passes = 1.0 if feature satisfies the folded condition, else 0.0
          - contribution = weights[i] * passes

        Returns the sum of contributions (float in [0, max_W]).
        """
        folded_conditions = np.where(
            self._folded_is_high,
            features > self.thresholds,
            features < self.thresholds,
        ).astype(np.float64)  # shape (7,), values 0.0 or 1.0

        return float(np.dot(self.weights, folded_conditions))

    # ── Fast path (classify only) ─────────────────────────────────────────────

    def classify(self, sequence: str) -> int:
        """
        Classify a protein sequence.
        Returns 1 (Folded) or 0 (Disordered).
        """
        canonical = "".join(aa for aa in sequence.upper() if aa in CANONICAL)
        if not canonical or len(canonical) < self.window_size:
            return self.DISORDERED

        cup_level           = 0
        consecutive_ordered = 0

        for window in window_generator(canonical, self.window_size, self.step):
            features = compute_features(window)
            score_w  = self._score_window(features)

            # ── v4 state machine ─────────────────────────────────────────────
            if self.super_hatch and score_w >= self._max_score:
                cup_level           = 0
                consecutive_ordered = 0

            elif score_w < self.T_fill:
                cup_level           += 1
                consecutive_ordered  = 0

            elif score_w >= self.T_drain:
                consecutive_ordered += 1
                if consecutive_ordered >= self.N:
                    cup_level           = max(0, cup_level - self.D)
                    consecutive_ordered = 0

            if cup_level > self.K:
                return self.DISORDERED

        return self.FOLDED

    # ── Diagnostic trace ─────────────────────────────────────────────────────

    def trace(self, sequence: str) -> Dict[str, Any]:
        """
        Run the state machine and return a full per-window trace.

        Returns
        -------
        dict with keys:
          positions          : list[int]   — window start indices
          scores_w           : list[float] — per-window weighted scores
          entropy_levels     : list[int]   — cup_level after each window
          drain_events       : list[bool]  — True when consensus drain fired
          super_hatch_events : list[bool]  — True when Super-Hatch fired
          fill_events        : list[bool]  — True when cup filled
          grace_events       : list[bool]  — True when window in grace zone
          overflow_at        : int | None  — index of first overflow, or None
          prediction         : int         — 0 (Disordered) or 1 (Folded)
          n_windows          : int         — total windows evaluated
          max_score          : float       — maximum possible weighted score
        """
        canonical = "".join(aa for aa in sequence.upper() if aa in CANONICAL)
        if not canonical or len(canonical) < self.window_size:
            return {
                "prediction":         self.DISORDERED,
                "overflow_at":        None,
                "positions":          [],
                "scores_w":           [],
                "entropy_levels":     [],
                "drain_events":       [],
                "super_hatch_events": [],
                "fill_events":        [],
                "grace_events":       [],
                "n_windows":          0,
                "max_score":          self._max_score,
            }

        cup_level           = 0
        consecutive_ordered = 0
        overflow_at: Optional[int] = None

        positions:          List[int]   = []
        scores_w:           List[float] = []
        entropy_levels:     List[int]   = []
        drain_events:       List[bool]  = []
        super_hatch_events: List[bool]  = []
        fill_events:        List[bool]  = []
        grace_events:       List[bool]  = []

        for i, window in enumerate(
            window_generator(canonical, self.window_size, self.step)
        ):
            features = compute_features(window)
            score_w  = self._score_window(features)

            # ── v4 state machine ─────────────────────────────────────────────
            is_drain       = False
            is_super_hatch = False
            is_fill        = False
            is_grace       = False

            if self.super_hatch and score_w >= self._max_score:
                cup_level           = 0
                consecutive_ordered = 0
                is_super_hatch      = True

            elif score_w < self.T_fill:
                cup_level           += 1
                consecutive_ordered  = 0
                is_fill              = True

            elif score_w >= self.T_drain:
                is_grace = (score_w < self.T_fill)  # True only in grace zone
                consecutive_ordered += 1
                if consecutive_ordered >= self.N:
                    cup_level           = max(0, cup_level - self.D)
                    consecutive_ordered = 0
                    is_drain            = True

            # ── Overflow check ────────────────────────────────────────────────
            if cup_level > self.K and overflow_at is None:
                overflow_at = i

            positions.append(i * self.step)
            scores_w.append(round(score_w, 4))
            entropy_levels.append(cup_level)
            drain_events.append(is_drain)
            super_hatch_events.append(is_super_hatch)
            fill_events.append(is_fill)
            grace_events.append(is_grace)

        prediction = self.DISORDERED if overflow_at is not None else self.FOLDED

        return {
            "prediction":         prediction,
            "overflow_at":        overflow_at,
            "positions":          positions,
            "scores_w":           scores_w,
            "entropy_levels":     entropy_levels,
            "drain_events":       drain_events,
            "super_hatch_events": super_hatch_events,
            "fill_events":        fill_events,
            "grace_events":       grace_events,
            "n_windows":          len(positions),
            "max_score":          self._max_score,
        }

    # ── Convenience ──────────────────────────────────────────────────────────

    def predict(self, sequence: str) -> int:
        return self.classify(sequence)

    def describe(self) -> str:
        sh = "ON" if self.super_hatch else "OFF"
        return (
            f"HatchV4(W={self.window_size}, K={self.K}, "
            f"T_fill={self.T_fill:.2f}, T_drain={self.T_drain:.2f}, "
            f"N={self.N}, D={self.D}, super_hatch={sh}, "
            f"max_score={self._max_score:.4f})"
        )

    def weight_summary(self) -> str:
        names = [
            "hydrophobicity", "flexibility", "h_bond_potential",
            "net_charge", "shannon_entropy", "proline_freq", "bulky_hydrophobic_freq"
        ]
        lines = ["Feature Weights:"]
        for i, (name, w) in enumerate(zip(names, self.weights)):
            bar = "#" * int(w * 20)
            lines.append(f"  [{i}] {name:30s} {w:.4f}  {bar}")
        lines.append(f"  Max weighted score: {self._max_score:.4f}")
        return "\n".join(lines)
