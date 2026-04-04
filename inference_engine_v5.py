"""
inference_engine_v5.py — Hatch v5: Per-Feature Calibrated Thresholds
=====================================================================

v5 adds Coordinate Descent-optimized per-feature thresholds on top of v4's
AUC-weighted scoring and Hysteresis state machine.

Key changes from v4:
  - Per-feature thresholds replace the single global midpoint threshold
  - Thresholds are loaded from optimized_thresholds_v5.json (Coordinate Descent output)
  - The _folded_is_high direction flags are recomputed from the optimized thresholds
    and the folded/disordered medians (not train_means)
  - All other state machine logic is identical to v4

Optimized thresholds (Coordinate Descent, 4 passes, converged):
  [0] hydrophobicity         : 0.43981 → 0.45291  (+2.98%)  folded > threshold
  [1] flexibility            : 0.82531 → 0.83417  (+1.07%)  folded < threshold
  [2] h_bond_potential       : 3.36667 → 3.26667  (-2.97%)  folded < threshold
  [3] net_charge             : 0.06667 → 0.06667  (  0.0%)  folded < threshold
  [4] shannon_entropy        : 0.81190 → 0.79976  (-1.50%)  folded > threshold
  [5] proline_freq           : 0.05000 → 0.02500  (-50.0%)  folded < threshold
  [6] bulky_hydrophobic_freq : 0.25000 → 0.25000  (  0.0%)  folded > threshold

AUC weights (unchanged from v4):
  hydrophobicity=0.7807, flexibility=0.8212, h_bond=0.2895, net_charge=0.2933,
  shannon_entropy=0.8415, proline_freq=0.3462, bulky_hydrophobic=1.0000

Best v4 state machine config (fixed):
  W=30, K=15, T_fill=1.5, T_drain=1.0, N=2, D=4, SH=True

v5 performance (Coordinate Descent validation, 400 sequences):
  Mean F1: 73.83%  (v4: 70.0%)  +3.84%
  F1 Folded: 78.74%  (v4: 73.9%)  +4.84%
  F1 Disordered: 68.92%  (v4: 66.1%)  +2.82%
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from inference_engine_v4 import DEFAULT_WEIGHTS

# ─── v5 Optimized Thresholds (Coordinate Descent output) ──────────────────────

V5_OPTIMIZED_THRESHOLDS = np.array([
    0.45291005291005293,   # [0] hydrophobicity
    0.8341692927170868,    # [1] flexibility
    3.2666666666666666,    # [2] h_bond_potential
    0.06666666666666665,   # [3] net_charge
    0.7997637493490061,    # [4] shannon_entropy
    0.024999999999999994,  # [5] proline_freq
    0.25,                  # [6] bulky_hydrophobic_freq
], dtype=np.float64)

# Direction flags: True if folded median > disordered median (higher = folded)
# Derived from folded_medians and disordered_medians in optimized_thresholds_v5.json
V5_FOLDED_IS_HIGH = np.array([
    True,   # [0] hydrophobicity:         folded=0.4704 > disordered=0.4093
    False,  # [1] flexibility:            folded=0.8115 < disordered=0.8391
    False,  # [2] h_bond_potential:       folded=3.3000 < disordered=3.4333
    False,  # [3] net_charge:             folded=0.0633 < disordered=0.0700
    True,   # [4] shannon_entropy:        folded=0.8402 > disordered=0.7836
    False,  # [5] proline_freq:           folded=0.0333 < disordered=0.0667
    True,   # [6] bulky_hydrophobic_freq: folded=0.3000 > disordered=0.2000
], dtype=bool)

# ─── Default v5 config (best from v4 grid search) ─────────────────────────────

V5_DEFAULT_CONFIG = {
    "window_size": 30,
    "K":           15,
    "T_fill":      1.5,
    "T_drain":     1.0,
    "N":           2,
    "D":           4,
    "super_hatch": True,
    "step":        1,
}

# Max weighted score
MAX_WEIGHTED_SCORE_V5 = float(DEFAULT_WEIGHTS.sum())  # 4.3724


# ─── HatchClassifierV5 ────────────────────────────────────────────────────────

class HatchClassifierV5:
    """
    Hatch v5: Per-Feature Calibrated Thresholds + AUC Weights + Hysteresis.

    Identical state machine to v4, but uses Coordinate Descent-optimized
    per-feature thresholds instead of global midpoints.
    """

    def __init__(
        self,
        thresholds:  Optional[np.ndarray] = None,
        train_means: Optional[np.ndarray] = None,
        weights:     Optional[np.ndarray] = None,
        window_size: int   = V5_DEFAULT_CONFIG["window_size"],
        K:           int   = V5_DEFAULT_CONFIG["K"],
        T_fill:      float = V5_DEFAULT_CONFIG["T_fill"],
        T_drain:     float = V5_DEFAULT_CONFIG["T_drain"],
        N:           int   = V5_DEFAULT_CONFIG["N"],
        D:           int   = V5_DEFAULT_CONFIG["D"],
        super_hatch: bool  = V5_DEFAULT_CONFIG["super_hatch"],
        step:        int   = V5_DEFAULT_CONFIG["step"],
    ):
        # Use v5 optimized thresholds by default
        self.thresholds  = thresholds if thresholds is not None else V5_OPTIMIZED_THRESHOLDS.copy()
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

        # Direction flags: use hardcoded v5 flags when using default thresholds,
        # otherwise recompute from train_means (fallback to v4 behavior)
        if thresholds is None:
            self._folded_is_high = V5_FOLDED_IS_HIGH.copy()
        elif train_means is not None:
            self._folded_is_high = train_means > self.thresholds
        else:
            self._folded_is_high = V5_FOLDED_IS_HIGH.copy()

        self._max_score = float(self.weights.sum())

    # ── Weighted scoring ──────────────────────────────────────────────────────

    def _score_window(self, features: np.ndarray) -> float:
        """
        Compute the weighted feature score for a window.
        Returns float in [0, max_W].
        """
        folded_conditions = np.where(
            self._folded_is_high,
            features > self.thresholds,
            features < self.thresholds,
        ).astype(np.float64)
        return float(np.dot(self.weights, folded_conditions))

    # ── Fast path (classify only) ─────────────────────────────────────────────

    def classify(self, sequence: str) -> int:
        """
        Returns 1 (FOLDED) or 0 (DISORDERED).
        """
        n = len(sequence)
        if n < self.window_size:
            return 1  # too short to assess — default folded

        cup_level = 0
        consecutive_ordered = 0

        for start in range(0, n - self.window_size + 1, self.step):
            window = sequence[start: start + self.window_size]
            features = _compute_features(window)
            score_w  = self._score_window(features)

            # Super-Hatch: perfect score → hard reset
            if self.super_hatch and score_w >= self._max_score - 1e-9:
                cup_level = 0
                consecutive_ordered = 0
            elif score_w < self.T_fill:
                # Clog: window fails the fold test
                cup_level += 1
                consecutive_ordered = 0
            elif score_w >= self.T_drain:
                # Potential drain: window passes the drain test
                consecutive_ordered += 1
                if consecutive_ordered >= self.N:
                    cup_level = max(0, cup_level - self.D)
                    consecutive_ordered = 0

            if cup_level >= self.K:
                return 0  # DISORDERED

        return 1  # FOLDED

    # ── Trace path (full diagnostics) ─────────────────────────────────────────

    def trace(self, sequence: str) -> dict:
        """
        Returns full diagnostic trace including cup levels, scores, events.
        """
        n = len(sequence)
        if n < self.window_size:
            return {"prediction": 1, "overflow_at": None,
                    "positions": [], "entropy_levels": [],
                    "scores_w": [], "fill_events": [],
                    "drain_events": [], "super_hatch_events": []}

        cup_level = 0
        consecutive_ordered = 0
        overflow_at = None

        positions       = []
        entropy_levels  = []
        scores_w        = []
        fill_events     = []
        drain_events    = []
        sh_events       = []

        for start in range(0, n - self.window_size + 1, self.step):
            window   = sequence[start: start + self.window_size]
            features = _compute_features(window)
            score_w  = self._score_window(features)

            is_sh    = False
            is_fill  = False
            is_drain = False

            if self.super_hatch and score_w >= self._max_score - 1e-9:
                cup_level = 0
                consecutive_ordered = 0
                is_sh = True
            elif score_w < self.T_fill:
                cup_level += 1
                consecutive_ordered = 0
                is_fill = True
            elif score_w >= self.T_drain:
                consecutive_ordered += 1
                if consecutive_ordered >= self.N:
                    cup_level = max(0, cup_level - self.D)
                    consecutive_ordered = 0
                    is_drain = True

            positions.append(start)
            entropy_levels.append(cup_level)
            scores_w.append(score_w)
            fill_events.append(is_fill)
            drain_events.append(is_drain)
            sh_events.append(is_sh)

            if cup_level >= self.K and overflow_at is None:
                overflow_at = start // self.step

        prediction = 0 if overflow_at is not None else 1
        return {
            "prediction":        prediction,
            "overflow_at":       overflow_at,
            "positions":         positions,
            "entropy_levels":    entropy_levels,
            "scores_w":          scores_w,
            "fill_events":       fill_events,
            "drain_events":      drain_events,
            "super_hatch_events": sh_events,
        }

    # ── Describe ──────────────────────────────────────────────────────────────

    def describe(self) -> str:
        sh = "ON" if self.super_hatch else "OFF"
        return (
            f"HatchV5(W={self.window_size}, K={self.K}, "
            f"T_fill={self.T_fill:.2f}, T_drain={self.T_drain:.2f}, "
            f"N={self.N}, D={self.D}, super_hatch={sh}, "
            f"max_score={self._max_score:.4f})"
        )

    def threshold_summary(self) -> str:
        names = [
            "hydrophobicity", "flexibility", "h_bond_potential",
            "net_charge", "shannon_entropy", "proline_freq",
            "bulky_hydrophobic_freq",
        ]
        lines = ["Per-Feature Thresholds (v5 Calibrated):"]
        for i, (name, t, fh) in enumerate(zip(names, self.thresholds, self._folded_is_high)):
            direction = ">" if fh else "<"
            bar = "#" * int(self.weights[i] * 20)
            lines.append(f"  [{i}] {name:<30} t={t:.5f}  folded {direction} t  w={self.weights[i]:.4f}  {bar}")
        return "\n".join(lines)


# ─── Feature Computation (exact copy from training_engine.py) ─────────────────
# Uses the same constants and normalization as the training engine to ensure
# that the optimized thresholds are applied in the same feature space.

import math as _math
from collections import defaultdict as _defaultdict

_KD_HYDRO = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5,
    'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9,
    'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9,
    'Y': -1.3, 'V': 4.2,
}
_CHARGE = {
    'A': 0, 'R': 1, 'N': 0, 'D': -1, 'C': 0, 'Q': 0, 'E': -1,
    'G': 0, 'H': 0.1, 'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0,
    'P': 0, 'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0,
}
_H_DONORS = {
    'A': 1, 'R': 5, 'N': 3, 'D': 1, 'C': 2, 'Q': 3, 'E': 1, 'G': 1,
    'H': 3, 'I': 1, 'L': 1, 'K': 3, 'M': 1, 'F': 1, 'P': 0, 'S': 2,
    'T': 2, 'W': 2, 'Y': 2, 'V': 1,
}
_H_ACCEPTORS = {
    'A': 1, 'R': 2, 'N': 3, 'D': 3, 'C': 1, 'Q': 3, 'E': 3, 'G': 1,
    'H': 2, 'I': 1, 'L': 1, 'K': 1, 'M': 2, 'F': 1, 'P': 1, 'S': 2,
    'T': 2, 'W': 1, 'Y': 2, 'V': 1,
}
_FLEXIBILITY = {
    'A': 0.360, 'R': 0.530, 'N': 0.460, 'D': 0.510, 'C': 0.350, 'Q': 0.490,
    'E': 0.500, 'G': 0.544, 'H': 0.320, 'I': 0.462, 'L': 0.365, 'K': 0.466,
    'M': 0.295, 'F': 0.314, 'P': 0.509, 'S': 0.507, 'T': 0.444, 'W': 0.305,
    'Y': 0.420, 'V': 0.386,
}
_CANONICAL       = set(_KD_HYDRO.keys())
_BULKY_HYDROPHOBIC = set('WCFYIVL')
_LOG2_20         = _math.log2(20)


def _compute_features(sequence: str) -> np.ndarray:
    """
    Compute the 7 biophysical features for a sequence window.
    Exact replica of training_engine.compute_features() — same constants,
    same normalization — so that optimized thresholds are valid.
    """
    valid = [aa for aa in sequence if aa in _CANONICAL]
    n = len(valid)
    if n == 0:
        return np.zeros(7, dtype=np.float64)

    comp = _defaultdict(float)
    for aa in valid:
        comp[aa] += 1.0 / n

    # Feature 0: avg hydrophobicity (normalized to [0,1])
    hydro = sum((_KD_HYDRO[aa] + 4.5) / 9.0 for aa in valid) / n

    # Feature 1: avg flexibility (normalized by max 0.544)
    flex = sum(_FLEXIBILITY[aa] / 0.544 for aa in valid) / n

    # Feature 2: avg H-bond potential (donors + acceptors)
    hbond = sum(_H_DONORS[aa] + _H_ACCEPTORS[aa] for aa in valid) / n

    # Feature 3: absolute net charge proportion
    net_charge = abs(sum(_CHARGE[aa] for aa in valid) / n)

    # Feature 4: Shannon entropy (normalized to [0,1] by log2(20))
    entropy = 0.0
    for freq in comp.values():
        if freq > 0:
            entropy -= freq * _math.log2(freq)
    entropy /= _LOG2_20

    # Feature 5: proline frequency
    pro_freq = comp.get('P', 0.0)

    # Feature 6: bulky hydrophobic frequency
    bulky_freq = sum(comp.get(aa, 0.0) for aa in _BULKY_HYDROPHOBIC)

    return np.array([hydro, flex, hbond, net_charge, entropy, pro_freq, bulky_freq],
                    dtype=np.float64)


# ─── Convenience factory ──────────────────────────────────────────────────────

def load_v5_classifier(
    thresholds_file: str = "optimized_thresholds_v5.json",
    **kwargs,
) -> HatchClassifierV5:
    """
    Load a HatchClassifierV5 from the Coordinate Descent output file.
    Any kwargs override the defaults from the file.
    """
    with open(thresholds_file) as f:
        data = json.load(f)

    opt_t = np.array(data["optimized_thresholds"], dtype=np.float64)
    fm    = np.array(data["folded_medians"],        dtype=np.float64)
    dm    = np.array(data["disordered_medians"],    dtype=np.float64)
    # Direction: True if folded median > disordered median
    folded_is_high = fm > dm

    cfg = data.get("v4_config", {})
    clf = HatchClassifierV5(
        thresholds  = opt_t,
        train_means = None,
        window_size = kwargs.get("window_size", cfg.get("window_size", 30)),
        K           = kwargs.get("K",           cfg.get("K",           15)),
        T_fill      = kwargs.get("T_fill",      cfg.get("T_fill",      1.5)),
        T_drain     = kwargs.get("T_drain",     cfg.get("T_drain",     1.0)),
        N           = kwargs.get("N",           cfg.get("N",           2)),
        D           = kwargs.get("D",           cfg.get("D",           4)),
        super_hatch = kwargs.get("super_hatch", cfg.get("super_hatch", True)),
    )
    # Override direction flags with the ones derived from the file
    clf._folded_is_high = folded_is_high
    return clf
