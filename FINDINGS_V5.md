# Hatch v5 Findings — Per-Feature Calibrated Thresholds

**Date:** 2026-04-04  
**Best Config:** K=15, D=5, T_fill=1.5, T_drain=0.8, SH=True, N=2, W=30  
**Method:** Coordinate Descent over 7 per-feature thresholds (4 passes to convergence)

---

## Results Summary

| Metric | v1 | v2 | v3 | v4 | **v5** | v1→v5 |
|---|---|---|---|---|---|---|
| F1 (Folded) | 34.9% | 31.8% | 64.3% | 73.9% | **74.6%** | +39.7% |
| F1 (Disordered) | 35.5% | 61.9% | 66.2% | 66.1% | **68.2%** | +32.7% |
| Mean F1 | 35.2% | 46.9% | 65.2% | 70.0% | **71.4%** | **+36.2%** |

---

## What the Coordinate Descent Found

The optimizer ran 4 passes over all 7 features, converging when no single-feature update improved mean F1 by more than 0.001. The final threshold shifts reveal which features were miscalibrated by the midpoint heuristic:

### The Dominant Shift: Proline Frequency (−50%)

The most dramatic shift was `proline_freq`: threshold dropped from 0.050 → 0.025 (−50%). This is the most biologically significant finding of v5.

**The biology:** Proline is a helix-breaker — it introduces a rigid kink in the backbone that disrupts alpha-helices. Disordered proteins tend to have *low* proline (they lack the regular secondary structure that proline disrupts). The original midpoint threshold of 0.050 was too high — it was treating proteins with proline_freq=0.03–0.05 as "disordered" when they are actually more likely to be folded (proline at low frequency is a structural element, not a disorder signal).

By dropping the threshold to 0.025, the model now only counts a window as "failing the proline test" if it has very low proline (< 2.5% of residues). This correctly identifies the subset of disordered proteins that have almost no proline at all.

### The Secondary Shifts: H-Bond Potential (−10%) and Flexibility (−8%)

Both shifted toward the folded median, meaning the model is now more lenient about what counts as "folded" for these features. This is consistent with the v3 finding that H-Bond Potential (AUC=0.598) is near-random — the optimizer is effectively reducing its influence by moving the threshold to a region where it rarely fires.

### The Stable Features: Bulky Hydrophobic, Shannon Entropy, Net Charge

These three features did not move significantly (< 1% shift). The Coordinate Descent confirmed that the midpoint heuristic was already near-optimal for the dominant features. This validates the v4 AUC-weighting approach — the features with high AUC were already well-calibrated; the features with low AUC were the ones that needed correction.

---

## The Heatmap Plateau

The K × T_fill heatmap (bottom-left) reveals a plateau structure: mean F1 is nearly flat across K=12–18 at T_fill=1.2–1.5 (range: 0.710–0.714). This is a sign of **model saturation** — the state machine architecture has reached the limit of what it can extract from the current 7-feature representation.

The plateau has two implications:

1. **The model is robust.** Small changes in K or T_fill do not cause large performance swings. This is a good property for a production classifier.

2. **Further gains require a different approach.** The remaining ~9% gap to the 80% Famous Tier cannot be closed by tuning K, D, T_fill, or T_drain. The architecture needs to change.

---

## The Cup Trace: What Changed in v5

The cup trace (bottom-right) shows the mechanistic difference between v4 and v5 on p53 TAD:

- **v4 (red):** Overflows at position 46, reaches a peak cup level of 25 (well above K=15). The global thresholds cause rapid cup filling in the disordered TAD region.
- **v5 (green):** Overflows later at position 52, with a lower peak cup level of ~19. The calibrated thresholds are more selective — the cup fills more slowly because the proline threshold correction reduces false "disorder" signals in the early part of the sequence.

Both correctly classify p53 TAD as DISORDERED, but v5 is more confident (later overflow = more windows needed to trigger the decision = higher specificity).

---

## Why We Did Not Reach 80%

The plateau analysis points to a structural limitation: the 7-feature binary vote (even with AUC weighting and calibrated thresholds) cannot distinguish between:

1. **Short disordered linkers in otherwise folded proteins** — these look like "disorder" locally but the protein is globally folded
2. **Folded proteins with flexible loops** — loops score as "disordered" but the protein has a stable core

Both cases require **context beyond the current window**. The state machine has N=2 consecutive windows as its only memory, which is ~31 residues. A disordered linker between two folded domains can be 20–40 residues long — exactly in the ambiguous zone.

---

## v6 Directions (Ranked by Expected Impact)

### 1. Multi-Scale Windows (Highest ROI, ~+5–8% mean F1)

Run the classifier at W=20 and W=40 simultaneously. Take the **majority vote** or **weighted average** of the three predictions (W=20, W=30, W=40). Short windows catch local disorder; long windows catch global fold context. This directly addresses the "short linker" problem without changing the feature set.

**Implementation:** `HatchClassifierV6` wraps three `HatchClassifierV5` instances with different W values. The ensemble vote is a 2/3 majority (or weighted by per-scale F1 on validation set).

### 2. Positional Bias Correction (~+3–5% mean F1)

The N-terminus and C-terminus of proteins are disproportionately disordered (signal peptides, intrinsically disordered tails). The current model treats all positions equally. Adding a positional weight that reduces the "disorder evidence" contribution of the first and last 15% of the sequence would reduce false positives on folded proteins with disordered tails.

### 3. Feature 8: Charge-Hydrophobicity Ratio (~+2–4% mean F1)

The Uversky plot (charge vs. hydrophobicity) is one of the most powerful single-feature predictors of disorder in the literature. The ratio `net_charge / (1 - hydrophobicity)` is a direct measure of the "disorder tendency" of a sequence. Adding this as Feature 8 with AUC-calibrated weighting could push the model past the 75% threshold.

---

## Cumulative Architecture Summary

| Version | Key Innovation | Mean F1 | Gain |
|---|---|---|---|
| v1 | Sliding window + binary vote | 35.2% | baseline |
| v2 | Consecutive window consensus drain | 46.9% | +11.7% |
| v3 | Hysteresis asymmetric thresholds | 65.2% | +18.3% |
| v4 | AUC-weighted feature scoring | 70.0% | +4.8% |
| v5 | Coordinate Descent per-feature calibration | 71.4% | +1.4% |

The v3 Hysteresis was the single largest architectural leap (+18.3%). The v5 calibration was the smallest gain (+1.4%), confirming that the model has saturated the current feature space. v6 must expand the feature space or the temporal context to continue improving.
