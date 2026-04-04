# Hatch Sliding Window Experiments: v1 → v6

This document indexes the full experimental record of the Hatch sliding window classifier. Each version represents a distinct architectural hypothesis, tested against a held-out set of 400 sequences (200 folded from RCSB PDB, 200 disordered from DisProt).

The goal was to determine whether a biophysically-grounded sliding window state machine could match or exceed the 85% accuracy of the original global feature classifier from the [Concept Model Experiment notebook](../Concept%20Model%20Experiment%20-%20Protein%20Folding%20Predictions.ipynb).

---

## Summary Table

| Version | Architecture | Mean F1 | F1 Folded | F1 Disordered | Key Finding |
|---|---|---|---|---|---|
| [v1](./EXP_V1.md) | Full-Forgiveness state machine | 35.2% | 34.9% | 35.5% | Single passing window resets cup to zero — "Entropy Eraser" |
| [v2](./EXP_V2.md) | Consecutive Window Consensus Drain | 46.9% | 31.8% | 61.9% | +26.4% disordered F1; N=2 is the biophysical sweet spot |
| [v3](./EXP_V3.md) | Hysteresis Asymmetric Thresholds + Super-Hatch | 65.2% | 64.3% | 66.2% | Hydraulic phase transition at T_fill=3; biggest single leap |
| [v4](./EXP_V4.md) | AUC-Weighted Feature Scoring | 70.0% | 73.9% | 66.1% | Bulky Hydrophobic (AUC=0.838) is the dominant sensor |
| [v5](./EXP_V5.md) | Coordinate Descent Per-Feature Thresholds | 75.4% | 77.0% | 73.8% | Proline threshold miscalibrated by 50%; CD converged in 4 passes |
| [v6](./EXP_V6.md) | Multi-Scale Ensemble + Positional Weighting | 75.4% | 77.0% | 73.8% | W=30 is the Biophysical Information Horizon; ensemble adds noise |

---

## The Wall

The sliding window approach plateaued at **75.4% mean F1** after v5. All v6 experiments — multi-scale ensembles (W=20/30/40), positional terminal de-weighting, and the Uversky charge-hydrophobicity ratio as Feature 8 — failed to improve on the W=30 solo result.

The plateau is architectural, not a tuning failure. The 7 biophysical features used by Hatch are **global thermodynamic properties** — they describe the average character of a protein, not its local structure. When averaged over 30-residue windows, they are noisy samples of a global quantity. When averaged over the full sequence (as the global classifier does), they are the actual quantity. The global classifier achieves 85% accuracy precisely because it measures these features at the right scale.

See [EXP_V6.md](./EXP_V6.md) for the full analysis of the plateau and the Uversky Scale Mismatch finding.

---

## Key Biophysical Findings

These findings emerged from the experimental record and are independent of the classification performance:

**1. The Biophysical Information Horizon is W=30.** Below 30 residues, the hydrophobic core signal (AUC=0.838) is too noisy to be discriminative. At W=30, the signal stabilizes. W=40 adds marginal noise by blurring short ordered domains.

**2. N=2 is the minimum sustained order signal.** Two consecutive ordered windows at W=30 ≈ 31–35 residues — the exact length of one alpha-helix or a beta-strand pair. The grid search consistently found N=2 as the optimal consensus window count, confirming that the minimum meaningful "sustained order" signal corresponds to one secondary structure element.

**3. Bulky Hydrophobic Frequency is the dominant disorder predictor at the window level.** AUC=0.838, Cohen's d=1.39. Disordered proteins cannot maintain a dense hydrophobic core — it requires stable tertiary structure. Shannon Entropy is second (AUC=0.785). H-Bond Potential is near-random at the window level (AUC=0.598).

**4. The Uversky Charge-Hydrophobicity Ratio is a macroscopic property.** The published AUC of ~0.85–0.90 for the Uversky ratio is measured on full-sequence averages. At W=30, a single charged residue dominates the net charge of the window, making the ratio unstable (measured AUC=0.5708 on our dataset). This is a fundamental scale mismatch — the ratio cannot be used as a window-level feature.

**5. The "Full-Forgiveness" failure mode.** v1's instant cup reset on a single passing window was destroying disorder memory. A single ordered window in a disordered protein (e.g., a short hydrophobic patch) would erase all accumulated evidence of disorder. The Consecutive Window Consensus Drain (v2) fixed this.

**6. The Hydraulic Phase Transition at T_fill=3.** Lowering the fill threshold from 4 to 3 (out of a max weighted score of ~4.37) produced a discontinuous jump in performance — not a gradual improvement. The model was penalizing "marginal order" windows (score=3/7) that represent breathing loops and flexible linkers in folded proteins. This threshold corresponds to approximately 34–43% of maximum fold evidence, a structural invariant that appeared consistently across all parameter sweeps.

---

## Next Steps

The natural continuation is to apply the Coordinate Descent calibration to the **global feature classifier**. The original notebook uses midpoint thresholds computed from training set medians. Applying per-feature threshold optimization to the global classifier — using the same CD algorithm that improved the sliding window from 70% to 75.4% — is the highest-ROI path toward 87–89% accuracy.

See [ROADMAP.md](./ROADMAP.md) for the proposed v7 global classifier architecture.
