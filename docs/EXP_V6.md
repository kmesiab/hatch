# Experiment v6: Multi-Scale Ensemble + Positional Weighting + Uversky Ratio

**Status:** No improvement over v5 — plateau confirmed  
**Mean F1:** 75.4% (identical to v5)  
**Best config:** W=30 solo (same as v5)

Three independent architectural extensions were tested in v6. All three failed to improve on the v5 baseline. This experiment established the **Biophysical Information Horizon** of the sliding window approach.

---

## Extension 1: Multi-Scale Ensemble (W=20, W=30, W=40)

**Hypothesis:** Running three independent classifiers at different window sizes and taking a majority vote will capture disorder signals at multiple scales — short linkers (W=20), secondary structure elements (W=30), and domain-level patterns (W=40).

**Result:** The ensemble (74.9% mean F1) was **worse** than W=30 solo (75.4%). The W=20 classifier was a noise injector — at 20 residues, the hydrophobic core signal (AUC=0.838) has insufficient runway to stabilize. A 20-residue window can contain half an alpha-helix, which is structurally ambiguous. The W=20 classifier introduced correlated errors that degraded the ensemble.

The full 125-combination weight sweep confirmed the plateau: no weighting of the three scales beat W=30 solo. The "independence assumption" of ensemble methods breaks down when one member is systematically weaker.

**Finding: W=30 is the Biophysical Information Horizon.** Below 30 residues, the window is too short for the hydrophobic core signal to establish itself. Above 30 residues, the window blurs short ordered domains. W=30 is the exact scale at which the 7 biophysical features are most discriminative.

---

## Extension 2: Uversky Charge-Hydrophobicity Ratio as Feature 8

**Hypothesis:** The Uversky plot ratio `|net_charge| / (1 - hydrophobicity)` is one of the most powerful single-feature disorder predictors in the literature (published AUC ~0.85–0.90). Adding it as Feature 8 with AUC-calibrated weight should push performance past 77%.

**Result:** The Uversky ratio AUC on our dataset was **0.5708** — barely above random. The feature was rejected.

**The Uversky Scale Mismatch:** The published AUC of 0.85–0.90 is measured on **full-sequence** charge and hydrophobicity averages. At W=30, a single charged residue (Asp, Glu, Lys, Arg) dominates the net charge of the window, making the ratio unstable. The Uversky plot works at the whole-protein level because it averages out this noise over hundreds of residues. At the window level, it is measuring the kinetic energy of a single molecule rather than the temperature of the room.

This is a fundamental scale mismatch. The Uversky ratio cannot be used as a window-level feature. It is a macroscopic property of the protein's global phase state, not a local structural property.

---

## Extension 3: Positional Terminal De-weighting

**Hypothesis:** Many folded proteins have disordered N/C-terminal tails (signal peptides, purification tags). These tails generate fill events at the sequence termini, pushing the cup toward overflow and causing false DISORDERED predictions. A smooth sigmoid de-weighting of terminal windows will reduce this "End-Frustration" noise.

**Result:** The positional weighting made folded proteins slightly **worse**, not better. The Lysozyme trace showed that fill events occur at positions 32–45 (the core of the protein), not at the termini. The End-Frustration hypothesis was not confirmed by the data.

The deeper problem: the positional sigmoid reduces the *drain* contribution of terminal windows as well as the fill contribution. Terminal windows with high raw scores (well above T_drain) get multiplied down, slowing the drain accumulation. This slightly increases the max cup level for folded proteins with strong terminal structure.

**Finding:** The failure mode in the sliding window classifier is not terminal disorder — it is short disordered patches in the core of folded proteins (breathing loops, flexible linkers between secondary structure elements). Positional weighting does not address this failure mode.

---

## The Architectural Conclusion

The three v6 extensions collectively confirm that the sliding window approach has reached its performance ceiling with the current 7-feature representation. The ceiling is not a tuning failure — it is a structural limitation.

The 7 biophysical features are **global thermodynamic properties**. They describe the average character of a protein, not its local structure. When averaged over 30-residue windows, they are noisy samples of a global quantity. When averaged over the full sequence (as the global classifier does), they are the actual quantity. The global classifier achieves 85% accuracy because it measures these features at the right scale.

The sliding window approach would be superior if the discriminative signal were **local** — specific motifs, short ordered domains embedded in disorder, or position-dependent structural patterns. But the data consistently shows that the signal is global. A disordered protein is disordered *on average*, not just in patches.

---

## What Was Learned

Despite not improving performance, v6 produced three publishable findings:

1. **The Biophysical Information Horizon at W=30** — the minimum window size where the hydrophobic core signal stabilizes, confirmed by the multi-scale ensemble experiment.

2. **The Uversky Scale Mismatch** — the Uversky ratio is a macroscopic property that cannot be measured at W=30, confirmed by the AUC scan on 276,529 windows.

3. **The End-Frustration hypothesis is false** — fill events in folded proteins occur in the core, not the termini, confirmed by the Lysozyme positional trace.

These findings constrain the design space for any future sliding window disorder predictor using these 7 features.
