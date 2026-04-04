# The Science Behind HATCH

> **"Entropy is the global blueprint. Hydrophobicity is the local engine."**

This document explains the key scientific findings from the v1–v7.1 experiment series — what we measured, what surprised us, and what it means for our understanding of protein disorder.

---

## The Central Finding: Scale Determines Which Signal Wins

The most important result of the entire experiment is not the 89.70% accuracy. It is the **scale mismatch** between two dominant features.

At the **window level** (W=30, 794,870 windows), Bulky Hydrophobic Frequency is the strongest predictor (AUC=0.838), outperforming Shannon Entropy (AUC=0.785).

At the **global level** (full-sequence averages, 5,680 sequences), Shannon Entropy alone achieves 85.51% accuracy, outperforming Bulky Hydrophobic alone (84.24%).

The same two features, the same proteins, the same labels — and the ranking inverts depending on the scale of measurement.

![Single-Feature Performance and Window AUC vs Global Accuracy](https://files.manuscdn.com/user_upload_by_module/session_file/113883019/QVVspqDDcJKSIExl.png)

---

## Why Entropy Wins Globally

Shannon Entropy measures sequence complexity — the diversity of amino acid usage across the full protein. A high-entropy sequence uses many different amino acids in roughly equal proportions. A low-entropy sequence is repetitive or compositionally biased.

The reason entropy wins at the global scale is information-theoretic: **a protein cannot fold into a unique 3D structure without sufficient sequence complexity to encode one.** Below a certain entropy threshold, the sequence does not contain enough information to specify a unique energy minimum. It stays disordered because there is no unique structure to collapse into.

This is not a statistical artifact. It is a direct consequence of the sequence-to-structure mapping. A protein with 441 residues of polyglutamine (like the huntingtin expansion) has near-zero entropy and near-zero probability of folding. A protein with 441 residues of diverse amino acids (like p53) has high entropy and a well-defined fold — even though p53 has large disordered regions.

The entropy threshold (3.8419 bits, calibrated by Coordinate Descent) is the empirical lower bound on the sequence complexity required to sustain a folded domain.

---

## Why Hydrophobicity Wins Locally

At the window level, Bulky Hydrophobic Frequency (W, C, F, Y, I, V, L) is the strongest predictor because hydrophobic packing is a **local phenomenon**. The hydrophobic core of a protein is formed by specific residues in specific positions within secondary structure elements. A 30-residue window that contains a beta-strand or the core of an alpha-helix will have a high density of bulky hydrophobic residues — consistently, reliably, in every folded protein.

A 30-residue window of a disordered region will have low bulky hydrophobic density because disordered regions are enriched in charged and polar residues (the "PEST" motif: Pro, Glu, Ser, Thr) that are incompatible with hydrophobic core formation.

The hydrophobic core is the **mechanism** of folding. Entropy is the **prerequisite**. You need the sequence diversity to encode a core before you can build one.

---

## The Tier Structure

The experiment revealed a clean bimodal structure in feature discriminative power:

| Feature | Window AUC | Global Solo Accuracy | Role |
|---|---|---|---|
| Bulky Hydrophobic Freq | 0.838 | 84.24% | Local engine |
| Shannon Entropy | 0.785 | 85.51% | Global blueprint |
| Flexibility | 0.778 | 77.10% | Backbone rigidity |
| Hydrophobicity (mean) | 0.764 | 74.42% | Core character |
| Proline Frequency | 0.617 | 62.78% | Helix-breaking |
| Net Charge | 0.599 | 73.98% | Electrostatic expansion |
| H-Bond Potential | 0.598 | 60.40% | Near-random |

The gap between Tier 1 (AUC ≥ 0.76) and Tier 2 (AUC ≤ 0.62) is not gradual — it is a cliff. The bottom three features are measuring properties that are weakly correlated with disorder at both the window and global scale. H-Bond Potential at 60.40% solo accuracy is barely above a coin flip.

---

## The Robustness Result

The classifier is not fragile. Removing any single Tier-1 feature from the unanimous vote costs at most 2.55% accuracy:

![Feature Robustness](https://files.manuscdn.com/user_upload_by_module/session_file/113883019/npfIHTtUnFGSxTEV.png)

The most striking result: **dropping Bulky Hydrophobic Frequency costs only 0.39%** (89.70% → 89.31%). The remaining three features — Shannon Entropy, Flexibility, and Hydrophobicity — cover for the dominant feature almost completely. This is because all four Tier-1 features are measuring the same underlying physical phenomenon (the capacity to form and maintain a hydrophobic core) from different angles. They are correlated, not independent, and the unanimous vote is robust to losing any one of them.

---

## The Architectural Ceiling

The experiment also proved a hard architectural limit for sliding window approaches on this feature set.

The v1–v5 series exhausted every available lever within the sliding window paradigm:
- v2: Consecutive window consensus drain
- v3: Hysteresis asymmetric thresholds
- v4: AUC-weighted feature scoring
- v5: Coordinate Descent per-feature threshold calibration

The ceiling was **75.4% mean F1** — and it did not move regardless of parameter tuning.

The reason is the scale mismatch described above. These features are macroscopic thermodynamic properties. At W=30, you are computing a noisy sample of a global quantity. The noise is not reducible by better thresholds or smarter state machines — it is inherent in the measurement scale.

The architectural change from sliding windows to global averages produced a **+14.3% jump** to 89.7% in a single step. This is the correct scale for these features.

![v1 to v7.1 Progression](https://files.manuscdn.com/user_upload_by_module/session_file/113883019/WszktlqwHKLWOhtc.png)

---

## The Coordinate Descent Finding

After running Coordinate Descent to calibrate all 7 thresholds on the global classifier, the dominant feature (Bulky Hydrophobic Frequency) needed **zero adjustment**. The midpoint between the folded and disordered medians (0.2607) was already the optimal decision boundary.

This is not a coincidence. The folded and disordered distributions for Bulky Hydrophobic Frequency are nearly symmetric around their midpoint — the feature has the cleanest separation of any in the set. The CD confirmed that the midpoint heuristic was already optimal for this feature, while finding meaningful improvements for H-Bond Potential (−0.0575) and Shannon Entropy (+0.0780).

The physics was right. We just needed to measure it carefully enough to see it.

---

## The Remaining ~10%

The errors in v7.1 are nearly symmetric: 339 false positives (disordered called folded) and 433 false negatives (folded called disordered). These errors are not random — they cluster in three biological categories:

1. **Metastable folds**: Proteins that are structurally folded in the PDB but are on the thermodynamic edge of disorder. The binary labels in the training set are correct, but the biology is a gradient.

2. **Context-dependent folders**: Proteins that only fold when bound to a partner (chaperones, DNA, other proteins). A 1D sequence classifier cannot predict a 3D binding event.

3. **Short fragments**: Sequences under ~100 residues where the global averages have not fully stabilized. The Tau repeat domain (144 residues) is the canonical example — it has high bulky hydrophobic content for a disordered protein because it is a fragment of a much longer disordered protein.

None of these failure modes are addressable by tuning the current 7-feature set. The path to 92%+ requires either structural data (AlphaFold confidence scores as Feature 8) or a hybrid architecture that uses the sliding window classifier as a second-pass tiebreaker for borderline cases.

---

## Summary

| Finding | Implication |
|---|---|
| Shannon Entropy wins globally (85.51% solo) | Sequence complexity is the prerequisite for folding |
| Bulky Hydrophobic wins locally (AUC=0.838) | Hydrophobic packing is a local, window-scale phenomenon |
| 4-feature unanimous vote: 89.70% | The classifier is robust — no single feature is load-bearing |
| Sliding window ceiling: 75.4% | Scale mismatch is architectural, not tunable |
| CD left Bulky Hydrophobic unchanged | The midpoint was already the physics |
| Removing any Tier-1 feature: ≤2.55% drop | The four features are measuring the same underlying phenomenon |

---

*Full experimental record: [EXPERIMENTS.md](EXPERIMENTS.md)*  
*Roadmap for v8: [ROADMAP.md](ROADMAP.md)*
