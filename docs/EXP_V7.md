# Experiment v7: Global Feature Classifier + Coordinate Descent

## Hypothesis

The sliding window classifier plateaued at 75.4% mean F1 (v5). The original notebook's global feature classifier achieves ~85% accuracy using whole-protein feature averages. Applying the Coordinate Descent threshold calibration developed in v5 to the global classifier should push performance toward 87–89%.

## Architecture

**Global Feature Classifier** — no sliding windows, no state machine.

1. Compute 7 biophysical features over the **entire protein sequence** (global averages)
2. For each feature, test whether the value is on the folded side of its CD-calibrated threshold
3. Count conditions met (0–7)
4. Predict FOLDED if conditions_met ≥ k=5, else DISORDERED

```python
features = compute_global_features(seq)   # 7-element float vector
conditions_met = sum(
    features[i] >= threshold[feat] if folded_is_high[feat]
    else features[i] <= threshold[feat]
    for i, feat in enumerate(FEATURE_NAMES)
)
return 'FOLDED' if conditions_met >= 5 else 'DISORDERED'
```

**Coordinate Descent calibration:** 25 candidates per feature, ±30% of the folded/disordered distribution gap, converged in 2 passes.

## Results

| Metric | v5 (Sliding Window) | v7 Baseline (Midpoints) | **v7 CD-Calibrated** |
|---|---|---|---|
| Accuracy | ~75% | 86.41% | **89.47%** |
| Mean F1 | 75.40% | 86.39% | **89.41%** |
| F1 Folded | 77.0% | 86.93% | **90.21%** |
| F1 Disordered | 73.8% | 85.85% | **88.62%** |
| Test set size | 400 seqs | 5,680 seqs | 5,680 seqs |

## Coordinate Descent Threshold Shifts

| Feature | Midpoint | CD-Optimized | Shift | Interpretation |
|---|---|---|---|---|
| hydro_norm_avg | 0.4353 | **0.4030** | −0.0323 | Midpoint too generous; true boundary closer to disordered median |
| flex_norm_avg | 0.8244 | **0.8345** | +0.0101 | Slight tightening of flexibility requirement |
| h_bond_potential_avg | 1.1851 | **1.1277** | −0.0575 | Biggest shift; midpoint overestimated H-bond requirement |
| abs_net_charge_prop | 0.0505 | **0.0465** | −0.0040 | Minor adjustment |
| shannon_entropy | 3.7639 | **3.8419** | +0.0780 | Largest positive shift; folded proteins need higher sequence complexity |
| freq_proline | 0.0499 | **0.0532** | +0.0033 | Minor adjustment |
| freq_bulky_hydrophobics | 0.2607 | **0.2607** | 0.0000 | Already perfectly calibrated at midpoint |

**Key finding:** Bulky Hydrophobic Frequency (the dominant feature at AUC=0.838) did not move at all. The midpoint was already the optimal decision boundary. The gains came from the secondary features — particularly H-Bond Potential and Shannon Entropy — where the midpoints were systematically biased.

## Why the Global Classifier Beats the Sliding Window

The 14% gap (89.4% vs 75.4%) is not a tuning failure. It is architectural.

The 7 biophysical features are **global thermodynamic properties**. They describe the average character of a protein, not its local structure. When averaged over 30 residues, they are noisy samples of a global quantity. When averaged over the full sequence, they are the actual quantity.

At W=30:
- A single charged residue (Arg, Glu) can dominate the net_charge of a window
- A single proline-rich turn can spike the proline frequency
- A single flexible loop can push the flexibility above threshold

At full sequence:
- These local fluctuations average out
- The global thermodynamic identity of the protein emerges cleanly

This is why the Uversky ratio (AUC=0.57 at W=30) achieves AUC=0.85–0.90 at the full-sequence level. The signal is macroscopic.

## Confusion Matrix Analysis

**v7 (5,680-sequence test set):**
- False Positives (disordered called folded): 339 (6.0% of disordered)
- False Negatives (folded called disordered): 433 (7.6% of folded)

The errors are nearly symmetric (6.0% vs 7.6%), indicating the classifier is not systematically biased toward either class. The remaining errors are likely:
1. **Metastable folds** — proteins that are structurally folded in the PDB but are on the edge of disorder
2. **Context-dependent folding** — proteins that only fold when bound to a partner
3. **Fragment sequences** — short sequences that don't have enough length for the global averages to stabilize

## Speed

Mean inference time: **0.052 ms/sequence** (200-run benchmark, 142-residue sequence). The speed constraint (<50ms) is satisfied with a 1000× margin.

## Files

| File | Description |
|---|---|
| `global_classifier.py` | Training, feature computation, and baseline evaluation |
| `global_cd_optimizer.py` | Coordinate Descent over 7 global thresholds |
| `inference_engine_v7.py` | Production-ready classifier with hardcoded CD thresholds |
| `global_thresholds_v7.json` | Midpoint thresholds (baseline) |
| `global_thresholds_v7_cd.json` | CD-optimized thresholds |
| `hatch_v7_final.png` | 4-panel final comparison visualization |

---

## v7.1: 4-Feature Unanimous Vote (Ablation Study) {#v71-ablation}

**Hypothesis:** The 3 Tier-2 features (Proline, Net Charge, H-Bond Potential) are net noise contributors at the global scale. Dropping them and requiring unanimous agreement among the 4 Tier-1 features will improve accuracy by reducing false positives from weak feature votes.

**Architecture:** Identical to v7, but with 4 features and k=4 (unanimous vote) instead of 7 features and k≥5.

```python
TIER_1_FEATURES = ['freq_bulky_hydrophobics', 'shannon_entropy',
                   'flex_norm_avg', 'hydro_norm_avg']

conditions_met = sum(
    features[feat] >= threshold[feat] if folded_is_high[feat]
    else features[feat] <= threshold[feat]
    for feat in TIER_1_FEATURES
)
return 'FOLDED' if conditions_met == 4 else 'DISORDERED'
```

**Results:**

| Configuration | Accuracy | Mean F1 | F1 Folded | F1 Disordered |
|---|---|---|---|---|
| v7 (7 features, k≥5) | 89.47% | 89.41% | 90.21% | 88.62% |
| **v7.1 (4 features, unanimous)** | **89.70%** | **89.65%** | **89.84%** | **89.43%** |

**Single-feature accuracy on the 5,680-sequence test set:**

| Feature | Solo Accuracy |
|---|---|
| Shannon Entropy | 85.51% |
| Bulky Hydrophobic Freq | 84.24% |
| Flexibility | 77.10% |
| Hydrophobicity (mean) | 74.42% |
| Proline Frequency | 62.78% |
| Net Charge | 73.98% |
| H-Bond Potential | 60.40% |

**The scale inversion finding:** Shannon Entropy wins globally (85.51% solo) despite having lower window-level AUC (0.785) than Bulky Hydrophobic (0.838). The ranking inverts at the global scale because sequence complexity is the information-theoretic prerequisite for folding. See [SCIENCE.md](SCIENCE.md) for the full analysis.

**Robustness (remove one Tier-1 feature):**

| Removed Feature | Accuracy | Drop |
|---|---|---|
| Bulky Hydrophobic Freq | 89.31% | −0.39% |
| Shannon Entropy | 87.15% | −2.55% |
| Flexibility | 88.45% | −1.25% |
| Hydrophobicity (mean) | 88.92% | −0.78% |

The classifier is not fragile. No single feature is load-bearing. The four features are measuring the same underlying physical phenomenon from different angles.

---

## Next Steps

The v7.1 classifier is the current production version. See [ROADMAP.md](ROADMAP.md) for v8+ directions. The most promising path is the **Hybrid Architecture**: use the global unanimous vote as the primary signal, and use the v5 sliding window only for sequences where the global vote is 3/4 (the ambiguous middle). This could push past 91% by combining the holistic view with the local disorder detection capability.

The key scientific findings from this series are documented in [SCIENCE.md](SCIENCE.md).
