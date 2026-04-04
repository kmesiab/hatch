# Experiment v4: AUC-Weighted Feature Scoring

**Status:** +4.8% over v3  
**Mean F1:** 70.0%  
**F1 Folded:** 73.9% | **F1 Disordered:** 66.1%  
**Best config:** W=30, N=2, T_fill=1.5, T_drain=1.0, K=15, D=4, SH=True

---

## Hypothesis

The 7 biophysical features are not equally discriminative. In v1–v3, each feature had an equal vote (binary: pass/fail, weight=1). Replacing the binary sum with an **AUC-weighted sum** gives more discriminative features proportionally more influence over the classification.

## Feature Importance Scan

A per-feature AUC scan was run on 794,870 training windows (646,623 folded, 148,247 disordered):

| Rank | Feature | AUC | Cohen's d | Weight |
|---|---|---|---|---|
| 1 | Bulky Hydrophobic Freq | **0.838** | 1.39 | **1.000** |
| 2 | Shannon Entropy | 0.785 | 1.05 | 0.842 |
| 3 | Flexibility | 0.778 | 1.06 | 0.821 |
| 4 | Hydrophobicity | 0.764 | 1.01 | 0.781 |
| 5 | Proline Freq | 0.617 | 0.54 | 0.346 |
| 6 | Net Charge | 0.599 | 0.48 | 0.293 |
| 7 | H-Bond Potential | 0.598 | 0.35 | 0.289 |

**The surprise:** Bulky Hydrophobic Frequency (AUC=0.838) is the dominant predictor — not Shannon Entropy. Disordered proteins cannot maintain a dense hydrophobic core; it requires stable tertiary structure. H-Bond Potential is near-random at the window level (AUC=0.598).

**The weight gap is dramatic:** Features 1–4 (AUC ≥ 0.76) get weights of 0.78–1.00. Features 5–7 (AUC ≤ 0.62) get weights of 0.29–0.35. The bottom three features contribute less than a third of the signal of the top four.

## Weighted Scoring

The binary sum `score = Σ(condition_i met)` is replaced by:

```
score_w = Σ(weight_i × condition_i_met)   # float in [0, max_weight_sum]
```

The T_fill and T_drain thresholds are now expressed as fractions of the maximum weighted score (4.37), not as integer counts. The grid search sweeps T_fill in [0.3, 0.5, 0.7, 1.0, 1.2, 1.5] × max_score.

## Results

Mean F1 improved from 65.2% to **70.0%** (+4.8%). The folded F1 jumped significantly (64.3% → 73.9%) while disordered F1 regressed slightly (66.2% → 66.1%). The weighting correctly identified that H-Bond Potential was adding noise to the folded classification.

**The K=15 finding:** The optimal cup depth expanded from K=8 (v3) to K=15. The v3 search grid stopped at K=8; v4 extended to K=20 and found the true optimum at K=15. At W=30, K=15 represents the length of a disordered linker between two folded domains — approximately 15 consecutive windows of disorder evidence before declaring the protein disordered.

## Key Insight

The feature importance scan confirmed that the 7 features are not a homogeneous set. The top 4 features (hydrophobic core, entropy, flexibility, hydrophobicity) are measuring the same underlying phenomenon — the collapse of the hydrophobic core — from different angles. The bottom 3 features (proline, charge, H-bond) are measuring secondary effects that are noisier at the window level. The AUC weighting correctly penalizes the noise contributors.
