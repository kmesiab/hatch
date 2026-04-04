# Hatch v2 Findings: Consecutive Window Consensus Drain

**Date:** April 3, 2026  
**Algorithm:** Hatch — Water-in-the-Cup Protein Disorder Classifier  
**Comparison:** v1 (Full-Forgiveness) vs v2 (Consecutive Window Consensus)

---

## Executive Summary

Hatch v2 achieves a **+11.67% improvement in mean F1** over the v1 baseline by replacing the full-forgiveness drain mechanism with a consecutive window consensus requirement. The improvement is asymmetric: disordered sequence detection improves substantially (+26.4% F1), while folded sequence detection regresses slightly (-3.1% F1). This asymmetry is expected and interpretable — v2 is more conservative about erasing disorder evidence.

| Metric | v1 (Full-Forgiveness) | v2 (Consensus Drain) | Delta |
|---|---|---|---|
| F1 (Folded) | 0.349 | 0.318 | -0.031 |
| F1 (Disordered) | 0.355 | 0.619 | +0.264 |
| Mean F1 | 0.352 | 0.469 | **+0.117** |
| Accuracy | 35.2% | 51.2% | +16.0% |

---

## v1 Problem: Full-Forgiveness Over-Resets the Cup

In v1, a single passing window (score ≥ threshold) resets `entropy_level` to zero. This means one ordered window anywhere in a disordered sequence erases all accumulated disorder evidence. Biologically, this is equivalent to saying: "if I see one organized residue stretch, the whole protein is probably folded."

The result is that the classifier is over-forgiving — it predicts "Folded" too readily for sequences that are predominantly disordered, because any brief ordered patch triggers a full cup reset.

**Evidence from v1 grid search:**
- Best configuration: W=40, K=6, score≥4
- F1 (Folded): 34.9%, F1 (Disordered): 35.5%
- Both classes near 35% — essentially random performance

---

## v2 Solution: Consecutive Window Consensus

v2 requires **N consecutive passing windows** before the cup drains by **D units**. A single passing window has no effect on `entropy_level`.

```
For each window w_i:
    score = count of features satisfying folded condition (out of 7)
    IF score < threshold:
        entropy_level += 1
    
    Append (score >= threshold) to recent_buffer[maxlen=N]
    
    IF len(recent_buffer) == N AND all(recent_buffer):
        entropy_level = max(0, entropy_level - D)   # consensus drain
    
    IF entropy_level > K:
        return 0  # Disordered
```

**Biological rationale:** N=2 consecutive windows at W=30 ≈ 31 residues of sustained order. This is roughly the minimum length of a stable secondary structure element (alpha-helix: ~15 residues; beta-strand: ~5-10 residues). A single ordered window is likely noise; two consecutive ordered windows indicate a real folded domain.

---

## Grid Search Results (180 Combinations)

**Fixed:** W=30 (sweet spot from v1), step=1  
**Searched:** N ∈ {2,3,4,5} × D ∈ {1,2,3} × K ∈ {2,3,4,5,6} × score_threshold ∈ {4,5,6}

### Best Configuration

| Parameter | Value | Meaning |
|---|---|---|
| N | 2 | 2 consecutive passing windows required to drain |
| D | 3 | Drain 3 units per consensus event |
| K | 6 | Cup overflows at 7 (depth 6) |
| score_threshold | 4 | Window passes if ≥4/7 features are folded-like |
| W | 30 | Window size: 30 residues |

### Top 10 Configurations by Mean F1

| N | D | K | score≥ | Accuracy | F1 Folded | F1 Disordered | Mean F1 |
|---|---|---|---|---|---|---|---|
| 2 | 3 | 6 | 4 | 0.512 | 0.318 | 0.619 | **0.469** |
| 2 | 2 | 6 | 4 | 0.511 | 0.315 | 0.620 | 0.467 |
| 3 | 3 | 6 | 4 | 0.506 | 0.303 | 0.617 | 0.460 |
| 2 | 1 | 6 | 4 | 0.505 | 0.301 | 0.617 | 0.459 |
| 3 | 2 | 6 | 4 | 0.504 | 0.298 | 0.616 | 0.457 |
| 4 | 3 | 6 | 4 | 0.504 | 0.292 | 0.618 | 0.455 |
| 4 | 2 | 6 | 4 | 0.501 | 0.285 | 0.617 | 0.451 |
| 5 | 3 | 6 | 4 | 0.501 | 0.284 | 0.617 | 0.451 |
| 5 | 2 | 6 | 4 | 0.500 | 0.282 | 0.617 | 0.449 |
| 2 | 3 | 5 | 4 | 0.503 | 0.277 | 0.622 | 0.449 |

### Key Observations

1. **K=6 dominates the top-10** — a deeper cup is consistently better, suggesting the classifier benefits from more tolerance before declaring disorder.

2. **N=2 outperforms N=3,4,5** — the minimum consensus requirement (2 windows) is optimal. Requiring more consecutive windows is too strict and misses real folded domains.

3. **D has minimal effect** (D=1,2,3 all appear in top-10) — the drain amount matters less than the consensus requirement itself. The cup refills quickly anyway.

4. **score_threshold=4 dominates** — requiring only 4/7 features to pass is the right sensitivity level. Higher thresholds (5,6) are too strict and miss folded windows.

5. **The improvement is asymmetric** — F1 (Disordered) improves dramatically (+26.4%) while F1 (Folded) regresses slightly (-3.1%). v2 is better at detecting disorder but slightly worse at detecting folded proteins.

---

## Mechanistic Interpretation

The entropy trace comparison (see `hatch_v2_analysis.png`) shows the key difference:

- **v1 (red line):** Drops to zero at position 9 — a single passing window triggers a full cup reset, erasing all accumulated disorder evidence.
- **v2 (green line):** Stays elevated at position 9, then drains gradually via the consensus mechanism. The cup retains disorder memory across the sequence.

This is the "water-in-cup" metaphor working correctly: v2 requires sustained order (multiple consecutive windows) before the cup drains, rather than resetting on any single ordered patch.

---

## Limitations and Next Steps

### Current Limitations

1. **Folded F1 is still low (31.8%)** — v2 is better at detecting disorder than folded proteins. The classifier is biased toward predicting "Disordered."

2. **The improvement is bounded** — mean F1 of 0.469 is better than random (0.352) but still not production-ready. The 7-feature biophysical model may lack the discriminative power needed for high accuracy.

3. **W=30 may not be optimal for all protein families** — the fixed window size is a simplification. Proteins with short structured domains may need smaller W.

### Proposed v3 Directions

**Option A: Asymmetric Thresholds**  
Use separate thresholds for the "fill" and "drain" decisions. Currently both use `score_threshold=4`. A lower threshold for draining (e.g., score≥3 triggers drain) might improve folded detection.

**Option B: Feature Weighting**  
Not all 7 features are equally discriminative. Weight features by their individual AUC on the training set. Disorder propensity and complexity may be more informative than aromaticity.

**Option C: Sequence-Length Normalization**  
Short sequences are harder to classify because they have fewer windows. Normalize the overflow threshold K by sequence length to avoid length bias.

**Option D: Hybrid v1+v2**  
Use v2 consensus drain as the primary mechanism, but add a "hard reset" trigger: if a window scores 7/7 (perfect folded), reset the cup regardless of N. This handles clearly folded domains without requiring consensus.

---

## Files

| File | Description |
|---|---|
| `inference_engine_v2.py` | v2 classifier with consecutive window consensus |
| `grid_search_v2.py` | 180-combo grid search script |
| `optimization_report_v2.csv` | Full 180-row results table |
| `best_config_v2.json` | Best configuration and metrics |
| `hatch_v2_analysis.png` | 4-panel comparison visualization |
| `inference_engine.py` | v1 classifier (full-forgiveness baseline) |
| `optimization_report.csv` | v1 60-combo baseline results |
