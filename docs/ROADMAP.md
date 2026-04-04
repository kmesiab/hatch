# Hatch Roadmap

## Current Status

The sliding window experiments (v1–v6) have reached their performance ceiling at **75.4% mean F1**. The global feature classifier from the original [Concept Model Experiment notebook](../Concept%20Model%20Experiment%20-%20Protein%20Folding%20Predictions.ipynb) achieves **85% accuracy** using whole-protein feature averages with midpoint thresholds.

---

## v7: Coordinate Descent Global Classifier

**Goal:** Apply the Coordinate Descent threshold calibration (developed in v5) to the global feature classifier.

**Rationale:** The global classifier uses the same 7 features as the sliding window classifier, but computes them over the full sequence. The midpoint thresholds in the original notebook are the same heuristic that v5 improved by +5.4% in the sliding window context. Applying the same CD calibration to the global classifier is the highest-ROI next step.

**Expected gain:** +2–4% accuracy (87–89% target), based on the magnitude of the proline threshold miscalibration found in v5 (+50% shift). The global feature distributions are smoother than window-level distributions (noise is averaged out), so the CD may converge faster and find larger gains.

**Implementation plan:**

1. Port the global feature computation from the notebook into `global_classifier.py`
2. Benchmark the baseline global classifier on the same 400-sequence test set used for v1–v6 (for apples-to-apples comparison)
3. Run Coordinate Descent over the 7 global feature thresholds
4. Optionally: test a **hybrid model** — use the global classifier as the primary signal, and use the Hatch sliding window (v5) only for sequences where the global vote is 3/7 or 4/7 (the ambiguous middle)

---

## v8: Hybrid Global + Sliding Window

**Goal:** Combine the global classifier's accuracy on clear-cut cases with the sliding window's ability to detect locally disordered proteins.

**Architecture:**
```
global_score = count(global_features meeting folded condition)   # 0–7
if global_score >= 5:
    return FOLDED      # High-confidence global fold
elif global_score <= 2:
    return DISORDERED  # High-confidence global disorder
else:
    # Ambiguous — use Hatch sliding window as tiebreaker
    return hatch_v5.classify(sequence)
```

**Rationale:** The global classifier's confusion matrix shows that most errors occur in the 3/7–4/7 range — proteins that are borderline by global features. The Hatch sliding window may provide additional discriminative power for these borderline cases by examining the *distribution* of ordered vs disordered windows, not just the global average.

**Expected gain:** +1–3% accuracy over the global classifier alone, primarily by recovering borderline cases that the global classifier misclassifies.

---

## Long-Term: The O(n) Proteome Scanner

If v7 or v8 reaches 87%+ accuracy, the natural next application is a full human proteome scan. The classifier runs in O(n) time per sequence (n = sequence length). The human proteome (~20,000 proteins, average length ~450 residues) would complete in under 10 minutes on a single CPU.

This would produce a first-principles disorder map of the human proteome — no training on sequence databases, no neural network, no alignment. Pure biophysics.
