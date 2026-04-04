# Hatch Roadmap

## Current Status: v7.1 Complete

**89.70% accuracy. 4 features. Unanimous vote. 0.052 ms/sequence.**

The v1–v7.1 experimental series is complete. The sliding window experiments (v1–v6) established a hard ceiling at **75.4% mean F1** after exhausting every available lever within the window paradigm. A single architectural change — computing features over the full protein sequence instead of 30-residue windows — produced a **+14.3% jump** to 89.4% in one step (v7). A subsequent ablation study (v7.1) showed that dropping the 3 weakest features and requiring unanimous agreement among the 4 strong features improves accuracy to **89.70%** while simplifying the model.

| Version | Architecture | Accuracy | Test Set |
|---|---|---|---|
| v1–v6 | Sliding window state machine | 35.2% → 75.4% | 400 seqs |
| v7 | Global classifier, 7 features, k≥5 | 89.47% | 5,680 seqs |
| **v7.1** | **Global classifier, 4 features, unanimous vote** | **89.70%** | **5,680 seqs** |

The key scientific finding from this series is documented in [`SCIENCE.md`](SCIENCE.md): Shannon Entropy is the global blueprint (85.51% solo accuracy), while Bulky Hydrophobic Frequency is the local engine (AUC=0.838 at W=30). The ranking inverts depending on the scale of measurement.

---

## v8: Hybrid Sliding Window Rescue

**Goal:** Push past 91% by using the v5 sliding window classifier as a second-pass tiebreaker for borderline sequences.

**Rationale:** The v7.1 confusion matrix shows that errors are concentrated in a specific region: sequences where the global vote is 3/4 (three features agree, one disagrees). These are the borderline cases — proteins that are globally ambiguous by full-sequence averages. The sliding window classifier, despite its lower average accuracy, may provide additional discriminative power for these cases by examining the *distribution* of ordered vs disordered windows, not just the global average.

**Architecture:**

```python
# Stage 1: Global unanimous vote (v7.1)
global_conditions = count_conditions_met(seq)   # 0–4

if global_conditions == 4:
    return 'FOLDED'      # High-confidence: all 4 features agree
elif global_conditions == 0:
    return 'DISORDERED'  # High-confidence: all 4 features agree

# Stage 2: Borderline — use sliding window as tiebreaker
else:
    return hatch_v5.classify(seq)   # Local disorder distribution
```

**Expected gain:** +1–2% accuracy (91–92% target), primarily by recovering the 3/4-vote sequences that the global classifier misclassifies. The sliding window is not expected to help for 0/4 or 4/4 cases — those are already decided with high confidence.

**Implementation plan:**

1. Identify the 3/4-vote sequences in the v7.1 test set and measure their current accuracy
2. Run the v5 sliding window classifier on those sequences alone and measure its accuracy on that subset
3. If the sliding window outperforms the global classifier on the borderline subset, implement the hybrid
4. Benchmark the full hybrid on the 5,680-sequence test set

**Risk:** The sliding window may not generalize to the borderline subset. The borderline sequences may be inherently ambiguous (metastable folds, context-dependent folders) rather than cases where local information would help. If the sliding window accuracy on the borderline subset is not meaningfully higher than the global classifier, the hybrid is not worth the added complexity.

---

## v9: AlphaFold Confidence Score Integration

**Goal:** Use AlphaFold2 pLDDT scores as Feature 8 to address the context-dependent folder failure mode.

**Rationale:** The remaining ~10% errors in v7.1 cluster in three biological categories: metastable folds, context-dependent folders, and short fragments. The first two categories are not addressable by sequence features alone — they require structural information. AlphaFold2 pLDDT scores are a proxy for structural confidence and are available for the entire human proteome via the AlphaFold database.

**Architecture:** Add the mean pLDDT score as a 5th feature in the unanimous vote. Proteins with mean pLDDT < 50 are predicted disordered by AlphaFold with high confidence; this signal is complementary to the 4 biophysical features.

**Constraint:** This requires an external database lookup (AlphaFold DB API), which breaks the pure-sequence, no-external-database design principle of HATCH. This should be implemented as an optional enhancement, not a core requirement.

---

## Long-Term: The O(n) Proteome Scanner

The v7.1 classifier runs in O(n) time per sequence (n = sequence length) with no external database, no GPU, and no alignment. The human proteome (~20,371 proteins, average length ~450 residues) completes in approximately **1.06 seconds** on a single CPU core.

This enables a first-principles disorder map of the human proteome — no training on sequence databases, no neural network, no alignment. Pure biophysics. The natural outputs are:

1. **Disorder prevalence by protein family** — do kinases have more disorder than transcription factors?
2. **Disorder as a function of protein length** — does longer mean more disordered?
3. **Cross-species comparison** — how does the human disorder map compare to yeast or E. coli?
4. **Validation against known disorder databases** (DisProt, MobiDB) at the proteome scale

The proteome scanner is a direct application of the current v7.1 classifier with no architectural changes required.

---

## What Is Not on the Roadmap

**More features.** The Tier-2 features (Proline, Net Charge, H-Bond Potential) were tested and rejected in the ablation study. Adding new sequence-derived features is unlikely to break the 90% barrier — the signal in the sequence is already captured by the 4 Tier-1 features. The remaining errors are biological, not informational.

**Larger training sets.** The classifier is not trained in the traditional sense — it uses Coordinate Descent to calibrate thresholds on the training set. The 22,716-sequence training set is already large enough that the thresholds have converged. A larger training set would not change the thresholds meaningfully.

**Neural networks.** The explicit design constraint of HATCH is interpretability: every prediction must be explainable in terms of the 4 biophysical features and their thresholds. A neural network would break this constraint. The goal is not maximum accuracy — it is maximum accuracy *given the interpretability constraint*.
