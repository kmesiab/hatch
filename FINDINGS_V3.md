# Hatch v3 Findings: Hysteresis + Super-Hatch

**Date:** April 4, 2026  
**Algorithm:** Hatch — Water-in-the-Cup Protein Disorder Classifier  
**Comparison:** v2 (Consensus Drain) vs v3 (Hysteresis + Super-Hatch)

---

## Executive Summary

Hatch v3 achieves a **+18.34% improvement in mean F1 over v2** and a **+30.01% improvement over v1**, reaching **65.22% balanced mean F1**. Critically, v3 resolves the asymmetry problem from v2: both classes now score within 2% of each other (F1 Folded: 64.3%, F1 Disordered: 66.2%), indicating the classifier has found a genuinely balanced operating point.

| Metric | v1 (Full-Forgiveness) | v2 (Consensus Drain) | v3 (Hysteresis+SH) | v1→v3 Delta |
|---|---|---|---|---|
| F1 (Folded) | 34.9% | 31.8% | **64.3%** | +29.4% |
| F1 (Disordered) | 35.5% | 61.9% | **66.2%** | +30.7% |
| Mean F1 | 35.2% | 46.9% | **65.2%** | **+30.0%** |
| Accuracy | 35.2% | 51.2% | **65.3%** | +30.1% |

---

## v3 Best Configuration

| Parameter | Value | Meaning |
|---|---|---|
| T_fill | 3 | Score < 3 fills the cup (stricter than v2's score < 4) |
| T_drain | 2 | Score ≥ 2 counts toward drain consensus (lower bar) |
| K | 8 | Cup overflows at 9 (deeper than v2's K=6) |
| D | 3 | Drain 3 units per consensus event |
| N | 2 | 2 consecutive drain-eligible windows required (fixed) |
| W | 30 | Window size: 30 residues (fixed) |
| super_hatch | True | Score==7 triggers hard reset |

---

## The Hysteresis Effect: What Actually Happened

The key insight from v3 is that **lowering T_fill from 4 to 3** is the dominant driver of improvement — not the Super-Hatch.

### Why T_fill=3 Works

In v2, a window scoring 3/7 was treated as a "clog" (cup fills). In v3, a window scoring 3/7 is in the **grace zone** — it neither fills the cup nor resets the consecutive counter, but it *does* count toward the drain consensus.

Biophysically, a score of 3/7 means the window has 3 features consistent with folded structure. This is not random noise — it is a "marginal order" signal, the kind produced by:
- Flexible loops connecting structured domains
- Surface-exposed hydrophilic residues on otherwise folded helices
- Short turns between beta-strands

v2 was penalizing these marginal windows as disorder evidence. v3 gives them a "pass" — they don't fill the cup, and they can contribute to draining it. This is the **Hysteresis**: the system is more tolerant of ambiguity on the way down (draining) than on the way up (filling).

### The Hysteresis Gap: T_drain=2 to T_fill=3

Windows scoring exactly 2/7 are still clogs (cup fills). Windows scoring 3/7 are grace zone. This 1-unit gap is the hysteresis band — the "chattering prevention" zone where the model doesn't commit to either filling or draining, but leans toward draining.

### T_fill=3 vs T_fill=4 vs T_fill=5

The heatmap shows a dramatic cliff between T_fill=3 (mean F1 ≈ 0.57–0.65) and T_fill=4 (mean F1 ≈ 0.43–0.51) and T_fill=5 (mean F1 ≈ 0.35–0.39). This is not a gradual improvement — it is a phase transition. The model's behavior changes qualitatively when T_fill drops below 4.

**Interpretation:** The 7-feature biophysical model produces scores of 3–4 very frequently for folded proteins. These are the "breathing" windows — momentarily disordered-looking patches on otherwise folded proteins (surface loops, flexible linkers, etc.). v2 was filling the cup on every one of these. v3 ignores them.

---

## The Super-Hatch: Negligible at This Parameter Point

The Super-Hatch (score==7 → hard reset) was predicted to help with large folded proteins by providing a "structural anchor" hard reset. The grid search result is surprising: **SH=True and SH=False produce nearly identical results** across all K values when T_fill=3, T_drain=2.

The Super-Hatch impact panel shows the SH delta is < 0.001 mean F1 at every K value. This means:

1. **The Hysteresis is already handling the problem the Super-Hatch was designed to solve.** By lowering T_fill to 3, the model no longer fills the cup on marginal windows, so the cup rarely builds up enough entropy to need a hard reset.

2. **Score==7 windows are rare.** In the hemoglobin trace, only 8 out of 113 windows score 7/7. The Super-Hatch fires infrequently enough that its effect is swamped by the Hysteresis mechanism.

3. **The Super-Hatch may become relevant at higher K values** (K > 8) where the cup can accumulate more entropy before overflowing. This is a direction for v4.

---

## Grid Search Results (240 Combinations)

**Fixed:** W=30, N=2  
**Searched:** T_fill ∈ {3,4,5} × T_drain ∈ {2,3,4} × K ∈ {4,5,6,7,8} × D ∈ {2,3,4} × SH ∈ {True,False}  
(Invalid combos where T_drain > T_fill excluded)

### Top 10 Configurations by Mean F1

| T_fill | T_drain | K | D | SH | Accuracy | F1 Folded | F1 Disordered | Mean F1 |
|---|---|---|---|---|---|---|---|---|
| 3 | 2 | 8 | 3 | True | 65.3% | 64.3% | 66.2% | **65.2%** |
| 3 | 2 | 8 | 3 | False | 65.3% | 64.3% | 66.2% | 65.2% |
| 3 | 3 | 8 | 3 | True | 65.3% | 64.3% | 66.2% | 65.2% |
| 3 | 3 | 8 | 3 | False | 65.3% | 64.3% | 66.2% | 65.2% |
| 3 | 2 | 8 | 2 | True | 65.3% | 64.1% | 66.3% | 65.2% |
| 3 | 2 | 8 | 2 | False | 65.3% | 64.1% | 66.3% | 65.2% |
| 3 | 3 | 8 | 2 | True | 65.3% | 64.1% | 66.3% | 65.2% |
| 3 | 3 | 8 | 2 | False | 65.3% | 64.1% | 66.3% | 65.2% |
| 3 | 2 | 8 | 4 | True | 65.0% | 64.1% | 65.9% | 65.0% |
| 3 | 2 | 8 | 4 | False | 65.0% | 64.1% | 65.9% | 65.0% |

### Key Observations

1. **T_fill=3 is the critical parameter.** Every top-10 config has T_fill=3. The improvement is not gradual — it is a threshold effect.

2. **T_drain=2 and T_drain=3 are equivalent** when T_fill=3. The grace zone width (1 unit vs 0 units) doesn't matter much — what matters is that T_fill dropped.

3. **K=8 is consistently best.** Deeper cup = more tolerance before declaring disorder. Combined with T_fill=3 (fewer fills), the cup rarely overflows on folded proteins.

4. **D=2 and D=3 are equivalent.** The drain amount is not the bottleneck.

5. **Super-Hatch has no measurable effect** at this parameter point. SH=True and SH=False produce identical results in the top-10.

---

## Progression Summary

| Version | Key Innovation | Mean F1 | F1 Folded | F1 Disordered |
|---|---|---|---|---|
| v1 | Full-forgiveness (single window resets cup) | 35.2% | 34.9% | 35.5% |
| v2 | Consensus drain (N=2 consecutive windows) | 46.9% | 31.8% | 61.9% |
| v3 | Hysteresis (T_fill=3, T_drain=2) + Super-Hatch | **65.2%** | **64.3%** | **66.2%** |

The progression tells a clear story:
- v1 → v2: Fixed the "Entropy Eraser" problem. Disordered detection improved dramatically (+26.4%), but folded detection regressed (-3.1%) because v2 was still too strict.
- v2 → v3: Fixed the "Strictness Tax" problem. By lowering T_fill to 3, the model stops penalizing marginal-order windows. Both classes improve simultaneously (+32.5% folded, +4.3% disordered).

---

## Limitations and v4 Directions

### Current Ceiling: ~65% Mean F1

The model appears to be approaching a ceiling imposed by the 7-feature biophysical representation. The features (hydrophobicity, charge, aromaticity, complexity, MW, disorder propensity, PG fraction) are computed over 30-residue windows and compared against fixed thresholds. This representation has limited discriminative power for:

- Short proteins (< 60 aa) — too few windows
- Proteins with large disordered regions flanking a small folded core
- Proteins with non-standard amino acid compositions (e.g., coiled-coils)

### Proposed v4 Directions

**Direction A: Feature Weighting (Most Promising)**  
Not all 7 features are equally discriminative. Weight features by their individual AUC on the training set. Disorder propensity and complexity are likely more informative than aromaticity. This could push mean F1 toward 75%+ without changing the state machine.

**Direction B: Extend K Search to K=10–15**  
The K=8 optimum suggests the model wants an even deeper cup. Extending the search to K=10–15 with T_fill=3 may find another improvement tier.

**Direction C: Adaptive T_fill**  
Instead of a fixed T_fill, use a sequence-length-adaptive threshold: `T_fill = 3 + floor(len(seq) / 200)`. Longer proteins have more windows and can tolerate a stricter fill threshold.

**Direction D: Two-Pass Classification**  
First pass: classify with T_fill=3 (high recall for disorder). Second pass: re-evaluate borderline cases (cup level 7–9 at end of sequence) with T_fill=4 (higher precision for folded). This could improve the precision-recall tradeoff without changing the core architecture.

---

## Files

| File | Description |
|---|---|
| `inference_engine_v3.py` | v3 classifier with Hysteresis + Super-Hatch |
| `grid_search_v3.py` | 240-combo grid search script |
| `optimization_report_v3.csv` | Full 240-row results table |
| `best_config_v3.json` | Best configuration and metrics |
| `hatch_v3_analysis.png` | 4-panel comparison visualization |
| `FINDINGS_V2.md` | v2 findings (Consecutive Window Consensus) |
| `FINDINGS_V3.md` | This document |
