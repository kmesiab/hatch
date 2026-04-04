# Hatch

**Scale-Aware Hybrid Protein Disorder Classifier**

> A rule-based protein folding state classifier built on the Water-in-the-Cup analogy — disorder signals accumulate like water in a cup; a single ordered window opens the Hatch and resets the level entirely.

Forked from [`kmesiab/concept-model-experiment-protein-folding`](https://github.com/kmesiab/concept-model-experiment-protein-folding) as a v2 implementation of the Concept Model (4-Layer Matrix) framework.

Reference: https://kevinmesiab.substack.com/p/emergent-concept-modeling-a-paradigm

---

## The Hatch Algorithm

The core insight is that protein disorder is not a global property — it is a **local accumulation problem**. A single disordered window in an otherwise ordered sequence should not condemn the whole protein. But sustained, uncancelled disorder should.

```
entropy_level = 0

for each window w_i in sequence:
    score = features_meeting_folded_condition(w_i)   # out of 7

    if score >= score_threshold:
        entropy_level = 0        ← The Hatch opens: full forgiveness
    else:
        entropy_level += 1

    if entropy_level > K:
        return DISORDERED        ← Overflow

return FOLDED
```

**Parameters:**
| Parameter | Description | Search space |
|---|---|---|
| `W` | Window size (amino acids) | 20, 25, 30, 40 |
| `K` | Cup depth (overflow threshold) | 2, 3, 4, 5, 6 |
| `score_threshold` | Features a window must satisfy to open the Hatch | 4, 5, 6 |

---

## Architecture

```
hatch/
├── training_engine.py      ← Windowed fragmentation + local midpoint thresholds
├── inference_engine.py     ← Hatch state machine + evaluation
├── grid_search.py          ← 60-combo hyperparameter search → optimization_report.csv
├── visualize_overflow.py   ← 4 diagnostic plots
└── Concept Model Experiment - Protein Folding Predictions.ipynb  ← v1 baseline
```

### Key Design Decisions

- **Local thresholds, not global:** Thresholds are computed as midpoints between the *median* feature values of folded vs disordered *windows* at a given W. This is scale-aware — a W=20 threshold is different from a W=40 threshold.
- **Full forgiveness (v1):** A single passing window resets `entropy_level` to 0. This is the most forgiving variant. A partial drain variant (passing window reduces entropy by N instead of zeroing) is planned for v2 comparison.
- **Memory-efficient:** Windows are generated via Python generators — no window matrix is ever stored in RAM. Supports sequences of any length.
- **Speed constraint:** <50ms per sequence at inference time (enforced by `HatchClassifier.benchmark()`).

---

## Data Sources

- **Folded:** [RCSB PDB](https://www.rcsb.org/) — `pdb_chains.fasta` (15,000 chains, auto-downloaded)
- **Disordered:** [DisProt](https://disprot.org/) — `disprot_13000.fasta` (13,000 sequences, auto-downloaded)

---

## Features (7 biophysical)

| # | Feature | Folded tendency |
|---|---|---|
| 1 | Avg normalized hydrophobicity | Higher |
| 2 | Avg normalized flexibility | Lower |
| 3 | Avg H-bond potential (donors + acceptors) | Higher |
| 4 | Absolute net charge proportion | Lower |
| 5 | Shannon entropy of AA composition (normalized) | Lower |
| 6 | Proline frequency | Lower |
| 7 | Bulky hydrophobic frequency (W,C,F,Y,I,V,L) | Higher |

---

## Usage

### Install dependencies
```bash
pip install numpy pandas scikit-learn matplotlib requests
```

### Run the full pipeline
```bash
# 1. Train + grid search (downloads data automatically, ~30–60 min)
python3 grid_search.py

# 2. Visualize results
python3 visualize_overflow.py

# 3. Classify a single sequence
python3 inference_engine.py \
  --thresholds hatch_thresholds_W25.json \
  --sequence "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDG..." \
  --K 3 --score-threshold 5 --window-size 25
```

### Python API
```python
from training_engine import train
from inference_engine import HatchClassifier, evaluate

# Train
thresholds, train_means, meta = train(window_size=25)

# Classify
clf = HatchClassifier(thresholds, train_means, K=3, score_threshold=5, window_size=25)
label = clf.classify("MKTAYIAKQRQ...")   # 1=Folded, 0=Disordered

# Trace the state machine
trace = clf.trace("MKTAYIAKQRQ...")
# → {"positions": [...], "entropy_levels": [...], "hatch_events": [...], ...}

# Evaluate on test set
metrics = evaluate(clf, meta["test_sequences"])
print(f"F1 (Folded): {metrics['folded']['f1']:.2%}")
```

---

## Outputs

| File | Description |
|---|---|
| `hatch_thresholds_W{N}.json` | Trained thresholds for window size N |
| `optimization_report.csv` | Full 60-combo grid search results |
| `best_config.json` | Best hyperparameter configuration |
| `overflow_trace.png` | Entropy level curve for a single sequence |
| `grid_heatmap.png` | F1 heatmap over K × score_threshold per W |
| `f1_tradeoff.png` | F1 (Folded) vs F1 (Disordered) scatter |
| `feature_separation.png` | Feature distribution: folded vs disordered windows |

---

## Baseline Comparison

The v1 notebook achieves ~85% accuracy with a global feature classifier and a sliding window with failure cancellation. Hatch v2 targets improvement through:
- Scale-aware local thresholds (vs global midpoints)
- Full-forgiveness state machine (vs fixed failure count)
- Systematic hyperparameter optimization (vs manual tuning)

---

## Reference

If you use this code, please credit this repository and the original Concept Model framework:
> Mesiab, K. (2024). *Emergent Concept Modeling: A Paradigm Shift in AI*. [Substack](https://kevinmesiab.substack.com/p/emergent-concept-modeling-a-paradigm)

