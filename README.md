# Hatch: A Biophysical Sliding Window Disorder Classifier

> Disorder signals accumulate like water in a cup. Sustained, uncancelled disorder overflows it. Pure biophysics — no neural network, no sequence alignment, no training database.

Forked from [`kmesiab/concept-model-experiment-protein-folding`](https://github.com/kmesiab/concept-model-experiment-protein-folding) as a v2 implementation of the Concept Model (4-Layer Matrix) framework.

Reference: https://kevinmesiab.substack.com/p/emergent-concept-modeling-a-paradigm

---

## Experimental Record

Six sliding window architectures were tested (v1–v6). The experiments are fully documented:

| Document | Description |
|---|---|
| **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** | Full experiment index with summary table and key findings |
| [docs/EXP_V1.md](docs/EXP_V1.md) | v1: Full-Forgiveness baseline — the "Entropy Eraser" failure mode |
| [docs/EXP_V2.md](docs/EXP_V2.md) | v2: Consecutive Window Consensus Drain — +26.4% disordered F1 |
| [docs/EXP_V3.md](docs/EXP_V3.md) | v3: Hysteresis Asymmetric Thresholds — the Hydraulic Phase Transition |
| [docs/EXP_V4.md](docs/EXP_V4.md) | v4: AUC-Weighted Feature Scoring — Bulky Hydrophobic is dominant |
| [docs/EXP_V5.md](docs/EXP_V5.md) | v5: Coordinate Descent Calibration — plateau entry at 75.4% |
| [docs/EXP_V6.md](docs/EXP_V6.md) | v6: Multi-Scale Ensemble + Uversky Ratio — plateau confirmed |
| **[docs/ROADMAP.md](docs/ROADMAP.md)** | v7+ plan: Global classifier + Coordinate Descent |

### Performance Progression

| Version | Mean F1 | F1 Folded | F1 Disordered |
|---|---|---|---|
| v1 (baseline) | 35.2% | 34.9% | 35.5% |
| v2 | 46.9% | 31.8% | 61.9% |
| v3 | 65.2% | 64.3% | 66.2% |
| v4 | 70.0% | 73.9% | 66.1% |
| **v5 (best)** | **75.4%** | **77.0%** | **73.8%** |
| v6 | 75.4% | 77.0% | 73.8% |

The sliding window approach plateaued at **75.4% mean F1**. The global feature classifier (original notebook) achieves **85% accuracy**. The gap is architectural — see [docs/EXP_V6.md](docs/EXP_V6.md) for the full analysis.

---

## The Hatch Algorithm

The core insight is that protein disorder is not a global property — it is a **local accumulation problem**. A single disordered window in an otherwise ordered sequence should not condemn the whole protein. But sustained, uncancelled disorder should.

**v5 state machine (current best):**

```python
cup_level = 0
consecutive_ordered = 0
for each window w_i:
    score_w = Σ(auc_weight_i × condition_i_met)   # AUC-weighted float
    if score_w >= max_score:                        # Super-Hatch: perfect window
        cup_level = 0
        consecutive_ordered = 0
    elif score_w < T_fill:                          # Clog: disorder evidence
        cup_level += 1
        consecutive_ordered = 0
    elif score_w >= T_drain:                        # Potential drain
        consecutive_ordered += 1
        if consecutive_ordered == N:
            cup_level = max(0, cup_level - D)
            consecutive_ordered = 0
    if cup_level >= K:
        return DISORDERED
return FOLDED
```

**Best parameters:** W=30, K=15, T_fill=1.5, T_drain=0.8, N=2, D=5, SH=True

**v1 (original) state machine** — documented for reference:

```
entropy_level = 0
for each window w_i:
    score = count(features meeting folded condition)   # 0–7
    if score >= score_threshold:
        entropy_level = 0        # Full forgiveness — the Entropy Eraser
    else:
        entropy_level += 1
    if entropy_level > K:
        return DISORDERED
return FOLDED
```

---

## Architecture

```
hatch/
├── training_engine.py              ← Windowed fragmentation + local midpoint thresholds
├── inference_engine.py             ← v1: Full-Forgiveness state machine
├── inference_engine_v2.py          ← v2: Consecutive Window Consensus Drain
├── inference_engine_v3.py          ← v3: Hysteresis + Super-Hatch
├── inference_engine_v4.py          ← v4: AUC-Weighted Feature Scoring
├── inference_engine_v5.py          ← v5: Coordinate Descent Calibrated (BEST)
├── inference_engine_v6.py          ← v6: Multi-Scale Ensemble (no improvement)
├── feature_importance_scan.py      ← Per-feature AUC scan on 794,870 windows
├── feature_threshold_optimizer.py  ← Coordinate Descent optimizer
├── optimized_thresholds_v5.json    ← CD-optimized per-feature thresholds
├── docs/
│   ├── EXPERIMENTS.md              ← Experiment index
│   ├── EXP_V1.md → EXP_V6.md      ← Per-version experiment docs
│   └── ROADMAP.md                  ← v7+ plan
└── Concept Model Experiment - Protein Folding Predictions.ipynb  ← Original (85% global)
```

### Key Design Decisions

- **Local thresholds, not global:** Thresholds are computed as midpoints between the *median* feature values of folded vs disordered *windows* at a given W. This is scale-aware — a W=20 threshold is different from a W=40 threshold.
- **Consensus drain (v2+):** A single passing window does not reset the cup. N consecutive passing windows are required to drain by D units. This preserves disorder memory across short ordered patches.
- **AUC-weighted scoring (v4+):** Features are weighted by their discriminative power (AUC on training windows). Bulky Hydrophobic (AUC=0.838) has 3.5× the weight of H-Bond Potential (AUC=0.598).
- **Memory-efficient:** Windows are generated via Python generators — no window matrix is ever stored in RAM. Supports sequences of any length.
- **Speed constraint:** <50ms per sequence at inference time.

---

## Data Sources

- **Folded:** [RCSB PDB](https://www.rcsb.org/) — `pdb_chains.fasta` (15,000 chains, auto-downloaded)
- **Disordered:** [DisProt](https://disprot.org/) — `disprot_13000.fasta` (13,000 sequences, auto-downloaded)

---

## Features (7 biophysical)

| # | Feature | Folded tendency | Window AUC |
|---|---|---|---|
| 1 | Avg normalized hydrophobicity | Higher | 0.764 |
| 2 | Avg normalized flexibility | Lower | 0.778 |
| 3 | Avg H-bond potential (donors + acceptors) | Lower | 0.598 |
| 4 | Absolute net charge proportion | Lower | 0.599 |
| 5 | Shannon entropy of AA composition (normalized) | Higher | 0.785 |
| 6 | Proline frequency | Lower | 0.617 |
| 7 | Bulky hydrophobic frequency (W,C,F,Y,I,V,L) | Higher | **0.838** |

AUC measured on 794,870 training windows (646,623 folded, 148,247 disordered). See [docs/EXP_V4.md](docs/EXP_V4.md) for the full feature importance analysis.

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

## Comparison with Global Classifier

The original notebook achieves **85% accuracy** with a global feature classifier (whole-protein feature averages, k=5 threshold vote). The sliding window approach plateaued at **75.4% mean F1** after 6 versions of architectural improvement.

The gap is not a tuning failure — it is structural. The 7 biophysical features are global thermodynamic properties that are most discriminative when averaged over the full sequence. At W=30, they are noisy samples of a global quantity. See [docs/EXP_V6.md](docs/EXP_V6.md) for the full analysis.

The next step is to apply the Coordinate Descent calibration (developed in v5) to the global classifier. See [docs/ROADMAP.md](docs/ROADMAP.md).

---

## Reference

If you use this code, please credit this repository and the original Concept Model framework:
> Mesiab, K. (2024). *Emergent Concept Modeling: A Paradigm Shift in AI*. [Substack](https://kevinmesiab.substack.com/p/emergent-concept-modeling-a-paradigm)

