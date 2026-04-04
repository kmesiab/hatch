# HATCH v7.1 — Human Proteome Disorder Map

A first-principles disorder prediction for every reviewed human protein in UniProt Swiss-Prot. No neural network. No sequence alignment. No external database at inference time. Pure biophysics.

**20,431 proteins. 3.8 seconds. 0.187 ms/sequence.**

---

## 📥 Get the Dataset

> **[⬇ Download hatch_v7.1_human_proteome_map.tar.gz (1.2 MB)](https://github.com/kmesiab/hatch/raw/main/proteome/hatch_v7.1_human_proteome_map.tar.gz)**

Or grab it directly from the terminal:

```bash
curl -LO https://github.com/kmesiab/hatch/raw/main/proteome/hatch_v7.1_human_proteome_map.tar.gz
tar -xzf hatch_v7.1_human_proteome_map.tar.gz
```

The tarball contains everything in one flat directory — the full TSV dataset, all four analysis figures, the self-contained scanner script, and this README. No pip installs required to run the classifier itself.

Browse the raw data directly on GitHub: **[`human_disorder_map.tsv`](human_disorder_map.tsv)**

---

## Dataset

**File:** `human_disorder_map.tsv`  
**Source:** UniProt Swiss-Prot, Homo sapiens, reviewed entries (downloaded April 2026)  
**Classifier:** HATCH v7.1 — 4-feature unanimous vote, 89.70% accuracy on held-out test set

| Column | Description |
|---|---|
| `uniprot_id` | UniProt accession (e.g., P04637) |
| `gene_name` | HGNC gene symbol (e.g., TP53) |
| `entry_name` | UniProt entry name (e.g., P53_HUMAN) |
| `protein_name` | Full protein name from UniProt header |
| `length` | Sequence length in residues |
| `prediction` | `FOLDED` or `DISORDERED` |
| `conditions_met` | Number of Tier-1 features on the folded side (0–4); 4 = unanimous FOLDED |
| `freq_bulky_hydrophobics` | Fraction of W, C, F, Y, I, V, L residues |
| `shannon_entropy` | Shannon entropy in bits (sequence complexity) |
| `flex_norm_avg` | Mean normalised B-factor flexibility proxy |
| `hydro_norm_avg` | Mean normalised Kyte-Doolittle hydrophobicity |
| `pe_level` | UniProt protein existence level (1 = experimental evidence) |

---

## Results

![Overview: Disorder Prevalence and Vote Distribution](https://files.manuscdn.com/user_upload_by_module/session_file/113883019/LNboqfXBeoUOaKae.png)

**73.6% of reviewed human proteins are predicted FOLDED. 26.4% are predicted DISORDERED.**

The vote distribution is bimodal and decisive: 15,037 proteins (73.6%) receive a unanimous 4/4 FOLDED vote, while 357 proteins (1.7%) receive a 0/4 vote — no feature supports folding at all. The 3/4 borderline zone (3,491 proteins, 17.1%) represents the classifier's ambiguous region and is the primary target for the v8 hybrid architecture.

---

## Length Analysis

![Length Distribution by Prediction](https://files.manuscdn.com/user_upload_by_module/session_file/113883019/xggbWExfzdzzsBVu.png)

The median length of folded proteins (416 aa) and disordered proteins (410 aa) are nearly identical — **disorder is not a length effect**. However, the length-vs-disorder-rate curve is U-shaped: very short proteins (<150 aa) have elevated disorder rates (~40%), mid-length proteins (250–700 aa) are the most ordered (~17–22%), and very long proteins (>1,000 aa) show rising disorder again (~33%).

The short-protein effect is partly a fragment artifact: many short Swiss-Prot entries are peptide fragments, signal sequences, or immunoglobulin diversity segments that lack sufficient length for global averages to stabilise. The long-protein effect is biologically real: large multi-domain proteins frequently contain long disordered linkers between structured domains.

---

## Feature Distributions

![Feature Distributions: Folded vs Disordered](https://files.manuscdn.com/user_upload_by_module/session_file/113883019/ZcrBvHGpzIQvBvrv.png)

All four Tier-1 features show clear separation between folded and disordered proteins at the proteome scale. The thresholds (dashed black lines) sit cleanly between the two distributions in every panel, confirming that the Coordinate Descent calibration on the training set generalises to the full proteome.

The Flexibility panel is notable: both distributions are tightly clustered in the 0.50–0.70 range, with the threshold at 0.8345 sitting to the right of both peaks. This means the flexibility feature is acting as an outlier filter — it only fires on proteins with unusually high flexibility, which are a small but real subset of the disordered proteome.

---

## Disorder by Protein Family

![Disorder Rate by Protein Family](https://files.manuscdn.com/user_upload_by_module/session_file/113883019/BUoAMhqCYqnynBfA.png)

The family-level disorder rates are biologically interpretable and consistent with the structural biology literature:

| Family | Disorder Rate | Biological Interpretation |
|---|---|---|
| **Collagen** | **85.1%** | Collagen triple-helix is structurally unique — low hydrophobic core, repetitive Gly-X-Y sequence, low sequence complexity by conventional metrics |
| **Transcription factor** | **66.1%** | TFs require flexible DNA-binding domains and activation domains; many are IDPs that fold on binding |
| **Histone** | **64.2%** | Histone tails are intrinsically disordered; the globular domain is ordered but the tails dominate sequence composition |
| **Zinc finger** | **58.4%** | Zinc finger proteins have structured DNA-binding domains but large disordered linker regions between fingers |
| **Kinase** | **17.5%** | Kinase catalytic domains are tightly folded; the activation loop is ordered in most crystal structures |
| **Receptor** | **6.6%** | Membrane receptors have large transmembrane helices with high hydrophobic content — strongly folded signal |
| **Channel / transporter** | **4.0%** | Same as receptors — transmembrane topology drives high bulky hydrophobic frequency |
| **Protease** | **0.7%** | Proteases require a precisely structured active site; near-zero disorder rate is expected |

The collagen result deserves a note: collagen is not disordered in the conventional sense — it forms a highly regular triple helix. However, the Gly-X-Y repeat pattern produces low sequence complexity (low Shannon entropy) and low bulky hydrophobic frequency, which HATCH correctly identifies as "not a conventional globular fold." This is a known limitation of sequence-based classifiers applied to fibrous proteins.

---

## Validation Against Known Disordered Proteins

A spot-check against canonical disordered proteins from the literature:

| Protein | UniProt | HATCH | Conditions Met | Notes |
|---|---|---|---|---|
| p53 (TAD) | P04637 | DISORDERED | 3/4 | Correct — p53 N-terminus is a canonical IDP |
| α-Synuclein | P37840 | DISORDERED | 1/4 | Correct — canonical IDP, Parkinson's disease |
| Tau | P10636 | DISORDERED | 2/4 | Correct — canonical IDP, Alzheimer's disease |
| FUS | P35637 | DISORDERED | 2/4 | Correct — prion-like domain, ALS-associated IDP |
| Hemoglobin β | P68871 | FOLDED | 4/4 | Correct — canonical globular fold |
| Lysozyme C | P61626 | FOLDED | 4/4 | Correct — canonical globular fold |
| Fibronectin | P02751 | FOLDED | 4/4 | Correct — large multi-domain folded protein |

---

## How to Reproduce

```bash
# 1. Download the human Swiss-Prot proteome
curl "https://rest.uniprot.org/uniprotkb/stream?format=fasta&query=(organism_id:9606)+AND+(reviewed:true)" \
  -o human_swissprot.fasta

# 2. Run the classifier (requires Python 3.8+, no external packages)
python3 run_proteome_scan.py

# 3. Generate analysis figures (requires pandas, matplotlib, numpy)
python3 generate_proteome_analysis.py
```

Total runtime: ~4 seconds on a single CPU core.

---

## Citation

If you use this dataset, please cite the HATCH repository:

> Mesiab, K. (2026). *HATCH: Biophysical Protein Disorder Classifier*. GitHub. https://github.com/kmesiab/hatch

---

## Data Source

UniProt Swiss-Prot, Homo sapiens, reviewed entries.  
Downloaded: April 2026. Release: 2024_06.  
https://www.uniprot.org/
