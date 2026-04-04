# LinkedIn Post — Hatch v7

---

We built a protein disorder classifier that hits **89.47% accuracy**.

No neural network. No GPU. No training database. No sequence alignment.

Seven biophysical features. Seven thresholds. Pure arithmetic. **0.052 milliseconds per sequence.**

---

Here's what we actually did — and what we found.

**The starting point:** A sliding window "cup" model. Disorder signals accumulate like water in a cup. When the cup overflows, the protein is disordered. Simple, interpretable, O(n). The first version hit 35.2% mean F1 — a coin flip.

**Six versions of controlled experiments later**, we had learned something real:

The dominant signal in protein disorder prediction is **Bulky Hydrophobic Frequency** — the fraction of residues that are W, C, F, Y, I, V, or L. AUC=0.838 on 794,870 training windows. Not Shannon entropy. Not H-bond potential. The Hydrophobic Core. Disordered proteins cannot maintain a dense hydrophobic core because it requires stable tertiary structure. We measured this from first principles and got the same answer the structural biology literature has been pointing at for 30 years.

We also found the **Biophysical Information Horizon**: the sliding window approach has a hard ceiling at ~75% mean F1 for this feature set. Not because of tuning failures — because the 7 features are macroscopic thermodynamic properties. At a 30-residue window, a single charged residue can dominate the net charge signal. A single proline-rich turn can spike the proline frequency. The signal is global. The window is local. The Uversky charge-hydrophobicity ratio — which achieves AUC=0.85–0.90 at the full-sequence level in the literature — scored AUC=0.57 at W=30. Scale mismatch.

The fix was architectural, not parametric. Computing the 7 features over the **entire protein sequence** instead of 30-residue windows produced a **+14% jump** from 75.4% to 89.4% mean F1. Then Coordinate Descent calibrated the 7 thresholds and converged in 2 passes — half the passes needed for the window classifier, because the full-sequence averaging had already removed the inter-feature correlations.

The most striking result from the CD run: **the dominant feature needed zero calibration**. Bulky Hydrophobic Frequency threshold did not move at all. The midpoint between the folded and disordered medians was already the optimal decision boundary. The physics was right. We just needed to measure it carefully enough to see it.

---

The human proteome — ~20,000 proteins — completes in under **2 seconds** on a single CPU thread.

The full experiment record (v1–v7, every hypothesis, every result, every failure) is documented and open source.

→ github.com/kmesiab/hatch

---

What's next: a hybrid architecture that uses the global classifier as the primary signal and invokes the sliding window only for the ~8% of sequences where the global vote is ambiguous (3/7 or 4/7). The target is 91%+.

But first — we document what we found.

#proteomics #bioinformatics #machinelearning #computationalbiology #openscience
