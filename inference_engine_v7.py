"""
inference_engine_v7.py — Hatch v7: Global Feature Classifier (Production)

Architecture: Whole-protein global feature averages + k-of-7 threshold vote
              with Coordinate Descent calibrated thresholds.

Performance (5,680-sequence test set):
  Accuracy:       89.47%
  Mean F1:        89.41%
  F1 Folded:      90.21%
  F1 Disordered:  88.62%

vs. Sliding Window ceiling (v5):
  Mean F1:        75.40%
  Accuracy:       ~75%

The 14% gap is architectural: the 7 biophysical features are global
thermodynamic properties that are most discriminative when averaged over the
full sequence, not over 30-residue windows.

Usage:
    from inference_engine_v7 import HatchClassifierV7, load_v7_classifier

    clf = load_v7_classifier()
    result = clf.classify("MKVLWAALLVTFLAGCQA...")
    print(result)  # {'prediction': 'FOLDED', 'conditions_met': 6, 'confidence': 0.857}
"""

import math
import json
import time
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Amino acid property tables (identical to original notebook / global_classifier.py)
# ---------------------------------------------------------------------------
KD_HYDRO = {
    'A':  1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C':  2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I':  4.5,
    'L':  3.8, 'K': -3.9, 'M':  1.9, 'F':  2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V':  4.2
}
H_DONORS = {
    'A':0,'R':2,'N':2,'D':0,'C':0,'Q':2,'E':0,'G':0,'H':1,'I':0,
    'L':0,'K':1,'M':0,'F':0,'P':0,'S':1,'T':1,'W':1,'Y':1,'V':0
}
H_ACCEPTORS = {
    'A':0,'R':0,'N':2,'D':2,'C':1,'Q':2,'E':2,'G':0,'H':1,'I':0,
    'L':0,'K':0,'M':0,'F':0,'P':0,'S':1,'T':1,'W':0,'Y':1,'V':0
}
FLEXIBILITY = {
    'A': 0.357, 'R': 0.529, 'N': 0.463, 'D': 0.511, 'C': 0.346,
    'Q': 0.493, 'E': 0.497, 'G': 0.544, 'H': 0.323, 'I': 0.462,
    'L': 0.365, 'K': 0.466, 'M': 0.295, 'F': 0.314, 'P': 0.509,
    'S': 0.507, 'T': 0.444, 'W': 0.305, 'Y': 0.420, 'V': 0.386
}

CANONICAL_SET = set(KD_HYDRO.keys())
BULKY_HYDROPHOBICS = {'W', 'C', 'F', 'Y', 'I', 'V', 'L'}

FEATURE_NAMES = [
    "hydro_norm_avg",
    "flex_norm_avg",
    "h_bond_potential_avg",
    "abs_net_charge_prop",
    "shannon_entropy",
    "freq_proline",
    "freq_bulky_hydrophobics",
]

# Pre-computed per-AA lookup
_AA_PROPS = {
    aa: {
        'hydro_norm': (KD_HYDRO[aa] + 4.5) / 9.0,
        'flexibility': FLEXIBILITY[aa],
        'h_donors': H_DONORS[aa],
        'h_acceptors': H_ACCEPTORS[aa],
    }
    for aa in CANONICAL_SET
}

# CD-calibrated thresholds (from global_cd_optimizer.py, converged in 2 passes)
_DEFAULT_THRESHOLDS = {
    "hydro_norm_avg":         0.4030,
    "flex_norm_avg":          0.8345,
    "h_bond_potential_avg":   1.1277,
    "abs_net_charge_prop":    0.0465,
    "shannon_entropy":        3.8419,
    "freq_proline":           0.0532,
    "freq_bulky_hydrophobics": 0.2607,
}

# Direction: True = folded proteins score higher than disordered
_DEFAULT_FOLDED_IS_HIGH = {
    "hydro_norm_avg":          True,
    "flex_norm_avg":           False,
    "h_bond_potential_avg":    False,
    "abs_net_charge_prop":     False,
    "shannon_entropy":         True,
    "freq_proline":            False,
    "freq_bulky_hydrophobics": True,
}

_DEFAULT_K = 5


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def _compute_global_features(seq: str) -> np.ndarray:
    """Compute the 7 global biophysical features for a full protein sequence."""
    canonical = "".join(aa for aa in seq if aa in CANONICAL_SET)
    if not canonical:
        return np.zeros(7)

    n = len(canonical)
    comp = {aa: 0 for aa in CANONICAL_SET}
    for aa in canonical:
        comp[aa] += 1
    for aa in comp:
        comp[aa] /= n

    hydro_sum = flex_sum = hbond_sum = 0.0
    for aa in canonical:
        p = _AA_PROPS[aa]
        hydro_sum += p['hydro_norm']
        flex_sum  += p['flexibility'] / 0.544
        hbond_sum += p['h_donors'] + p['h_acceptors']

    net_charge = abs(
        (comp.get('R', 0) + comp.get('K', 0)) -
        (comp.get('D', 0) + comp.get('E', 0))
    )

    entropy = 0.0
    for f in comp.values():
        if f > 0:
            entropy -= f * math.log2(f)

    return np.array([
        hydro_sum / n,
        flex_sum  / n,
        hbond_sum / n,
        net_charge,
        entropy,
        comp.get('P', 0),
        sum(comp.get(aa, 0) for aa in BULKY_HYDROPHOBICS),
    ])


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class HatchClassifierV7:
    """
    Hatch v7: Global Feature Classifier with CD-calibrated thresholds.

    A protein is predicted FOLDED if it meets >= k_threshold of the 7
    biophysical conditions. Each condition tests whether the global feature
    value is on the folded side of its CD-calibrated threshold.

    O(n) time complexity. No training required at inference time.
    """

    def __init__(
        self,
        thresholds: dict = None,
        folded_is_high: dict = None,
        k_threshold: int = None,
    ):
        self.thresholds    = thresholds    or _DEFAULT_THRESHOLDS
        self.folded_is_high = folded_is_high or _DEFAULT_FOLDED_IS_HIGH
        self.k_threshold   = k_threshold   if k_threshold is not None else _DEFAULT_K

    def _count_conditions(self, features: np.ndarray) -> int:
        count = 0
        for i, feat in enumerate(FEATURE_NAMES):
            t = self.thresholds[feat]
            if self.folded_is_high[feat]:
                if features[i] >= t:
                    count += 1
            else:
                if features[i] <= t:
                    count += 1
        return count

    def classify(self, seq: str) -> dict:
        """
        Classify a protein sequence.

        Returns:
            dict with keys:
              prediction   : 'FOLDED' or 'DISORDERED'
              conditions_met: int 0–7
              confidence   : float (conditions_met / 7)
              features     : dict of feature name → value
        """
        t0 = time.perf_counter()
        features = _compute_global_features(seq)
        n_met = self._count_conditions(features)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return {
            'prediction':     'FOLDED' if n_met >= self.k_threshold else 'DISORDERED',
            'conditions_met': n_met,
            'confidence':     n_met / 7,
            'features':       dict(zip(FEATURE_NAMES, features.tolist())),
            'elapsed_ms':     round(elapsed_ms, 3),
        }

    def benchmark(self, seq: str, n: int = 100) -> float:
        """Return mean inference time in ms over n runs."""
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            _compute_global_features(seq)
            times.append((time.perf_counter() - t0) * 1000)
        return float(np.mean(times))


def load_v7_classifier(thresholds_file: str = None) -> HatchClassifierV7:
    """
    Load a HatchClassifierV7.

    If thresholds_file is provided, loads thresholds from that JSON file.
    Otherwise uses the hardcoded CD-calibrated defaults.
    """
    if thresholds_file:
        with open(thresholds_file) as f:
            data = json.load(f)
        return HatchClassifierV7(
            thresholds=data['midpoints'],
            folded_is_high=data['folded_is_high'],
            k_threshold=data.get('k_threshold', _DEFAULT_K),
        )
    return HatchClassifierV7()


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    clf = load_v7_classifier()

    test_proteins = [
        ("Hemoglobin alpha (FOLDED)",
         "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"),
        ("Lysozyme (FOLDED)",
         "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV"),
        ("Ubiquitin (FOLDED)",
         "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"),
        ("p53 TAD (DISORDERED)",
         "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYPQGLNGTVNLFGRNSFEVRAVAIHHQSSLDSSP"),
        ("Tau repeat domain (DISORDERED)",
         "GKVQIINKKLDLSNVQSKCGSKDNIKHVPGGGSVQIVYKPVDLSKVTSKCGSLGNIHHKPGGGQVEVKSEKLDFKDRVQSKIGSLDNITHVPGGGNKKIETHKLTFRENAKAKTDHGAEIVYKSPVVSGDTSPRHLSNVSSTGSIDMVDSPQLATLADEVSASLAKQGL"),
        ("Alpha-synuclein (DISORDERED)",
         "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"),
    ]

    print("=" * 65)
    print("Hatch v7 — Global Classifier Smoke Test")
    print(f"k_threshold={clf.k_threshold}, CD-calibrated thresholds")
    print("=" * 65)

    for name, seq in test_proteins:
        result = clf.classify(seq)
        icon = "✓" if (
            ("FOLDED" in name and result['prediction'] == 'FOLDED') or
            ("DISORDERED" in name and result['prediction'] == 'DISORDERED')
        ) else "✗"
        print(f"\n{icon} {name}")
        print(f"  Prediction:     {result['prediction']}")
        print(f"  Conditions met: {result['conditions_met']}/7  "
              f"(confidence={result['confidence']:.2f})")
        print(f"  Elapsed:        {result['elapsed_ms']:.3f} ms")
        print(f"  Features:")
        for feat, val in result['features'].items():
            t = clf.thresholds[feat]
            hi = clf.folded_is_high[feat]
            passes = (val >= t) if hi else (val <= t)
            mark = "✓" if passes else "✗"
            print(f"    {mark} {feat:30s} = {val:.4f}  (threshold={t:.4f})")

    # Benchmark
    bench_seq = test_proteins[0][1]
    mean_ms = clf.benchmark(bench_seq, n=200)
    print(f"\nBenchmark (200 runs, len={len(bench_seq)}): {mean_ms:.3f} ms/sequence")
    print(f"Speed constraint (<50ms): {'PASS' if mean_ms < 50 else 'FAIL'}")
