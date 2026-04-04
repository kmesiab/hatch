"""
training_engine.py — Hatch Classifier (v2)
===========================================
Scale-aware training: fragments sequences into overlapping windows,
computes the 7 biophysical features per window, then calculates local
decision thresholds (midpoints) between the folded and disordered
window populations.

Key design constraints:
  - NO global thresholds (theta_global is never used for window judgment)
  - Memory-efficient: windows are generated via a generator, never stored all at once
  - Data is auto-downloaded from PDB / DisProt if FASTA files are absent

Usage:
    from training_engine import train
    thresholds, train_means, meta = train(window_size=25)
"""

import os
import math
import gzip
import json
import random
import urllib.request
from collections import defaultdict
from typing import Generator, Tuple, Dict, List

import numpy as np

# ─── Amino Acid Property Tables (from original notebook) ──────────────────────

KD_HYDRO = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5,
    'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9,
    'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9,
    'Y': -1.3, 'V': 4.2,
}
CHARGE = {
    'A': 0, 'R': 1, 'N': 0, 'D': -1, 'C': 0, 'Q': 0, 'E': -1,
    'G': 0, 'H': 0.1, 'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0,
    'P': 0, 'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0,
}
H_DONORS = {
    'A': 1, 'R': 5, 'N': 3, 'D': 1, 'C': 2, 'Q': 3, 'E': 1, 'G': 1,
    'H': 3, 'I': 1, 'L': 1, 'K': 3, 'M': 1, 'F': 1, 'P': 0, 'S': 2,
    'T': 2, 'W': 2, 'Y': 2, 'V': 1,
}
H_ACCEPTORS = {
    'A': 1, 'R': 2, 'N': 3, 'D': 3, 'C': 1, 'Q': 3, 'E': 3, 'G': 1,
    'H': 2, 'I': 1, 'L': 1, 'K': 1, 'M': 2, 'F': 1, 'P': 1, 'S': 2,
    'T': 2, 'W': 1, 'Y': 2, 'V': 1,
}
FLEXIBILITY = {
    'A': 0.360, 'R': 0.530, 'N': 0.460, 'D': 0.510, 'C': 0.350, 'Q': 0.490,
    'E': 0.500, 'G': 0.544, 'H': 0.320, 'I': 0.462, 'L': 0.365, 'K': 0.466,
    'M': 0.295, 'F': 0.314, 'P': 0.509, 'S': 0.507, 'T': 0.444, 'W': 0.305,
    'Y': 0.420, 'V': 0.386,
}
SIDECHAIN_VOL = {
    'A': 67.0, 'R': 148.0, 'N': 96.0, 'D': 91.0, 'C': 86.0, 'Q': 114.0,
    'E': 109.0, 'G': 48.0, 'H': 118.0, 'I': 124.0, 'L': 124.0, 'K': 135.0,
    'M': 124.0, 'F': 135.0, 'P': 90.0, 'S': 73.0, 'T': 93.0, 'W': 163.0,
    'Y': 141.0, 'V': 105.0,
}

CANONICAL = set(KD_HYDRO.keys())
BULKY_HYDROPHOBIC = set('WCFYIVL')

# ─── Data Download ─────────────────────────────────────────────────────────────

# Correct working URLs (ftp.wwpdb.org is DNS-blocked in some environments)
PDB_SEQRES_URL = "https://files.rcsb.org/pub/pdb/derived_data/pdb_seqres.txt.gz"
DISPROT_FASTA_URL = "https://disprot.org/api/search?release=current&show_ambiguous=true&show_obsolete=false&format=fasta"

# Local file names — pdb_seqres.txt is the raw PDB file (protein+DNA/RNA)
# pdb_chains.fasta is the filtered protein-only version we produce
PDB_SEQRES_FILE = "pdb_seqres.txt"
PDB_FASTA_FILE = "pdb_chains.fasta"
DISPROT_FASTA_FILE = "disprot_13000.fasta"


def _download_if_missing():
    """Download PDB and DisProt FASTA files if not present. Uses curl as primary
    downloader (more reliable in restricted network environments than urllib)."""
    import subprocess

    # ── PDB ──
    if not os.path.exists(PDB_FASTA_FILE):
        if not os.path.exists(PDB_SEQRES_FILE):
            print(f"Downloading PDB seqres to {PDB_SEQRES_FILE} ...")
            gz_path = PDB_SEQRES_FILE + ".gz"
            ret = subprocess.run(
                ["curl", "-L", "--max-time", "600", "-o", gz_path, PDB_SEQRES_URL],
                capture_output=True
            )
            if ret.returncode != 0 or not os.path.exists(gz_path):
                raise RuntimeError(f"PDB download failed: {ret.stderr.decode()[:200]}")
            with gzip.open(gz_path, 'rt') as gz_in, open(PDB_SEQRES_FILE, 'w') as out:
                out.write(gz_in.read())
            os.remove(gz_path)
            print(f"  → {PDB_SEQRES_FILE} written.")

        # Filter protein-only chains from the raw seqres file
        print(f"Filtering protein chains → {PDB_FASTA_FILE} ...")
        _filter_pdb_proteins(PDB_SEQRES_FILE, PDB_FASTA_FILE)
        print(f"  → {PDB_FASTA_FILE} written.")

    # ── DisProt ──
    if not os.path.exists(DISPROT_FASTA_FILE):
        print(f"Downloading DisProt sequences to {DISPROT_FASTA_FILE} ...")
        ret = subprocess.run(
            ["curl", "-L", "--max-time", "120", "-o", DISPROT_FASTA_FILE, DISPROT_FASTA_URL],
            capture_output=True
        )
        if ret.returncode != 0:
            raise RuntimeError(f"DisProt download failed: {ret.stderr.decode()[:200]}")
        print(f"  → {DISPROT_FASTA_FILE} written.")


def _filter_pdb_proteins(seqres_file: str, out_fasta: str, max_seqs: int = 15000):
    """Extract protein-only chains from pdb_seqres.txt (filters out DNA/RNA entries)."""
    written = 0
    with open(seqres_file) as fin, open(out_fasta, 'w') as fout:
        header, seq = None, []
        for line in fin:
            line = line.strip()
            if line.startswith('>'):
                if header and seq:
                    s = ''.join(seq)
                    if set(s) <= CANONICAL and len(s) >= 30:
                        fout.write(f"{header}\n{s}\n")
                        written += 1
                        if written >= max_seqs:
                            break
                # Only keep protein entries (mol:protein in header)
                header = line if 'mol:protein' in line else None
                seq = []
            elif header:
                seq.append(line)
        # flush last record
        if header and seq and written < max_seqs:
            s = ''.join(seq)
            if set(s) <= CANONICAL and len(s) >= 30:
                fout.write(f"{header}\n{s}\n")
    print(f"  Filtered {written} protein chains from PDB seqres.")


# ─── FASTA Loading ─────────────────────────────────────────────────────────────

def _load_fasta(filepath: str, label: int, max_seqs: int = None) -> List[Dict]:
    """Load sequences from a FASTA file with a given label (1=folded, 0=disordered)."""
    records = []
    try:
        with open(filepath) as f:
            header, seq = None, []
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if header and seq:
                        s = "".join(seq)
                        if set(s) <= CANONICAL:
                            records.append({"sequence": s, "label": label, "header": header})
                            if max_seqs and len(records) >= max_seqs:
                                return records
                    header, seq = line, []
                else:
                    seq.append(line)
            if header and seq:
                s = "".join(seq)
                if set(s) <= CANONICAL:
                    records.append({"sequence": s, "label": label, "header": header})
    except FileNotFoundError:
        print(f"  Warning: {filepath} not found.")
    return records


# ─── Feature Computation ───────────────────────────────────────────────────────

def compute_features(sequence: str) -> np.ndarray:
    """
    Compute the 7 biophysical features for a sequence or window.
    Returns a numpy array of length 7.
    Features:
      0: avg normalized hydrophobicity
      1: avg normalized flexibility
      2: avg H-bond potential (donors + acceptors)
      3: absolute net charge proportion
      4: Shannon entropy of AA composition
      5: proline frequency
      6: bulky hydrophobic frequency
    """
    valid = [aa for aa in sequence if aa in CANONICAL]
    n = len(valid)
    if n == 0:
        return np.zeros(7)

    # Composition
    comp: Dict[str, float] = defaultdict(float)
    for aa in valid:
        comp[aa] += 1.0 / n

    # Feature 0: avg hydrophobicity (normalized to [0,1])
    hydro = sum((KD_HYDRO[aa] + 4.5) / 9.0 for aa in valid) / n

    # Feature 1: avg flexibility (normalized by max 0.544)
    flex = sum(FLEXIBILITY[aa] / 0.544 for aa in valid) / n

    # Feature 2: avg H-bond potential
    hbond = sum(H_DONORS[aa] + H_ACCEPTORS[aa] for aa in valid) / n

    # Feature 3: absolute net charge proportion
    net_charge = abs(
        sum(CHARGE[aa] for aa in valid) / n
    )

    # Feature 4: Shannon entropy
    entropy = 0.0
    for freq in comp.values():
        if freq > 0:
            entropy -= freq * math.log2(freq)
    # Normalize to [0,1] by max possible entropy for 20 AAs = log2(20)
    entropy /= math.log2(20)

    # Feature 5: proline frequency
    pro_freq = comp.get('P', 0.0)

    # Feature 6: bulky hydrophobic frequency
    bulky_freq = sum(comp.get(aa, 0.0) for aa in BULKY_HYDROPHOBIC)

    return np.array([hydro, flex, hbond, net_charge, entropy, pro_freq, bulky_freq])


# ─── Window Generator (memory-efficient) ──────────────────────────────────────

def window_generator(sequence: str, window_size: int, step: int = 1) -> Generator[str, None, None]:
    """Yield overlapping windows of a sequence without storing them all in RAM."""
    canonical = "".join(aa for aa in sequence if aa in CANONICAL)
    for i in range(0, len(canonical) - window_size + 1, step):
        yield canonical[i: i + window_size]


# ─── Training ─────────────────────────────────────────────────────────────────

def train(
    window_size: int = 25,
    step: int = 1,
    train_split: float = 0.8,
    max_pdb: int = 15000,
    max_disprot: int = 13000,
    seed: int = 42,
    cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Train the Hatch classifier.

    Returns:
        thresholds  : np.ndarray shape (7,) — local midpoint per feature
        train_means : np.ndarray shape (7,) — mean feature values for folded windows
                      (used to determine which direction is "folded" for each feature)
        meta        : dict with split sizes, feature names, window_size
    """
    import sys

    # ── Cache check: if thresholds already exist for this W, load them ──────────
    cache_path = f"hatch_thresholds_W{window_size}.json"
    if cache and os.path.exists(cache_path):
        print(f"[Hatch Training] Cache hit: loading W={window_size} thresholds from {cache_path}", flush=True)
        thresholds, train_means, meta_saved = load_thresholds(cache_path)
        # Rebuild test sequences (not stored in cache file — re-load and re-split)
        _download_if_missing()
        random.seed(seed)
        np.random.seed(seed)
        pdb_seqs = _load_fasta(PDB_FASTA_FILE, label=1, max_seqs=max_pdb)
        dis_seqs = _load_fasta(DISPROT_FASTA_FILE, label=0, max_seqs=max_disprot)
        all_seqs = pdb_seqs + dis_seqs
        random.shuffle(all_seqs)
        split_idx = int(len(all_seqs) * train_split)
        test_seqs = all_seqs[split_idx:]
        meta_saved["test_sequences"] = test_seqs
        print(f"  Rebuilt test set: {len(test_seqs)} sequences", flush=True)
        return thresholds, train_means, meta_saved

    _download_if_missing()

    random.seed(seed)
    np.random.seed(seed)

    print(f"\n[Hatch Training] window_size={window_size}, step={step}", flush=True)

    # Load sequences
    pdb_seqs = _load_fasta(PDB_FASTA_FILE, label=1, max_seqs=max_pdb)
    dis_seqs = _load_fasta(DISPROT_FASTA_FILE, label=0, max_seqs=max_disprot)
    print(f"  Loaded {len(pdb_seqs)} PDB (folded) | {len(dis_seqs)} DisProt (disordered)", flush=True)

    all_seqs = pdb_seqs + dis_seqs
    random.shuffle(all_seqs)

    split_idx = int(len(all_seqs) * train_split)
    train_seqs = all_seqs[:split_idx]
    test_seqs = all_seqs[split_idx:]

    # Accumulate window features per class — use running sums to avoid RAM explosion
    # We collect up to 500k windows per class (enough for stable medians)
    MAX_WINDOWS_PER_CLASS = 500_000
    folded_features: List[np.ndarray] = []
    disordered_features: List[np.ndarray] = []

    print(f"  Fragmenting training sequences into windows (W={window_size}, step={step}) ...", flush=True)
    for record in train_seqs:
        seq = record["sequence"]
        label = record["label"]
        bucket = folded_features if label == 1 else disordered_features
        if len(bucket) >= MAX_WINDOWS_PER_CLASS:
            continue
        for window in window_generator(seq, window_size, step):
            if len(bucket) >= MAX_WINDOWS_PER_CLASS:
                break
            bucket.append(compute_features(window))

    print(f"  Folded windows: {len(folded_features):,} | Disordered windows: {len(disordered_features):,}", flush=True)

    if not folded_features or not disordered_features:
        raise RuntimeError("Insufficient windows for training. Check FASTA files.")

    folded_arr = np.array(folded_features)    # shape (N_folded, 7)
    disordered_arr = np.array(disordered_features)  # shape (N_disordered, 7)

    # Local thresholds: midpoint between class medians (scale-aware, not global mean)
    folded_medians = np.median(folded_arr, axis=0)
    disordered_medians = np.median(disordered_arr, axis=0)
    thresholds = (folded_medians + disordered_medians) / 2.0

    # Train means for direction: which side of threshold is "folded"?
    train_means = np.mean(folded_arr, axis=0)

    feature_names = [
        "hydrophobicity", "flexibility", "h_bond_potential",
        "net_charge", "shannon_entropy", "proline_freq", "bulky_hydrophobic_freq"
    ]

    meta = {
        "window_size": window_size,
        "step": step,
        "n_train": len(train_seqs),
        "n_test": len(test_seqs),
        "n_folded_windows": len(folded_features),
        "n_disordered_windows": len(disordered_features),
        "feature_names": feature_names,
        "folded_medians": folded_medians.tolist(),
        "disordered_medians": disordered_medians.tolist(),
        "thresholds": thresholds.tolist(),
        "train_means": train_means.tolist(),
        "test_sequences": test_seqs,  # kept for inference evaluation
    }

    print(f"  Thresholds computed (midpoint of class medians):", flush=True)
    for name, t in zip(feature_names, thresholds):
        print(f"    {name:30s}: {t:.4f}")

    return thresholds, train_means, meta


# ─── Threshold Persistence ─────────────────────────────────────────────────────

def save_thresholds(thresholds: np.ndarray, train_means: np.ndarray, meta: Dict, path: str = "hatch_thresholds.json"):
    """Save computed thresholds and metadata to JSON (test_sequences excluded for size)."""
    payload = {k: v for k, v in meta.items() if k != "test_sequences"}
    payload["thresholds"] = thresholds.tolist()
    payload["train_means"] = train_means.tolist()
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Thresholds saved → {path}")


def load_thresholds(path: str = "hatch_thresholds.json") -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load thresholds from a previously saved JSON file."""
    with open(path) as f:
        payload = json.load(f)
    thresholds = np.array(payload["thresholds"])
    train_means = np.array(payload["train_means"])
    return thresholds, train_means, payload


# ─── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hatch Training Engine")
    parser.add_argument("--window-size", type=int, default=25)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--output", default="hatch_thresholds.json")
    args = parser.parse_args()

    thresholds, train_means, meta = train(window_size=args.window_size, step=args.step)
    save_thresholds(thresholds, train_means, meta, path=args.output)
    print("\nTraining complete.")
