"""
HATCH v7.1 — Human Proteome Disorder Map
=========================================
Runs the v7.1 classifier on all 20,431 reviewed human proteins from
UniProt Swiss-Prot and produces a TSV dataset with per-protein predictions
and feature values.

Output: human_disorder_map.tsv
"""

import sys
import os
import time
import math
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── v7.1 classifier constants (hardcoded from inference_engine_v7_1.py) ──────

FEATURE_NAMES = [
    'freq_bulky_hydrophobics',
    'shannon_entropy',
    'flex_norm_avg',
    'hydro_norm_avg',
]

THRESHOLDS = {
    'freq_bulky_hydrophobics': 0.2607,
    'shannon_entropy':         3.8419,
    'flex_norm_avg':           0.8345,
    'hydro_norm_avg':          0.4030,
}

FOLDED_IS_HIGH = {
    'freq_bulky_hydrophobics': True,
    'shannon_entropy':         True,
    'flex_norm_avg':           False,   # low flexibility → folded
    'hydro_norm_avg':          True,
}

# Kyte-Doolittle hydrophobicity scale (normalised to [0,1])
_KD_RAW = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}
_KD_MIN, _KD_MAX = -4.5, 4.5
HYDRO = {aa: (v - _KD_MIN) / (_KD_MAX - _KD_MIN) for aa, v in _KD_RAW.items()}

# B-factor flexibility proxy (normalised)
_FLEX_RAW = {
    'A': 0.357, 'R': 0.529, 'N': 0.463, 'D': 0.511, 'C': 0.346,
    'Q': 0.493, 'E': 0.497, 'G': 0.544, 'H': 0.323, 'I': 0.462,
    'L': 0.365, 'K': 0.466, 'M': 0.295, 'F': 0.314, 'P': 0.509,
    'S': 0.507, 'T': 0.444, 'W': 0.305, 'Y': 0.420, 'V': 0.386,
}
_FLEX_MIN, _FLEX_MAX = min(_FLEX_RAW.values()), max(_FLEX_RAW.values())
FLEX = {aa: (v - _FLEX_MIN) / (_FLEX_MAX - _FLEX_MIN) for aa, v in _FLEX_RAW.items()}

BULKY = set('WCFYIVL')
STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')


def compute_features(seq: str) -> dict:
    seq = seq.upper()
    valid = [aa for aa in seq if aa in STANDARD_AA]
    n = len(valid)
    if n == 0:
        return {f: 0.0 for f in FEATURE_NAMES}

    # Bulky hydrophobic frequency
    freq_bulky = sum(1 for aa in valid if aa in BULKY) / n

    # Shannon entropy (bits)
    counts = {}
    for aa in valid:
        counts[aa] = counts.get(aa, 0) + 1
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)

    # Mean flexibility
    flex_avg = sum(FLEX.get(aa, 0.5) for aa in valid) / n

    # Mean hydrophobicity
    hydro_avg = sum(HYDRO.get(aa, 0.5) for aa in valid) / n

    return {
        'freq_bulky_hydrophobics': freq_bulky,
        'shannon_entropy':         entropy,
        'flex_norm_avg':           flex_avg,
        'hydro_norm_avg':          hydro_avg,
    }


def classify(features: dict) -> tuple[str, int]:
    conditions_met = sum(
        1 for feat in FEATURE_NAMES
        if (features[feat] >= THRESHOLDS[feat]) == FOLDED_IS_HIGH[feat]
    )
    prediction = 'FOLDED' if conditions_met == 4 else 'DISORDERED'
    return prediction, conditions_met


def parse_fasta(path: str):
    """Yield (header, sequence) tuples from a FASTA file."""
    header, parts = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith('>'):
                if header is not None:
                    yield header, ''.join(parts)
                header, parts = line[1:], []
            else:
                parts.append(line)
    if header is not None:
        yield header, ''.join(parts)


def parse_uniprot_header(header: str) -> dict:
    """
    Parse a UniProt FASTA header like:
    sp|P04637|P53_HUMAN Cellular tumor antigen p53 OS=Homo sapiens OX=9606 GN=TP53 PE=1 SV=4
    """
    m = re.match(r'^(\S+)\|(\S+)\|(\S+)\s+(.*)', header)
    if not m:
        return {'db': '', 'uniprot_id': '', 'entry_name': '', 'protein_name': '',
                'gene_name': '', 'pe_level': ''}
    db, uid, entry, rest = m.groups()

    # Extract fields from the rest
    protein_name = rest.split(' OS=')[0].strip()
    gene_match = re.search(r'GN=(\S+)', rest)
    pe_match   = re.search(r'PE=(\d+)', rest)

    return {
        'db':           db,
        'uniprot_id':   uid,
        'entry_name':   entry,
        'protein_name': protein_name,
        'gene_name':    gene_match.group(1) if gene_match else '',
        'pe_level':     pe_match.group(1) if pe_match else '',
    }


def main():
    fasta_path  = os.path.join(os.path.dirname(__file__), 'human_swissprot.fasta')
    output_path = os.path.join(os.path.dirname(__file__), 'human_disorder_map.tsv')

    print(f"Reading {fasta_path} ...")
    sequences = list(parse_fasta(fasta_path))
    total = len(sequences)
    print(f"  {total:,} sequences loaded")

    print(f"\nRunning HATCH v7.1 classifier ...")
    t0 = time.perf_counter()

    rows = []
    for i, (header, seq) in enumerate(sequences):
        meta     = parse_uniprot_header(header)
        features = compute_features(seq)
        pred, cm = classify(features)
        rows.append({
            **meta,
            'length':                  len(seq),
            'prediction':              pred,
            'conditions_met':          cm,
            'freq_bulky_hydrophobics': round(features['freq_bulky_hydrophobics'], 6),
            'shannon_entropy':         round(features['shannon_entropy'], 6),
            'flex_norm_avg':           round(features['flex_norm_avg'], 6),
            'hydro_norm_avg':          round(features['hydro_norm_avg'], 6),
        })
        if (i + 1) % 2000 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i+1:,}/{total:,}  ({elapsed:.2f}s elapsed)")

    elapsed = time.perf_counter() - t0
    print(f"\n  Done. {total:,} sequences in {elapsed:.3f}s  ({elapsed/total*1000:.4f} ms/seq)")

    # Write TSV
    cols = [
        'uniprot_id', 'gene_name', 'entry_name', 'protein_name',
        'length', 'prediction', 'conditions_met',
        'freq_bulky_hydrophobics', 'shannon_entropy',
        'flex_norm_avg', 'hydro_norm_avg', 'pe_level',
    ]
    with open(output_path, 'w') as fh:
        fh.write('\t'.join(cols) + '\n')
        for row in rows:
            fh.write('\t'.join(str(row[c]) for c in cols) + '\n')

    print(f"\nOutput: {output_path}")

    # Quick summary
    folded    = sum(1 for r in rows if r['prediction'] == 'FOLDED')
    disordered = total - folded
    print(f"\n{'='*50}")
    print(f"  Human Proteome Disorder Map — Summary")
    print(f"{'='*50}")
    print(f"  Total proteins:  {total:,}")
    print(f"  FOLDED:          {folded:,}  ({folded/total*100:.1f}%)")
    print(f"  DISORDERED:      {disordered:,}  ({disordered/total*100:.1f}%)")
    print(f"  Speed:           {elapsed/total*1000:.4f} ms/sequence")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
