#!/usr/bin/env python3
"""
prep_data.py — Prepare data files for Hatch grid search.
Filters pdb_seqres.txt to protein-only chains and copies DisProt to expected filename.
"""
import os

CANONICAL = set('ACDEFGHIKLMNPQRSTVWY')
MAX_PDB = 15000

def filter_pdb():
    src = 'pdb_seqres.txt'
    dst = 'pdb_chains.fasta'
    if os.path.exists(dst):
        lines = sum(1 for _ in open(dst))
        print(f"pdb_chains.fasta already exists ({lines} lines), skipping.")
        return
    print(f"Filtering {src} → {dst} (protein-only, max {MAX_PDB} chains)...")
    written = 0
    with open(src) as fin, open(dst, 'w') as fout:
        header, seq = None, []
        for line in fin:
            line = line.strip()
            if line.startswith('>'):
                if header and seq:
                    s = ''.join(seq)
                    if set(s) <= CANONICAL and len(s) >= 30:
                        fout.write(f'{header}\n{s}\n')
                        written += 1
                        if written >= MAX_PDB:
                            break
                header = line if 'mol:protein' in line else None
                seq = []
            elif header:
                seq.append(line)
        if header and seq and written < MAX_PDB:
            s = ''.join(seq)
            if set(s) <= CANONICAL and len(s) >= 30:
                fout.write(f'{header}\n{s}\n')
    print(f"  Done: {written} protein chains written to {dst}")

def copy_disprot():
    src = 'disprot_raw.fasta'
    dst = 'disprot_13000.fasta'
    if os.path.exists(dst):
        lines = sum(1 for _ in open(dst))
        print(f"disprot_13000.fasta already exists ({lines} lines), skipping.")
        return
    if not os.path.exists(src):
        print(f"ERROR: {src} not found. Run download first.")
        return
    import shutil
    shutil.copy(src, dst)
    lines = sum(1 for _ in open(dst))
    print(f"  Copied {src} → {dst} ({lines} lines)")

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print(f"Working dir: {os.getcwd()}")
    copy_disprot()
    filter_pdb()
    print("\nData prep complete. Ready to run grid_search.py")
