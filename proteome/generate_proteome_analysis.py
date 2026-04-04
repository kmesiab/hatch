"""
HATCH v7.1 — Human Proteome Disorder Map: Analysis & Visualizations
====================================================================
Reads human_disorder_map.tsv and produces 4 publication-quality figures:

  proteome_overview.png       — Pie + conditions_met bar
  proteome_length.png         — Length distribution by class
  proteome_features.png       — Feature distributions folded vs disordered
  proteome_keyword_disorder.png — Disorder rate by UniProt keyword group
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os
import re

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'font.size':        11,
    'axes.spines.top':  False,
    'axes.spines.right':False,
    'axes.linewidth':   0.8,
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'figure.dpi':       150,
})

FOLDED_COLOR    = '#2E86AB'   # steel blue
DISORDER_COLOR  = '#E84855'   # coral red
NEUTRAL_COLOR   = '#6C757D'   # grey

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
TSV     = os.path.join(OUT_DIR, 'human_disorder_map.tsv')

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data ...")
df = pd.read_csv(TSV, sep='\t')
total      = len(df)
n_folded   = (df['prediction'] == 'FOLDED').sum()
n_disorder = (df['prediction'] == 'DISORDERED').sum()
print(f"  {total:,} proteins  |  {n_folded:,} folded ({n_folded/total*100:.1f}%)  |  {n_disorder:,} disordered ({n_disorder/total*100:.1f}%)")

folded_df   = df[df['prediction'] == 'FOLDED']
disorder_df = df[df['prediction'] == 'DISORDERED']

# ═══════════════════════════════════════════════════════════════════════════════
# Figure 1: Overview — pie + conditions_met bar
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('HATCH v7.1 — Human Proteome Disorder Map\n20,431 Swiss-Prot Reviewed Proteins',
             fontsize=14, fontweight='bold', y=1.01)

# Pie
ax = axes[0]
sizes  = [n_folded, n_disorder]
colors = [FOLDED_COLOR, DISORDER_COLOR]
wedges, texts, autotexts = ax.pie(
    sizes, labels=['FOLDED', 'DISORDERED'],
    colors=colors, autopct='%1.1f%%',
    startangle=90, pctdistance=0.75,
    wedgeprops=dict(linewidth=1.5, edgecolor='white'),
    textprops=dict(fontsize=12),
)
for at in autotexts:
    at.set_fontsize(12)
    at.set_fontweight('bold')
    at.set_color('white')
ax.set_title(f'Disorder Prevalence\n(n = {total:,})', fontsize=12, pad=10)

# Conditions-met bar
ax = axes[1]
cm_counts = df['conditions_met'].value_counts().sort_index()
bar_colors = [DISORDER_COLOR if i < 4 else FOLDED_COLOR for i in cm_counts.index]
bars = ax.bar(cm_counts.index, cm_counts.values, color=bar_colors,
              edgecolor='white', linewidth=1.2, width=0.6)
ax.set_xlabel('Conditions Met (out of 4)', fontsize=11)
ax.set_ylabel('Number of Proteins', fontsize=11)
ax.set_title('Vote Distribution\n(4 = unanimous FOLDED)', fontsize=12)
ax.set_xticks([0, 1, 2, 3, 4])

# Annotate bars
for bar, val in zip(bars, cm_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
            f'{val:,}', ha='center', va='bottom', fontsize=9, color='#333333')

# Legend
folded_patch   = mpatches.Patch(color=FOLDED_COLOR,   label='FOLDED (4/4)')
disorder_patch = mpatches.Patch(color=DISORDER_COLOR, label='DISORDERED (<4/4)')
ax.legend(handles=[folded_patch, disorder_patch], fontsize=9, framealpha=0.7)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'proteome_overview.png')
plt.savefig(out, bbox_inches='tight')
plt.close()
print(f"  Saved: {out}")

# ═══════════════════════════════════════════════════════════════════════════════
# Figure 2: Length distribution
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Protein Length Distribution by HATCH Prediction', fontsize=13, fontweight='bold')

bins = np.logspace(np.log10(20), np.log10(35000), 60)

ax = axes[0]
ax.hist(folded_df['length'],   bins=bins, color=FOLDED_COLOR,   alpha=0.75, label='FOLDED',     density=True)
ax.hist(disorder_df['length'], bins=bins, color=DISORDER_COLOR, alpha=0.75, label='DISORDERED', density=True)
ax.set_xscale('log')
ax.set_xlabel('Sequence Length (residues, log scale)', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Overlaid Length Distributions', fontsize=11)
ax.legend(fontsize=10)

# Median lines
for data, color, label in [
    (folded_df['length'],   FOLDED_COLOR,   f'Folded median: {int(folded_df["length"].median())} aa'),
    (disorder_df['length'], DISORDER_COLOR, f'Disordered median: {int(disorder_df["length"].median())} aa'),
]:
    ax.axvline(data.median(), color=color, linestyle='--', linewidth=1.5, alpha=0.9, label=label)
ax.legend(fontsize=9)

ax = axes[1]
# Disorder rate by length decile
df['length_decile'] = pd.qcut(df['length'], q=10, labels=False)
decile_stats = df.groupby('length_decile').agg(
    disorder_rate=('prediction', lambda x: (x == 'DISORDERED').mean()),
    median_length=('length', 'median'),
    count=('length', 'count'),
).reset_index()

ax.bar(range(10), decile_stats['disorder_rate'] * 100,
       color=[DISORDER_COLOR if r > 0.264 else FOLDED_COLOR
              for r in decile_stats['disorder_rate']],
       edgecolor='white', linewidth=1.0)
ax.axhline(n_disorder / total * 100, color='black', linestyle='--',
           linewidth=1.2, alpha=0.6, label=f'Overall: {n_disorder/total*100:.1f}%')
ax.set_xticks(range(10))
ax.set_xticklabels([f'{int(m)}' for m in decile_stats['median_length']], rotation=45, ha='right', fontsize=8)
ax.set_xlabel('Length Decile (median residues)', fontsize=11)
ax.set_ylabel('Disorder Rate (%)', fontsize=11)
ax.set_title('Disorder Rate by Protein Length', fontsize=11)
ax.legend(fontsize=9)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'proteome_length.png')
plt.savefig(out, bbox_inches='tight')
plt.close()
print(f"  Saved: {out}")

# ═══════════════════════════════════════════════════════════════════════════════
# Figure 3: Feature distributions — folded vs disordered
# ═══════════════════════════════════════════════════════════════════════════════
features = [
    ('freq_bulky_hydrophobics', 'Bulky Hydrophobic Freq', 0.2607),
    ('shannon_entropy',         'Shannon Entropy (bits)', 3.8419),
    ('flex_norm_avg',           'Flexibility (normalised)', 0.8345),
    ('hydro_norm_avg',          'Hydrophobicity (normalised)', 0.4030),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle('Feature Distributions: Folded vs Disordered\n(20,431 Human Proteins)',
             fontsize=13, fontweight='bold')

for ax, (col, label, threshold) in zip(axes.flat, features):
    f_vals = folded_df[col].dropna()
    d_vals = disorder_df[col].dropna()

    lo = min(f_vals.min(), d_vals.min())
    hi = max(f_vals.max(), d_vals.max())
    bins = np.linspace(lo, hi, 60)

    ax.hist(f_vals, bins=bins, color=FOLDED_COLOR,   alpha=0.65, density=True, label=f'Folded (n={len(f_vals):,})')
    ax.hist(d_vals, bins=bins, color=DISORDER_COLOR, alpha=0.65, density=True, label=f'Disordered (n={len(d_vals):,})')
    ax.axvline(threshold, color='black', linestyle='--', linewidth=1.5,
               label=f'Threshold: {threshold}')

    # Median markers
    ax.axvline(f_vals.median(), color=FOLDED_COLOR,   linestyle=':',  linewidth=1.2, alpha=0.9)
    ax.axvline(d_vals.median(), color=DISORDER_COLOR, linestyle=':',  linewidth=1.2, alpha=0.9)

    ax.set_xlabel(label, fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    ax.legend(fontsize=8)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'proteome_features.png')
plt.savefig(out, bbox_inches='tight')
plt.close()
print(f"  Saved: {out}")

# ═══════════════════════════════════════════════════════════════════════════════
# Figure 4: Disorder rate by protein name keyword group
# ═══════════════════════════════════════════════════════════════════════════════

KEYWORD_GROUPS = {
    'Kinase':         r'\bkinase\b',
    'Transcription factor': r'transcription factor',
    'Receptor':       r'\breceptor\b',
    'Collagen':       r'\bcollagen\b',
    'Ribosomal':      r'ribosomal',
    'Histone':        r'\bhistone\b',
    'Ubiquitin':      r'ubiquitin',
    'Protease':       r'\bprotease\b|\bpeptidase\b',
    'Channel / transporter': r'\bchannel\b|\btransporter\b',
    'Chaperone':      r'\bchaperone\b|\bheat shock\b',
    'Cytoskeletal':   r'\bactin\b|\btubulin\b|\bmyosin\b|\bkinesin\b',
    'Zinc finger':    r'zinc finger',
}

rows_kw = []
for group, pattern in KEYWORD_GROUPS.items():
    mask = df['protein_name'].str.contains(pattern, case=False, na=False, regex=True)
    sub  = df[mask]
    if len(sub) < 5:
        continue
    n_dis = (sub['prediction'] == 'DISORDERED').sum()
    rows_kw.append({
        'group':          group,
        'n':              len(sub),
        'disorder_rate':  n_dis / len(sub) * 100,
    })

kw_df = pd.DataFrame(rows_kw).sort_values('disorder_rate', ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle('Disorder Rate by Protein Family\n(HATCH v7.1, Human Swiss-Prot)',
             fontsize=13, fontweight='bold')

colors = [DISORDER_COLOR if r > n_disorder/total*100 else FOLDED_COLOR
          for r in kw_df['disorder_rate']]
bars = ax.barh(kw_df['group'], kw_df['disorder_rate'], color=colors,
               edgecolor='white', linewidth=1.0)
ax.axvline(n_disorder / total * 100, color='black', linestyle='--',
           linewidth=1.2, alpha=0.7, label=f'Proteome avg: {n_disorder/total*100:.1f}%')

for bar, row in zip(bars, kw_df.itertuples()):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f'{row.disorder_rate:.1f}%  (n={row.n:,})',
            va='center', fontsize=9, color='#333333')

ax.set_xlabel('Disorder Rate (%)', fontsize=11)
ax.set_xlim(0, 105)
ax.legend(fontsize=9)
plt.tight_layout()
out = os.path.join(OUT_DIR, 'proteome_keyword_disorder.png')
plt.savefig(out, bbox_inches='tight')
plt.close()
print(f"  Saved: {out}")

# ── Print top disordered and top folded proteins ───────────────────────────────
print("\n── Top 10 most disordered (conditions_met=0) ──")
top_dis = df[df['conditions_met'] == 0].nsmallest(10, 'shannon_entropy')[
    ['uniprot_id', 'gene_name', 'protein_name', 'length', 'conditions_met']
]
print(top_dis.to_string(index=False))

print("\n── 10 shortest proteins predicted DISORDERED ──")
short_dis = disorder_df.nsmallest(10, 'length')[
    ['uniprot_id', 'gene_name', 'protein_name', 'length', 'conditions_met']
]
print(short_dis.to_string(index=False))

print("\nAll figures saved.")
