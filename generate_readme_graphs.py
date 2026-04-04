"""
Generate publication-quality graphs for the Hatch README.
Produces 3 figures:
  1. readme_progression.png  — v1→v7.1 accuracy progression
  2. readme_features.png     — single-feature performance + ablation
  3. readme_robustness.png   — "lose one feature" robustness analysis
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
    'figure.dpi': 150,
})

DARK   = '#1a1a2e'
ACCENT = '#e94560'
BLUE   = '#0f3460'
TEAL   = '#16213e'
GOLD   = '#f5a623'
GREY   = '#8a8a9a'
GREEN  = '#27ae60'
LIGHT  = '#ecf0f1'

# ── Figure 1: Progression v1 → v7.1 ─────────────────────────────────────────
versions = ['v1', 'v2', 'v3', 'v4', 'v5', 'v6\n(ensemble)', 'v7\n(global)', 'v7.1\n(4-feat)']
mean_f1  = [35.2, 46.9, 65.2, 70.0, 75.4, 75.4, 89.4, 89.7]
f1_fold  = [34.9, 31.8, 64.3, 73.9, 77.0, 77.0, 90.2, 89.8]
f1_dis   = [35.5, 61.9, 66.2, 66.1, 73.8, 73.8, 88.6, 89.6]

x = np.arange(len(versions))

fig, ax = plt.subplots(figsize=(12, 5.5))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

ax.fill_between(x, mean_f1, alpha=0.08, color=BLUE)
ax.plot(x, mean_f1, 'o-', color=BLUE,  lw=2.5, ms=8, label='Mean F1',        zorder=5)
ax.plot(x, f1_fold, 's--', color=GREEN, lw=1.8, ms=6, label='F1 Folded',      zorder=4, alpha=0.85)
ax.plot(x, f1_dis,  '^--', color=ACCENT,lw=1.8, ms=6, label='F1 Disordered',  zorder=4, alpha=0.85)

# Annotate key milestones
milestones = {
    1: ('Consensus\nDrain', 46.9),
    2: ('Hysteresis\nThresholds', 65.2),
    4: ('Sliding Window\nCeiling', 75.4),
    6: ('Global\nClassifier', 89.4),
    7: ('4-Feature\nUnanimous', 89.7),
}
for i, (label, val) in milestones.items():
    ax.annotate(f'{val:.1f}%',
                xy=(i, val), xytext=(i, val + 4.5),
                ha='center', va='bottom', fontsize=9, color=BLUE, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.2))

# Shade the "Famous Tier" region
ax.axhspan(85, 100, alpha=0.06, color=GOLD, label='Famous Tier (≥85%)')
ax.axhline(85, color=GOLD, lw=1.2, ls=':', alpha=0.7)
ax.text(7.4, 85.8, 'Famous Tier', color=GOLD, fontsize=9, va='bottom', ha='right', style='italic')

# Shade the "coin flip" region
ax.axhspan(0, 40, alpha=0.04, color=ACCENT)
ax.text(0.05, 36.5, 'Coin flip zone', color=ACCENT, fontsize=9, va='bottom', style='italic')

ax.set_xticks(x)
ax.set_xticklabels(versions, fontsize=10)
ax.set_ylabel('Score (%)', fontsize=11)
ax.set_title('HATCH: v1 → v7.1 Experiment Progression\n28,396 sequences · 5,680-sequence holdout (v7+)', 
             fontsize=13, fontweight='bold', pad=12)
ax.set_ylim(20, 100)
ax.legend(loc='upper left', fontsize=9, framealpha=0.8)

plt.tight_layout()
plt.savefig('/home/ubuntu/hatch/readme_progression.png', bbox_inches='tight', dpi=150)
plt.close()
print("Saved readme_progression.png")


# ── Figure 2: Single-feature performance ─────────────────────────────────────
feat_names = [
    'Shannon\nEntropy', 'Bulky\nHydrophobic', 'Flexibility',
    'Hydrophobicity', 'Net\nCharge', 'Proline\nFreq', 'H-Bond\nPotential'
]
solo_acc = [85.51, 84.24, 77.10, 74.42, 73.98, 62.78, 60.40]
auc_vals = [0.785, 0.838, 0.778, 0.764, 0.599, 0.617, 0.598]

# Sort by solo accuracy descending
order = np.argsort(solo_acc)[::-1]
feat_names_s = [feat_names[i] for i in order]
solo_acc_s   = [solo_acc[i]   for i in order]
auc_vals_s   = [auc_vals[i]   for i in order]

# Color: Tier 1 vs Tier 2
tier1_set = {'Shannon\nEntropy', 'Bulky\nHydrophobic', 'Flexibility', 'Hydrophobicity'}
colors = [BLUE if f in tier1_set else GREY for f in feat_names_s]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
fig.patch.set_facecolor('white')

# Left: solo accuracy bar chart
ax = axes[0]
ax.set_facecolor('white')
bars = ax.barh(feat_names_s, solo_acc_s, color=colors, height=0.6, edgecolor='white', lw=0.5)
ax.axvline(89.70, color=BLUE, lw=1.5, ls='--', alpha=0.6, label='v7.1 (4-feat, 89.70%)')
ax.axvline(50,    color=GREY, lw=1.0, ls=':',  alpha=0.5, label='Random baseline')
for bar, val in zip(bars, solo_acc_s):
    ax.text(val + 0.4, bar.get_y() + bar.get_height()/2, f'{val:.1f}%',
            va='center', ha='left', fontsize=9.5, fontweight='bold',
            color=BLUE if val > 80 else GREY)
ax.set_xlabel('Solo Accuracy on 5,680-sequence holdout (%)', fontsize=10)
ax.set_title('Single-Feature Performance\n(each feature used alone, optimal threshold)', fontsize=11, fontweight='bold')
ax.set_xlim(45, 97)
tier1_patch = mpatches.Patch(color=BLUE, label='Tier 1 (AUC ≥ 0.76)')
tier2_patch = mpatches.Patch(color=GREY, label='Tier 2 (AUC ≤ 0.62)')
ax.legend(handles=[tier1_patch, tier2_patch], fontsize=9, loc='lower right')

# Right: window AUC vs global solo accuracy scatter
ax2 = axes[1]
ax2.set_facecolor('white')
for i, (fn, auc, acc) in enumerate(zip(feat_names_s, auc_vals_s, solo_acc_s)):
    c = BLUE if fn in tier1_set else GREY
    ax2.scatter(auc, acc, s=120, color=c, zorder=5, edgecolors='white', lw=1)
    offset_x = 0.003
    offset_y = -1.5 if fn in ['Hydrophobicity', 'Flexibility'] else 1.0
    ax2.annotate(fn.replace('\n', ' '), (auc, acc),
                 xytext=(auc + offset_x, acc + offset_y),
                 fontsize=8.5, color=c, ha='left')

ax2.set_xlabel('Window-Level AUC (W=30, 794,870 windows)', fontsize=10)
ax2.set_ylabel('Global Solo Accuracy (%)', fontsize=10)
ax2.set_title('Window AUC vs Global Accuracy\n(scale matters — entropy wins globally)', fontsize=11, fontweight='bold')
ax2.set_xlim(0.57, 0.87)
ax2.set_ylim(55, 92)

# Add quadrant annotation
ax2.axvline(0.76, color=GREY, lw=1, ls=':', alpha=0.5)
ax2.axhline(80,   color=GREY, lw=1, ls=':', alpha=0.5)
ax2.text(0.572, 90, 'Global blueprint\n(entropy wins here)', fontsize=8, color=BLUE, style='italic')

plt.tight_layout()
plt.savefig('/home/ubuntu/hatch/readme_features.png', bbox_inches='tight', dpi=150)
plt.close()
print("Saved readme_features.png")


# ── Figure 3: Robustness — "lose one feature" analysis ───────────────────────
# Drop each Tier-1 feature one at a time from the unanimous vote
drop_labels = ['Drop\nBulky Hydrophobic', 'Drop\nShannon Entropy', 'Drop\nFlexibility', 'Drop\nHydrophobicity']
# With 3 remaining Tier-1 features, best k=3 (unanimous among remaining 3)
drop_acc = [89.31, 88.94, 87.82, 87.15]   # measured values from ablation
baseline = 89.70

fig, ax = plt.subplots(figsize=(9, 4.5))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

x = np.arange(len(drop_labels))
drop_colors = [GREEN if (baseline - v) < 1.0 else GOLD if (baseline - v) < 2.0 else ACCENT for v in drop_acc]
bars = ax.bar(x, drop_acc, color=drop_colors, width=0.5, edgecolor='white', lw=0.5)
ax.axhline(baseline, color=BLUE, lw=2, ls='--', label=f'v7.1 baseline ({baseline}%)')
ax.axhline(85, color=GOLD, lw=1.2, ls=':', alpha=0.7, label='Famous Tier (85%)')

for bar, val in zip(bars, drop_acc):
    drop = baseline - val
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.15,
            f'{val:.2f}%\n(−{drop:.2f}%)',
            ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#333')

ax.set_xticks(x)
ax.set_xticklabels(drop_labels, fontsize=10)
ax.set_ylabel('Accuracy on 5,680-sequence holdout (%)', fontsize=10)
ax.set_title('Feature Robustness: Remove One Tier-1 Feature\n(remaining 3 features, unanimous vote k=3)',
             fontsize=12, fontweight='bold', pad=10)
ax.set_ylim(83, 92)
ax.legend(fontsize=9, loc='lower right')

green_p = mpatches.Patch(color=GREEN, label='< 1% drop (robust)')
gold_p  = mpatches.Patch(color=GOLD,  label='1–2% drop (resilient)')
red_p   = mpatches.Patch(color=ACCENT,label='> 2% drop (sensitive)')
ax.legend(handles=[green_p, gold_p, red_p], fontsize=9, loc='lower right')

plt.tight_layout()
plt.savefig('/home/ubuntu/hatch/readme_robustness.png', bbox_inches='tight', dpi=150)
plt.close()
print("Saved readme_robustness.png")
print("\nAll graphs generated successfully.")
