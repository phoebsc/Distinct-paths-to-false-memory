"""Supplementary Figure S1 — correlations among outcome variables
(factual conflict, confabulation, inference rates).

Reads tables_figures/data/features_and_recalls.xlsx, computes event-level means,
plots pairwise regressions with Pearson r and Bonferroni-corrected significance.
"""
from pathlib import Path
import seaborn as sns
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
new_rc_params = {'text.usetex': False, "svg.fonttype": 'none'}
import matplotlib
matplotlib.rcParams.update(new_rc_params)
import matplotlib.pyplot as plt

BASE_PATH = Path(__file__).resolve().parents[2]
df = pd.read_excel(BASE_PATH / 'reviews' / 'data' / 'features_and_recalls.xlsx')

main_color = '#97c5cf'
line_color = '#271614'
dependent = ['conflict', 'confab', 'inference']
df_dependent = df[dependent + ['story_id', 'event_id']].groupby(['story_id', 'event_id']).mean()
rename_dict = {
    'conflict': 'Factual error rate',
    'confab': 'Confabulation rate',
    'inference': 'Inference rate',
}
df_dependent = df_dependent.rename(columns=rename_dict)

cols = df_dependent.columns[:3]
pairwise = [(cols[0], cols[1]), (cols[1], cols[2]), (cols[2], cols[0])]

fig, axes = plt.subplots(1, 3, figsize=(7, 2.5), constrained_layout=True)
label_fontsize = 8
tick_fontsize = 6.5

for j, (xcol, ycol) in enumerate(pairwise):
    ax = axes[j]
    sns.regplot(
        data=df_dependent, x=xcol, y=ycol, ax=ax,
        line_kws={'color': line_color, 'lw': 1.5},
        scatter_kws={'color': main_color, 's': 10},
    )
    ax.set_xlabel(xcol, fontsize=label_fontsize)
    ax.set_ylabel(ycol, fontsize=label_fontsize)
    ax.tick_params(axis='both', labelsize=tick_fontsize)
    ax.spines['left'].set_linewidth(0.6)
    ax.spines['bottom'].set_linewidth(0.6)
    ax.spines[['right', 'top']].set_visible(False)

    r_val, p_val = pearsonr(df_dependent[xcol], df_dependent[ycol])
    p_val = 3 * p_val  # Bonferroni correction across 3 pairs
    if p_val < 0.001:
        stars = '***'
    elif p_val < 0.01:
        stars = '**'
    elif p_val < 0.05:
        stars = '*'
    else:
        stars = ''
    ax.text(
        0.95, 0.05, fr"$\it{{r}}$ = {r_val:.2f}{stars}",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=label_fontsize,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7),
    )

plt.tight_layout()
plt.savefig(BASE_PATH / 'reviews' / 'figures' / 'corr_outcome.svg')
plt.show()
