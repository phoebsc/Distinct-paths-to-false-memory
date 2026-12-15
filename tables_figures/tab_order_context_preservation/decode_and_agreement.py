"""
Decode the 5-run GPT classification outputs into binary error/factual/confab columns
and compute inter-run agreement, treating the 5 runs as if they were 5 human raters.

Algorithm mirrors make_hh_agreement_matrix + bootstrap_compare from
C. human_validation/data_analysis_experiment_1.py — pairwise agreement per item
across all 5C2 = 10 rater pairs, then bootstrap CI on the mean.
"""
import os
import re
from itertools import combinations

import numpy as np
import pandas as pd

from pathlib import Path as _P; PROJECT_ROOT = str(_P(__file__).resolve().parents[2])  # repo root
COMPARISON_PATH = os.path.join(PROJECT_ROOT, 'tables_figures/tab_order_context_preservation/pieman_consistency_comparison.xlsx')
DECODED_PATH = os.path.join(PROJECT_ROOT, 'tables_figures/tab_order_context_preservation/pieman_decoded_comparison.xlsx')
AGREEMENT_PATH = os.path.join(PROJECT_ROOT, 'tables_figures/tab_order_context_preservation/pieman_inter_run_agreement.csv')
N_RUNS = 5
RUN_COLS = ['output_run_%d' % i for i in range(1, N_RUNS + 1)]


def decode_output(raw):
    """
    Parse a single GPT response of the form `1) ... 2) ... 3) ...`.
    Returns (error_any, factual_error, confabulation) as booleans.
    Mapping: (1) factual error, (2) confabulation, (3) inference (ignored).
    A slot has "content" if it is non-empty and not the literal None.
    """
    if pd.isna(raw):
        return False, False, False
    s = str(raw)
    m1 = re.search(r'1\s*\)(.*?)(?=\s*2\s*\)|$)', s, re.DOTALL)
    m2 = re.search(r'2\s*\)(.*?)(?=\s*3\s*\)|$)', s, re.DOTALL)
    p1 = (m1.group(1) if m1 else '').strip()
    p2 = (m2.group(1) if m2 else '').strip()

    def has_content(part):
        cleaned = part.strip().strip('.,;:').strip().strip('"\'').strip().lower()
        return cleaned not in ('', 'none')

    factual = has_content(p1)
    confab = has_content(p2)
    error = factual or confab
    return error, factual, confab


def make_hh_agreement_matrix(labels):
    """labels: N x R bool -> N x C(R,2) bool of per-pair agreement."""
    N, R = labels.shape
    cols = []
    for r1, r2 in combinations(range(R), 2):
        cols.append(labels[:, r1] == labels[:, r2])
    return np.column_stack(cols)


def bootstrap_mean_ci(hh_data, B=2000, alpha=0.05, random_state=42):
    """Bootstrap the mean of an N x P boolean matrix by resampling rows."""
    rng = np.random.default_rng(random_state)
    N = hh_data.shape[0]
    obs = float(np.mean(hh_data))
    dist = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, N, size=N)
        dist[b] = np.mean(hh_data[idx, :])
    lo = float(np.percentile(dist, 100 * alpha / 2))
    hi = float(np.percentile(dist, 100 * (1 - alpha / 2)))
    return obs, (lo, hi), dist


def main():
    if not os.path.isfile(COMPARISON_PATH):
        raise SystemExit('Comparison file not found: %s' % COMPARISON_PATH)
    df = pd.read_excel(COMPARISON_PATH)

    # Decode original output (for reference) and each run
    for src_col, prefix in [('output', 'orig')] + [(c, c) for c in RUN_COLS]:
        if src_col not in df.columns:
            continue
        decoded = df[src_col].apply(decode_output)
        df['%s_error' % prefix] = decoded.apply(lambda t: t[0])
        df['%s_factual' % prefix] = decoded.apply(lambda t: t[1])
        df['%s_confab' % prefix] = decoded.apply(lambda t: t[2])

    df.to_excel(DECODED_PATH, index=False)
    print('Decoded comparison saved to: %s' % DECODED_PATH)

    # Build N x 5 boolean matrices per binary column and compute inter-run agreement
    results = []
    for label, suffix in [('error', '_error'), ('factual_error', '_factual'), ('confabulation', '_confab')]:
        cols = [c + suffix for c in RUN_COLS]
        labels = df[cols].astype(bool).to_numpy()  # N x 5
        if labels.shape[0] == 0:
            continue
        hh = make_hh_agreement_matrix(labels)  # N x 10
        obs, (lo, hi), _ = bootstrap_mean_ci(hh, B=2000, random_state=42)
        # also report exact unanimity rate (all 5 runs identical) for context
        unanimity = float(np.mean(labels.sum(axis=1) % N_RUNS == 0))
        # per-pair agreements averaged across items
        pair_means = hh.mean(axis=0)
        results.append({
            'binary_column': label,
            'n_items': labels.shape[0],
            'n_pairs': hh.shape[1],
            'mean_pairwise_agreement': obs,
            'ci_low': lo,
            'ci_high': hi,
            'unanimity_rate': unanimity,
            'min_pair_agreement': float(pair_means.min()),
            'max_pair_agreement': float(pair_means.max()),
            'positive_rate_mean': float(labels.mean()),
        })
        print('\n=== %s ===' % label)
        print('  N items: %d, N pairs: %d' % (labels.shape[0], hh.shape[1]))
        print('  Mean pairwise agreement: %.3f, 95%% CI: (%.3f, %.3f)' % (obs, lo, hi))
        print('  Unanimity (all 5 identical): %.3f' % unanimity)
        print('  Per-pair agreement range: [%.3f, %.3f]' % (pair_means.min(), pair_means.max()))
        print('  Positive rate (mean across runs): %.3f' % labels.mean())

    pd.DataFrame(results).to_csv(AGREEMENT_PATH, index=False)
    print('\nAgreement summary saved to: %s' % AGREEMENT_PATH)


if __name__ == '__main__':
    main()
