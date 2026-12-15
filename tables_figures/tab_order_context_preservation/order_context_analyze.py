"""
Decode every condition's GPT output into binary error/factual/confab columns,
match each condition's sentences to the existing production control (k=5,
original order), and compute per-condition agreement with the control.

Outputs (see PLAN.md):
  - pieman_order_context_per_sentence.xlsx : per-sentence change matrix
  - pieman_order_context_summary.csv       : pooled summary (one row per
                                             condition x binary)

Uses the same regex-based decoder and three-tier fuzzy sentence matcher as
the consistency analysis under tables_figures/tab_order_context_preservation/.
"""
import os
import re

import numpy as np
import pandas as pd


from pathlib import Path as _P; PROJECT_ROOT = str(_P(__file__).resolve().parents[2])  # repo root
STORY_ID = 'pieman'
CONTROL_DIR = os.path.join(PROJECT_ROOT, 'GPT_output/memory_classification/%s' % STORY_ID)
OUTPUT_BASE = os.path.join(PROJECT_ROOT, 'tables_figures/tab_order_context_preservation/output')
EXP_DIR = os.path.join(PROJECT_ROOT, 'tables_figures/tab_order_context_preservation')
SUMMARY_PATH = os.path.join(EXP_DIR, 'pieman_order_context_summary.csv')
PER_SENT_PATH = os.path.join(EXP_DIR, 'pieman_order_context_per_sentence.xlsx')

CONDITIONS = ['A_k0', 'D_k1', 'D_k10', 'B_shuffled', 'C_reverse']
BINARY_LABELS = ['error', 'factual', 'confab']


def decode_output(raw):
    """Same decoder as tables_figures/tab_order_context_preservation/decode_and_agreement.py."""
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


def _norm(s):
    return re.sub(r'\s+', ' ', str(s)).strip().lower()


def find_match(target_sentence, candidate_df):
    target_n = _norm(target_sentence)
    norms = [_norm(s) for s in candidate_df['sentence']]
    # Tier 1: exact normalized
    for j, n in enumerate(norms):
        if n == target_n:
            return j
    # Tier 2: substring (either direction)
    candidates = [j for j, n in enumerate(norms) if target_n in n or n in target_n]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        return max(candidates, key=lambda j: len(os.path.commonprefix([norms[j], target_n])))
    return None


def decode_df(df):
    decoded = df['output'].apply(decode_output)
    df = df.copy()
    df['error'] = decoded.apply(lambda t: t[0])
    df['factual'] = decoded.apply(lambda t: t[1])
    df['confab'] = decoded.apply(lambda t: t[2])
    return df


def list_subjects():
    """Subjects = those that have at least one condition file written under output/."""
    seen = set()
    for cond in CONDITIONS:
        d = os.path.join(OUTPUT_BASE, cond)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith('.xlsx'):
                seen.add(f)
    return sorted(seen)


def main():
    subjects = list_subjects()
    if not subjects:
        raise SystemExit('No condition output files found under %s' % OUTPUT_BASE)
    print('Subjects found: %s' % subjects)

    per_sentence_rows = []
    unmatched_counts = {cond: 0 for cond in CONDITIONS}

    for subj_file in subjects:
        control_path = os.path.join(CONTROL_DIR, subj_file)
        if not os.path.isfile(control_path):
            print('[warn] missing control for %s -- skipping' % subj_file)
            continue
        ctrl_df = decode_df(pd.read_excel(control_path))

        cond_dfs = {}
        for cond in CONDITIONS:
            cp = os.path.join(OUTPUT_BASE, cond, subj_file)
            if not os.path.isfile(cp):
                print('[warn] missing %s for %s' % (cond, subj_file))
                continue
            cond_dfs[cond] = decode_df(pd.read_excel(cp))

        # Iterate over the control's sentences as the canonical sentence set.
        for _, ctrl_row in ctrl_df.iterrows():
            row = {
                'subject': subj_file,
                'sentence': ctrl_row['sentence'],
                'control_output': ctrl_row['output'],
                'control_error': bool(ctrl_row['error']),
                'control_factual': bool(ctrl_row['factual']),
                'control_confab': bool(ctrl_row['confab']),
            }
            for cond, cdf in cond_dfs.items():
                j = find_match(ctrl_row['sentence'], cdf)
                if j is None:
                    unmatched_counts[cond] += 1
                    for col in ['output'] + BINARY_LABELS:
                        row['%s_%s' % (cond, col)] = None
                    for lab in BINARY_LABELS:
                        row['%s_flipped_%s' % (cond, lab)] = None
                    continue
                cand = cdf.iloc[j]
                row['%s_output' % cond] = cand['output']
                for lab in BINARY_LABELS:
                    row['%s_%s' % (cond, lab)] = bool(cand[lab])
                    row['%s_flipped_%s' % (cond, lab)] = bool(cand[lab]) != bool(ctrl_row[lab])
            per_sentence_rows.append(row)

    per_sent_df = pd.DataFrame(per_sentence_rows)

    # Drop any control sentence that failed to match in ANY condition, so the
    # agreement table is computed on the same set of items across conditions.
    n_before = len(per_sent_df)
    out_cols = ['%s_output' % c for c in CONDITIONS if '%s_output' % c in per_sent_df.columns]
    if out_cols:
        keep = per_sent_df[out_cols].notna().all(axis=1)
        per_sent_df = per_sent_df.loc[keep].reset_index(drop=True)
    n_after = len(per_sent_df)
    print('Dropped %d control sentence(s) with at least one unmatched condition '
          '(kept %d / %d).' % (n_before - n_after, n_after, n_before))

    per_sent_df.to_excel(PER_SENT_PATH, index=False)
    print('Per-sentence matrix saved: %s (n=%d)' % (PER_SENT_PATH, len(per_sent_df)))

    # Pooled summary: one row per (condition, binary)
    summary_rows = []
    for cond in CONDITIONS:
        for lab in BINARY_LABELS:
            flip_col = '%s_flipped_%s' % (cond, lab)
            if flip_col not in per_sent_df.columns:
                continue
            mask = per_sent_df[flip_col].notna()
            n = int(mask.sum())
            if n == 0:
                continue
            flips = per_sent_df.loc[mask, flip_col].astype(bool)
            flip_rate = float(flips.mean())
            agreement = 1.0 - flip_rate
            # per-subject breakdown
            per_subj = (
                per_sent_df.loc[mask]
                .groupby('subject')[flip_col]
                .apply(lambda s: round(float(s.astype(bool).mean()), 3))
                .to_dict()
            )
            summary_rows.append({
                'condition': cond,
                'binary': lab,
                'n_sentences_matched': n,
                'n_unmatched': unmatched_counts.get(cond, 0),
                'agreement_with_control': round(agreement, 4),
                'flip_rate_vs_control': round(flip_rate, 4),
                'control_positive_rate': round(float(per_sent_df['control_%s' % lab].mean()), 4),
                'condition_positive_rate': round(
                    float(per_sent_df.loc[mask, '%s_%s' % (cond, lab)].astype(bool).mean()), 4
                ),
                'per_subject_flip_rate': str(per_subj),
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    print('Summary saved: %s' % SUMMARY_PATH)
    print()
    print(summary_df.to_string(index=False))


if __name__ == '__main__':
    main()
