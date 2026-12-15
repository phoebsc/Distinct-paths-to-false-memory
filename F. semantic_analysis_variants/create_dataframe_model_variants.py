"""
Reproduce features_and_recalls.xlsx with alternate semantic-feature model
combinations. Mirrors `create_dataframe_all rows.py` but loops over
(prior, centrality, surprisal) model triples and writes one xlsx per triple.

Variants produced:
  1. USE prior + USE centrality + GPT-2 surprisal
     -> F.semantic_analysis_variants/data/features_and_recalls_USE_USE_gpt2.xlsx
  2. USE prior + USE centrality + Pythia surprisal
     -> F.semantic_analysis_variants/data/features_and_recalls_USE_USE_pythia.xlsx

Assumes the underlying feature files already exist in `semantic_features/`
(built by `tables_figures/D. compute_semantic_features/2..4.*.py`). Uses GPT-4o
classifier outputs under `GPT_output/output_gpt4o/`, matching the canonical
table.
"""
import os, re
import pandas as pd
import numpy as np
import pickle

from pathlib import Path
BASE_PATH = Path(__file__).resolve().parents[1]  # repo root
base_path = str(BASE_PATH)
SAVE_PATH = str(BASE_PATH / 'GPT_output' / 'results_arrays')
RECALL_ROOT = str(BASE_PATH / 'GPT_output' / 'memory_classification')
MATCH_ROOT = str(BASE_PATH / 'GPT_output' / 'event_matching')


def process_recall_df(df):
    df = df[['sentence', 'ind', 'output']]

    def split_output(text):
        return re.split(r'\d\)\s*', text)[1:]

    def merge_outputs(series):
        split_rows = [split_output(x) for x in series]
        merged = []
        for i in range(len(split_rows[0])):
            merged.append(" | ".join(row[i] for row in split_rows))
        labels = ["factual errors", "confabulations", "inferences"]
        return " ".join(f"{label}: {content}" for label, content in zip(labels, merged))

    return df.groupby('ind').agg({
        'sentence': lambda x: " | ".join(x),
        'output': merge_outputs,
    }).reset_index()


def check_correct(t, c):
    return np.nan if np.isnan(t) else (t == 1 and c == 0)


def check_false(t, c):
    return np.nan if np.isnan(t) else (t == 0 or c == 1)


vectorize_correct = np.vectorize(check_correct, otypes=[object])
vectorize_false = np.vectorize(check_false, otypes=[object])


def find_index_for_sum(nums, target_sum):
    current_sum = 0
    for index, num in enumerate(nums):
        current_sum += num
        if current_sum == target_sum:
            return index
    return -1


def build_dataframe(model_ids):
    """model_ids: [prior_model, centrality_model, surprisal_model]"""
    story_ids = ['pieman', 'eyespy', 'oregontrail', 'baseball']

    df_all = pd.DataFrame(columns=[
        'story_id', 'par_id', 'event_id', 'story text',
        'centrality', 'PPL_context', 'prior',
        'recall', 'conflict', 'confab', 'correct', 'false', 'inference', 'length',
    ])
    df_recalls_all = pd.DataFrame(columns=['sentence', 'output', 'event_id', 'par_id', 'story_id'])

    keep_ids = np.load(base_path + '/semantic_features/keep_ids.npy', allow_pickle=True)
    with open(base_path + f'/semantic_features/PriorKnowledge_allstories_{model_ids[0]}.pkl', 'rb') as f:
        pickled_prior = pickle.load(f)

    n = 0
    for j, story_id in enumerate(story_ids):
        recall_path = f'{RECALL_ROOT}/{story_id}'
        recall_paths = [f'{recall_path}/{x}' for x in os.listdir(recall_path)]

        story_segs = pd.read_excel(
            base_path + '/A. script_prompting/story_segs.xlsx',
            sheet_name=f'{story_id}_segs',
        )['events'].to_list()
        story_segs = np.array(story_segs)[keep_ids[j]]

        centrality = np.load(base_path + f'/semantic_features/centrality_{model_ids[1]}_{story_id}.npy')
        prior = pickled_prior[j]
        PPL_context = np.load(base_path + f'/semantic_features/PPL_context_{model_ids[2]}_{story_id}.npy')

        match_path = f'{MATCH_ROOT}/{story_id}'
        confab = np.load(f'{SAVE_PATH}/confab_{story_id}.npy')[:, keep_ids[j]]
        true = np.load(f'{SAVE_PATH}/conflict_{story_id}.npy')[:, keep_ids[j]]
        inference = np.load(f'{SAVE_PATH}/inference_{story_id}.npy')[:, keep_ids[j]]
        par_id_order = np.load(f'{SAVE_PATH}/participant_ids_{story_id}.npy')
        correct = vectorize_correct(true, confab).astype(float)
        false = vectorize_false(true, confab).astype(float)

        df_recalls = pd.DataFrame(columns=['sentence', 'output', 'event_id', 'par_id'])
        for path in recall_paths:
            df = pd.read_excel(path)
            df_match = pd.read_excel(f'{match_path}/{os.path.basename(path)}')
            df = df.merge(df_match, on='sentence', how='left')
            df = process_recall_df(df)
            df['par_id'] = os.path.basename(path).split('_')[0]
            df['event_id'] = df['ind']
            df_recalls = pd.concat(
                [df_recalls, df[['sentence', 'output', 'event_id', 'par_id']]],
                ignore_index=True,
            )
        df_recalls['story_id'] = story_id
        df_recalls_all = pd.concat([df_recalls_all, df_recalls], ignore_index=True)

        for i in range(confab.shape[0]):
            for k in range(confab.shape[1]):
                recall = 0 if np.isnan(confab[i, k]) else 1
                par_id = par_id_order[i]
                event_id = find_index_for_sum(keep_ids[j], k + 1) + 1
                df_all.loc[n] = [
                    story_id, par_id, event_id, story_segs[k],
                    centrality[k], PPL_context[k], prior[k],
                    recall, true[i, k], confab[i, k],
                    correct[i, k], false[i, k], inference[i, k], len(story_segs[k]),
                ]
                n += 1

    return df_all.merge(df_recalls_all, on=['story_id', 'par_id', 'event_id'], how='left')


VARIANTS = [
    (['USE', 'USE', 'gpt2'], 'features_and_recalls_USE_USE_gpt2.xlsx'),
    (['USE', 'USE', 'pythia'], 'features_and_recalls_USE_USE_pythia.xlsx'),
]

if __name__ == '__main__':
    for model_ids, out_name in VARIANTS:
        print(f'Building {out_name} with model_ids={model_ids} ...')
        df = build_dataframe(model_ids)
        out_path = f'{base_path}/F.semantic_analysis_variants/data/{out_name}'
        df.to_excel(out_path)
        print(f'  -> wrote {out_path}  shape={df.shape}')
