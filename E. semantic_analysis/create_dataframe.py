#%%
import os, re
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
BASE_PATH = Path(__file__).resolve().parents[1]  # repo root
SAVE_PATH = str(BASE_PATH / 'GPT_output' / 'results_arrays')
base_path = str(BASE_PATH)  # kept for compatibility with later cells
def process_recall_df(df):
    # keep only needed columns
    df = df[['sentence', 'ind', 'output']]

    # function to split "1) ... 2) ... 3) ..." into parts
    def split_output(text):
        parts = re.split(r'\d\)\s*', text)[1:]  # remove leading empty
        return parts  # [part1, part2, part3]

    # aggregation function for output
    def merge_outputs(series):
        split_rows = [split_output(x) for x in series]
        
        # transpose: group all "1)", "2)", "3)" together
        merged = []
        for i in range(len(split_rows[0])):  # assuming always 3 parts
            combined = " | ".join(row[i] for row in split_rows)
            merged.append(combined)
        
        # rebuild string with labels
        labels = ["factual errors", "confabulations", "inferences"]
        final = " ".join(f"{label}: {content}" for label, content in zip(labels, merged))
        
        return final

    # group and aggregate
    df_merged = df.groupby('ind').agg({
        'sentence': lambda x: " | ".join(x),
        'output': merge_outputs
    }).reset_index()
    return df_merged
def check_correct(t, c):
    return np.nan if np.isnan(t) else (t == 1 and c == 0)
# Vectorize the function to apply it element-wise
vectorize_correct = np.vectorize(check_correct,otypes=[object])

def check_false(t, c):
    return np.nan if np.isnan(t) else (t == 0 or c == 1)
# Vectorize the function to apply it element-wise
vectorize_false = np.vectorize(check_false,otypes=[object])

def find_index_for_sum(nums, target_sum):
    current_sum = 0
    for index, num in enumerate(nums):
        current_sum += num
        if current_sum == target_sum:
            return index
    return -1  # Return -1 if the target sum is not reached

story_ids = ['pieman','eyespy','oregontrail','baseball']
model_ids = ['mpnet', 'mpnet','gpt2'] # prior knowledge, centrality, surprisal
axis = 0  # 0=event, 1=subject
arr_perc_false = []
arr_perc_correct = []
arr_perc_conflict = []
arr_perc_overlap = []
arr_perc_confab = []
arr_perc_inference = []
df_all = pd.DataFrame(columns=['story_id', 'par_id', 'event_id','story text', 'centrality', 'PPL_context', 'prior',
                                 'recall', 'conflict', 'confab', 'correct','false','inference','length'])
df_recalls_all = pd.DataFrame(columns=['sentence', 'output', 'event_id', 'par_id','story_id'])
keep_ids = np.load(base_path+'/semantic_features/keep_ids.npy',allow_pickle=True)
with open(base_path+'/semantic_features/PriorKnowledge_allstories_%s.pkl' % model_ids[0], 'rb') as file:
    pickled_prior=pickle.load(file)
n=0
for j, (story_id) in enumerate(story_ids):
    recall_path = base_path+'/GPT_output/memory_classification/%s' % story_id  # the already rated recall transcripts
    recall_paths = [recall_path + '/'+x
                    for x in os.listdir(recall_path)]
    story_segs = pd.read_excel(base_path+'/A. script_prompting/story_segs.xlsx',
                               sheet_name='%s_segs' % story_id)['events'].to_list()
    story_segs = np.array(story_segs)[keep_ids[j]]
    # features of the sentences
    centrality = np.load(base_path+'/semantic_features/centrality_%s_%s.npy' % (model_ids[1],story_id))
    prior = pickled_prior[j]
    PPL_context = np.load(base_path+'/semantic_features/PPL_context_%s_%s.npy' % (model_ids[2],story_id))
    # performance
    match_path = base_path+'/GPT_output/event_matching/%s' % story_id
    confab = np.load(SAVE_PATH+'/confab_%s.npy'%(story_id))[:, keep_ids[j]]
    true = np.load(SAVE_PATH+'/conflict_%s.npy'%(story_id))[:, keep_ids[j]]
    inference = np.load(SAVE_PATH+'/inference_%s.npy'%(story_id))[:, keep_ids[j]]
    par_id_order = np.load(SAVE_PATH+'/participant_ids_%s.npy' % story_id)    
    correct = vectorize_correct(true, confab).astype(float)
    false = vectorize_false(true,confab).astype(float)
    # match sentences
    df_recalls = pd.DataFrame(columns=['sentence', 'output', 'event_id', 'par_id'])
    for p, path in enumerate(recall_paths):
        df = pd.read_excel(path)  # false mem result
        df_match = pd.read_excel(match_path + '/' + os.path.basename(path))  # matching result
        df = df.merge(df_match, on='sentence',how='left')
        df = process_recall_df(df)
        df['par_id'] = os.path.basename(path).split('_')[0]
        df['event_id'] = df['ind']
        df_recalls = pd.concat([df_recalls,df[['sentence', 'output', 'event_id', 'par_id']]],ignore_index=True)
    df_recalls['story_id'] = story_id
    # event_id starts from 1
    df_recalls_all = pd.concat([df_recalls_all,df_recalls],ignore_index=True)
    # add data
    for i in range(confab.shape[0]):  # person
        for k in range(confab.shape[1]):  # event
            if np.isnan(confab[i,k]):
                recall = 0
            else:
                recall = 1
            par_id = par_id_order[i]
            #par_id = os.path.basename(recall_paths[i]).split('_')[0]
            event_id = find_index_for_sum(keep_ids[j], k+1)+1
            df_all.loc[n] = [story_id, par_id, event_id, story_segs[k], centrality[k], PPL_context[k], prior[k],
                             recall, true[i,k], confab[i,k], correct[i,k],false[i,k],
                             inference[i,k],len(story_segs[k])]
            n+=1

df_all2 = df_all.merge(df_recalls_all, on=['story_id', 'par_id', 'event_id'],how='left')
df_all2.to_excel(base_path+'/tables_figures/data/features_and_recalls.xlsx')
# df_all.to_excel(base_path+'/tables_figures/data/features.xlsx')
