import os, re
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer

project_root = str(Path(__file__).resolve().parents[1])  # repo root
def find_index_for_sum(nums, target_sum):
    current_sum = 0
    for index, num in enumerate(nums):
        current_sum += num
        if current_sum == target_sum:
            return index
    return -1  # Return -1 if the target sum is not reached

story_ids = ['pieman','eyespy','oregontrail','baseball']
model_ids = ['mpnet', 'mpnet','gpt2'] # prior knowledge, centrality, surprisal

df_prior = pd.DataFrame(columns=['story_id', 'event_id', 'event_text','similarity to prior corpus', 'semantic centrality', 'contextual surprisal'])
keep_ids = np.load(project_root+'/semantic_features/keep_ids.npy',allow_pickle=True)
with open(project_root+'/semantic_features/PriorKnowledge_allstories_%s.pkl' % model_ids[0], 'rb') as file:
    pickled_prior=pickle.load(file)
model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
n=0
embeddings = []
for j, story_id in enumerate(story_ids):
    story_segs = pd.read_excel(project_root+'/A. script_prompting/story_segs.xlsx',
                               sheet_name='%s_segs' % story_id)['events'].to_list()
    story_segs = np.array(story_segs)[keep_ids[j]]
    # features of the sentences
    prior = pickled_prior[j]
    centrality = np.load(project_root+'/semantic_features/centrality_%s_%s.npy' % (model_ids[1],story_id))
    PPL_context = np.load(project_root+'/semantic_features/PPL_context_%s_%s.npy' % (model_ids[2],story_id))
    # embedding
    story_embedding = model.encode(story_segs)
    # add data
    for k in range(len(prior)):  # event
        event_id = find_index_for_sum(keep_ids[j], k+1)
        df_prior.loc[n] = [story_id, event_id, story_segs[k], prior[k], centrality[k], PPL_context[k]]
        n+=1
    embeddings.extend(story_embedding)
np.save(project_root+'/tables_figures/data/extract_features_story_embeddings.npy', np.array(embeddings))
df_prior.to_excel(project_root+'/tables_figures/data/extract_features_prior.xlsx')
