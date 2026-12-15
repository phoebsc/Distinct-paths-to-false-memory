"""
from the NarrativeXL dataset, extract an average embedding as the general "prior knowledge"
"""
import pandas as pd
import os, re, pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
from torch import Tensor

WINDOW_SIZE = 55
col_sep = "###THISISOURUNIQUECOLUMNSEPARATORUNLIKELYTOBEENCOUNTEREDINANYBOOK###"
line_sep = "###THISISOURUNIQUELINESEPARATORUNLIKELYTOBEENCOUNTEREDINANYBOOK###"

# NarrativeXL corpus (download separately — see README)
NARRATIVEXL_ROOT = Path(os.environ.get('NARRATIVEXL_ROOT', 'NarrativeXL_DATA_Oct21_2023'))
path1 = NARRATIVEXL_ROOT / 'TrueAndFalseSummaries' / 'TestSet500'
path2 = NARRATIVEXL_ROOT / 'TrueAndFalseSummaries' / 'TrainSet1000'

BASE_PATH = Path(__file__).resolve().parents[1]  # repo root
save_path = BASE_PATH / 'semantic_features' / 'narrativeXL_embed' / 'mpnet'
save_path.mkdir(parents=True, exist_ok=True)

files_test = os.listdir(path1)
files_train = os.listdir(path2)

# model setup
def embed_mpnet(input_texts):
    model = SentenceTransformer('all-mpnet-base-v2')
    docs_embeddings = model.encode(input_texts, normalize_embeddings=False)

    return docs_embeddings

def read_file(filename):
    with open(filename, "r",errors="ignore") as f:
        content = f.read()
    # Split the content by the custom line separator to get rows
    raw_rows = content.split(line_sep)
    # Build a list of rows (lists of columns)
    all_rows = []
    for row in raw_rows:
        # Skip entirely blank lines (if any appear)
        if not row.strip():
            continue
        columns = row.split(col_sep)
        all_rows.append(columns)
    # The first row is presumably your header
    header = all_rows[0]
    data_rows = all_rows[1:]
    # Create a DataFrame
    df = pd.DataFrame(data_rows, columns=header)
    txt = ' '.join(df['BookChunks'])
    del df
    return txt

if __name__ == "__main__":
    files_test = os.listdir(path1)
    files_train = os.listdir(path2)
    for source_dir, files in [(path1, files_test), (path2, files_train)]:
        for ff in files:
            filename = source_dir / ff
            out_pkl = save_path / (Path(ff).stem + '_embed.pkl')
            if out_pkl.exists():
                print('skip ' + Path(ff).name)
                continue
            txt = read_file(filename)
            txt = txt.replace('\\n', ' ')
            txt = txt.replace('\\t', ' ')
            txt = txt.replace('\\', ' ')
            txt = txt.replace('\n', ' ')
            txt = re.sub(' +', ' ', txt)
            txt = txt.split()
            txt = [' '.join(txt[i:i + WINDOW_SIZE]) for i in range(0, len(txt), WINDOW_SIZE)]

            embeddings = embed_mpnet(txt)

            with open(out_pkl, 'wb') as f:
                pickle.dump(embeddings, f)
