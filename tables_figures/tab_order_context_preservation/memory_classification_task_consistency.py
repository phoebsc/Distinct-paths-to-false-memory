import os
import pandas as pd
import tiktoken
from langchain.schema import (
    SystemMessage
)
from langchain.prompts.chat import (
    ChatPromptTemplate,
    AIMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chat_models import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferWindowMemory

def clean_text(text):
    unwanted_char = '\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\x0c\r\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f\x7f\x80\x81\x82\x83\x84\x85\x86\x87\x88\x89\x8a\x8b\x8c\x8d\x8e\x8f\x90\x91\x92\x93\x94\x95\x96\x97\x98\x99\x9a\x9b\x9c\x9d\x9e\x9f\xa0\xa1\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xab\xac\xad\xae\xaf\xb0\xb1\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xbb\xbc\xbd\xbe\xbf\xc0\xc1\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xcb\xcc\xcd\xce\xcf\xd0\xd1\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9\xda\xdb\xdc\xdd\xde\xdf\xe0\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xeb\xec\xed\xee\xef\xf0\xf1\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa\xfb\xfc\xfd\xfe\xff'
    text = "".join([(" " if n in unwanted_char else n) for n in text if n not in unwanted_char])
    return text

def encoding_getter(encoding_type: str):
    """
    Returns the appropriate encoding based on the given encoding type (either an encoding string or a model name).
    """
    if "k_base" in encoding_type:
        return tiktoken.get_encoding(encoding_type)
    else:
        return tiktoken.encoding_for_model(encoding_type)

def tokenizer(string: str, encoding_type: str) -> list:
    """
    Returns the tokens in a text string using the specified encoding.
    """
    encoding = encoding_getter(encoding_type)
    tokens = encoding.encode(string)
    return tokens

from pathlib import Path as _P; PROJECT_ROOT = str(_P(__file__).resolve().parents[2])  # repo root

# Load OPENAI_API_KEY from project .env (python-dotenv not installed; parse manually)
env_path = os.path.join(PROJECT_ROOT, '.env')
if 'OPENAI_API_KEY' not in os.environ and os.path.isfile(env_path):
    with open(env_path, encoding='utf-8') as _f:
        for _line in _f:
            _line = _line.strip()
            if not _line or _line.startswith('#') or '=' not in _line:
                continue
            _k, _v = _line.split('=', 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

model = 'gpt-4o-2024-05-13'
# TRANSCRIPT_PATH must point to raw recall transcripts (not included; see OSF https://osf.io/cmxae/). Set via env var or hard-code here.
TRANSCRIPT_PATH = os.environ.get('RECALL_TRANSCRIPT_PATH', '')
REFERENCE_XLSX = os.path.join(PROJECT_ROOT, 'Exp1/stimuli_sheets/pieman.xlsx')
OUTPUT_BASE = os.path.join(PROJECT_ROOT, 'tables_figures/tab_order_context_preservation/consistency_runs')
COMPARISON_PATH = os.path.join(PROJECT_ROOT, 'tables_figures/tab_order_context_preservation/pieman_consistency_comparison.xlsx')
N_RUNS = 5
story_id = 'pieman'

# Determine which transcripts to process from the reference Excel's subject column
ref_df = pd.read_excel(REFERENCE_XLSX)
subject_basenames = ref_df['subject'].apply(lambda x: os.path.basename(x)).unique()
# Each subject path ends in '<transcript>.txt.xlsx'; strip the trailing '.xlsx' to recover the transcript filename
transcript_files = [b[:-len('.xlsx')] if b.endswith('.xlsx') else b for b in subject_basenames]

# Build the chat prompt once; the prompt structure is identical across runs and subjects
prompt_path = os.path.join(PROJECT_ROOT, 'A. script_prompting/memory_classification_prompts/%s_prompt.txt' % story_id)
with open(prompt_path, encoding='utf-8') as f:
    content = f.read()
    system, examples_raw = content.split('##')
system_message_prompt = SystemMessage(content=system)
human_template = "Current conversation: {history} \nPsychologist: {input}"
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)
examples = [e for e in examples_raw.split('\nPsychologist: ') if len(e) > 1]
example_prompts = []
for example in examples:
    human, ai = example.split('\nanswer: ')
    human = HumanMessagePromptTemplate.from_template('The next recall sentence:' + human)
    ai = AIMessagePromptTemplate.from_template(ai.replace('\n', ''))
    example_prompts.extend([human, ai])
chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt] + example_prompts + [human_message_prompt])

# Run the classification N_RUNS times, saving each run's outputs into its own folder
transcript_folder = os.path.join(TRANSCRIPT_PATH, story_id)
for run_idx in range(1, N_RUNS + 1):
    run_dir = os.path.join(OUTPUT_BASE, 'run_%d' % run_idx)
    os.makedirs(run_dir, exist_ok=True)
    for file in transcript_files:
        file_path = os.path.join(run_dir, file + '.xlsx')
        if os.path.isfile(file_path):
            continue
        with open(os.path.join(transcript_folder, file), encoding='latin1') as f:
            contents = clean_text(f.read())
        sents = contents.replace('?', '.').replace('!', '.').split('.')
        # if fewer than 10 words, combine with the previous sentence
        new_sents = []
        for sent in sents:
            nletter = len([s for s in sent.split(' ') if len(s) > 1])
            if nletter < 10 and len(new_sents) > 0:
                new_sents[-1] = new_sents[-1] + ' ' + sent + '.'
            else:
                new_sents.append(sent + '.')
        # Fresh chat + memory per (run, file) so each run is independent
        chat = ChatOpenAI(model_name=model, temperature=0)
        conversation = ConversationChain(
            prompt=chat_prompt,
            llm=chat,
            verbose=True,
            memory=ConversationBufferWindowMemory(k=5)
        )
        df = pd.DataFrame(columns=['sentence', 'output', 'note'])
        n = 0
        for sent in new_sents:
            output = conversation.predict(input='The next recall sentence: """' + sent + '"""').replace('\nAI: ', '').replace('AI: ', '')
            df.loc[n] = [sent, output, '']
            n += 1
        df.to_excel(file_path)

# Build the comparison: for every row in the reference, pull the matching sentence's output from each run.
# Reference sentences in pieman.xlsx don't always match the freshly-parsed sentences exactly — internal
# whitespace can differ and one side may include extra trailing text. So match in three tiers:
#   (1) exact equality after collapsing all whitespace runs to single spaces (case-insensitive),
#   (2) substring containment in either direction (also whitespace-normalized),
#   (3) longest common prefix as a tiebreaker if multiple candidates contain each other.
import re as _re

def _norm(s):
    return _re.sub(r'\s+', ' ', str(s)).strip().lower()

def _find_match(target_sentence, run_df):
    target_n = _norm(target_sentence)
    norms = [_norm(s) for s in run_df['sentence']]
    # Tier 1: exact normalized
    for j, n in enumerate(norms):
        if n == target_n:
            return j
    # Tier 2: substring (either direction)
    candidates = [j for j, n in enumerate(norms) if target_n in n or n in target_n]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        # Tier 3: longest common prefix
        return max(candidates, key=lambda j: len(os.path.commonprefix([norms[j], target_n])))
    return None

comparison_df = ref_df.copy()
run_columns = ['output_run_%d' % i for i in range(1, N_RUNS + 1)]
for col in run_columns:
    comparison_df[col] = ''

for i, row in ref_df.iterrows():
    basename = os.path.basename(row['subject'])  # e.g., 'P47_pieman.txt.xlsx'
    for run_idx in range(1, N_RUNS + 1):
        run_file = os.path.join(OUTPUT_BASE, 'run_%d' % run_idx, basename)
        if not os.path.isfile(run_file):
            continue
        run_df = pd.read_excel(run_file)
        j = _find_match(row['sentence'], run_df)
        if j is not None:
            comparison_df.at[i, 'output_run_%d' % run_idx] = run_df.iloc[j]['output']

comparison_df.to_excel(COMPARISON_PATH, index=False)
