"""
Reviewer-comment experiment: sentence-order and conversational-history sensitivity.

For each (subject, condition) pair, classify every parsed recall sentence with
gpt-4o-2024-05-13 + the production prompt, varying only:
  - ConversationBufferWindowMemory(k)
  - the order in which sentences are presented

Conditions (see PLAN.md):
  A_k0       : k=0,  original order      (no conversational history)
  D_k1       : k=1,  original order      (minimal history)
  D_k10      : k=10, original order      (larger window)
  B_shuffled : k=5,  shuffled per subject
  C_reverse  : k=5,  reversed
The k=5 / original-order "control" is the existing production file at
GPT_output/memory_classification/pieman/<subject>.txt.xlsx -- not regenerated here.

Outputs: tables_figures/tab_order_context_preservation/output/<condition>/<subject>.txt.xlsx
with columns [sentence, output, presentation_index].

Idempotent: per-subject output xlsx exists ==> skip.
"""
import os
import random

import numpy as np
import pandas as pd
from langchain.schema import SystemMessage
from langchain.prompts.chat import (
    ChatPromptTemplate,
    AIMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chat_models import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferWindowMemory


from pathlib import Path as _P; PROJECT_ROOT = str(_P(__file__).resolve().parents[2])  # repo root

# Load OPENAI_API_KEY from project .env (python-dotenv not assumed)
env_path = os.path.join(PROJECT_ROOT, '.env')
if 'OPENAI_API_KEY' not in os.environ and os.path.isfile(env_path):
    with open(env_path, encoding='utf-8') as _f:
        for _line in _f:
            _line = _line.strip()
            if not _line or _line.startswith('#') or '=' not in _line:
                continue
            _k, _v = _line.split('=', 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))


MODEL = 'gpt-4o-2024-05-13'
STORY_ID = 'pieman'
# TRANSCRIPT_PATH must point to raw recall transcripts (not included; see OSF https://osf.io/cmxae/). Set via env var or hard-code here.
TRANSCRIPT_PATH = os.environ.get('RECALL_TRANSCRIPT_PATH', '')
REFERENCE_XLSX = os.path.join(PROJECT_ROOT, 'Exp1/stimuli_sheets/%s.xlsx' % STORY_ID)
OUTPUT_BASE = os.path.join(PROJECT_ROOT, 'tables_figures/tab_order_context_preservation/output')
PROMPT_PATH = os.path.join(PROJECT_ROOT, 'A. script_prompting/memory_classification_prompts/%s_prompt.txt' % STORY_ID)

# Plan calls for 5 subjects; current run uses the first 3 from the seeded sample.
N_SUBJECTS = 3

CONDITIONS = [
    # (id, k, order)
    ('A_k0',       0,  'original'),
    ('D_k1',       1,  'original'),
    ('D_k10',     10,  'original'),
    ('B_shuffled', 5,  'shuffled'),
    ('C_reverse',  5,  'reversed'),
]


def clean_text(text):
    unwanted_char = '\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\x0c\r\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f\x7f\x80\x81\x82\x83\x84\x85\x86\x87\x88\x89\x8a\x8b\x8c\x8d\x8e\x8f\x90\x91\x92\x93\x94\x95\x96\x97\x98\x99\x9a\x9b\x9c\x9d\x9e\x9f\xa0\xa1\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xab\xac\xad\xae\xaf\xb0\xb1\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xbb\xbc\xbd\xbe\xbf\xc0\xc1\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xcb\xcc\xcd\xce\xcf\xd0\xd1\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9\xda\xdb\xdc\xdd\xde\xdf\xe0\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xeb\xec\xed\xee\xef\xf0\xf1\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa\xfb\xfc\xfd\xfe\xff'
    return "".join([(" " if n in unwanted_char else n) for n in text if n not in unwanted_char])


def parse_sentences(transcript_path):
    """Production chunker: split on .?! then merge short fragments into previous."""
    with open(transcript_path, encoding='latin1') as f:
        contents = clean_text(f.read())
    sents = contents.replace('?', '.').replace('!', '.').split('.')
    new_sents = []
    for sent in sents:
        nletter = len([s for s in sent.split(' ') if len(s) > 1])
        if nletter < 10 and len(new_sents) > 0:
            new_sents[-1] = new_sents[-1] + ' ' + sent + '.'
        else:
            new_sents.append(sent + '.')
    return new_sents


def build_chat_prompt():
    with open(PROMPT_PATH, encoding='utf-8') as f:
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
    return ChatPromptTemplate.from_messages([system_message_prompt] + example_prompts + [human_message_prompt])


def order_indices(n_sents, order_kind, subject_basename):
    """Return a permutation of range(n_sents) for the given order kind."""
    base = list(range(n_sents))
    if order_kind == 'original':
        return base
    if order_kind == 'reversed':
        return list(reversed(base))
    if order_kind == 'shuffled':
        rng = random.Random(42 + hash(subject_basename))
        shuf = base[:]
        rng.shuffle(shuf)
        return shuf
    raise ValueError('unknown order kind: %s' % order_kind)


def choose_subjects():
    ref_df = pd.read_excel(REFERENCE_XLSX)
    basenames = ref_df['subject'].apply(lambda x: os.path.basename(x)).unique()
    transcripts = [b[:-len('.xlsx')] if b.endswith('.xlsx') else b for b in basenames]
    np.random.seed(42)
    chosen = np.random.choice(transcripts, size=5, replace=False)
    return list(chosen)[:N_SUBJECTS]


def run_condition(subject_file, cond_id, k, order_kind, chat_prompt):
    out_dir = os.path.join(OUTPUT_BASE, cond_id)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, subject_file + '.xlsx')
    if os.path.isfile(out_path):
        print('[skip] %s exists' % out_path)
        return

    transcript_path = os.path.join(TRANSCRIPT_PATH, STORY_ID, subject_file)
    sents = parse_sentences(transcript_path)
    order = order_indices(len(sents), order_kind, subject_file)

    chat = ChatOpenAI(model_name=MODEL, temperature=0)
    conversation = ConversationChain(
        prompt=chat_prompt,
        llm=chat,
        verbose=False,
        memory=ConversationBufferWindowMemory(k=k),
    )

    rows = []
    for pres_idx, sent_idx in enumerate(order):
        sent = sents[sent_idx]
        output = conversation.predict(
            input='The next recall sentence: """' + sent + '"""'
        ).replace('\nAI: ', '').replace('AI: ', '')
        rows.append({
            'sentence': sent,
            'output': output,
            'presentation_index': pres_idx,
            'original_index': sent_idx,
        })

    df = pd.DataFrame(rows, columns=['sentence', 'output', 'presentation_index', 'original_index'])
    df.to_excel(out_path, index=False)
    print('[done] %s (%d sentences)' % (out_path, len(rows)))


def main():
    subjects = choose_subjects()
    print('Subjects to process (%d): %s' % (len(subjects), subjects))
    chat_prompt = build_chat_prompt()
    for subj in subjects:
        for cond_id, k, order_kind in CONDITIONS:
            print('--- %s | %s (k=%d, order=%s) ---' % (subj, cond_id, k, order_kind))
            run_condition(subj, cond_id, k, order_kind, chat_prompt)


if __name__ == '__main__':
    main()
