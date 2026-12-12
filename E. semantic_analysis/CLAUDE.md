# E. semantic_analysis/ — CLAUDE.md

`create_dataframe.py` is the only script here. It builds the canonical long-format table at `reviews/data/features_and_recalls.xlsx` — the single source of truth for every downstream statistical analysis.

## What it reads

| Source | Provides |
|---|---|
| `A. script_prompting/story_segs.xlsx` (sheet `{story}_segs`) | canonical event list per story |
| `semantic_features/keep_ids.npy` | which event indices to retain per story |
| `semantic_features/PriorKnowledge_allstories_mpnet.pkl` | `prior` column (similarity to NarrativeXL corpus) |
| `semantic_features/centrality_mpnet_{story}.npy` | `centrality` column |
| `semantic_features/PPL_context_gpt2_{story}.npy` | `PPL_context` column (contextual surprisal) |
| `GPT_output/results_arrays/{confab,conflict,inference,participant_ids}_{story}.npy` | classification arrays |
| `GPT_output/memory_classification/{story}/*.xlsx` | per-participant classified recalls |
| `GPT_output/event_matching/{story}/*.xlsx` | per-recall event-match index |

Stories: `pieman`, `eyespy`, `oregontrail`, `baseball`.

## Row derivations

- `correct = (conflict == 1) & (confab == 0)` (NaN if `conflict` is NaN)
- `false = (conflict == 0) | (confab == 1)` (NaN if `conflict` is NaN)
- `recall = 1` if `confab` is non-NaN for that (participant, event), else `0`
- Recall sentence + `output` labels are aggregated per event via `process_recall_df` (splits GPT's `"1) ... 2) ... 3) ..."` into `factual errors | confabulations | inferences`).

## Downstream consumers

- `reviews/fig4_tab1_lmm/LMM_semantic_measures.Rmd` — main GLMM → Figure 4 + Table 1
- `reviews/tab_*/` — most supp tables / robustness analyses
- `reviews/figS1_outcome_correlations/corr_outcome.py`, `reviews/figS2_predictor_correlations/corr_predictor.py` — supp figures
- `F. semantic_analysis_variants/create_dataframe_model_variants.py` — rebuilds with alternate embedding/LM
