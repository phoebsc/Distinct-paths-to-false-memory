# Distinct paths to false memory

Analysis pipeline for [*Distinct paths to false memory revealed in hundreds of narrative recalls*](https://osf.io/sfqea_v1) (Chen, Raccah, Vo, Poeppel, Gureckis). All human data referenced here (behavioral JSONs, verbatim recall transcripts) live on the [OSF project](https://osf.io/cmxae/).

## Installation

```sh
uv sync
```

Then run anything with `uv run python <script>` or `uv run Rscript <script>`.

## How the pipeline fits together

```
raw recalls (OSF)
  → A. script_prompting/           annotate with GPT-4o (classification + event matching)
  → B. read_GPT_output/            merge into results_arrays/
                                   ────────────┐
narrative stimuli                              │
  → D. compute_semantic_features/  centrality, similarity-to-narrative-corpus, surprisal
                                   ────────────┤
  → E. semantic_analysis/          build the master long-format table
                                       features_and_recalls.xlsx
                                   ────────────┤
  → reviews/fig*/, tab*/           each folder produces one paper figure or table
```

All downstream analysis reads **`reviews/data/features_and_recalls.xlsx`**.

## Folder guide

### Pipeline (run in order to regenerate from raw transcripts)

| Folder | What it does |
|---|---|
| `A. script_prompting/` | GPT-4o classification of recall sentences + event matching. Prompts are in-folder. |
| `B. read_GPT_output/` | Merges per-participant classifier outputs into stacked NumPy arrays under `GPT_output/results_arrays/`. |
| `C. human_validation/` | Analyzes `Exp1/` and `Exp2/` participant data for human validation of AI labels. |
| `D. compute_semantic_features/` | Computes the three semantic features used in the LMM: `centrality`, similarity-to-narrative-corpus (`prior`), contextual surprisal (`PPL_context`). |
| `E. semantic_analysis/` | `create_dataframe.py` builds `reviews/data/features_and_recalls.xlsx` — the canonical long-format table everything downstream reads. |
| `F. semantic_analysis_variants/` | Rebuilds the master table with alternate embedding/LM model combinations. Produces Supplementary Table S5. |

### Paper-figure code (`reviews/`)

Each `fig*/` or `tab*/` subfolder produces **one paper figure or table**:

| Folder | Paper artifact |
|---|---|
| `reviews/fig2_validation_classification/` | Figure 2 (validation + classification summary) |
| `reviews/fig4_tab1_lmm/` | Figure 4 + Table 1 (GLMM betas + full coefficient table) |
| `reviews/figS1_outcome_correlations/` | Supp Fig S1 (correlations among outcome rates) |
| `reviews/figS2_predictor_correlations/` | Supp Fig S2 (correlations among semantic predictors) |
| `reviews/tab_inference_removed/` | Supp table: LMM with inference-labeled sentences removed |
| `reviews/tab_vif_diss/` | Supp tables: VIF diagnostics + multivariate dissociation |
| `reviews/tab_order_context_preservation/` | Supp table: GPT-4o label stability under re-runs / shuffled context |
| `reviews/tab_recency_primacy/` | Supp analysis: serial-position effects on recall |
| `reviews/tab_narrativeXL_centroid_similarity/` | Supp tables: NarrativeXL embedding clustering + per-cluster centroid similarity |

`reviews/data/features_and_recalls.xlsx` is the canonical table. `reviews/figures/` collects the rendered figure files.

### Experiments (human validation data)

| Folder | Paper label | OSF location |
|---|---|---|
| `Exp1/` | Experiment 1 (online open-ended) | `osf.io/cmxae/exp1/` |
| `Exp2/` | Experiment 2 (online comprehension) | `osf.io/cmxae/exp2/` |
| `Exp3A/` | Experiment 3A (expert open-ended) | `osf.io/cmxae/exp3a/` |
| `Exp3B/` | Experiment 3B (expert 2AFC factual vs. confab) | `osf.io/cmxae/exp3b/` |

Each `Exp*/data/` is empty in the repo — download the ratings JSON from OSF and place it there. See each `Exp*/data/README.md`.

### Data folders (checked into the repo)

- `GPT_output/` — GPT-4o classifier outputs (per-story memory-classification and event-matching xlsx, plus stacked `results_arrays/*.npy`). Also on OSF.
- `semantic_features/` — derived feature arrays (`centrality_*`, `PPL_context_*`, `PriorKnowledge_*`, `keep_ids.npy`). Regenerable from `D.`; also on OSF.
