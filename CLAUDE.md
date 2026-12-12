# CLAUDE.md

Analysis pipeline for **"Distinct paths to false memory revealed in hundreds of narrative recalls"** (Chen, Raccah, Vo, Poeppel, Gureckis). Human data on OSF: https://osf.io/cmxae/. See `README.md` for install (`uv sync`).

## Canonical dataset

`reviews/data/features_and_recalls.xlsx` is the master long-format table (story × participant × event) that every downstream statistical analysis reads. It is built by `E. semantic_analysis/create_dataframe.py`.

### Build chain

```
A. script_prompting/           GPT-4o classification + event matching     → GPT_output/memory_classification/, event_matching/
B. read_GPT_output/            stack per-participant outputs              → GPT_output/results_arrays/*.npy
D. compute_semantic_features/  centrality, similarity-to-corpus, surprisal → semantic_features/*.npy, *.pkl
E. semantic_analysis/create_dataframe.py                                  → reviews/data/features_and_recalls.xlsx
```

Columns of the master table: `story_id`, `par_id`, `event_id`, `story text`, `centrality`, `PPL_context` (contextual surprisal), `prior` (similarity to narrative corpus, computed via NarrativeXL), `recall`, `conflict`, `confab`, `correct`, `false`, `inference`, `length`, `sentence`, `output`.

## Paper ↔ repo naming

| Paper                                    | Repo     | OSF         |
|------------------------------------------|----------|-------------|
| Experiment 1 (online, open-ended)        | `Exp1/`  | `exp1/`     |
| Experiment 2 (online, comprehension)     | `Exp2/`  | `exp2/`     |
| Experiment 3A (expert, open-ended)       | `Exp3A/` | `exp3a/`    |
| Experiment 3B (expert, 2AFC error-type)  | `Exp3B/` | `exp3b/`    |

Raw ratings JSONs are not checked in — each `Exp*/data/README.md` points to the OSF location.

## Per-figure/table code

Every subfolder under `reviews/` named `fig*/` or `tab*/` produces exactly one paper figure or table:

- `reviews/fig2_validation_classification/` — Figure 2 (validation + summary)
- `reviews/fig4_tab1_lmm/` — Figure 4 + Table 1
- `reviews/figS1_outcome_correlations/` — Supp Fig S1
- `reviews/figS2_predictor_correlations/` — Supp Fig S2
- `reviews/tab_inference_removed/` — supp table, LMM with inferences dropped
- `reviews/tab_vif_diss/` — supp tables, VIF + multivariate dissociation
- `reviews/tab_order_context_preservation/` — supp table, classifier stability
- `reviews/tab_recency_primacy/` — supp analysis, serial-position effects
- `reviews/tab_narrativeXL_centroid_similarity/` — supp tables, NarrativeXL clustering

`reviews/data/` holds the master xlsx and intermediate artifacts. `reviews/figures/` collects rendered SVG/PDF outputs. `F. semantic_analysis_variants/` produces Supp Table S5 (alternate embedding/LM combinations).

Figures 1 and 3 (schematics) are drawn in Illustrator — no code in this repo.
