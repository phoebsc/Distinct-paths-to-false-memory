# Data for `tables_figures/`

This folder holds the analysis-input files that `tables_figures/figN_*/` and
`tables_figures/tabN_*/` scripts read. To keep the public repository lean, the
data are hosted on [OSF](https://osf.io/cmxae/) (folder `Analyzed_data_sheets/`) rather than checked in.

## Usage

Download the files from OSF and place them under the repository root at the
paths listed below. All code paths in the repo resolve to these post-download
locations.

| File | Place in local clone at |
|---|---|
| `features_and_recalls.xlsx` | `tables_figures/data/features_and_recalls.xlsx` |
| `features_and_recalls_with_centroid_similarity.xlsx` | `tables_figures/data/features_and_recalls_with_centroid_similarity.xlsx` |
| `extract_features_prior.xlsx` | `tables_figures/data/extract_features_prior.xlsx` |
| `extract_features_story_embeddings.npy` | `tables_figures/data/extract_features_story_embeddings.npy` |
| `story_event_closest_centroid.csv` | `tables_figures/data/story_event_closest_centroid.csv` |
| `subject_distribution.xlsx` | `tables_figures/data/subject_distribution.xlsx` |
| `pieman_order_context_per_sentence.xlsx` | `tables_figures/tab_order_context_preservation/pieman_order_context_per_sentence.xlsx` |
| `pieman_order_context_summary.csv` | `tables_figures/tab_order_context_preservation/pieman_order_context_summary.csv` |
| `pieman_consistency_comparison.xlsx` | `tables_figures/tab_order_context_preservation/pieman_consistency_comparison.xlsx` |
| `pieman_decoded_comparison.xlsx` | `tables_figures/tab_order_context_preservation/pieman_decoded_comparison.xlsx` |
| `pieman_inter_run_agreement.csv` | `tables_figures/tab_order_context_preservation/pieman_inter_run_agreement.csv` |

Upstream feature arrays used to build `features_and_recalls.xlsx` live in the
top-level `semantic_features/` folder (`centrality_*.npy`, `PPL_context_*.npy`,
`PriorKnowledge_allstories_*.pkl`, `keep_ids.npy`); those are produced by
`D. compute_semantic_features/` and are not part of the OSF data bundle.

## Top-level files

| File | Size | Purpose |
|---|---|---|
| `features_and_recalls.xlsx` | 2.0 MB | Canonical master table — one row per (story × participant × event) with semantic features and behavioral outcomes. Input to every GLMM/correlation analysis. |
| `features_and_recalls_with_centroid_similarity.xlsx` | 1.9 MB | Same table as above with an added `closest_centroid_similarity` column (cosine similarity of each event to its nearest NarrativeXL cluster centroid, 768D). |
| `extract_features_prior.xlsx` | 25 KB | Per-event metadata: `story_id`, `event_id`, event text, prior similarity, centrality, contextual surprisal. Used as the index for the centroid-similarity analysis. |
| `extract_features_story_embeddings.npy` | 439 KB | 768-D embeddings (`all-mpnet-base-v2`) of every story event, in the same row order as `extract_features_prior.xlsx`. |
| `story_event_closest_centroid.csv` | 43 KB | Per-event output of the NarrativeXL centroid analysis: `story_id`, `event_id`, `closest_centroid_similarity`. |
| `subject_distribution.xlsx` | 26 KB | Subject-level aggregation of recall / correct / conflict / confab / false rates — produced by Figure 2's notebook for validation. |

## `tab_order_context_preservation/` files

Classifier-stability experiment: 5 repeated GPT-4o runs + 5 order/context
conditions on the Pie Man transcripts.

Of these five aggregates, `results.ipynb` reads only
`pieman_order_context_per_sentence.xlsx` and `pieman_order_context_summary.csv`
to produce the supplementary figure/table. The other three carry the
inter-run-agreement numbers reported in the paper text.

| File | Size | Purpose |
|---|---|---|
| `pieman_order_context_per_sentence.xlsx` | 16 KB | Per-sentence labels under the 5 order/context conditions (A_k0, D_k1, D_k10, B_shuffled, C_reverse). Written by `order_context_analyze.py`. **Read by `results.ipynb`.** |
| `pieman_order_context_summary.csv` | 2.2 KB | Condition-level summary of agreement with the production run. Written by `order_context_analyze.py`. **Read by `results.ipynb`.** |
| `pieman_consistency_comparison.xlsx` | 10 KB | Per-sentence decoded labels across the 5 identical re-runs. Written by `memory_classification_task_consistency.py`; source of the inter-run-agreement numbers in the paper. |
| `pieman_decoded_comparison.xlsx` | 11 KB | Decoded labels aligned across all 5 runs. Written by `decode_and_agreement.py`. |
| `pieman_inter_run_agreement.csv` | 474 B | Pairwise inter-run agreement rates. Written by `decode_and_agreement.py`. |

Regenerating these aggregates from scratch requires raw GPT-4o classifier
outputs (not hosted on OSF): the 5 runs × 24 subjects for the consistency
analysis, and the 5 conditions × 3 subjects for the order/context analysis.
Rerunning `memory_classification_task_consistency.py` and
`order_context_runner.py` with the Pie Man recall transcripts from OSF
(`Experiment_1/`) recreates them.

## Figure/table coverage

| Paper figure / table | Required files |
|---|---|
| Figure 2 (validation) | `subject_distribution.xlsx` (output only) |
| Figure 4 + Table 1 (GLMM) | `features_and_recalls.xlsx` |
| Supp Fig S1 (outcome correlations) | `features_and_recalls.xlsx` |
| Supp Fig S2 (predictor correlations) | `features_and_recalls.xlsx` |
| Supp Table — NarrativeXL centroid similarity | `features_and_recalls_with_centroid_similarity.xlsx`, `extract_features_prior.xlsx`, `extract_features_story_embeddings.npy`, `story_event_closest_centroid.csv` |
| Supp Table — classifier stability (`tab_order_context_preservation`) | `pieman_order_context_per_sentence.xlsx` + `pieman_order_context_summary.csv` (for `results.ipynb`); the other 3 files back the inter-run-agreement numbers in the paper text |
| Other supp tables (`tab_inference_removed`, `tab_vif_diss`, `tab_recency_primacy`) | `features_and_recalls.xlsx` |
