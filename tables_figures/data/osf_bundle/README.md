
## Usage

To rerun any `tables_figures/figN_*/` or `tables_figures/tabN_*/` script,
download the files in this folder from OSF and place them back in the

| File in this bundle | Place in local clone at |
|---|---|
| `tables_figures/data/osf_bundle/<file>` | `tables_figures/data/<file>` |
| `tables_figures/data/osf_bundle/tab_order_context_preservation/<path>` | `tables_figures/tab_order_context_preservation/<path>` |

All code paths resolve to those post-download locations.

## Top-level file manifest

Place these at `tables_figures/data/<filename>`:

| File | Size | Purpose |
|---|---|---|
| `features_and_recalls.xlsx` | 2.0 MB | Canonical master table — one row per (story × participant × event) with semantic features and behavioral outcomes. Input to every GLMM/correlation analysis. |
| `features_and_recalls_with_centroid_similarity.xlsx` | 1.9 MB | Same table as above with an added `closest_centroid_similarity` column (cosine similarity of each event to its nearest NarrativeXL cluster centroid, 768D). |
| `extract_features_prior.xlsx` | 25 KB | Per-event metadata: `story_id`, `event_id`, event text, prior similarity, centrality, contextual surprisal. Used as the index for the centroid-similarity analysis. |
| `extract_features_story_embeddings.npy` | 439 KB | 768-D embeddings (`all-mpnet-base-v2`) of every story event, in the same row order as `extract_features_prior.xlsx`. |
| `story_event_closest_centroid.csv` | 43 KB | Per-event output of the NarrativeXL centroid analysis: `story_id`, `event_id`, `closest_centroid_similarity`. |
| `subject_distribution.xlsx` | 26 KB | Subject-level aggregation of recall / correct / conflict / confab / false rates — produced by Figure 2's notebook for validation. |

## `tab_order_context_preservation/` subfolder manifest

Produced by the four `.py` scripts that remain in
`tables_figures/tab_order_context_preservation/` (classifier-stability
experiment: 5 repeated GPT-4o runs + 5 order/context conditions on the Pie Man
transcripts). Place the contents at
`tables_figures/tab_order_context_preservation/<path>`.

### Aggregates (read by `results.ipynb`)

| File | Size | Purpose |
|---|---|---|
| `pieman_consistency_comparison.xlsx` | 10 KB | Per-sentence decoded labels across the 5 identical re-runs — written by `memory_classification_task_consistency.py`. |
| `pieman_decoded_comparison.xlsx` | 11 KB | Decoded labels aligned across all 5 runs — written by `decode_and_agreement.py`. |
| `pieman_inter_run_agreement.csv` | 474 B | Pairwise inter-run agreement rates — written by `decode_and_agreement.py`. |
| `pieman_order_context_per_sentence.xlsx` | 16 KB | Per-sentence labels under the 5 order/context conditions (A_k0, D_k1, D_k10, B_shuffled, C_reverse) — written by `order_context_analyze.py`. |
| `pieman_order_context_summary.csv` | 2.2 KB | Condition-level summary of agreement with the production run — written by `order_context_analyze.py`. |

## Figure/table coverage

| Paper figure / table | Needs from this bundle |
|---|---|
| Figure 2 (validation) | `subject_distribution.xlsx` (output only) |
| Figure 4 + Table 1 (GLMM) | `features_and_recalls.xlsx` |
| Supp Fig S1 (outcome correlations) | `features_and_recalls.xlsx` |
| Supp Fig S2 (predictor correlations) | `features_and_recalls.xlsx` |
| Supp Table — NarrativeXL centroid similarity | `features_and_recalls_with_centroid_similarity.xlsx`, `extract_features_prior.xlsx`, `extract_features_story_embeddings.npy`, `story_event_closest_centroid.csv` |
| Supp Table — classifier stability (`tab_order_context_preservation`) | everything in the `tab_order_context_preservation/` subfolder |
| Other supp tables (`tab_inference_removed`, `tab_vif_diss`, `tab_recency_primacy`) | `features_and_recalls.xlsx` |
