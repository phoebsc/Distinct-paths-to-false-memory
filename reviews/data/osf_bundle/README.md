## Usage

To rerun any `reviews/figN_*/` or `reviews/tabN_*/` script, download the files
in this folder from OSF and place them at `reviews/data/<filename>` in your
local clone. All code paths resolve to `reviews/data/<filename>`.

Upstream feature arrays used to build `features_and_recalls.xlsx` live in the
top-level `semantic_features/` folder (`centrality_*.npy`, `PPL_context_*.npy`,
`PriorKnowledge_allstories_*.pkl`, `keep_ids.npy`).

## Files

| File | Size | Purpose |
|---|---|---|
| `features_and_recalls.xlsx` | 2.0 MB | Canonical master table — one row per (story × participant × event) with semantic features and behavioral outcomes. Input to every GLMM/correlation analysis. |
| `features_and_recalls_with_centroid_similarity.xlsx` | 1.9 MB | Same table as above with an added `closest_centroid_similarity` column (cosine similarity of each event to its nearest NarrativeXL cluster centroid, 768D). |
| `extract_features_prior.xlsx` | 25 KB | Per-event metadata: `story_id`, `event_id`, event text, prior similarity, centrality, contextual surprisal. Used as the index for the centroid-similarity analysis. |
| `extract_features_story_embeddings.npy` | 439 KB | 768-D embeddings (`all-mpnet-base-v2`) of every story event, in the same row order as `extract_features_prior.xlsx`. |
| `story_event_closest_centroid.csv` | 43 KB | Per-event output of the NarrativeXL centroid analysis: `story_id`, `event_id`, `closest_centroid_similarity`. |
| `subject_distribution.xlsx` | 26 KB | Subject-level aggregation of recall / correct / conflict / confab / false rates — produced by Figure 2's notebook for validation. |

## Figure/table coverage

| Paper figure / table | Needs from this bundle |
|---|---|
| Figure 2 (validation) | `subject_distribution.xlsx` (output only) |
| Figure 4 + Table 1 (GLMM) | `features_and_recalls.xlsx` |
| Supp Fig S1 (outcome correlations) | `features_and_recalls.xlsx` |
| Supp Fig S2 (predictor correlations) | `features_and_recalls.xlsx` |
| Supp Table — NarrativeXL centroid similarity | all files in this bundle |
| Other supp tables (`tab_inference_removed`, `tab_vif_diss`, `tab_order_context_preservation`, `tab_recency_primacy`) | `features_and_recalls.xlsx` (via `reviews/data/features_and_recalls.xlsx`) |

