# D. compute_semantic_features/ — CLAUDE.md

Computes the three semantic features that go into the paper's GLMM.

| Paper name | Column in `features_and_recalls.xlsx` | Produced by |
|---|---|---|
| Semantic centrality | `centrality` | `3. compute_centrality.py` → `semantic_features/centrality_mpnet_{story}.npy` |
| Similarity to narrative corpus | `prior` | `2. compute_priorknowledge.py` → `semantic_features/PriorKnowledge_allstories_mpnet.pkl` |
| Contextual surprisal | `PPL_context` | `4. compute_surprisal.py` → `semantic_features/PPL_context_gpt2_{story}.npy` |

Script 2 needs NarrativeXL corpus embeddings built first. Run one of:
- `1A. narrativeXL_mpnet.py` — MPNet embeddings → `semantic_features/narrativeXL_embed/mpnet/*.pkl`
- `1B. narrativeXL_USE.py` — USE embeddings → `semantic_features/narrativeXL_embed/USE/*.pkl` (needed for `F. semantic_analysis_variants/` supp table)

Point `NARRATIVEXL_ROOT` (env var) at a local copy of the NarrativeXL dataset before running 1A/1B.
