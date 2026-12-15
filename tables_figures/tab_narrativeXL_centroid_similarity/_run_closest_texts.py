"""One-shot runner that mirrors the new notebook block in
`reviewer_reply_figures.ipynb`. Loads cached figure inputs + cached 768D
centroids, then streams the 2.3M mpnet embeddings once to find the top-N
text windows closest to (a) the global 768D centroid and (b) each of 5
randomly-chosen good clusters' 768D centroids.

Writes:
  figures/closest_text_windows_global.csv
  figures/closest_text_windows_per_cluster.csv
"""
import heapq
import json
import os
import pickle
import sys
import time
from glob import glob

import numpy as np
import pandas as pd

CACHE_DIR = (
    "/Users/fadechen/Documents/side projects/"
    "Distinct-paths-to-false-memory/tables_figures/explore_narrativeXL_result/figures"
)
EMB_FOLDER = (
    "/Users/fadechen/Dropbox/PycharmProjects/false_mem/C. main_analysis/"
    "helper_files/narrativeXL_embed/mpnet"
)
TEXT_FOLDER = (
    "/Users/fadechen/Dropbox/PycharmProjects/false_mem/C. main_analysis/"
    "helper_files/narrativeXL_textWindows"
)
CENTROIDS_CACHE_PATH = os.path.join(CACHE_DIR, "cluster_centroids_768d.npz")
GLOBAL_CENTROID_CACHE_PATH = os.path.join(CACHE_DIR, "global_centroid_768d.npy")


def load_figure_inputs(cache_dir=CACHE_DIR):
    u              = np.load(os.path.join(cache_dir, "u.npy"))
    uclusters      = np.load(os.path.join(cache_dir, "uclusters.npy"))
    global_cent_u  = np.load(os.path.join(cache_dir, "global_cent_u.npy"))
    sizes_no_noise = pd.read_pickle(os.path.join(cache_dir, "sizes_no_noise.pkl"))
    spread_df      = pd.read_pickle(os.path.join(cache_dir, "spread_df.pkl"))
    story_df       = pd.read_pickle(os.path.join(cache_dir, "story_df.pkl"))
    return u, uclusters, sizes_no_noise, spread_df, story_df, global_cent_u


def load_cached_centroids():
    npz = np.load(CENTROIDS_CACHE_PATH)
    return npz["cluster_labels"], npz["centroids"]


def load_cached_global_centroid():
    return np.load(GLOBAL_CENTROID_CACHE_PATH)


def load_text_windows(text_folder=TEXT_FOLDER):
    all_texts = []
    for f in glob(os.path.join(text_folder, "*.json")):
        with open(f, "r") as fp:
            all_texts.extend(json.load(fp))
    return all_texts


def pick_good_clusters(spread_df, n=5, seed=0):
    df = spread_df.copy()
    med_density = df["density_pts_per_area"].median()
    med_size = df["n_points"].median()
    good = df[(df["density_pts_per_area"] >= med_density)
              & (df["n_points"] >= med_size)]
    if len(good) < n:
        good = df.nlargest(n, "density_pts_per_area")
    rng = np.random.default_rng(seed)
    picks = rng.choice(good["cluster"].to_numpy(), size=n, replace=False)
    return sorted(int(c) for c in picks)


def _push_topn(heap, item, n):
    if len(heap) < n:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def closest_text_examples_original(
    uclusters,
    spread_df,
    n_global=10,
    n_per_cluster=5,
    n_clusters=5,
    seed=0,
    n_total=2_304_582,
    sample_seed=42,
    sample_frac=10,
):
    print("Loading cached centroids...", flush=True)
    global_cent = load_cached_global_centroid()
    cluster_labels, centroids = load_cached_centroids()
    cluster_to_row = {int(c): i for i, c in enumerate(cluster_labels)}

    selected = pick_good_clusters(spread_df, n=n_clusters, seed=seed)
    missing = [c for c in selected if c not in cluster_to_row]
    if missing:
        raise ValueError(f"selected clusters {missing} not in centroid cache")
    print(f"Selected clusters (good metrics, random pick): {selected}", flush=True)

    rng = np.random.default_rng(seed=sample_seed)
    sample_inds = rng.choice(np.arange(n_total), size=n_total // sample_frac, axis=0)
    if len(sample_inds) != len(uclusters):
        raise ValueError(
            f"sample size {len(sample_inds)} != len(uclusters) {len(uclusters)}"
        )
    sort_order = np.argsort(sample_inds)
    sorted_global = sample_inds[sort_order]
    sorted_clusters = uclusters[sort_order]

    g_norm = global_cent / np.linalg.norm(global_cent)
    cent_norm = {
        c: centroids[cluster_to_row[c]] / np.linalg.norm(centroids[cluster_to_row[c]])
        for c in selected
    }

    global_heap = []
    cluster_heaps = {c: [] for c in selected}

    files = glob(os.path.join(EMB_FOLDER, "*.pkl"))
    n_files = len(files)
    print(f"Streaming {n_files} pkl files ({len(sample_inds):,} sampled labels)...", flush=True)
    t0 = time.time()
    running_offset = 0
    for fi, f in enumerate(files):
        with open(f, "rb") as fp:
            data = np.asarray(pickle.load(fp))
        if data.ndim == 1:
            data = data.reshape(1, -1)
        file_size = data.shape[0]
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        data_n = data / norms

        sims_g = data_n @ g_norm
        for local_i in range(file_size):
            s = float(sims_g[local_i])
            if not np.isfinite(s):
                continue
            _push_topn(global_heap, (s, running_offset + local_i), n_global)

        lo = int(np.searchsorted(sorted_global, running_offset))
        hi = int(np.searchsorted(sorted_global, running_offset + file_size))
        if lo < hi:
            local_idx = sorted_global[lo:hi] - running_offset
            local_clusters = sorted_clusters[lo:hi]
            for c in selected:
                mask = local_clusters == c
                if not mask.any():
                    continue
                # sample_inds was drawn with replace=True, so dedupe per file
                # to avoid pushing identical (sim, global_idx) tuples multiple times.
                idxs = np.unique(local_idx[mask])
                sims_c = data_n[idxs] @ cent_norm[c]
                for j, s in zip(idxs, sims_c):
                    if not np.isfinite(s):
                        continue
                    _push_topn(cluster_heaps[c],
                               (float(s), running_offset + int(j)),
                               n_per_cluster)

        running_offset += file_size
        del data, data_n

        if (fi + 1) % 150 == 0 or fi == n_files - 1:
            dt = time.time() - t0
            print(f"  [{fi + 1:4d}/{n_files}] offset={running_offset:>9,}  "
                  f"elapsed={dt:6.1f}s", flush=True)

    if running_offset != n_total:
        raise ValueError(
            f"streamed {running_offset} points, expected {n_total}"
        )

    print("Loading text windows...", flush=True)
    t1 = time.time()
    y_text = load_text_windows()
    if len(y_text) != n_total:
        raise ValueError(
            f"text count {len(y_text)} != n_total {n_total}"
        )
    print(f"  loaded {len(y_text):,} text windows in {time.time() - t1:.1f}s",
          flush=True)

    global_rows = sorted(global_heap, key=lambda x: -x[0])
    table_global = pd.DataFrame([
        {
            "rank": r + 1,
            "global_idx": int(gi),
            "cosine_to_global_centroid": s,
            "text_window": y_text[int(gi)],
        }
        for r, (s, gi) in enumerate(global_rows)
    ])

    rows = []
    for c in selected:
        for r, (s, gi) in enumerate(sorted(cluster_heaps[c], key=lambda x: -x[0])):
            rows.append({
                "cluster": c,
                "rank_in_cluster": r + 1,
                "global_idx": int(gi),
                "cosine_to_cluster_centroid": s,
                "text_window": y_text[int(gi)],
            })
    table_per_cluster = pd.DataFrame(rows)

    return table_global, table_per_cluster


def main():
    u, uclusters, sizes_no_noise, spread_df, story_df, global_cent_u = load_figure_inputs()
    print(f"Loaded figure inputs. uclusters={uclusters.shape}, "
          f"n_clusters={len(np.unique(uclusters)) - 1}", flush=True)

    table_global, table_per_cluster = closest_text_examples_original(
        uclusters, spread_df,
        n_global=10, n_per_cluster=5, n_clusters=5, seed=0,
    )

    out_global = os.path.join(CACHE_DIR, "closest_text_windows_global.csv")
    out_cluster = os.path.join(CACHE_DIR, "closest_text_windows_per_cluster.csv")
    table_global.to_csv(out_global, index=False)
    table_per_cluster.to_csv(out_cluster, index=False)
    print(f"\nWrote {out_global}", flush=True)
    print(f"Wrote {out_cluster}", flush=True)


if __name__ == "__main__":
    main()
