"""
Figure code for the reviewer reply on the "similarity to narrative corpus" metric.

Three standalone functions, each taking the variables already created in the
emb_clustering notebook as input. Drop these into a new cell of any notebook
that has `u`, `uclusters`, `sizes_no_noise`, `spread_df`, `story_df`, and
`global_cent_u` in scope (see emb_clustering.ipynb / .html for how those are
built). They write a PDF to `out_path` and also display inline.

Expected inputs
---------------
u             : ndarray, shape (n_sample, 2)        UMAP coordinates of the corpus sample
uclusters     : ndarray, shape (n_sample,)          HDBSCAN labels (-1 = noise)
sizes_no_noise: DataFrame with columns ['cluster','n_points','fraction'], sorted desc
spread_df     : DataFrame with columns including
                  ['cluster','n_points','centroid_x','centroid_y',
                   'mean_radius','dist_to_global','dist_in_radii']
story_df      : DataFrame with columns ['story','umap_x','umap_y','cluster']
global_cent_u : ndarray, shape (2,)                 projection of the 768-D corpus mean
"""

import os
import pickle
from glob import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.colors import LogNorm, Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.spatial import ConvexHull


# ---------------------------------------------------------------------
# Persistence: dump / load the variables the figures need, so the plots
# can be regenerated without re-running the full embedding/UMAP pipeline.
# ---------------------------------------------------------------------

CACHE_DIR = "/Users/fadechen/Documents/side projects/Distinct-paths-to-false-memory/tables_figures/explore_narrativeXL_result/figures"


def save_figure_inputs(u, uclusters, sizes_no_noise, spread_df, story_df,
                       global_cent_u, cache_dir=CACHE_DIR):
    """Dump the variables needed by the figure functions into `cache_dir`.

    Call once from the notebook after these variables are built. Arrays go to
    .npy; DataFrames go to .pkl (preserves dtypes).
    """
    os.makedirs(cache_dir, exist_ok=True)
    np.save(os.path.join(cache_dir, "u.npy"), u)
    np.save(os.path.join(cache_dir, "uclusters.npy"), uclusters)
    np.save(os.path.join(cache_dir, "global_cent_u.npy"), np.asarray(global_cent_u))
    sizes_no_noise.to_pickle(os.path.join(cache_dir, "sizes_no_noise.pkl"))
    spread_df.to_pickle(os.path.join(cache_dir, "spread_df.pkl"))
    story_df.to_pickle(os.path.join(cache_dir, "story_df.pkl"))
    print(f"Saved figure inputs to {cache_dir}")


def load_figure_inputs(cache_dir=CACHE_DIR):
    """Load what `save_figure_inputs` wrote, in the same order the figure
    functions expect.

    Returns
    -------
    u, uclusters, sizes_no_noise, spread_df, story_df, global_cent_u
    """
    u              = np.load(os.path.join(cache_dir, "u.npy"))
    uclusters      = np.load(os.path.join(cache_dir, "uclusters.npy"))
    global_cent_u  = np.load(os.path.join(cache_dir, "global_cent_u.npy"))
    sizes_no_noise = pd.read_pickle(os.path.join(cache_dir, "sizes_no_noise.pkl"))
    spread_df      = pd.read_pickle(os.path.join(cache_dir, "spread_df.pkl"))
    story_df       = pd.read_pickle(os.path.join(cache_dir, "story_df.pkl"))
    return u, uclusters, sizes_no_noise, spread_df, story_df, global_cent_u


def _plot_cov_ellipse(mean, cov, ax, n_std=2.0, edgecolor="black", alpha=0.35, lw=1.3):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.clip(vals, 0, None))
    ax.add_patch(
        Ellipse(mean, w, h, angle=angle,
                edgecolor=edgecolor, facecolor="none", lw=lw, alpha=alpha)
    )


def fig_umap_overlay(u, uclusters, story_df, global_cent_u,
                     out_path="figs/umap_overlay.pdf",
                     story_colors=None):
    """Figure 1: corpus UMAP + cluster ellipses + global centroid + story events."""
    if story_colors is None:
        story_colors = {
            "baseball":    "tab:blue",
            "eyespy":      "tab:orange",
            "oregontrail": "tab:green",
            "pieman":      "tab:red",
        }

    fig, ax = plt.subplots(figsize=(10, 8))
    ci = uclusters >= 0
    ax.scatter(u[~ci, 0], u[~ci, 1], c="lightgrey", s=2, alpha=0.05,
               rasterized=True)
    ax.scatter(u[ci, 0],  u[ci, 1],  c=uclusters[ci], cmap="tab20",
               s=2, alpha=0.06, rasterized=True)

    for c in np.unique(uclusters[uclusters >= 0]):
        pts = u[uclusters == c]
        cent = pts.mean(axis=0)
        _plot_cov_ellipse(cent, np.cov(pts.T), ax,
                          n_std=2.0, edgecolor="black", alpha=0.35)
        ax.text(cent[0], cent[1], str(c), fontsize=9, weight="bold",
                ha="center", va="center")

    ax.scatter(*global_cent_u, marker="*", s=420, color="red",
               edgecolor="black", zorder=5, label="global centroid")

    for name, color in story_colors.items():
        m = story_df["story"] == name
        if m.any():
            ax.scatter(story_df.loc[m, "umap_x"], story_df.loc[m, "umap_y"],
                       s=35, color=color, edgecolor="black", lw=0.4,
                       label=name, zorder=4)

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Story events overlaid on NarrativeXL UMAP clusters")
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.show()


def fig_rank_size(sizes_no_noise,
                  out_path="figs/rank_size.pdf"):
    """Figure 2: linear + log-log rank-size, with power-law fit on log-log."""
    ranks = np.arange(1, len(sizes_no_noise) + 1)
    sizes = sizes_no_noise["n_points"].values.astype(float)
    slope, intercept = np.polyfit(np.log(ranks), np.log(sizes), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(ranks, sizes, color="steelblue")
    axes[0].set_xlabel("Cluster rank")
    axes[0].set_ylabel("# points")
    axes[0].set_title("Cluster size by rank")

    axes[1].loglog(ranks, sizes, "o", color="steelblue")
    axes[1].loglog(ranks, np.exp(intercept) * ranks ** slope, "--",
                   color="black",
                   label=f"power-law fit: slope = {slope:.2f}")
    axes[1].set_xlabel("Rank (log)")
    axes[1].set_ylabel("Size (log)")
    axes[1].set_title("Rank-size on log-log")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.show()


def fig_density_clusters(u, uclusters, global_cent_u,
                         out_path="figs/density_clusters.pdf",
                         bins=300, cmap_density="Greys",
                         outline_percentile=0.95):
    """Two-panel figure:

    Panel A: 2D density heatmap of the UMAP cloud `u`. Denser bins get a more
    intense colour via a sequential white-to-black colormap on a log scale —
    no alpha is used, so the impression of density comes purely from colour
    intensity.

    Panel B: same density heatmap as a background, with each HDBSCAN cluster
    represented by a coloured convex-hull outline (no per-point shading).
    The hull is computed on the central `outline_percentile` of points to
    avoid a small number of outliers blowing the outline up; lowering this
    value gives tighter outlines.

    Both panels mark `global_cent_u` with a red star (same style as
    `fig_umap_overlay`).
    """
    ci = uclusters >= 0

    H, xedges, yedges = np.histogram2d(u[:, 0], u[:, 1], bins=bins)
    H = H.T
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    Hm = np.ma.masked_where(H == 0, H)
    norm = LogNorm(vmin=1, vmax=H.max())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    im0 = axes[0].imshow(Hm, origin="lower", extent=extent,
                         cmap=cmap_density, norm=norm,
                         aspect="auto", interpolation="nearest")
    axes[0].scatter(*global_cent_u, marker="*", s=420, color="red",
                    edgecolor="black", zorder=5, label="global centroid")
    axes[0].set_title("A. Corpus density (UMAP)")
    axes[0].set_xlabel("UMAP 1")
    axes[0].set_ylabel("UMAP 2")
    axes[0].legend(loc="best", fontsize=9)

    axes[1].imshow(Hm, origin="lower", extent=extent,
                   cmap=cmap_density, norm=norm,
                   aspect="auto", interpolation="nearest")

    unique_clusters = np.unique(uclusters[ci])
    cluster_cmap = plt.get_cmap("tab20")
    cluster_norm = Normalize(vmin=float(unique_clusters.min()),
                             vmax=float(unique_clusters.max()))

    for c in unique_clusters:
        pts = u[uclusters == c]
        cent = pts.mean(axis=0)
        d = np.linalg.norm(pts - cent, axis=1)
        pts_trim = pts[d <= np.quantile(d, outline_percentile)]
        if len(pts_trim) < 3:
            continue
        try:
            hull = ConvexHull(pts_trim)
        except Exception:
            continue
        hull_pts = pts_trim[hull.vertices]
        hull_pts = np.vstack([hull_pts, hull_pts[0]])
        color = cluster_cmap(cluster_norm(float(c)))
        axes[1].fill(hull_pts[:, 0], hull_pts[:, 1],
                     color=color, alpha=0.15, zorder=3)
        axes[1].plot(hull_pts[:, 0], hull_pts[:, 1],
                     color=color, lw=1.5, zorder=4)

    axes[1].scatter(*global_cent_u, marker="*", s=420, color="red",
                    edgecolor="black", zorder=6, label="global centroid")
    axes[1].set_title("B. HDBSCAN cluster outlines over density background")
    axes[1].set_xlabel("UMAP 1")
    axes[1].legend(loc="best", fontsize=9)

    # Reserve a same-sized strip on the right of both panels so the colourbar
    # on panel A doesn't shrink its plot area relative to panel B.
    divider0 = make_axes_locatable(axes[0])
    cax0 = divider0.append_axes("right", size="3%", pad=0.1)
    cb0 = fig.colorbar(im0, cax=cax0)
    cb0.set_label("# points per bin (log)")

    divider1 = make_axes_locatable(axes[1])
    cax1 = divider1.append_axes("right", size="3%", pad=0.1)
    cax1.axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.show()


def fig_centroid_distances(spread_df,
                           out_path="figs/centroid_distance.pdf"):
    """Figure 3: distance from each cluster centroid to the global centroid,
    in cluster-radii, with marker size proportional to cluster size."""
    df = spread_df.sort_values("dist_in_radii").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    sizes = df["n_points"].values
    s = 30 + 270 * (sizes - sizes.min()) / (sizes.max() - sizes.min() + 1e-9)

    sc = ax.scatter(np.arange(len(df)), df["dist_in_radii"], s=s,
                    c=df["n_points"], cmap="viridis",
                    edgecolor="black", lw=0.4, zorder=3)
    ax.axhline(2.0, ls="--", color="grey", lw=1,
               label=r"$2\sigma$ inclusion boundary")

    for i, row in df.iterrows():
        ax.text(i, row["dist_in_radii"] + 0.4, str(int(row["cluster"])),
                fontsize=8, ha="center")

    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Cluster size (# points)")

    ax.set_xlabel("Cluster (ordered by distance from global centroid)")
    ax.set_ylabel("Distance to global centroid (cluster-radii)")
    ax.set_title("Cluster centroids vs. the global corpus centroid")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------
# Closest-centroid analysis
#
# For each story-event embedding (768D), find the HDBSCAN cluster centroid
# nearest in cosine distance and record that similarity. The per-event
# similarity is then appended as a column on features_and_recalls.xlsx so
# the downstream LMM can use it directly (no aggregation, no Spearman).
# ---------------------------------------------------------------------

STORY_EMB_PATH = (
    "/Users/fadechen/Library/CloudStorage/"
    "GoogleDrive-phoebe.chen1117@gmail.com/.shortcut-targets-by-id/"
    "14iZ_JN0wChREEHamavoQ2TdAUcJAhlRm/false-mem/story_event_features/"
    "extract_features_story_embeddings.npy"
)
STORY_META_PATH = (
    "/Users/fadechen/Library/CloudStorage/"
    "GoogleDrive-phoebe.chen1117@gmail.com/.shortcut-targets-by-id/"
    "14iZ_JN0wChREEHamavoQ2TdAUcJAhlRm/false-mem/story_event_features/"
    "extract_features_prior.xlsx"
)
EMB_FOLDER = (
    "/Users/fadechen/Dropbox/PycharmProjects/false_mem/C. main_analysis/"
    "helper_files/narrativeXL_embed/mpnet"
)
FEATURES_RECALLS_PATH = (
    "/Users/fadechen/Documents/side projects/"
    "Distinct-paths-to-false-memory/tables_figures/data/features_and_recalls.xlsx"
)
CENTROIDS_CACHE_PATH = os.path.join(CACHE_DIR, "cluster_centroids_768d.npz")


def compute_or_load_centroids_768d(
    uclusters,
    embs_folder=EMB_FOLDER,
    n_total=2_304_582,
    embedding_dim=768,
    sample_seed=42,
    sample_frac=10,
    cache_path=CENTROIDS_CACHE_PATH,
):
    """Per-cluster centroid in the original 768D embedding space.

    Reads from `cache_path` when present; otherwise streams the NarrativeXL
    `.pkl` shards in the same order as the notebook's `load_embeddings`, builds
    per-cluster running sums for just the points that belong to the same UMAP
    sample (`np.random.default_rng(sample_seed).choice(n_total, n_total /
    sample_frac)`), and averages. Returns `(cluster_labels, centroids)` whose
    rows align.

    `n_total` matches the corpus size printed by the notebook (2,304,582).
    """
    if os.path.exists(cache_path):
        npz = np.load(cache_path)
        return npz["cluster_labels"], npz["centroids"]

    rng = np.random.default_rng(seed=sample_seed)
    sample_inds = rng.choice(np.arange(n_total), size=n_total // sample_frac, axis=0)
    if len(sample_inds) != len(uclusters):
        raise ValueError(
            f"sample size {len(sample_inds)} != len(uclusters) {len(uclusters)}; "
            "sample_seed / sample_frac do not match the notebook run."
        )

    sort_order = np.argsort(sample_inds)
    sorted_global = sample_inds[sort_order]
    sorted_clusters = uclusters[sort_order]

    cluster_labels = np.array(sorted(int(c) for c in np.unique(uclusters) if c != -1))
    n_c = len(cluster_labels)
    sums = np.zeros((n_c, embedding_dim), dtype=np.float64)
    counts = np.zeros(n_c, dtype=np.int64)
    label_to_row = {c: i for i, c in enumerate(cluster_labels)}

    files = glob(os.path.join(embs_folder, "*.pkl"))
    running_offset = 0
    for f in files:
        with open(f, "rb") as fp:
            data = np.asarray(pickle.load(fp))
        if data.ndim == 1:
            data = data.reshape(1, -1)
        file_size = data.shape[0]
        end = running_offset + file_size

        lo = int(np.searchsorted(sorted_global, running_offset))
        hi = int(np.searchsorted(sorted_global, end))
        if lo < hi:
            local_idx = sorted_global[lo:hi] - running_offset
            local_clusters = sorted_clusters[lo:hi]
            for c_label, row in label_to_row.items():
                mask = local_clusters == c_label
                if mask.any():
                    sums[row] += data[local_idx[mask]].sum(axis=0)
                    counts[row] += int(mask.sum())

        running_offset = end
        del data

    if running_offset != n_total:
        raise ValueError(
            f"streamed {running_offset} points, expected {n_total}; "
            "the embedding folder content has changed since uclusters was built."
        )
    if (counts == 0).any():
        empty = cluster_labels[counts == 0]
        raise ValueError(f"no sample points found for clusters {empty.tolist()}")

    centroids = sums / counts[:, None]

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, cluster_labels=cluster_labels, centroids=centroids)
    return cluster_labels, centroids


def closest_centroid_analysis(
    uclusters,
    story_emb_path=STORY_EMB_PATH,
    story_meta_path=STORY_META_PATH,
    features_path=FEATURES_RECALLS_PATH,
    embs_folder=EMB_FOLDER,
):
    """Append per-event `closest_centroid_similarity` to features_and_recalls.

    Steps
    -----
    1. Compute 768D centroids per HDBSCAN cluster (cached).
    2. For each row of `extract_features_story_embeddings.npy`, take the
       cosine similarity to its most-similar centroid and call that
       `closest_centroid_similarity` (higher = better aligned with a cluster).
    3. story_meta `event_id` is 0-indexed but features_and_recalls is
       1-indexed, so shift story_meta by +1 before merging on
       (story_id, event_id). Every row of features_and_recalls receives the
       similarity for its event (subjects of the same event share a value).
    4. Save the augmented features sheet alongside the source xlsx.

    Returns
    -------
    feats : DataFrame with the new `closest_centroid_similarity` column.
    """
    cluster_labels, centroids = compute_or_load_centroids_768d(
        uclusters, embs_folder=embs_folder
    )

    all_story_embs = np.load(story_emb_path, allow_pickle=True).astype(np.float64)
    story_meta = pd.read_excel(story_meta_path)
    if len(story_meta) != all_story_embs.shape[0]:
        raise ValueError(
            f"Row mismatch: xlsx has {len(story_meta)}, npy has {all_story_embs.shape[0]}"
        )

    story_norm = all_story_embs / np.linalg.norm(all_story_embs, axis=1, keepdims=True)
    cent_norm = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    cos_sim = story_norm @ cent_norm.T
    nearest = cos_sim.argmax(axis=1)
    closest_centroid_similarity = cos_sim[np.arange(len(cos_sim)), nearest]

    # story_meta event_id is 0-indexed; features_and_recalls is 1-indexed.
    per_event = pd.DataFrame(
        {
            "story_id": story_meta["story_id"].values,
            "event_id": story_meta["event_id"].values + 1,
            "closest_centroid_similarity": closest_centroid_similarity,
        }
    )

    feats = pd.read_excel(features_path)
    if "closest_centroid_similarity" in feats.columns:
        feats = feats.drop(columns=["closest_centroid_similarity"])
    feats = feats.merge(per_event, on=["story_id", "event_id"], how="left")

    n_missing = feats["closest_centroid_similarity"].isna().sum()
    if n_missing:
        print(
            f"warning: {n_missing} of {len(feats)} rows had no matching "
            "(story_id, event_id) in story_meta after the +1 shift."
        )

    out_dir = os.path.dirname(features_path)
    out_path = os.path.join(
        out_dir, "features_and_recalls_with_centroid_similarity.xlsx"
    )
    feats.to_excel(out_path, index=False)
    print(f"Wrote {len(feats)} rows to {out_path}")
    return feats


# running the figure code
u, uclusters, sizes_no_noise, spread_df, story_df, global_cent_u = \
    load_figure_inputs()
fig_path = '/Users/fadechen/Documents/side projects/Distinct-paths-to-false-memory/tables_figures/explore_narrativeXL_result/figures'
fig_umap_overlay(u, uclusters, story_df, global_cent_u, fig_path+"/umap_overlay.pdf")
fig_rank_size(sizes_no_noise, fig_path+"/rank_size.pdf")
fig_centroid_distances(spread_df, fig_path+"/centroid_distance.pdf")
fig_density_clusters(u, uclusters, global_cent_u, fig_path+"/density_clusters.pdf")

features_with_similarity = closest_centroid_analysis(uclusters)
# ---------------------------------------------------------------------
# Usage
#
# In the notebook, once `u`, `uclusters`, `sizes_no_noise`, `spread_df`,
# `story_df`, and `global_cent_u` are in scope, dump them once:
#
#     from reviewer_reply_figures import save_figure_inputs
#     save_figure_inputs(u, uclusters, sizes_no_noise, spread_df,
#                        story_df, global_cent_u)
#
# Afterwards, regenerate plots without the notebook by loading the cache:
#
#     from reviewer_reply_figures import (load_figure_inputs,
#         fig_umap_overlay, fig_rank_size, fig_centroid_distances)
#     u, uclusters, sizes_no_noise, spread_df, story_df, global_cent_u = \
#         load_figure_inputs()
#     fig_umap_overlay(u, uclusters, story_df, global_cent_u, "figs/umap_overlay.pdf")
#     fig_rank_size(sizes_no_noise, "figs/rank_size.pdf")
#     fig_centroid_distances(spread_df, "figs/centroid_distance.pdf")
# ---------------------------------------------------------------------
