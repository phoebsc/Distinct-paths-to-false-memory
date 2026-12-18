"""
Run the Expert Annotation 2 analysis under three confidence-filter thresholds AND a
confidence-weighted variant, saving key statistics to expert_annotation_2/results/.

Thresholds:
  no_filter            — all trials kept (valid = all True)
  confidence_gte2      — drop confidence < 2 (keep 2-4)
  confidence_gte3      — drop confidence < 3 (keep 3-4)  [notebook default]
  confidence_weighted  — all trials kept; each cell weighted by normalised
                         confidence (conf/4) rather than binary include/exclude.
                         H-H pair weight = mean(conf_r1, conf_r2) / 4.
                         H-AI cell weight = conf_human / 4.

Outputs written to results/<label>/:
  agreement_stats.csv   — H-H and AI-H agreement (overall + by correct_type + per-subject/pair)
  confusion_matrix.csv  — raw counts (2x2)   [threshold conditions only]
  metrics.csv           — accuracy, Cohen's κ [threshold conditions only]

Also writes results/threshold_comparison.csv summarising the headline numbers.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "false-memory-rating-exp3-default-rtdb-export.json"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# load & parse  (mirrors data_analysis_expert_annotation_2.ipynb)
# ---------------------------------------------------------------------------
with open(DATA_PATH, encoding="utf-8") as f:
    raw = json.load(f)


def extract_name(sub_dict):
    for t in sub_dict["data"]:
        r = t.get("response")
        if isinstance(r, dict) and "name" in r:
            return r["name"]
    return "?"


def rating_trials(sub_dict):
    return [t for t in sub_dict["data"] if "id" in t]


def normalize(name):
    return name.strip().split()[0].lower()


pooled = {}
for k in sorted(raw.keys()):
    sub = raw[k]
    raw_name = extract_name(sub)
    norm = normalize(raw_name)
    bucket = pooled.setdefault(norm, {"name": None, "trials": []})
    if bucket["name"] is None or (raw_name.istitle() and not bucket["name"].istitle()):
        bucket["name"] = raw_name
    bucket["trials"].extend(rating_trials(sub))

pooled_keys = sorted(pooled.keys(), key=lambda nk: pooled[nk]["name"])
names = [pooled[nk]["name"] for nk in pooled_keys]

first_trials = sorted(pooled[pooled_keys[0]]["trials"], key=lambda t: t["id"])
trial_ids = [t["id"] for t in first_trials]
correct_type_arr = np.array([t["correct_type"] for t in first_trials])
ai_choice = (correct_type_arr == "conflict").astype(int)

n_sub = len(pooled_keys)
n_trial = len(trial_ids)
assert n_trial == 49

choices = np.zeros((n_sub, n_trial), dtype=int)
confidence = np.zeros((n_sub, n_trial), dtype=int)
for s, nk in enumerate(pooled_keys):
    by_id = {t["id"]: t for t in pooled[nk]["trials"]}
    for j, tid in enumerate(trial_ids):
        resp = by_id[tid]["response"]
        choices[s, j] = resp["choice"]
        confidence[s, j] = resp["confidence"]

# ---------------------------------------------------------------------------
# analysis helpers
# ---------------------------------------------------------------------------

def majority_vote(item_choices, item_valid):
    confident = item_choices[item_valid]
    if len(confident) < 2:
        return np.nan
    m = confident.mean()
    if m > 0.5:
        return 1
    if m < 0.5:
        return 0
    return np.nan  # tie


def run_threshold(threshold_label, valid):
    """Run the full analysis for a given boolean valid mask (n_sub x n_trial)."""
    n_dropped = int((~valid).sum())

    # --- H-H agreement ---
    hh_cols = []
    pair_labels = []
    for r1, r2 in combinations(range(n_sub), 2):
        agree = (choices[r1] == choices[r2]).astype(float)
        pair_valid = valid[r1] & valid[r2]
        agree[~pair_valid] = np.nan
        hh_cols.append(agree)
        pair_labels.append(f"{names[r1]} vs {names[r2]}")

    hh = np.column_stack(hh_cols)  # (n_trial, n_pairs)

    overall_hh = float(np.nanmean(hh))
    hh_usable = int(np.isfinite(hh).sum())

    hh_per_pair = {label: float(np.nanmean(col)) for label, col in zip(pair_labels, hh.T)}
    hh_by_type = {
        ctype: float(np.nanmean(hh[correct_type_arr == ctype]))
        for ctype in ("confab", "conflict")
    }

    # --- AI-H agreement ---
    ai_data = (choices == ai_choice[None, :]).astype(float)
    ai_data[~valid] = np.nan

    overall_ai = float(np.nanmean(ai_data))
    ai_usable = int(np.isfinite(ai_data).sum())

    ai_per_sub = {name: float(np.nanmean(ai_data[s])) for s, name in enumerate(names)}
    ai_by_type = {
        ctype: float(np.nanmean(ai_data[:, correct_type_arr == ctype]))
        for ctype in ("confab", "conflict")
    }

    # --- Confusion matrix (majority-vote vs AI) ---
    human_majority = np.array([
        majority_vote(choices[:, j], valid[:, j]) for j in range(n_trial)
    ])
    usable_items = ~np.isnan(human_majority)
    y_true = human_majority[usable_items].astype(int)
    y_pred = ai_choice[usable_items]

    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    label_ids = [0, 1]
    label_names_list = ["Confabulation", "Factual error"]
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, zero_division=0
    )
    accuracy = float((y_true == y_pred).mean()) if len(y_true) > 0 else np.nan
    kappa = cohen_kappa_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else np.nan

    # --- Save to subfolder ---
    sub_dir = OUT_DIR / threshold_label
    sub_dir.mkdir(exist_ok=True)

    # agreement_stats.csv
    agg_rows = [
        {"metric": "H-H overall", "value": overall_hh, "n_usable_cells": hh_usable},
        *[{"metric": f"H-H {lbl}", "value": v, "n_usable_cells": ""} for lbl, v in hh_per_pair.items()],
        *[{"metric": f"H-H {ctype}", "value": v, "n_usable_cells": ""} for ctype, v in hh_by_type.items()],
        {"metric": "AI-H overall", "value": overall_ai, "n_usable_cells": ai_usable},
        *[{"metric": f"AI-H {name}", "value": v, "n_usable_cells": ""} for name, v in ai_per_sub.items()],
        *[{"metric": f"AI-H {ctype}", "value": v, "n_usable_cells": ""} for ctype, v in ai_by_type.items()],
    ]
    pd.DataFrame(agg_rows).round(4).to_csv(sub_dir / "agreement_stats.csv", index=False)

    # confusion_matrix.csv
    cm_df = pd.DataFrame(
        cm,
        index=[f"expert_{n}" for n in label_names_list],
        columns=[f"AI_{n}" for n in label_names_list],
    )
    cm_df.index.name = "expert_consensus"
    cm_df.to_csv(sub_dir / "confusion_matrix.csv")

    # metrics.csv
    metrics_df = pd.DataFrame({
        "precision": prec, "recall": rec, "F1": f1, "n_expert_items": support,
    }, index=label_names_list)
    metrics_df.loc["overall", ["precision", "recall", "F1"]] = [accuracy, np.nan, np.nan]
    metrics_df.loc["overall", "n_expert_items"] = int(usable_items.sum())
    metrics_df["kappa"] = np.nan
    metrics_df.loc["overall", "kappa"] = kappa
    metrics_df.round(4).to_csv(sub_dir / "metrics.csv")

    print(f"\n[{threshold_label}]  n_dropped={n_dropped}  hh_usable={hh_usable}  ai_usable={ai_usable}")
    print(f"  H-H overall: {overall_hh:.3f}   AI-H overall: {overall_ai:.3f}")
    print(f"  Accuracy: {accuracy:.3f}   κ: {kappa:.3f}")
    print(f"  Items in confusion matrix: {int(usable_items.sum())} / {n_trial}")

    return {
        "threshold": threshold_label,
        "n_cells_dropped": n_dropped,
        "HH_overall": round(overall_hh, 4),
        "HH_conflict": round(hh_by_type["conflict"], 4),
        "HH_confab": round(hh_by_type["confab"], 4),
        "AIH_overall": round(overall_ai, 4),
        "AIH_conflict": round(ai_by_type["conflict"], 4),
        "AIH_confab": round(ai_by_type["confab"], 4),
        "accuracy": round(accuracy, 4),
        "kappa": round(kappa, 4) if not np.isnan(kappa) else np.nan,
        "n_items_confusion": int(usable_items.sum()),
    }


def run_confidence_weighted():
    """
    Confidence-weighted H-H and H-AI agreement.

    Every cell is included (no trials dropped). Each cell's agreement value is
    weighted by normalised confidence (0–4 scale → 0.0–1.0):
      - H-H pair weight for item j = mean(conf[r1,j], conf[r2,j]) / 4
      - H-AI cell weight for subject s, item j = conf[s,j] / 4

    Uses np.average(values, weights=w) so that high-confidence trials drive
    the aggregate more than low-confidence ones.
    """
    conf_norm = confidence / 4.0  # (n_sub, n_trial), range 0–1

    # --- H-H weighted agreement ---
    hh_agree = []
    hh_weights = []
    pair_labels = []
    hh_per_pair = {}
    for r1, r2 in combinations(range(n_sub), 2):
        agree = (choices[r1] == choices[r2]).astype(float)   # (n_trial,)
        w = (conf_norm[r1] + conf_norm[r2]) / 2              # mean conf of pair
        hh_agree.append(agree)
        hh_weights.append(w)
        pair_labels.append(f"{names[r1]} vs {names[r2]}")
        hh_per_pair[f"{names[r1]} vs {names[r2]}"] = float(np.average(agree, weights=w))

    # flatten across all pairs × items for the overall number
    all_agree = np.concatenate(hh_agree)
    all_w = np.concatenate(hh_weights)
    overall_hh = float(np.average(all_agree, weights=all_w))

    hh_by_type = {}
    for ctype in ("confab", "conflict"):
        mask = correct_type_arr == ctype
        a = np.concatenate([ag[mask] for ag in hh_agree])
        w = np.concatenate([wt[mask] for wt in hh_weights])
        hh_by_type[ctype] = float(np.average(a, weights=w))

    # --- H-AI weighted agreement ---
    ai_agree = (choices == ai_choice[None, :]).astype(float)   # (n_sub, n_trial)
    ai_w = conf_norm                                            # (n_sub, n_trial)

    overall_ai = float(np.average(ai_agree.ravel(), weights=ai_w.ravel()))

    ai_per_sub = {
        name: float(np.average(ai_agree[s], weights=ai_w[s]))
        for s, name in enumerate(names)
    }
    ai_by_type = {
        ctype: float(np.average(
            ai_agree[:, correct_type_arr == ctype].ravel(),
            weights=ai_w[:, correct_type_arr == ctype].ravel(),
        ))
        for ctype in ("confab", "conflict")
    }

    # --- Save ---
    label = "confidence_weighted"
    sub_dir = OUT_DIR / label
    sub_dir.mkdir(exist_ok=True)

    agg_rows = [
        {"metric": "H-H overall (weighted)", "value": overall_hh, "note": "weighted by mean(conf_r1,conf_r2)/4"},
        *[{"metric": f"H-H {lbl} (weighted)", "value": v, "note": ""} for lbl, v in hh_per_pair.items()],
        *[{"metric": f"H-H {ctype} (weighted)", "value": v, "note": ""} for ctype, v in hh_by_type.items()],
        {"metric": "AI-H overall (weighted)", "value": overall_ai, "note": "weighted by conf_human/4"},
        *[{"metric": f"AI-H {name} (weighted)", "value": v, "note": ""} for name, v in ai_per_sub.items()],
        *[{"metric": f"AI-H {ctype} (weighted)", "value": v, "note": ""} for ctype, v in ai_by_type.items()],
    ]
    pd.DataFrame(agg_rows).round(4).to_csv(sub_dir / "agreement_stats.csv", index=False)

    print(f"\n[{label}]  all 147 cells used, weighted by normalised confidence")
    print(f"  H-H overall: {overall_hh:.3f}   AI-H overall: {overall_ai:.3f}")

    return {
        "threshold": label,
        "n_cells_dropped": 0,
        "HH_overall": round(overall_hh, 4),
        "HH_conflict": round(hh_by_type["conflict"], 4),
        "HH_confab": round(hh_by_type["confab"], 4),
        "AIH_overall": round(overall_ai, 4),
        "AIH_conflict": round(ai_by_type["conflict"], 4),
        "AIH_confab": round(ai_by_type["confab"], 4),
        "accuracy": np.nan,
        "kappa": np.nan,
        "n_items_confusion": np.nan,
    }


# ---------------------------------------------------------------------------
# run three thresholds + confidence-weighted
# ---------------------------------------------------------------------------
thresholds = [
    ("no_filter", np.ones((n_sub, n_trial), dtype=bool)),
    ("confidence_gte2", confidence >= 2),
    ("confidence_gte3", confidence >= 3),
]

summary_rows = []
for label, valid_mask in thresholds:
    row = run_threshold(label, valid_mask)
    summary_rows.append(row)

summary_rows.append(run_confidence_weighted())

comparison_df = pd.DataFrame(summary_rows)
comparison_df.to_csv(OUT_DIR / "threshold_comparison.csv", index=False)
print(f"\nWrote {OUT_DIR / 'threshold_comparison.csv'}")
print(comparison_df.to_string(index=False))
