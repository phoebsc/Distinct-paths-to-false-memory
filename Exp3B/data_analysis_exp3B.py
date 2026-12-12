"""
Experiment 3 analysis.

Three subjects rate the same 29 recall sentences for the Pieman story,
classifying each underlined inaccuracy as either:
  choice = 0 -> Confabulation
  choice = 1 -> Factual error
along with a 1-5 confidence rating (stored as 0-4 in the data).

Outputs:
  - confidence_matrix.png : 3x29 heatmap of per-subject confidence
  - choices_matrix.png    : 3x29 heatmap of per-subject choice
  - prints overall human-human agreement, plus split by correct_type
"""

import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "false-memory-rating-exp3-default-rtdb-export.json"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------
with open(DATA_PATH, encoding="utf-8") as f:
    raw = json.load(f)

subject_ids = sorted(raw.keys())  # 3 participants
print(f"Subjects: {subject_ids}")

# Trials are the entries with an 'id' field; same id-set across subjects.
def rating_trials(sub_dict):
    return [t for t in sub_dict["data"] if "id" in t]

# Use the first subject's ids as the canonical column ordering.
first_trials = sorted(rating_trials(raw[subject_ids[0]]), key=lambda t: t["id"])
trial_ids = [t["id"] for t in first_trials]
correct_type_arr = np.array([t["correct_type"] for t in first_trials])  # 'confab' or 'conflict'

N_SUB = len(subject_ids)
N_TRIAL = len(trial_ids)
assert N_TRIAL == 29, N_TRIAL

choices = np.zeros((N_SUB, N_TRIAL), dtype=int)
confidence = np.zeros((N_SUB, N_TRIAL), dtype=int)

for s, sub in enumerate(subject_ids):
    trials = rating_trials(raw[sub])
    by_id = {t["id"]: t for t in trials}
    # sanity check: same ids
    assert sorted(by_id.keys()) == trial_ids, f"id mismatch for {sub}"
    for j, tid in enumerate(trial_ids):
        resp = by_id[tid]["response"]
        choices[s, j] = resp["choice"]
        confidence[s, j] = resp["confidence"]

print(f"choices shape: {choices.shape}, confidence shape: {confidence.shape}")
print(f"correct_type counts: confab={np.sum(correct_type_arr == 'confab')}, "
      f"conflict={np.sum(correct_type_arr == 'conflict')}")


# ---------------------------------------------------------------------------
# agreement (same formula as experiment 1's make_hh_agreement_matrix)
# ---------------------------------------------------------------------------
def make_hh_agreement_matrix(human_labels):
    """N x R array of labels -> N x P boolean (P = R*(R-1)/2 rater pairs)."""
    N, R = human_labels.shape
    cols = []
    for r1, r2 in combinations(range(R), 2):
        cols.append(human_labels[:, r1] == human_labels[:, r2])
    return np.column_stack(cols)


labels = choices.T  # (N_items=29, R_raters=3)
hh = make_hh_agreement_matrix(labels)  # (29, 3 pairs)
overall_agreement = float(np.mean(hh))

print()
print("=== Human-human agreement (exp_1 formula: mean over items x pairs) ===")
print(f"Overall: {overall_agreement:.3f}  ({overall_agreement * 100:.1f}%)")

# per-pair
for (r1, r2), col in zip(combinations(range(N_SUB), 2), hh.T):
    name1 = subject_ids[r1].split("_")[-1]
    name2 = subject_ids[r2].split("_")[-1]
    print(f"  pair {name1} vs {name2}: {col.mean():.3f}")

# split by correct_type
print()
print("=== Agreement split by correct_type ===")
for ctype in ("conflict", "confab"):
    mask = correct_type_arr == ctype
    sub_hh = hh[mask, :]
    print(f"  {ctype:8s} (n={mask.sum()} items): {sub_hh.mean():.3f}  "
          f"({sub_hh.mean() * 100:.1f}%)")

# basic descriptives
print()
print("=== Per-subject mean confidence (0-4 scale) ===")
for s, sub in enumerate(subject_ids):
    print(f"  {sub}: {confidence[s].mean():.2f}")


# ---------------------------------------------------------------------------
# figures: 3x29 heatmaps
# ---------------------------------------------------------------------------
def _short_sub(s):
    return s.split("_")[-1]

short_subs = [_short_sub(s) for s in subject_ids]
col_labels = [f"{tid}\n{('c' if correct_type_arr[j] == 'confab' else 'f')}"
              for j, tid in enumerate(trial_ids)]


def heatmap(matrix, title, cbar_label, out_path, vmin, vmax, cmap):
    fig, ax = plt.subplots(figsize=(14, 3.2))
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(N_TRIAL))
    ax.set_xticklabels(col_labels, fontsize=7)
    ax.set_yticks(range(N_SUB))
    ax.set_yticklabels(short_subs)
    ax.set_xlabel("trial id  (c = confab, f = factual-conflict)")
    ax.set_title(title)
    # annotate cells
    for i in range(N_SUB):
        for j in range(N_TRIAL):
            ax.text(j, i, str(matrix[i, j]),
                    ha="center", va="center",
                    color="white" if matrix[i, j] >= (vmin + vmax) / 2 else "black",
                    fontsize=7)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


print()
print("=== Figures ===")
heatmap(confidence,
        title="Experiment 3 — confidence (0=not confident, 4=fully confident)",
        cbar_label="confidence",
        out_path=OUT_DIR / "confidence_matrix.png",
        vmin=0, vmax=4, cmap="viridis")

heatmap(choices,
        title="Experiment 3 — choice (0=Confabulation, 1=Factual error)",
        cbar_label="choice",
        out_path=OUT_DIR / "choices_matrix.png",
        vmin=0, vmax=1, cmap="coolwarm")
