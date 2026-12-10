#!/usr/bin/env python3
"""
eval_stage2_sub2k.py

Does restricting the stage-2 SupCon-AE pool to (all labelled + 2000 random unlabelled) change
held-out accuracy?  For each label arm (B1+B2, B1, B2) compare
    full pool (12,571)  vs  sub2k pool (labelled + 2000 unlabelled)
with a logreg on the latents (train-split fit, val-split score), same protocol as eval_stage2_rebuild_latents.py.
Also checks that both runs share the same train/val split of the labelled patches (they should,
because the sub-sampler keeps every image) and reports CP / ilastik on that same split for reference.

Outputs (results/stage2_sub2k/): val_metrics.csv, cm_{run}.png, summary.png
"""
import warnings; warnings.filterwarnings("ignore")
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_stage2_rebuild import load_run

OUT = Path(__file__).resolve().parents[1] / "results" / "stage2_sub2k"
OUT.mkdir(parents=True, exist_ok=True)
ARMS = {"B1+B2": "stage2", "B1": "stage2_b1", "B2": "stage2_b2"}
FA4 = ["Nascent Adhesion", "focal complex", "focal adhesion", "fibrillar adhesion"]
SHORT = dict(zip(FA4, ["nascent", "f.complex", "f.adhesion", "fibrillar"]))


def score(run, feat):
    lat, z = load_run(run, feat)
    lat = lat[lat.label.notna()]
    tr, va = lat[lat.split == "train"], lat[lat.split == "val"]
    sc = StandardScaler().fit(tr[z])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(tr[z]), tr.label)
    pv = clf.predict(sc.transform(va[z]))
    r = dict(run=run, feat=feat, n_train=len(tr), n_val=len(va),
             bal_acc_val=balanced_accuracy_score(va.label, pv),
             bal_acc_train=balanced_accuracy_score(tr.label, clf.predict(sc.transform(tr[z]))))
    for c in FA4:
        r["rec_" + SHORT[c]] = recall_score(va.label == c, pv == c)
    return r, va, pv, set(va.filename)


rows, split_ok = [], {}
for arm, base in ARMS.items():
    vals = {}
    for pool, run in (("full", base), ("sub2k", base + "_sub2k")):
        r, va, pv, vset = score(run, "latent")
        r.update(arm=arm, pool=pool); rows.append(r); vals[pool] = vset
        cm = confusion_matrix(va.label, pv, labels=FA4); cmn = cm / cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(5.2, 4.6)); ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cmn[i, j]:.2f}\n(n={cm[i, j]})", ha="center", va="center", fontsize=11,
                        color="white" if cmn[i, j] > 0.55 else "black")
        ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[c] for c in FA4], rotation=30, ha="right", fontsize=11)
        ax.set_yticks(range(4)); ax.set_yticklabels([SHORT[c] for c in FA4], fontsize=11)
        ax.set_xlabel("predicted", fontsize=11); ax.set_ylabel("true (val split)", fontsize=11)
        ax.set_title(f"AE {run}: val bal. acc {r['bal_acc_val']:.3f}", fontsize=11)
        fig.tight_layout(); fig.savefig(OUT / f"cm_{run}.png", dpi=200); plt.close(fig)
    split_ok[arm] = vals["full"] == vals["sub2k"]
    for feat in ("cp", "ilastik"):                       # same labelled patches + same split as the sub2k run
        r, *_ = score(base + "_sub2k", feat); r.update(arm=arm, pool="n/a"); rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(OUT / "val_metrics.csv", index=False)
pd.Series(split_ok, name="same_val_patches").to_csv(OUT / "split_check.csv")
print(df.round(3).to_string(index=False)); print("identical val patches:", split_ok)

fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
w = 0.2
series = [("AE full pool", "latent", "full", "#0f3d79"), ("AE sub2k", "latent", "sub2k", "#5b9bd5"),
          ("CP", "cp", "n/a", "#d65f0e"), ("ilastik", "ilastik", "n/a", "#2e8b57")]
for k, (name, feat, pool, col) in enumerate(series):
    v = [df[(df.arm == a) & (df.feat == feat) & (df.pool == pool)].bal_acc_val.iloc[0] for a in ARMS]
    ax.bar(np.arange(3) + (k - 1.5) * w, v, w, label=name, color=col)
ax.set_xticks(range(3)); ax.set_xticklabels(ARMS); ax.set_ylabel("held-out balanced accuracy"); ax.set_ylim(0, 1)
ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.savefig(OUT / "summary.png", dpi=200)
