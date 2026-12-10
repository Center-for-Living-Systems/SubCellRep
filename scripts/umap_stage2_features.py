#!/usr/bin/env python3
"""
umap_stage2_features.py

UMAP of CellProfiler / ilastik features for the stage-2 pool, drawn exactly like umap_stage2_rebuild.py
does for the SupCon-AE latents (UMAP n_neighbors=30, min_dist=0.2, random_state=42; same pool patches,
same colours, labelled coloured / unlabelled grey).  One difference: features are standardised
(z-score, NaN -> column median) first, since raw CP / ilastik columns have very different scales
whereas AE latents do not need it.

Output: results/stage2_rebuild/umap_{cp,ilastik}_{mode}.png (+ _coords.csv)
Usage : python scripts/umap_stage2_features.py            # all feats x modes
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, umap
from sklearn.preprocessing import StandardScaler
from umap_stage2_rebuild import COLORS, ORDER, OUT, RUN_DIR, PREP
from embed_stage2_rebuild import FEAT_DIR, FEAT_CSV

NAME = {"cp": "CellProfiler features", "ilastik": "ilastik features"}

ap = argparse.ArgumentParser()
ap.add_argument("--feats", nargs="+", default=["cp", "ilastik"])
ap.add_argument("--modes", nargs="+", default=["stage2", "stage2_b1", "stage2_b2"])
a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
for feat in a.feats:
    F = pd.read_csv(FEAT_DIR / FEAT_CSV[feat] / "ds1.csv")
    cols = [c for c in F.columns if c != "filename"]
    for mode in a.modes:
        d = RUN_DIR / f"stage2_rebuild_{mode}"
        pool = pd.read_csv(d / "latents.csv", usecols=["filename", "condition_name", "split"])   # same patches as the AE run
        used = d / "annotations" / "labels_used.csv"
        lab = pd.read_csv(used if used.exists() else PREP / "combined_labels.csv")[["filename", "label"]]
        df = pool.merge(F, on="filename", how="left").merge(lab, on="filename", how="left")
        df.loc[~df["label"].isin(ORDER[mode]), "label"] = np.nan
        X = df[cols].astype(float)
        X = X.fillna(X.median()).fillna(0)
        X = StandardScaler().fit_transform(X.values)
        xy = umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=42).fit_transform(X)
        df["umap1"], df["umap2"] = xy[:, 0], xy[:, 1]
        df[["filename", "condition_name", "split", "label", "umap1", "umap2"]].to_csv(OUT / f"umap_{feat}_{mode}_coords.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 7))
        bg = df["label"].isna()
        ax.scatter(df.loc[bg, "umap1"], df.loc[bg, "umap2"], s=2, c="#d9d9d9", alpha=0.5, rasterized=True, label=f"unlabelled (n={bg.sum()})")
        for name in ORDER[mode]:
            m = df["label"] == name
            ax.scatter(df.loc[m, "umap1"], df.loc[m, "umap2"], s=12, c=COLORS[name], edgecolors="none", label=f"{name} (n={m.sum()})")
        ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
        ax.set_title(f"{NAME[feat]}, stage-2 pool, {mode} labels (n={len(df)})")
        ax.legend(markerscale=2, fontsize=8, frameon=False)
        fig.tight_layout(); fig.savefig(OUT / f"umap_{feat}_{mode}.png", dpi=200); plt.close(fig)
        print("saved", OUT / f"umap_{feat}_{mode}.png", "missing-feature rows:", int(df[cols[0]].isna().sum()))
