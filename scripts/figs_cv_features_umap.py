#!/usr/bin/env python3
"""
figs_cv_features_umap.py

Same figure as the cross_umap_{run}.png slides of the SupCon-AE (figs_cv_b1b2.py): one embedding, drawn twice,
coloured by B1 labels (left) and B2 labels (right), grey = unlabelled -- but for the CP / ilastik features.
The feature embedding does not use labels, so a single figure per feature covers all label arms.
Embedding = results/stage2_rebuild/umap_{cp,ilastik}_stage2_coords.csv (umap_stage2_features.py).

Output: results/cv_b1b2/cross_umap_{cp,il}.png
"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_common import *

OUT = Path(__file__).resolve().parents[1] / "results" / "cv_b1b2"
RES = Path(__file__).resolve().parents[1] / "results" / "stage2_rebuild"
COLORS = {"Nascent Adhesion": "#1f77b4", "focal complex": "#ff7f0e", "focal adhesion": "#2ca02c", "fibrillar adhesion": "#d62728"}
b1, b2 = load_fa4()
for feat, tag, name in (("cp", "cp", "CP features"), ("ilastik", "il", "ilastik features")):
    u = pd.read_csv(RES / f"umap_{feat}_stage2_coords.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
    for ax, (nm, lab) in zip(axes, (("B1", b1), ("B2", b2))):
        m = u[["filename", "umap1", "umap2"]].merge(lab[["fn", "label"]].rename(columns={"fn": "filename", "label": "lab"}), on="filename", how="left")
        bg = m.lab.isna()
        ax.scatter(m.loc[bg, "umap1"], m.loc[bg, "umap2"], s=2, c="#d9d9d9", alpha=0.5, rasterized=True, linewidths=0)
        for c in FA4:
            s = m.lab == c
            ax.scatter(m.loc[s, "umap1"], m.loc[s, "umap2"], s=10, c=COLORS[c], linewidths=0, label=f"{c} (n={s.sum()})")
        ax.set_title(f"coloured by {nm} labels", fontsize=10)
        ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2"); ax.legend(markerscale=2, fontsize=8, frameon=False)
    fig.suptitle(f"{name}, stage-2 pool (n={len(u)}): embedding does not use labels (standardised features)", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / f"cross_umap_{tag}.png", dpi=150); plt.close(fig)
    print("saved", OUT / f"cross_umap_{tag}.png")
