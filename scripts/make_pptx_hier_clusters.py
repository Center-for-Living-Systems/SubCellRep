#!/usr/bin/env python3
"""Hierarchical agglomerative clustering (Ward) of patch features, inspected at several dendrogram cuts.
Usage: make_pptx_hier_clusters.py DIR KIND SIZE OUT.pptx [CUTS=2,4,6,8,10] [LINKAGE=ward]
Features: quantile->N(0,1) of features_{KIND}{SIZE}.csv (same as the KMeans feature-space runs).
Per cut: UMAP coloured by cluster, nearest-to-centroid and random members. Cuts are nested (one tree)."""
import sys
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.util import Inches
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, to_tree
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pptx_mt_patches as M  # noqa: E402

D, kind, S, out = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
CUTS = [int(c) for c in (sys.argv[5] if len(sys.argv) > 5 else "2,4,6,8,10").split(",")]
METHOD = sys.argv[6] if len(sys.argv) > 6 else "ward"
M.D = D
P = np.load(D / f"patches{S}.npy", mmap_mode="r")
emb = np.load(D / f"umap_{kind}{S}.npy")
old = pd.read_csv(D / f"clusters_{kind}{S}.csv")  # KMeans k=10, for comparison
X = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=0).fit_transform(
    np.nan_to_num(pd.read_csv(D / f"features_{kind}{S}.csv").drop(columns="name").values.astype(np.float64)))
Z = linkage(X, method=METHOD)
sub = np.random.default_rng(0).choice(len(X), min(8000, len(X)), replace=False)
labs_all = {k: fcluster(Z, k, criterion="maxclust") for k in range(1, max(CUTS) + 1)}  # 1-based ids: cut{k}_{j}
labs = {k: labs_all[k] for k in CUTS}
sil = {k: silhouette_score(X[sub], labs[k][sub]) for k in CUTS}
pd.DataFrame({f"k{k}": labs[k] for k in CUTS}).to_csv(D / f"clusters_hier{METHOD}_{kind}{S}.csv", index=False)

prs = Presentation()
prs.slide_width, prs.slide_height = M.SW, M.SH


def fig_img(fig):
    fig.tight_layout(); fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())); plt.close(fig)
    return im


# overview: dendrogram + silhouette
s = M.blank(prs)
M.header(s, f"{kind.upper()} {S} px: {METHOD.capitalize()} agglomerative clustering, N={len(X)}, cuts {CUTS}")
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [2, 1]})
thr = Z[-(max(CUTS) - 1), 2]
dendrogram(Z, truncate_mode="lastp", p=max(CUTS) * 3, no_labels=True, ax=ax[0], color_threshold=thr)
for k in CUTS:
    ax[0].axhline((Z[-(k - 1), 2] + Z[-k, 2]) / 2 if k > 1 else 0, color="gray", ls=":", lw=0.8)
    ax[0].text(ax[0].get_xlim()[1], (Z[-(k - 1), 2] + Z[-k, 2]) / 2, f" k={k}", va="center", fontsize=9)
ax[0].set_title("Dendrogram (truncated; dotted lines = cuts)"); ax[0].set_ylabel("merge distance")
ax[1].plot(CUTS, [sil[k] for k in CUTS], "o-"); ax[1].set_xlabel("clusters"); ax[1].set_ylabel("silhouette (8k subsample)")
ax[1].set_title("Silhouette at each cut")
M.pic(s, fig_img(fig), Inches(0.2), Inches(0.9), w=Inches(12.9))
M.text(s, "Cluster sizes: " + "   ".join(f"k={k}: {np.bincount(labs[k])[1:].tolist()}" for k in CUTS),
       Inches(0.3), Inches(6.7), Inches(12.7), Inches(0.7), 11)

# dendrogram with an example patch at every node (pruned to max(CUTS) leaves)
KT = max(CUTS)
root = to_tree(Z)
leaves, edges, nodes = [root], [], [root]
while len(leaves) < KT:
    n = max((l for l in leaves if not l.is_leaf()), key=lambda l: l.dist)
    leaves.remove(n); leaves += [n.left, n.right]; nodes += [n.left, n.right]
    edges += [(n, n.left), (n, n.right)]
leafset = {id(l) for l in leaves}
pos = {}
def lay(n, c=[0]):
    if id(n) in leafset:
        pos[id(n)] = c[0]; c[0] += 1
    else:
        lay(n.left); lay(n.right); pos[id(n)] = (pos[id(n.left)] + pos[id(n.right)]) / 2
lay(root)
yv = lambda n: 0 if id(n) in leafset else n.dist
def node_id(n):
    f = n.pre_order()[0]
    ids = [f"cut{k}_{labs_all[k][f]}" for k in CUTS if k <= KT and (labs_all[k] == labs_all[k][f]).sum() == n.count]
    if id(n) in leafset:
        return f"cut{KT}_{labs_all[KT][f]}"
    return "=".join(ids) if ids else f"cut{min(k for k in labs_all if (labs_all[k] == labs_all[k][f]).sum() == n.count)}_{labs_all[min(k for k in labs_all if (labs_all[k] == labs_all[k][f]).sum() == n.count)][f]}"
def thumb(n):
    ids = np.array(n.pre_order())
    i = ids[np.argmin(np.linalg.norm(X[ids] - X[ids].mean(0), axis=1))]
    p = np.asarray(P[i], dtype=float); p = (p - p.min()) / max(np.ptp(p), 1e-9)
    return p
fig, ax = plt.subplots(figsize=(16, 8.2))
for a, b in edges:
    ax.plot([pos[id(a)], pos[id(b)]], [a.dist, a.dist], "k-", lw=1)
    ax.plot([pos[id(b)]] * 2, [a.dist, yv(b)], "k-", lw=1)
for n in nodes:
    leaf = id(n) in leafset
    ab = AnnotationBbox(OffsetImage(thumb(n), cmap="gray", zoom=2.7 if leaf else 1.9), (pos[id(n)], yv(n)),
                        frameon=True, box_alignment=(0.5, 1.05) if leaf else (0.5, -0.05),
                        bboxprops=dict(edgecolor="tab:red" if leaf else "tab:blue", lw=1.5), pad=0.05)
    ax.add_artist(ab)
    ax.plot(pos[id(n)], yv(n), "o", color="tab:red" if leaf else "tab:blue", ms=4, zorder=5)
    ax.text(pos[id(n)], yv(n) - 260 if leaf else yv(n) + 185, f"{node_id(n)}\nn={n.count}", ha="center", va="top" if leaf else "bottom", fontsize=9, linespacing=1.1)
ax.set_xlim(-0.7, KT - 0.3); ax.set_ylim(-420, Z[-1, 2] * 1.45); ax.set_xticks([])
ax.set_ylabel("Ward merge distance"); ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.set_title(f"Hierarchy to {KT} clusters; each box = patch nearest the centroid of that node (red = final cluster)")
s = M.blank(prs)
M.header(s, f"{kind.upper()} {S} px: merge tree with example patch at every node")
M.pic(s, fig_img(fig), Inches(0.2), Inches(0.85), w=Inches(12.9))

# UMAP grid of all cuts
s = M.blank(prs)
M.header(s, f"{kind.upper()} {S} px: UMAP coloured by hierarchical cut")
fig, ax = plt.subplots(1, len(CUTS), figsize=(4.2 * len(CUTS), 4.4))
for a, k in zip(np.atleast_1d(ax), CUTS):
    a.scatter(emb[:, 0], emb[:, 1], c=labs[k], cmap="tab10", s=2, alpha=0.6)
    for c in range(1, k + 1):
        a.text(*np.median(emb[labs[k] == c], 0), str(c), fontsize=11, weight="bold", ha="center")
    a.set_title(f"k={k}  (sil {sil[k]:.2f})"); a.set_xticks([]); a.set_yticks([])
M.pic(s, fig_img(fig), Inches(0.1), Inches(1.2), w=Inches(13.1))
M.text(s, f"ARI vs feature-space KMeans k=10: {adjusted_rand_score(old.cluster, labs[10]):.2f}"
       if 10 in labs else "", Inches(0.4), Inches(6.9), Inches(8), Inches(0.4), 14)

rng = np.random.default_rng(0)
for k in CUTS:
    lab = labs[k]
    cen = np.stack([X[lab == c].mean(0) for c in range(1, k + 1)])
    dist = np.linalg.norm(X - cen[lab - 1], axis=1)
    sz = np.bincount(lab, minlength=k + 1)
    cols = min(k, 5) if k > 2 else k
    rows = math.ceil(k / cols)
    W = min(2.5 if k > 4 else 4.5, 12.9 / cols - 0.1, 6.5 / rows / 1.05)
    place = lambda c: (Inches(0.15) + (c % cols) * Inches(W + 0.1), Inches(0.8) + (c // cols) * Inches(W * 1.05 + 0.1))
    for what in ("closest to centroid", "RANDOM"):
        s = M.blank(prs)
        M.header(s, f"{kind.upper()} {S} px, {METHOD} cut k={k}: {M.N_PANEL} patches {what}")
        for c in range(1, k + 1):
            if what == "RANDOM":
                ids = rng.choice(np.where(lab == c)[0], min(M.N_PANEL, sz[c]), replace=False)
            else:
                ids = np.argsort(np.where(lab == c, dist, np.inf))[:M.N_PANEL]
            M.pic(s, M.panel([P[i] for i in ids], f"cut{k}_{c}  (N={sz[c]})", 64, 3), *place(c - 1), w=Inches(W))

prs.save(out); (D / "_tmp.png").unlink(missing_ok=True)
print(out, {k: round(v, 3) for k, v in sil.items()})
