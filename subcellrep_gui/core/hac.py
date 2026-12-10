"""Discover classes before any labels exist: hierarchical agglomerative clustering (HAC) of patches.

``run_hac`` (a background job, see ``jobs.py``) takes the handcrafted features of a random subset of patches,
standardises them, reduces them with PCA, builds a Ward linkage tree and stores it together with display
thumbnails of the patches in ``features/<label set>/hac/``.  ``cut_tree_view`` then cuts the tree into ``k``
clusters in memory (cheap, so the GUI can move a slider) and picks example patches for each.
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from .features import KEY, feature_dir, normalised_image
from .patches import crop_patch
from .project import LabelSet, Project

Progress = Callable[[float, str], None]


@dataclass
class HacParams:
    n_patches: int = 3000     # random patches clustered (Ward needs O(n^2) memory)
    n_pca: int = 20
    seed: int = 0


def hac_dir(project_dir: str | Path, label_set: str) -> Path:
    d = feature_dir(project_dir, label_set) / "hac"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_hac(project: Project, ls: LabelSet, p: HacParams, progress: Progress) -> Path:
    from joblib import Parallel, delayed
    from scipy.cluster.hierarchy import linkage
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    src = feature_dir(project.output_dir, ls.name) / "handcrafted.csv"
    if not src.is_file():
        raise FileNotFoundError("handcrafted.csv not found: compute the handcrafted features first.")
    progress(0.0, "reading features…")
    df = pd.read_csv(src, low_memory=False)
    cols = list(df.columns[len(KEY) + 1:])
    if len(df) > p.n_patches:
        df = df.iloc[np.sort(np.random.default_rng(p.seed).choice(len(df), p.n_patches, replace=False))]
    df = df.reset_index(drop=True)
    X = np.nan_to_num(df[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X = X[:, X.std(axis=0) > 0]
    X = np.clip(StandardScaler().fit_transform(X), -5, 5)
    emb = PCA(n_components=min(p.n_pca, X.shape[1], len(X) - 1), random_state=p.seed).fit_transform(X)
    progress(0.1, f"Ward linkage of {len(emb)} patches…")
    Z = linkage(emb, method="ward")
    progress(0.15, "UMAP of the patches…")
    import umap
    xy = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=p.seed).fit_transform(emb)

    ps = int(df["ps"].iloc[0])
    groups = list(df.groupby("image", sort=True))
    thumbs = np.zeros((len(df), ps, ps), dtype=np.uint8)

    def one(rel, rows):
        img = normalised_image(project, rel, True)[ls.channel][None]
        return rows.index.to_numpy(), np.stack([
            (crop_patch(img, int(r.cx), int(r.cy), int(r.ps))[0] * 255).astype(np.uint8) for r in rows.itertuples()])

    step = 16
    for i in range(0, len(groups), step):
        for idx, arr in Parallel(n_jobs=8)(delayed(one)(rel, rows) for rel, rows in groups[i:i + step]):
            thumbs[idx] = arr
        progress(0.2 + 0.8 * min(i + step, len(groups)) / len(groups),
                 f"cutting patches: {min(i + step, len(groups))}/{len(groups)} images")
    out = hac_dir(project.output_dir, ls.name)
    np.save(out / "Z.npy", Z)
    np.save(out / "emb.npy", emb.astype(np.float32))
    np.save(out / "umap.npy", xy.astype(np.float32))
    np.save(out / "thumbs.npy", thumbs)
    df[KEY].to_csv(out / "keys.csv", index=False)
    (out / "params.json").write_text(json.dumps(asdict(p)))
    return out


def load_hac(project_dir: str | Path, label_set: str):
    """(Z, emb, thumbs, keys, umap) of the last HAC run, or None (umap is None for runs made before it was added)."""
    d = hac_dir(project_dir, label_set)
    if not (d / "Z.npy").is_file():
        return None
    return (np.load(d / "Z.npy"), np.load(d / "emb.npy"), np.load(d / "thumbs.npy"), pd.read_csv(d / "keys.csv"),
            np.load(d / "umap.npy") if (d / "umap.npy").is_file() else None)


def cut_tree_view(Z: np.ndarray, emb: np.ndarray, k: int, n_typical: int = 8, n_random: int = 8,
                  seed: int = 0) -> Dict:
    """Cut the tree into ``k`` clusters (in dendrogram order, top to bottom).

    Returns ``clusters`` (list of dicts: members, typical, random indices), and the dendrogram segments
    ``icoord``/``dcoord`` of the truncated tree (leaf ``j`` sits at ``icoord`` 5 + 10 j).
    """
    from scipy.cluster.hierarchy import dendrogram, to_tree
    n = Z.shape[0] + 1
    d = dendrogram(Z, truncate_mode="lastp", p=k, no_plot=True)
    _, nodes = to_tree(Z, rd=True)
    rng = np.random.default_rng(seed)
    clusters = []
    for node_id in d["leaves"]:
        members = np.array(nodes[node_id].pre_order() if node_id >= n else [node_id])
        dist = np.linalg.norm(emb[members] - emb[members].mean(axis=0), axis=1)
        typical = members[np.argsort(dist)[:n_typical]]
        rest = np.setdiff1d(members, typical)
        rand = rng.choice(rest, min(n_random, len(rest)), replace=False) if len(rest) else np.array([], dtype=int)
        clusters.append(dict(members=members, typical=typical, random=rand,
                             height=float(Z[node_id - n, 2]) if node_id >= n else 0.0))
    return dict(clusters=clusters, icoord=d["icoord"], dcoord=d["dcoord"])


def montage_png(thumbs: np.ndarray, idx_rows: List[np.ndarray], size: int = 44, n_cols: int = 8, gap: int = 2) -> bytes:
    """PNG of rows of patch thumbnails (one row of ``n_cols`` per index array, blanks if fewer)."""
    from PIL import Image
    w = n_cols * size + (n_cols + 1) * gap
    h = len(idx_rows) * size + (len(idx_rows) + 1) * gap
    canvas = np.full((h, w), 40, dtype=np.uint8)
    for r, idx in enumerate(idx_rows):
        for c, i in enumerate(list(idx)[:n_cols]):
            im = np.asarray(Image.fromarray(thumbs[i]).resize((size, size), Image.BILINEAR))
            y, x = gap + r * (size + gap), gap + c * (size + gap)
            canvas[y:y + size, x:x + size] = im
    buf = io.BytesIO()
    Image.fromarray(canvas).save(buf, format="PNG")
    return buf.getvalue()
