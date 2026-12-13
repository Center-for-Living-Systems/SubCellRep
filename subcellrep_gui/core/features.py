"""Feature extraction for a project: handcrafted features, SupCon-AE latents, UMAP / PHATE.

Runs outside the UI (see ``jobs.py``).  Everything is written under
``<project>/features/<label set>/``:

    handcrafted.csv          one row per patch: image, cx, cy, ps, label, <features>
    handcrafted_umap.csv     image, cx, cy, ps, label, x, y   (also ``_phate``)
    supcon.csv, supcon_umap.csv, supcon_phate.csv, supcon/ (tiffs, model, latents)
    status_<kind>.json       progress of the running / last job
    <kind>.log               text log

The feature maths are the ones of ``scripts/extract_cp_features.py`` (intensity + Haralick/GLCM) and
``scripts/extract_ilastik_features.py`` (multiscale filter bank); they are loaded from there so there is a
single implementation.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from .labels import LabelStore, usable_files
from .patches import candidate_patches, cell_mask, crop_patch, display_scale, load_image
from .project import LabelSet, Project
from .scan import list_files

REPO = Path(__file__).resolve().parents[2]
KEY = ["image", "cx", "cy", "ps"]
FILTER_TYPES = ["gaussian", "log", "gradient_mag", "dog", "structure_tensor_large", "structure_tensor_small",
                "hessian_large", "hessian_small"]
Progress = Callable[[float, str], None]


@functools.lru_cache(maxsize=None)
def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"_subcellrep_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def feature_dir(project_dir: str | Path, label_set: str) -> Path:
    d = Path(project_dir) / "features" / label_set
    d.mkdir(parents=True, exist_ok=True)
    return d


# -- parameters -------------------------------------------------------------

@dataclass
class HandcraftedParams:
    channels: List[int] = field(default_factory=list)  # image channels to describe (empty: the label set's)
    normalize: bool = True            # divide each channel by its 99.9th percentile and clip to [0, 1]
    intensity: bool = True
    haralick: bool = True
    distances: List[int] = field(default_factory=lambda: [1, 2, 4])
    levels: int = 16
    filters: bool = True
    filter_types: List[str] = field(default_factory=lambda: list(FILTER_TYPES))
    scales: List[float] = field(default_factory=lambda: [0.3, 0.7, 1.0, 1.6, 3.5])
    scope: str = "all"                # "all" candidate patches | "subset": labelled + n_unlabelled random ones
    n_unlabelled: int = 2000
    annotator: str = ""               # "" = every annotator (latest label wins)
    seed: int = 0
    n_jobs: int = 8


@dataclass
class SupConParams:
    channel: Optional[int] = None     # None: the label set's channel
    n_unlabelled: int = 2000
    epochs: int = 100
    latent_dim: int = 12
    proj_dim: int = 8
    batch_size: int = 128
    annotator: str = ""
    seed: int = 0


def write_status(fdir: Path, kind: str, **kw) -> None:
    path = fdir / f"status_{kind}.json"
    cur = json.loads(path.read_text()) if path.is_file() else {}
    cur.update(kw)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur))
    os.replace(tmp, path)


# -- patch table --------------------------------------------------------------

def labels_table(project: Project, label_set: str, annotator: str = "") -> pd.DataFrame:
    """Latest label of every labelled patch of the set (all annotators, or just ``annotator``)."""
    df = LabelStore(project.output_dir, label_set).to_frame(annotator or None)
    df = df.sort_values("ts").drop_duplicates(KEY, keep="last")
    return df[KEY + ["label", "unsure"]].reset_index(drop=True)


def _candidates_one(project: Project, relpath: str, settings) -> pd.DataFrame:
    img = load_image(project.input_dir, relpath, project.file_type)
    df = candidate_patches(cell_mask(project, relpath, img), settings)
    return df.assign(image=relpath)[KEY]


def candidate_table(project: Project, label_set: LabelSet, n_jobs: int, progress: Progress) -> pd.DataFrame:
    """Candidate patches of every image, with the label set's own mask ratio."""
    from joblib import Parallel, delayed
    settings = project.patch_for(label_set)
    files = usable_files(project.output_dir, label_set.name,
                         list_files(project.input_dir, project.file_type, project.recursive))
    parts = []
    for i in range(0, len(files), max(n_jobs, 1) * 2):
        chunk = files[i:i + max(n_jobs, 1) * 2]
        parts += Parallel(n_jobs=n_jobs)(delayed(_candidates_one)(project, f, settings) for f in chunk)
        progress(min(1.0, (i + len(chunk)) / len(files)), f"finding patches: {min(i + len(chunk), len(files))}/{len(files)} images")
    return pd.concat(parts, ignore_index=True)


def select_patches(cand: pd.DataFrame, labels: pd.DataFrame, scope: str, n_unlabelled: int,
                   seed: int) -> pd.DataFrame:
    """All labelled patches (even if they are no longer candidates) + all / n random unlabelled candidates."""
    lab = labels[KEY + ["label"]]
    merged = pd.concat([cand, lab[KEY]]).drop_duplicates(KEY).merge(lab, on=KEY, how="left")
    merged["label"] = merged["label"].fillna("")
    if scope == "subset":
        unl = merged.index[merged["label"] == ""].to_numpy()
        keep = np.sort(np.random.default_rng(seed).permutation(unl)[:max(0, n_unlabelled)])
        merged = merged[(merged["label"] != "") | merged.index.isin(keep)]
    return merged.sort_values(KEY).reset_index(drop=True)


# -- handcrafted features ---------------------------------------------------------

def feature_names(p: HandcraftedParams, ch_names: List[str]) -> List[str]:
    cp = _script("extract_cp_features")
    base = []
    if p.intensity:
        base += cp.INTENSITY_NAMES
    if p.haralick:
        base += [f"{h}_d{d}" for d in p.distances for h in cp.HARALICK_NAMES]
    if p.filters:
        for f in FILTER_TYPES:
            if f in p.filter_types:
                for s in p.scales:
                    base += [f"{f}_{stat}_s{str(s).replace('.', 'p')}" for stat in ("mean", "std")]
    return [f"{c}__{n}" if len(ch_names) > 1 else n for c in ch_names for n in base]


def _patch_features(patch: np.ndarray, p: HandcraftedParams, cp, il) -> np.ndarray:
    out = []
    if p.intensity:
        out.append(cp.intensity_features(patch))
    if p.haralick:
        out.append(cp.haralick_features(patch))
    if p.filters:
        allf = il.ilastik_features(patch).reshape(len(FILTER_TYPES), len(p.scales), 2)
        sel = [i for i, f in enumerate(FILTER_TYPES) if f in p.filter_types]
        out.append(allf[sel].ravel())
    return np.concatenate(out).astype(np.float32)


def _featurise_image(project: Project, relpath: str, rows: pd.DataFrame, p: HandcraftedParams,
                     channels: List[int]) -> pd.DataFrame:
    cp, il = _script("extract_cp_features"), _script("extract_ilastik_features")
    cp.GLCM_DISTANCES, cp.GLCM_LEVELS = list(p.distances), int(p.levels)
    il.SCALES = list(p.scales)
    img = normalised_image(project, relpath, p.normalize)
    feats = [np.concatenate([_patch_features(crop_patch(img, int(r.cx), int(r.cy), int(r.ps))[c], p, cp, il)
                             for c in channels]) for r in rows.itertuples()]
    return pd.DataFrame(np.vstack(feats) if feats else np.empty((0, 0)), index=rows.index)


def normalised_image(project: Project, relpath: str, normalize: bool = True) -> np.ndarray:
    img = load_image(project.input_dir, relpath, project.file_type)
    if normalize:
        for c in range(img.shape[0]):
            img[c] = np.clip(img[c] / display_scale(img[c]), 0, 1)
    return img


def run_handcrafted(project: Project, label_set: LabelSet, p: HandcraftedParams, progress: Progress) -> Path:
    from joblib import Parallel, delayed
    fdir = feature_dir(project.output_dir, label_set.name)
    channels = p.channels or [label_set.channel]
    ch_names = [project.channels[c].name or f"ch{c}" for c in channels]
    cand = candidate_table(project, label_set, p.n_jobs, lambda f, m: progress(0.15 * f, m))
    table = select_patches(cand, labels_table(project, label_set.name, p.annotator), p.scope,
                           p.n_unlabelled, p.seed)
    names = feature_names(p, ch_names)
    groups = list(table.groupby("image", sort=True))
    results, t0 = [], time.time()
    for i in range(0, len(groups), max(p.n_jobs, 1) * 2):
        chunk = groups[i:i + max(p.n_jobs, 1) * 2]
        results += Parallel(n_jobs=p.n_jobs)(
            delayed(_featurise_image)(project, rel, rows, p, channels) for rel, rows in chunk)
        done = min(i + len(chunk), len(groups))
        progress(0.15 + 0.7 * done / len(groups), f"features: {done}/{len(groups)} images "
                 f"({len(table)} patches, {time.time() - t0:.0f} s)")
    mat = pd.concat(results).sort_index()
    mat.columns = names
    out = pd.concat([table, mat], axis=1)
    path = fdir / "handcrafted.csv"
    out.to_csv(path, index=False)
    (fdir / "handcrafted_params.json").write_text(json.dumps(asdict(p), indent=1))
    embed_file(path, "handcrafted", names, lambda f, m: progress(0.85 + 0.15 * f, m))
    return path


# -- embeddings ------------------------------------------------------------------------

def embed_file(csv_path: Path, prefix: str, feature_cols: List[str], progress: Progress) -> None:
    """UMAP and PHATE of a feature table; writes ``<prefix>_umap.csv`` and ``<prefix>_phate.csv`` next to it."""
    from sklearn.preprocessing import StandardScaler
    df = pd.read_csv(csv_path)
    X = df[feature_cols].to_numpy(dtype=np.float64)
    X = X[:, np.nanstd(X, axis=0) > 0]
    X = StandardScaler().fit_transform(np.nan_to_num(X))
    keys = df[KEY + ["label"]]
    progress(0.0, "UMAP…")
    import umap
    xy = umap.UMAP(n_components=2, random_state=0, n_neighbors=min(15, len(X) - 1)).fit_transform(X)
    pd.concat([keys, pd.DataFrame(xy, columns=["x", "y"])], axis=1).to_csv(csv_path.parent / f"{prefix}_umap.csv",
                                                                           index=False)
    progress(0.5, "PHATE…")
    import phate
    xy = phate.PHATE(n_components=2, random_state=0, verbose=0, n_jobs=-1,
                     knn=min(5, len(X) - 1)).fit_transform(X)
    pd.concat([keys, pd.DataFrame(xy, columns=["x", "y"])], axis=1).to_csv(csv_path.parent / f"{prefix}_phate.csv",
                                                                           index=False)
    progress(1.0, "embeddings done")


# -- SupCon-AE -----------------------------------------------------------------------------

def run_supcon(project: Project, label_set: LabelSet, p: SupConParams, progress: Progress) -> Path:
    """Train a SupCon-AE on all labelled patches + ``n_unlabelled`` random ones, save latents and embeddings."""
    import tifffile
    fdir = feature_dir(project.output_dir, label_set.name)
    work = fdir / "supcon"
    tdir = work / "tiff_patches"
    tdir.mkdir(parents=True, exist_ok=True)
    for old in tdir.glob("*.tif"):
        old.unlink()
    channel = label_set.channel if p.channel is None else p.channel
    classes = [c for c in label_set.class_names() if c != "/"]

    progress(0.0, "finding patches…")
    cand = candidate_table(project, label_set, 8, lambda f, m: progress(0.05 * f, m))
    labels = labels_table(project, label_set.name, p.annotator)
    table = select_patches(cand, labels, "subset", p.n_unlabelled, p.seed)
    n_lab = int(table["label"].isin(classes).sum())
    if n_lab < 2 or table.loc[table["label"].isin(classes), "label"].nunique() < 2:
        raise ValueError(f"SupCon needs labelled patches of at least 2 classes (found {n_lab} labelled patches).")

    pad = project.patch.pad_size
    ids = {r: i for i, r in enumerate(sorted(table["image"].unique()))}
    names = []
    for relpath, rows in table.groupby("image", sort=True):
        img = normalised_image(project, relpath, True)[channel]
        for r in rows.itertuples():
            patch = crop_patch(img[None], int(r.cx), int(r.cy), int(r.ps))[0]
            name = f"patch_f{ids[relpath]:04d}x{int(r.cx) + pad:04d}y{int(r.cy) + pad:04d}ps{int(r.ps)}.tif"
            tifffile.imwrite(tdir / name, patch.astype(np.float32))
            names.append((r.Index, name))
    table["tif"] = pd.Series(dict(names))
    ann = pd.DataFrame({"unique_ID": table["tif"].str.replace("patch_f", "patch-f", regex=False),
                        "classification": table["label"].where(table["label"].isin(classes), "")})
    ann_path = work / "annotations.csv"
    ann.to_csv(ann_path, index=False)
    progress(0.1, f"{len(table)} patches written ({n_lab} labelled); training…")

    from subcellae.pipeline.ae_pipeline import AEConfig, run_ae_pipeline
    res = work / "run"
    cfg = AEConfig(
        result_dir=res, patch_dirs=[{"path": str(tdir), "condition": 0, "condition_name": "patch"}],
        model_type="supcon", latent_dim=p.latent_dim, proj_dim=p.proj_dim, input_ps=project.patch.patch_size,
        no_ch=1, BN_flag=False, dropout_flag=False, output_sigmoid=False, recon_loss_type="nl1",
        noise_prob=0.0, temperature=0.5, lambda_recon=1.0, lambda_contrast=0.5,
        intensity_scale_range=(0.8, 1.2), epochs=p.epochs, lr=1e-3, batch_size=p.batch_size, num_workers=0,
        val_split=0.2, group_split=True, weight_decay=1e-4, warmup_epochs=0, lr_scheduler="none",
        early_stopping_patience=0, min_epochs_for_best=0, save_recon=False, device="auto",
        annotation_file=str(ann_path), label_col="classification", filename_col="unique_ID", label_order=classes,
    )
    run_ae_pipeline(cfg)

    lat = pd.read_csv(res / "latents.csv")
    zc = [c for c in lat.columns if c.startswith("z_")]
    out = table.merge(lat[["filename", "split"] + zc], left_on="tif", right_on="filename", how="left")
    if out[zc[0]].isna().any():
        raise RuntimeError("some patches are missing from latents.csv")
    out = out.drop(columns=["tif", "filename"])
    path = fdir / "supcon.csv"
    out.to_csv(path, index=False)
    (fdir / "supcon_params.json").write_text(json.dumps(asdict(p), indent=1))
    embed_file(path, "supcon", zc, lambda f, m: progress(0.9 + 0.1 * f, m))
    for old in tdir.glob("*.tif"):  # the tiffs are only training scaffolding
        old.unlink()
    return path
