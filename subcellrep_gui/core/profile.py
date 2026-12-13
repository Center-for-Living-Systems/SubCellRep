"""Profile: predict every patch of the project with a trained model, then describe each cell by the fraction of
its patches in each class (its *composition*), summarise per group and compare the distributions.

Predictions are written to ``<project>/predictions/<label set>/<source>__<model>.csv``:
``image, group, cx, cy, ps, pred, conf, p_<class>...`` (one row per candidate patch of every image).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import numpy as np
import pandas as pd

from .labels import usable_files
from .patches import candidate_patches, cell_mask, load_image
from .predict import Predictor
from .project import LabelSet, Project
from .scan import group_of, list_files

Progress = Callable[[float, str], None]


@dataclass
class PredictParams:
    source: str = ""
    model: str = ""


def predictions_dir(project_dir: str | Path, label_set: str) -> Path:
    d = Path(project_dir) / "predictions" / label_set
    d.mkdir(parents=True, exist_ok=True)
    return d


def predictions_path(project_dir: str | Path, label_set: str, source: str, model: str) -> Path:
    return predictions_dir(project_dir, label_set) / f"{source}__{model}.csv"


def predict_images(project: Project, ls: LabelSet, pr: Predictor, progress: Progress, lo: float = 0.0,
                   hi: float = 1.0) -> pd.DataFrame:
    """Predict all candidate patches of all images of ``project`` (progress is mapped to [lo, hi])."""
    files = usable_files(project.output_dir, ls.name,
                         list_files(project.input_dir, project.file_type, project.recursive))
    parts = []
    for i, rel in enumerate(files):
        progress(lo + (hi - lo) * i / len(files), f"image {i + 1}/{len(files)}: {Path(rel).name}")
        img = load_image(project.input_dir, rel, project.file_type)
        patches = candidate_patches(cell_mask(project, rel, img), project.patch_for(ls))
        if patches.empty:
            continue
        proba = pr.predict(rel, img, patches)
        df = patches[["cx", "cy", "ps"]].reset_index(drop=True)
        df.insert(0, "image", rel)
        df.insert(1, "group", group_of(rel))
        df["pred"] = [pr.classes[k] for k in proba.argmax(1)]
        df["conf"] = proba.max(1)
        parts.append(pd.concat([df, pd.DataFrame(proba, columns=[f"p_{c}" for c in pr.classes])], axis=1))
    if not parts:
        raise ValueError("No candidate patches found in any image.")
    return pd.concat(parts, ignore_index=True)


def run_predict(project: Project, ls: LabelSet, p: PredictParams, progress: Progress) -> Path:
    """Predict all candidate patches of all images with the final model ``p.source/p.model``."""
    pr = Predictor(project, ls, p.source, p.model)
    out = predictions_path(project.output_dir, ls.name, p.source, p.model)
    predict_images(project, ls, pr, progress).to_csv(out, index=False)
    return out


def composition(pred: pd.DataFrame, classes: List[str], min_conf: float = 0.0) -> pd.DataFrame:
    """One row per image (cell): group, number of patches, and the fraction of patches in each class.

    Patches predicted with confidence below ``min_conf`` are left out (the fractions sum to 1 over the rest).
    """
    d = pred[pred["conf"] >= min_conf]
    counts = d.groupby(["image", "pred"]).size().unstack(fill_value=0).reindex(columns=classes, fill_value=0)
    counts = counts.reindex(pred["image"].unique(), fill_value=0)
    n = counts.sum(axis=1)
    frac = counts.div(n.where(n > 0), axis=0).fillna(0.0)
    out = pd.DataFrame({"image": counts.index, "group": pred.drop_duplicates("image").set_index("image")["group"]
                        .reindex(counts.index).to_numpy(), "n_patches": n.to_numpy()})
    for c in classes:
        out[c] = frac[c].to_numpy()
    return out.reset_index(drop=True)


def group_summary(comp: pd.DataFrame, classes: List[str]) -> pd.DataFrame:
    """Per group: number of cells and mean / standard deviation of every class fraction over its cells."""
    rows = []
    for g, d in comp.groupby("group", sort=True):
        row = {"group": g or "-", "cells": len(d), "patches": int(d["n_patches"].sum())}
        for c in classes:
            row[f"{c} mean"] = d[c].mean()
            row[f"{c} sd"] = d[c].std(ddof=1) if len(d) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
