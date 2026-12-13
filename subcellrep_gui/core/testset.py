"""Apply the trained models to a *test dataset*: a new set of images with the same channels, pixel size and patch
settings as the project (``Project.test_sets``).

Steps (each a background job, see ``jobs.py``; both write under ``predictions/<label set>/test/<name>/``):

    1. register the dataset (folder, file type) and check it matches the project   -> ``check_testset``
    2. feature extraction (``test_features``)
         patches.csv                       every candidate patch of every image
         features_handcrafted.csv          handcrafted features, same recipe as training (handcrafted models)
         features_supcon__<model>.csv      SupCon-AE latents from the model's encoder (supcon models)
         (a direct CNN needs no features: it reads the patches)
    3. inference (``test_predict``)        ``<source>__<model>.csv``, same columns as the training-set predictions
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import pandas as pd

from .features import (KEY, HandcraftedParams, _featurise_image, candidate_table, feature_dir, feature_names)
from .patches import load_image
from .predict import Predictor, normalised
from .profile import predict_images
from .project import LabelSet, Project, TestSet, safe_set_name
from .scan import scan_folder

Progress = Callable[[float, str], None]


@dataclass
class TestParams:
    testset: str = ""
    source: str = ""
    model: str = ""
    n_jobs: int = 8


def test_dir(project_dir: str | Path, label_set: str, testset: str) -> Path:
    d = Path(project_dir) / "predictions" / label_set / "test" / safe_set_name(testset)
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_predictions_path(project_dir, label_set: str, testset: str, source: str, model: str) -> Path:
    return test_dir(project_dir, label_set, testset) / f"{source}__{model}.csv"


def features_path(project_dir, label_set: str, testset: str, source: str, model: str) -> Optional[Path]:
    """Feature table of a test set for this model (None for a direct CNN)."""
    d = test_dir(project_dir, label_set, testset)
    if source == "handcrafted":
        return d / "features_handcrafted.csv"
    if source == "supcon":
        return d / f"features_supcon__{model}.csv"
    return None


def check_testset(project: Project, ts: TestSet) -> tuple[List[str], List[str]]:
    """(errors, warnings) of a test dataset against the project; errors make the models unusable on it.

    Probes the first file and checks the others have the same shape.
    """
    if not Path(ts.input_dir).is_dir():
        return [f"Folder not found: {ts.input_dir}"], []
    res = scan_folder(ts.input_dir, ts.file_type, check_all=True, recursive=ts.recursive)
    if not res.files:
        return [f"No .{ts.file_type} files in the folder."], []
    if res.probe_error:
        return [f"The first file could not be read: {res.probe_error}"], []
    errors, warnings = [], []
    f = res.first
    if f.n_channels != len(project.channels):
        errors.append(f"The images have {f.n_channels} channel(s) but the project defines {len(project.channels)}; "
                      "the channel order must be the same as in the training data.")
    if f.pixel_size_xy_um and project.pixel_size_xy_um and abs(f.pixel_size_xy_um / project.pixel_size_xy_um - 1) > 0.05:
        warnings.append(f"Pixel size {f.pixel_size_xy_um:.4g} µm differs from the project's "
                        f"{project.pixel_size_xy_um:.4g} µm: a patch covers a different physical size.")
    if res.inconsistent:
        warnings.append(f"{len(res.inconsistent)} file(s) differ in channel count / size or could not be read "
                        f"(e.g. {res.inconsistent[0]}).")
    return errors, warnings


def _model_time(project: Project, ls: LabelSet, source: str, model: str) -> float:
    from .train import model_dir
    return (model_dir(project.output_dir, ls.name, source, model) / "model_meta.json").stat().st_mtime


def features_current(project: Project, ls: LabelSet, testset: str, source: str, model: str) -> bool:
    """True if the test set's feature table exists and is newer than the model (or none is needed)."""
    f = features_path(project.output_dir, ls.name, testset, source, model)
    if f is None:
        return (test_dir(project.output_dir, ls.name, testset) / "patches.csv").is_file()
    return f.is_file() and f.stat().st_mtime >= _model_time(project, ls, source, model)


def run_test_features(project: Project, ls: LabelSet, p: TestParams, progress: Progress) -> Path:
    from joblib import Parallel, delayed
    view = project.test_view(p.testset)
    d = test_dir(project.output_dir, ls.name, p.testset)
    cand = candidate_table(view, ls, p.n_jobs, lambda f, m: progress(0.3 * f, m))
    cand.to_csv(d / "patches.csv", index=False)
    out = features_path(project.output_dir, ls.name, p.testset, p.source, p.model)
    if out is None:
        progress(1.0, f"{len(cand)} patches found (a direct CNN needs no other features)")
        return d / "patches.csv"
    groups = list(cand.groupby("image", sort=True))
    results = []
    if p.source == "handcrafted":
        fd = feature_dir(project.output_dir, ls.name)
        hp = HandcraftedParams(**{k: v for k, v in json.loads((fd / "handcrafted_params.json").read_text()).items()
                                  if k in HandcraftedParams.__dataclass_fields__})
        channels = hp.channels or [ls.channel]
        names = feature_names(hp, [project.channels[c].name or f"ch{c}" for c in channels])
        step = max(p.n_jobs, 1) * 2
        for i in range(0, len(groups), step):
            chunk = groups[i:i + step]
            results += Parallel(n_jobs=p.n_jobs)(delayed(_featurise_image)(view, rel, rows, hp, channels)
                                                 for rel, rows in chunk)
            done = min(i + len(chunk), len(groups))
            progress(0.3 + 0.7 * done / len(groups), f"handcrafted features: {done}/{len(groups)} images")
        mat = pd.concat(results).sort_index()
        mat.columns = names
    else:  # supcon: latents of the model's own encoder
        pr = Predictor(project, ls, p.source, p.model)
        for i, (rel, rows) in enumerate(groups):
            progress(0.3 + 0.7 * i / len(groups), f"SupCon-AE latents: image {i + 1}/{len(groups)}")
            norm = normalised(load_image(view.input_dir, rel, view.file_type))
            z = pd.DataFrame(pr.latents(rel, norm, rows), index=rows.index, columns=pr.cols)
            results.append(z)
        mat = pd.concat(results).sort_index()
    pd.concat([cand[KEY], mat], axis=1).to_csv(out, index=False)
    return out


def run_test_predict(project: Project, ls: LabelSet, p: TestParams, progress: Progress) -> Path:
    """Extract features if they are missing / older than the model, then predict every patch of the test set."""
    if not features_current(project, ls, p.testset, p.source, p.model):
        run_test_features(project, ls, p, lambda f, m: progress(0.5 * f, m))
        lo = 0.5
    else:
        lo = 0.0
    view = project.test_view(p.testset)
    pr = Predictor(project.test_view(p.testset), ls, p.source, p.model,
                   feature_csv=features_path(project.output_dir, ls.name, p.testset, p.source, p.model))
    out = test_predictions_path(project.output_dir, ls.name, p.testset, p.source, p.model)
    predict_images(view, ls, pr, progress, lo=lo).to_csv(out, index=False)
    return out
