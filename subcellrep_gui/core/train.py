"""Train classifiers on a label set: k-fold cross-validation, then one final model on all labels.

Runs outside the UI (see ``jobs.py``).  Three sources, each with its own model choices:

    handcrafted   features/<set>/handcrafted.csv   lgbm | logreg | mlp
    supcon        features/<set>/supcon.csv        lgbm | logreg | mlp
    cnn           patches cut from the images      resnet | efficientnet   (1-channel, ImageNet-pretrained)

Everything lands in ``<project>/models/<set>/<source>/<model>/``:

    cv_summary.json       metrics, confusion matrix (rows = true class) and settings of the CV run
    cv_predictions.csv    out-of-fold prediction of every labelled patch (fold, predicted class, probabilities)
    ae_model.pt           (supcon) the SupCon-AE encoder the latents came from, to encode new patches
    final_model.joblib    (features) {"model", "classes", "feature_cols"}   or
    final_model.pt        (cnn)      {"state_dict", "arch", "classes", "img_size", "mean", "std", "channel"}
    model_meta.json       what the final model was trained on
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from .features import KEY, feature_dir, labels_table, normalised_image
from .patches import crop_patch
from .project import LabelSet, Project
from .scan import split_position

Progress = Callable[[float, str], None]

SOURCES = {"handcrafted": "Handcrafted features", "supcon": "SupCon-AE latents", "cnn": "Direct CNN"}
FEATURE_MODELS = {"lgbm": "LightGBM", "logreg": "Logistic regression", "mlp": "MLP"}
CNN_MODELS = {"resnet": "ResNet-18", "efficientnet": "EfficientNet-B0"}
CNN_ARCH = {"resnet": "resnet18", "efficientnet": "efficientnet_b0"}
MODELS = {"handcrafted": FEATURE_MODELS, "supcon": FEATURE_MODELS, "cnn": CNN_MODELS}


@dataclass
class TrainParams:
    source: str = "handcrafted"
    models: List[str] = field(default_factory=list)  # empty: all models of the source
    n_folds: int = 5
    group_by_image: bool = True       # patches of one image never sit in both train and test of a fold
    annotator: str = ""               # "" = every annotator (latest label wins)
    seed: int = 0
    n_jobs: int = 8
    epochs: int = 40                  # cnn
    img_size: int = 64                # cnn: patches are resized to img_size x img_size
    batch_size: int = 64              # cnn
    lr: float = 5e-4                  # cnn
    pretrained: bool = True           # cnn: ImageNet weights (stem averaged to 1 channel)


def models_dir(project_dir: str | Path, label_set: str) -> Path:
    d = Path(project_dir) / "models" / label_set
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_dir(project_dir: str | Path, label_set: str, source: str, model: str) -> Path:
    d = models_dir(project_dir, label_set) / source / model
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_summaries(project_dir: str | Path, label_set: str) -> List[dict]:
    """``cv_summary.json`` of every finished model of the label set (source, model keys added)."""
    out = []
    for f in sorted((Path(project_dir) / "models" / label_set).glob("*/*/cv_summary.json")):
        out.append(json.loads(f.read_text()))
    return out


# -- data -------------------------------------------------------------------------

def training_table(project: Project, ls: LabelSet, p: TrainParams, progress: Progress):
    """Labelled patches (KEY + label) of the used classes, and the classes that can be cross-validated."""
    used = [c for c in ls.class_names() if c != "/"]
    lab = labels_table(project, ls.name, p.annotator)
    lab = lab[lab["label"].isin(used)].reset_index(drop=True)
    counts = lab["label"].value_counts()
    too_few = [c for c in used if 0 < counts.get(c, 0) < p.n_folds]
    for c in too_few:
        progress(0.0, f"class {c!r} has only {counts[c]} labels (< {p.n_folds} folds): left out")
    classes = [c for c in used if counts.get(c, 0) >= p.n_folds]
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 classes with >= {p.n_folds} labelled patches each "
                         f"(counts: {counts.to_dict()}).")
    lab = lab[lab["label"].isin(classes)].reset_index(drop=True)
    return lab, classes, too_few


def feature_matrix(project: Project, ls: LabelSet, source: str, lab: pd.DataFrame):
    """Feature columns of the labelled patches; returns (table with KEY+label, X, column names, n_missing)."""
    path = feature_dir(project.output_dir, ls.name) / f"{source}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} not found: compute the {SOURCES[source].lower()} in the Features tab first.")
    df = pd.read_csv(path, low_memory=False)
    cols = [c for c in df.columns if c.startswith("z_")] if source == "supcon" else list(df.columns[len(KEY) + 1:])
    df = df[KEY + cols]
    merged = lab.merge(df, on=KEY, how="inner")
    n_missing = len(lab) - len(merged)
    X = np.nan_to_num(merged[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    keep = X.std(axis=0) > 0
    cols = [c for c, k in zip(cols, keep) if k]
    return merged[KEY + ["label"]], X[:, keep], cols, n_missing


def cnn_patches(project: Project, ls: LabelSet, table: pd.DataFrame, n_jobs: int, progress: Progress) -> np.ndarray:
    """(N, ps, ps) float32 patches of the label set's channel, normalised like the Label tab shows them."""
    from joblib import Parallel, delayed
    ps = int(table["ps"].iloc[0])
    groups = list(table.groupby("image", sort=True))

    def one(rel, rows):
        img = normalised_image(project, rel, True)[ls.channel][None]
        return rows.index.to_numpy(), np.stack([crop_patch(img, int(r.cx), int(r.cy), int(r.ps))[0] for r in rows.itertuples()])

    out = np.zeros((len(table), ps, ps), dtype=np.float32)
    step = max(n_jobs, 1) * 2
    for i in range(0, len(groups), step):
        for idx, arr in Parallel(n_jobs=n_jobs)(delayed(one)(rel, rows) for rel, rows in groups[i:i + step]):
            out[idx] = arr
        progress(0.0, f"cutting patches: {min(i + step, len(groups))}/{len(groups)} images")
    return out


# -- feature classifiers ------------------------------------------------------------------

def make_classifier(name: str, seed: int, n_jobs: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                              random_state=seed, n_jobs=n_jobs, verbose=-1)
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier((128, 64), alpha=1e-3, early_stopping=True,
                                                             max_iter=500, random_state=seed))
    raise ValueError(f"unknown model {name!r}")


def fit_classifier(name: str, X: np.ndarray, y: np.ndarray, seed: int, n_jobs: int):
    clf = make_classifier(name, seed, n_jobs)
    if name == "mlp":  # sklearn's MLP has no class weights: oversample every class to the size of the largest
        rng = np.random.default_rng(seed)
        n_max = np.bincount(y).max()
        idx = np.concatenate([rng.choice(np.flatnonzero(y == k), n_max, replace=True) for k in np.unique(y)])
        X, y = X[idx], y[idx]
    return clf.fit(X, y)


def predict_proba_full(model, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Probabilities with one column per class (a class missing from the training fold gets 0)."""
    pr = model.predict_proba(X)
    out = np.zeros((len(X), n_classes))
    out[:, np.asarray(model.classes_, dtype=int)] = pr
    return out


# -- CNN ------------------------------------------------------------------------------------

def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_cnn(arch: str, n_classes: int, pretrained: bool, progress: Progress):
    import timm
    try:
        return timm.create_model(arch, pretrained=pretrained, num_classes=n_classes, in_chans=1)
    except Exception as exc:  # noqa: BLE001 - offline machines: keep going without pretrained weights
        progress(0.0, f"pretrained {arch} weights unavailable ({type(exc).__name__}); training from scratch")
        return timm.create_model(arch, pretrained=False, num_classes=n_classes, in_chans=1)


def _prep(X: np.ndarray, size: int, device):
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(X).unsqueeze(1).to(device)
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False) if t.shape[-1] != size else t


def _augment(x):
    """Random flips and 90-degree rotations of every patch (dihedral group)."""
    import torch
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    k = torch.randint(0, 4, (len(x),), device=x.device)
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, (2, 3))
    return out


def train_cnn(arch: str, X: np.ndarray, y: np.ndarray, n_classes: int, p: TrainParams, seed: int,
              step: Callable[[int], None], progress: Progress):
    """Train one CNN; ``step(epoch)`` is called after every epoch.  Returns (model, mean, std)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = _device()
    xt = _prep(X, p.img_size, dev)
    mean, std = float(xt.mean()), float(xt.std() + 1e-6)
    xt = (xt - mean) / std
    yt = torch.from_numpy(y).long().to(dev)
    model = build_cnn(CNN_ARCH[arch], n_classes, p.pretrained, progress).to(dev)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = torch.tensor(1.0 / np.maximum(counts, 1.0), dtype=torch.float32)
    w = (w / w.sum() * n_classes).to(dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=p.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(p.epochs, 1))
    bs, n = min(p.batch_size, len(xt)), len(xt)
    model.train()
    for ep in range(p.epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n - bs + 1 if n >= bs else 1, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = crit(model(_augment(xt[idx])), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
        step(ep + 1)
    return model, mean, std


def predict_cnn(model, X: np.ndarray, size: int, mean: float, std: float) -> np.ndarray:
    import torch
    dev = _device()
    model.eval()
    xt = (_prep(X, size, dev) - mean) / std
    out = []
    with torch.no_grad():
        for i in range(0, len(xt), 256):
            out.append(torch.softmax(model(xt[i:i + 256]).float(), dim=1).cpu().numpy())
    return np.concatenate(out)


# -- cross-validation ------------------------------------------------------------------------

def make_folds(y: np.ndarray, groups, n_folds: int, seed: int) -> np.ndarray:
    """Fold index of every sample; stratified by class, and grouped by image when ``groups`` is given."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    fold = np.zeros(len(y), dtype=int)
    if groups is not None:
        splits = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups)
    else:
        splits = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    for k, (_, te) in enumerate(splits):
        fold[te] = k
    return fold


def summarise(y: np.ndarray, pred: np.ndarray, fold: np.ndarray, classes: List[str]) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
    k = len(classes)
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    per_fold = [float(balanced_accuracy_score(y[fold == f], pred[fold == f])) for f in np.unique(fold)]
    support = cm.sum(axis=1)
    return dict(
        balanced_accuracy=float(balanced_accuracy_score(y, pred)), accuracy=float(accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0)),
        fold_balanced_accuracy=per_fold, fold_std=float(np.std(per_fold)),
        confusion=cm.tolist(), per_class_recall=[float(cm[i, i] / s) if s else 0.0 for i, s in enumerate(support)],
        per_class_n=support.tolist())


def run_train(project: Project, ls: LabelSet, p: TrainParams, progress: Progress) -> Path:
    """CV + final model for every selected model of ``p.source``.  Returns the source's folder."""
    models = [m for m in (p.models or list(MODELS[p.source])) if m in MODELS[p.source]]
    if not models:
        raise ValueError("No model selected.")
    progress(0.0, "collecting labelled patches…")
    lab, classes, dropped = training_table(project, ls, p, progress)
    cls_idx = {c: i for i, c in enumerate(classes)}
    n_missing = 0
    if p.source == "cnn":
        table = lab
        X = cnn_patches(project, ls, table, p.n_jobs, progress)
        cols: List[str] = []
    else:
        table, X, cols, n_missing = feature_matrix(project, ls, p.source, lab)
        if n_missing:
            progress(0.0, f"{n_missing} labelled patches have no features (labelled after the features were "
                          "computed?): left out; recompute the features to include them")
        if table["label"].nunique() < 2:
            raise ValueError("Fewer than 2 classes have features.")
    y = table["label"].map(cls_idx).to_numpy()
    # all positions of a multi-position file (nd2) count as one image: neighbouring fields of view are not independent
    groups = table["image"].map(lambda r: split_position(r)[0]).to_numpy() if p.group_by_image else None
    fold = make_folds(y, groups, p.n_folds, p.seed)
    n_fits = len(models) * (p.n_folds + 1)
    unit_epochs = p.epochs if p.source == "cnn" else 1
    done = [0]
    total = n_fits * unit_epochs

    def advance(msg: str, n: int = 1):
        done[0] += n
        progress(done[0] / total, msg)

    for mi, name in enumerate(models):
        label = MODELS[p.source][name]
        out = model_dir(project.output_dir, ls.name, p.source, name)
        for f in out.glob("*"):
            f.unlink()
        proba = np.zeros((len(y), len(classes)))
        for k in range(p.n_folds):
            tr, te = fold != k, fold == k
            msg = f"{label}: fold {k + 1}/{p.n_folds}"
            if p.source == "cnn":
                model, mean, std = train_cnn(name, X[tr], y[tr], len(classes), p, p.seed + k,
                                             lambda ep: advance(f"{msg} (ep {ep}/{p.epochs})"), progress)
                proba[te] = predict_cnn(model, X[te], p.img_size, mean, std)
            else:
                clf = fit_classifier(name, X[tr], y[tr], p.seed + k, p.n_jobs)
                proba[te] = predict_proba_full(clf, X[te], len(classes))
                advance(msg)
        pred = proba.argmax(1)
        res = summarise(y, pred, fold, classes)
        pd.concat([table.reset_index(drop=True), pd.DataFrame({
            "fold": fold, "true": [classes[i] for i in y], "pred": [classes[i] for i in pred]}),
            pd.DataFrame(proba, columns=[f"p_{c}" for c in classes])], axis=1).to_csv(out / "cv_predictions.csv",
                                                                                      index=False)
        # final model on every label
        msg = f"{label}: final model on all {len(y)} labels"
        meta = dict(source=p.source, model=name, classes=classes, n_train=int(len(y)),
                    trained=datetime.now().isoformat(timespec="seconds"), label_set=ls.name,
                    channel=ls.channel, annotator=p.annotator, params=asdict(p))
        if p.source == "cnn":
            import torch
            model, mean, std = train_cnn(name, X, y, len(classes), p, p.seed + 100,
                                         lambda ep: advance(f"{msg} (ep {ep}/{p.epochs})"), progress)
            torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, arch=CNN_ARCH[name],
                            classes=classes, img_size=p.img_size, mean=mean, std=std, channel=ls.channel),
                       out / "final_model.pt")
        else:
            import joblib
            clf = fit_classifier(name, X, y, p.seed + 100, p.n_jobs)
            joblib.dump(dict(model=clf, classes=classes, feature_cols=cols), out / "final_model.joblib")
            meta["n_features"] = len(cols)
            ae = feature_dir(project.output_dir, ls.name) / "supcon" / "run" / "model_final.pt"
            if p.source == "supcon" and ae.is_file():  # keep the encoder the latents (and so the classifier) came from
                shutil.copy(ae, out / "ae_model.pt")
            advance(msg)
        (out / "model_meta.json").write_text(json.dumps(meta, indent=1))
        summary = dict(source=p.source, model=name, label=label, classes=classes, n=int(len(y)), n_folds=p.n_folds,
                       grouped_by_image=p.group_by_image, seed=p.seed, dropped_classes=dropped, n_missing=int(n_missing),
                       label_set=ls.name, finished=meta["trained"], final_model=True, **res)
        (out / "cv_summary.json").write_text(json.dumps(summary, indent=1))
    return models_dir(project.output_dir, ls.name) / p.source
