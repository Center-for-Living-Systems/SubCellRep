"""Apply a final model (see ``train.py``) to the patches of one image.

``Predictor(project, label_set, source, model).predict(relpath, img, patches)`` returns one probability row per
patch.  Handcrafted features are looked up in ``features/<set>/handcrafted.csv`` (computed on the fly for patches
that are not in it), SupCon-AE latents and CNN inputs are computed from the image.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .features import KEY, HandcraftedParams, _featurise_image, feature_dir, feature_names
from .patches import crop_patch, display_scale
from .project import LabelSet, Project
from .train import MODELS, SOURCES, list_summaries, model_dir


def available_models(project_dir: str, label_set: str) -> List[dict]:
    """Finished runs that have a final model, best balanced accuracy first (each dict gets ``key`` and ``text``)."""
    out = []
    for s in list_summaries(project_dir, label_set):
        d = model_dir(project_dir, label_set, s["source"], s["model"])
        if (d / "final_model.joblib").is_file() or (d / "final_model.pt").is_file():
            out.append(s)
    out.sort(key=lambda s: -s["balanced_accuracy"])
    for i, s in enumerate(out):
        s["key"] = f"{s['source']}/{s['model']}"
        s["text"] = (f"{'★ ' if i == 0 else ''}{SOURCES[s['source']]} – {s['label']}  "
                     f"(CV balanced accuracy {s['balanced_accuracy']:.3f}{', best' if i == 0 else ''})")
    return out


@functools.lru_cache(maxsize=2)
def _feature_table(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def normalised(img: np.ndarray) -> np.ndarray:
    """Each channel divided by its 99.9th percentile and clipped to [0, 1] (as in the feature jobs)."""
    out = img.copy()
    for c in range(out.shape[0]):
        out[c] = np.clip(out[c] / display_scale(out[c]), 0, 1)
    return out


class Predictor:
    def __init__(self, project: Project, ls: LabelSet, source: str, model: str, feature_csv: Optional[Path] = None):
        """``feature_csv``: precomputed features of the images to predict (handcrafted features or SupCon latents,
        columns ``image, cx, cy, ps, <features>``); default for handcrafted is the training table. Patches missing
        from it are computed on the fly."""
        self.project, self.ls, self.source, self.model_name = project, ls, source, model
        self.feature_csv = Path(feature_csv) if feature_csv else None
        self.dir = model_dir(project.output_dir, ls.name, source, model)
        self.meta = json.loads((self.dir / "model_meta.json").read_text())
        self.classes: List[str] = self.meta["classes"]
        self.warning = ""
        if source == "cnn":
            import timm
            import torch
            ck = torch.load(self.dir / "final_model.pt", map_location="cpu", weights_only=False)
            net = timm.create_model(ck["arch"], pretrained=False, num_classes=len(self.classes), in_chans=1)
            net.load_state_dict(ck["state_dict"])
            self.ck, self.net = ck, net
        else:
            import joblib
            ck = joblib.load(self.dir / "final_model.joblib")
            self.clf, self.cols = ck["model"], ck["feature_cols"]
            if source == "supcon":
                ae = self.dir / "ae_model.pt"
                if not ae.is_file():  # models trained before the encoder was kept: use the one in features/
                    ae = feature_dir(project.output_dir, ls.name) / "supcon" / "run" / "model_final.pt"
                    csv = feature_dir(project.output_dir, ls.name) / "supcon.csv"
                    if csv.is_file() and csv.stat().st_mtime > Path(self.dir / "model_meta.json").stat().st_mtime:
                        self.warning = ("The SupCon-AE was retrained after this classifier: its predictions are "
                                        "unreliable. Re-run the SupCon training in the Train tab.")
                import torch
                self.ae = torch.load(ae, map_location="cpu", weights_only=False).eval()

    # -- inputs -----------------------------------------------------------------------
    def _patches(self, norm: np.ndarray, patches: pd.DataFrame, channel: int) -> np.ndarray:
        return np.stack([crop_patch(norm[channel][None], int(r.cx), int(r.cy), int(r.ps))[0]
                         for r in patches.itertuples()]).astype(np.float32)

    def _handcrafted(self, relpath: str, patches: pd.DataFrame) -> np.ndarray:
        fdir = feature_dir(self.project.output_dir, self.ls.name)
        f = self.feature_csv or fdir / "handcrafted.csv"
        want = patches[["cx", "cy", "ps"]].assign(image=relpath)[KEY].reset_index(drop=True)
        have = _feature_table(str(f), f.stat().st_mtime) if f.is_file() else pd.DataFrame(columns=KEY + self.cols)
        have = have[have["image"] == relpath]
        X = want.merge(have[KEY + self.cols], on=KEY, how="left")
        miss = X[self.cols[0]].isna().to_numpy()
        if miss.any():  # patches that were not in the feature table (e.g. after changing the segmentation)
            hp = HandcraftedParams(**{k: v for k, v in json.loads(
                (fdir / "handcrafted_params.json").read_text()).items() if k in HandcraftedParams.__dataclass_fields__})
            channels = hp.channels or [self.ls.channel]
            names = feature_names(hp, [self.project.channels[c].name or f"ch{c}" for c in channels])
            rows = want[miss]
            new = _featurise_image(self.project, relpath, rows, hp, channels)
            new.columns = names
            X.loc[miss, self.cols] = new[self.cols].to_numpy()
        return np.nan_to_num(X[self.cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    def latents(self, relpath: str, norm: np.ndarray, patches: pd.DataFrame) -> np.ndarray:
        """SupCon-AE latents (n, latent_dim) of the patches; read from ``feature_csv`` where present."""
        import torch
        idx = [int(c[2:]) for c in self.cols]
        z = np.full((len(patches), len(idx)), np.nan)
        if self.feature_csv is not None and self.feature_csv.is_file():
            want = patches[["cx", "cy", "ps"]].assign(image=relpath)[KEY].reset_index(drop=True)
            have = _feature_table(str(self.feature_csv), self.feature_csv.stat().st_mtime)
            have = have[have["image"] == relpath]
            z = want.merge(have[KEY + self.cols], on=KEY, how="left")[self.cols].to_numpy(dtype=np.float64)
        miss = np.isnan(z).any(axis=1)
        if miss.any():
            x = torch.from_numpy(self._patches(norm, patches[miss], self.ls.channel))[:, None]
            with torch.no_grad():
                full = np.concatenate([self.ae(x[i:i + 512])[1].numpy() for i in range(0, len(x), 512)])
            z[miss] = full[:, idx]
        return z

    # -- prediction -------------------------------------------------------------------------
    def predict(self, relpath: str, img: np.ndarray, patches: pd.DataFrame) -> np.ndarray:
        """(n_patches, n_classes) probabilities."""
        n_cls = len(self.classes)
        if patches.empty:
            return np.zeros((0, n_cls))
        if self.source == "handcrafted":
            from .train import predict_proba_full
            return predict_proba_full(self.clf, self._handcrafted(relpath, patches), n_cls)
        norm = normalised(img)
        if self.source == "supcon":
            from .train import predict_proba_full
            return predict_proba_full(self.clf, self.latents(relpath, norm, patches).astype(np.float64), n_cls)
        from .train import predict_cnn
        ck = self.ck
        return predict_cnn(self.net.to(_dev()), self._patches(norm, patches, ck["channel"]), ck["img_size"],
                           ck["mean"], ck["std"])


def _dev():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
