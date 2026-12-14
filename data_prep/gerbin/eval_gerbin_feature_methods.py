#!/usr/bin/env python3
"""Evaluate the project's feature approaches on the Gerbin local-pattern patches.

Uses the same patches and the same two splits as train_gerbin_patch_cnn.py:
  random: train_test_split(test_size=0.2, random_state=42) on patches
  image : GroupShuffleSplit(test_size=0.2, random_state=42) by image_index

Methods (each followed by the repo's LightGBM settings from eval_le_b1b2_handcrafted.py):
  CP       50 intensity + Haralick features    (scripts/extract_cp_features.py)
  IL       80 ilastik-style filter-bank stats  (scripts/extract_ilastik_features.py)
  SupCon   32-d latent of a SupCon-AE trained on the 32x32 training patches
           (ContrastiveAE + train_supervised_contrastive_ae, config le_b2_supcon values)
CP and IL are computed on the native 96x96 crop and on a 32x32 downsized crop;
SupCon-AE uses the 32x32 crop. All inputs are the crop divided by its own maximum.

Run in core_env:  python eval_gerbin_feature_methods.py
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from lightgbm import LGBMClassifier
from skimage.transform import resize
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader, TensorDataset

REPO = Path("/home/lding/lding/gitcode/SubCellRep")
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "data_prep/gerbin")]
from extract_cp_features import haralick_features, intensity_features  # noqa: E402
from extract_ilastik_features import ilastik_features  # noqa: E402
from subcellae.modelling.autoencoders import ContrastiveAE, train_supervised_contrastive_ae  # noqa: E402
from train_gerbin_patch_cnn import CLASSES, load_patches  # noqa: E402

ROOT = Path("/home/lding/lding/data/gerbin_actn2")
LGBM_PARAMS = dict(n_estimators=200, num_leaves=31, learning_rate=0.05, min_child_samples=1,
                   class_weight="balanced", n_jobs=8, random_state=42, verbose=-1)


def cp_feat(img):
    return np.concatenate([intensity_features(img), haralick_features(img)])


def downsize(crop):
    d = resize(crop, (32, 32), anti_aliasing=True, preserve_range=True).astype(np.float32)
    return d / d.max() if d.max() > 0 else d


def feature_sets(X96, cache):
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    X32 = np.stack([downsize(x) for x in X96])
    out = {}
    with Pool(8) as pool:
        for name, fn, X in [("CP_96", cp_feat, X96), ("CP_32", cp_feat, X32),
                            ("IL_96", ilastik_features, X96), ("IL_32", ilastik_features, X32)]:
            out[name] = np.stack(pool.map(fn, list(X), chunksize=64)).astype(np.float32)
            print(name, out[name].shape, flush=True)
    np.savez(cache, **out)
    return out


def train_supcon(X32, y, tr, epochs, outdir, device, return_model=False):
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    t = torch.from_numpy(X32).unsqueeze(1)
    lab = torch.from_numpy(y).long()
    cond = torch.zeros(len(y), dtype=torch.long)
    train_ds = TensorDataset(t[tr], cond[tr], lab[tr])
    rng = np.random.default_rng(0)
    vi = rng.choice(tr, 256, replace=False)  # monitoring subset of TRAIN patches only
    val_ds = TensorDataset(t[vi], cond[vi], lab[vi])
    model = ContrastiveAE(latent_dim=32, proj_dim=8, input_ps=32, no_ch=1,
                          BN_flag=False, output_sigmoid=False).to(device)
    model, _, _ = train_supervised_contrastive_ae(
        model, DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True),
        DataLoader(val_ds, batch_size=128), device, epochs=epochs, lr=1e-3,
        lambda_recon=1.0, lambda_contrast=0.5, lambda_supcon=5.0, result_dir=str(outdir),
        rotation_mode="rot90", noise_prob=0.0, temperature=0.5, use_flip=False,
        intensity_scale_range=(0.8, 1.2), weight_decay=1e-4, warmup_epochs=0,
        min_epochs_for_best=epochs + 1, lr_scheduler="none", patch_size=32, recon_loss_type="nl1")
    model.eval()
    if return_model:
        return model
    with torch.no_grad():
        Z = torch.cat([model.encode(t[i:i + 512].to(device)).cpu() for i in range(0, len(t), 512)]).numpy()
    return Z


def score(F, y, tr, va):
    clf = LGBMClassifier(**LGBM_PARAMS).fit(F[tr], y[tr])
    p = clf.predict(F[va])
    return dict(acc=float((p == y[va]).mean()), bal_acc=float(balanced_accuracy_score(y[va], p)),
                cm=confusion_matrix(y[va], p, labels=range(5)).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()
    out = ROOT / "feature_methods"
    out.mkdir(exist_ok=True)
    X96, y, img = load_patches(ROOT)
    X32 = np.stack([downsize(x) for x in X96])
    feats = feature_sets(X96, out / "features.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = np.arange(len(y))
    splits = {"random": train_test_split(idx, test_size=0.20, random_state=42),
              "image": next(GroupShuffleSplit(1, test_size=0.20, random_state=42).split(idx, y, img))}
    results = {}
    for sname, (tr, va) in splits.items():
        print(f"== {sname}: train {len(tr)} val {len(va)}", flush=True)
        res = {k: score(F, y, tr, va) for k, F in feats.items()}
        Z = train_supcon(X32, y, tr, args.epochs, out / f"supcon_{sname}", device)
        res["SupCon_32"] = score(Z, y, tr, va)
        results[sname] = res
        for k, v in res.items():
            print(f"  {k:10s} acc {v['acc']:.3f}  bal_acc {v['bal_acc']:.3f}", flush=True)
    (out / "results.json").write_text(json.dumps(dict(classes=CLASSES, epochs=args.epochs, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
