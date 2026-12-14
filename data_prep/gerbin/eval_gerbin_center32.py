#!/usr/bin/env python3
"""Same as eval_gerbin_feature_methods.py, but on the native-resolution CENTER 32x32 of each 96x96 crop.

The earlier run downsized the whole 96x96 window to 32x32 (3x coarser). Here the middle 32x32
pixels are kept at native resolution (no resampling), then divided by their own maximum.
Same patches, same two splits, same CP / IL / SupCon-AE / LightGBM settings.

Run in core_env:  python eval_gerbin_center32.py
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit, train_test_split

import eval_gerbin_feature_methods as E
from eval_gerbin_feature_methods import CLASSES, ROOT, cp_feat, ilastik_features, load_patches, score, train_supcon


def center32(crop):
    c = crop[32:64, 32:64].astype(np.float32)
    return c / c.max() if c.max() > 0 else c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()
    out = ROOT / "feature_methods_center32"
    out.mkdir(exist_ok=True)
    X96, y, img = load_patches(ROOT)
    Xc = np.stack([center32(x) for x in X96])
    with Pool(8) as pool:
        feats = {"CP_c32": np.stack(pool.map(cp_feat, list(Xc), chunksize=64)).astype(np.float32),
                 "IL_c32": np.stack(pool.map(ilastik_features, list(Xc), chunksize=64)).astype(np.float32)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = np.arange(len(y))
    splits = {"random": train_test_split(idx, test_size=0.20, random_state=42),
              "image": next(GroupShuffleSplit(1, test_size=0.20, random_state=42).split(idx, y, img))}
    results = {}
    for sname, (tr, va) in splits.items():
        print(f"== {sname}: train {len(tr)} val {len(va)}", flush=True)
        res = {k: score(F, y, tr, va) for k, F in feats.items()}
        Z = train_supcon(Xc, y, tr, args.epochs, out / f"supcon_{sname}", device)
        res["SupCon_c32"] = score(Z, y, tr, va)
        results[sname] = res
        for k, v in res.items():
            print(f"  {k:10s} acc {v['acc']:.3f}  bal_acc {v['bal_acc']:.3f}", flush=True)
    (out / "results.json").write_text(json.dumps(dict(classes=CLASSES, epochs=args.epochs, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
