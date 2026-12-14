#!/usr/bin/env python3
"""3x3 tile context features on the Gerbin local-pattern patches.

Each 96x96 crop is split into nine 32x32 tiles (center + 8 neighbours, native resolution).
Features per method are the 9 per-tile feature vectors concatenated in fixed order
(row-major: TL,T,TR,L,C,R,BL,B,BR):
  CP  9 x 50   IL  9 x 80   (tiles keep the 96x96 crop's normalisation, so relative brightness
                              between tiles is preserved)
  SupCon-AE: trained on the CENTER tile only (own-max normalised, as in eval_gerbin_center32.py;
             only the center has a label), then ALL 9 tiles (each own-max normalised) are encoded
             with that encoder -> 9 x 32 latents.
Also reports the center tile alone from the same run (sanity check vs eval_gerbin_center32.py)
and a "ring mean" variant (center + mean of the 8 neighbour feature vectors).
Same patches, splits and LightGBM settings as the other Gerbin evals.

Run in core_env:  python eval_gerbin_3x3.py
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from eval_gerbin_feature_methods import CLASSES, ROOT, cp_feat, ilastik_features, load_patches, score
import eval_gerbin_feature_methods as E
from eval_gerbin_center32 import center32

TILES = [(r * 32, c * 32) for r in range(3) for c in range(3)]  # row-major; index 4 is the center


def tiles_of(x96):
    return [x96[r:r + 32, c:c + 32].astype(np.float32) for r, c in TILES]


def own_max(t):
    return t / t.max() if t.max() > 0 else t


def per_tile(fn, X96):
    """(N, 9, d) features, computing fn on every tile."""
    flat = [t for x in X96 for t in tiles_of(x)]
    with Pool(8) as pool:
        F = np.stack(pool.map(fn, flat, chunksize=128)).astype(np.float32)
    return F.reshape(len(X96), 9, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()
    out = ROOT / "feature_methods_3x3"
    out.mkdir(exist_ok=True)
    X96, y, img = load_patches(ROOT)
    feats = {"CP": per_tile(cp_feat, X96), "IL": per_tile(ilastik_features, X96)}
    Xc = np.stack([center32(x) for x in X96])
    T = np.stack([[own_max(t) for t in tiles_of(x)] for x in X96])  # (N, 9, 32, 32) for the AE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = np.arange(len(y))
    splits = {"random": train_test_split(idx, test_size=0.20, random_state=42),
              "image": next(GroupShuffleSplit(1, test_size=0.20, random_state=42).split(idx, y, img))}

    def variants(name, F):  # F: (N, 9, d)
        ring = np.delete(F, 4, axis=1).mean(1)
        return {f"{name}_center": F[:, 4], f"{name}_3x3": F.reshape(len(F), -1),
                f"{name}_center+ringmean": np.concatenate([F[:, 4], ring], 1)}

    results = {}
    for sname, (tr, va) in splits.items():
        print(f"== {sname}: train {len(tr)} val {len(va)}", flush=True)
        res = {}
        for name, F in feats.items():
            for k, V in variants(name, F).items():
                res[k] = score(V, y, tr, va)
        # SupCon-AE: train on center tile, encode all nine
        model = E.train_supcon(Xc, y, tr, args.epochs, out / f"supcon_{sname}", device, return_model=True)
        with torch.no_grad():
            flat = torch.from_numpy(T.reshape(-1, 1, 32, 32))
            Z = torch.cat([model.encode(flat[i:i + 512].to(device)).cpu() for i in range(0, len(flat), 512)]).numpy()
        Z = Z.reshape(len(y), 9, -1)
        for k, V in variants("SupCon", Z).items():
            res[k] = score(V, y, tr, va)
        results[sname] = res
        for k, v in res.items():
            print(f"  {k:24s} acc {v['acc']:.3f}  bal_acc {v['bal_acc']:.3f}", flush=True)
    (out / "results.json").write_text(json.dumps(dict(classes=CLASSES, epochs=args.epochs, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
