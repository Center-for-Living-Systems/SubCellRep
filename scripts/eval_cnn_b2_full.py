#!/usr/bin/env python3
"""
eval_cnn_b2_full.py

EfficientNet-B0 direct classifier on the FULL DS1 B2 label file (binarised to adhesion /
No adhesion), 5-fold stratified CV built as in setup_le_b2_supcon.py (shuffle, seed 42).
Each fold trains on the other four folds and tests on the held-out fold.
Label files: vinc_combined_label_Annabel_20260816.csv (1,224 patches, 18 images) or
vinc_combined_label_Annabel_20260911.csv (1,739 patches, 27 images; superset, no label changes).

Training reuses eval_cnn_le_b1b2.py (patch / max-normalise / 32->64 upsample, flip + rot90
augmentation, class-weighted CE, Adam, cosine, 100 epochs). `--no-augment` gives the
reference run without augmentation.

Usage (local layout):
  python scripts/eval_cnn_b2_full.py --label-csv <.../labelling/vinc_combined_label_Annabel_20260911.csv> \
      --patch-root <.../patches> --out-dir <dir> [--no-augment]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

import eval_cnn_le_b1b2 as cnn

FIVE = ["No adhesion", "Nascent Adhesion", "focal complex", "focal adhesion", "fibrillar adhesion"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label-csv", required=True)
    ap.add_argument("--patch-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--classes", type=int, choices=[2, 5], default=2,
                    help="2 = adhesion / No adhesion, 5 = the five annotated classes")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pr = Path(args.patch_root)
    cnn.PATCH_DIRS = {c: pr / "cio" / "vinc" / c / "tiff_patches32_mr10" for c in ["control", "ycomp"]}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fs = pd.read_csv(args.label_csv)
    fs["unique_ID"] = fs["filename"]            # underscore form = file name on disk
    names = ["No adhesion", "adhesion"] if args.classes == 2 else FIVE
    fs["y"] = fs["label"].map({c: i for i, c in enumerate(names)} if args.classes == 5
                              else lambda l: int(l != "No adhesion"))
    cnn.NUM_CLASSES = args.classes
    fs["fold"] = -1
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (_, te_idx) in enumerate(skf.split(np.arange(len(fs)), fs["y"])):
        fs.loc[fs.index[te_idx], "fold"] = fold
    print(len(fs), "patches; class counts", dict(zip(names, np.bincount(fs.y, minlength=args.classes).tolist())), flush=True)

    orig_ds = cnn.PatchDataset
    if args.no_augment:
        class NoAug(orig_ds):
            def __init__(self, uids, labels, augment=False):
                super().__init__(uids, labels, augment=False)
        cnn.PatchDataset = NoAug

    rows, cm = [], np.zeros((args.classes, args.classes), int)
    for fold in range(5):
        torch.manual_seed(args.seed + fold)
        tr, te = fs[fs.fold != fold], fs[fs.fold == fold]
        counts = np.bincount(tr.y, minlength=args.classes).astype(float)
        cw = torch.tensor(1.0 / counts / (1.0 / counts).sum() * args.classes, dtype=torch.float32)
        yt, yp = cnn._train_eval(tr.unique_ID.tolist(), tr.y.tolist(), te.unique_ID.tolist(), te.y.tolist(),
                                 cw, device, return_preds=True)
        cm += confusion_matrix(yt, yp, labels=range(args.classes))
        rows.append(dict(fold=fold, n_train=len(tr), n_test=len(te), bal_acc=float(balanced_accuracy_score(yt, yp)),
                         acc=float((yt == yp).mean())))
        print(rows[-1], flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = Path(args.label_csv).stem.split("_")[-1] + f"_{args.classes}class" + ("_noaug" if args.no_augment else "_aug")
    df = pd.DataFrame(rows)
    df.to_csv(out / f"cnn_b2_full_{tag}.csv", index=False)
    np.savetxt(out / f"cnn_b2_full_{tag}_confusion.csv", cm, fmt="%d", delimiter=",", header=",".join(names), comments="")
    summ = dict(augment=not args.no_augment, classes=names, mean_acc=float(df.acc.mean()), mean_bal_acc=float(df.bal_acc.mean()),
                std_bal_acc=float(df.bal_acc.std()), per_fold=df.bal_acc.round(4).tolist(),
                confusion_rows_true_cols_pred=cm.tolist())
    (out / f"cnn_b2_full_{tag}.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
