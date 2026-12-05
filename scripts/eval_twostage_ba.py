#!/usr/bin/env python3
"""
eval_twostage_ba.py

Recompute accuracy, balanced accuracy and the 5x5 confusion matrix for the two-stage
classifier of run_twostage_cls.py (stage 1 SupCon-2cls LightGBM, stage 2 4-class LightGBM on
z_recon latents), which only saved accuracy / macro-F1 / weighted-F1. Uses the saved
stage-1 model, the saved stage-2 model and the saved latents; nothing is retrained.

Usage:
  python scripts/eval_twostage_ba.py --data-root <.../fa_data_analysis> --out-dir <dir>
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

import run_twostage_cls as ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    root = Path(args.data_root)
    run_dir, label_dir = root / "ae_results" / "contrastive_run", root / "labelling"

    ann = pd.read_csv(label_dir / "vinc_control_label_Annabel_20260715_1554.csv")
    ann["_fn"] = ann["filename"].apply(ts._fn_norm)
    ann["unique_ID"] = ann["filename"].apply(ts._patch_to_uid)
    mv = pd.read_csv(label_dir / "labels_vinc_20260521.csv")
    mp = pd.read_csv(label_dir / "labels_ppax_20260521.csv")
    mf = pd.read_csv(label_dir / "labels_pfak_20260521.csv")
    ern = pd.read_csv(label_dir / "ppax_control_label_Ernest_20260727_1142.csv")
    ern["unique_ID"] = ern["filename"].apply(ts._patch_to_uid)

    labels = ts.LABEL_ORDER_5
    rows, cms = [], {}
    for split in ts.SPLITS:
        rd = run_dir / f"annabel_vinc_supcon2_{split}"
        stage1 = joblib.load(rd / "fa_cls_zrecon" / "model.pkl")
        stage2 = joblib.load(rd / "twostage" / "stage2_model.pkl")
        lat = pd.read_csv(rd / "latents.csv")
        lat["_fn"] = lat["filename"].apply(ts._fn_norm)
        lat = lat.merge(ann[["_fn", "label"]], on="_fn", how="left")
        tr_labels = lat[(lat["split"] == "train") & (lat["label"].isin(ts.ADHESION_TYPES))]["label"]
        lo4 = [c for c in ts.LABEL_ORDER_4 if c in set(tr_labels)]

        val = lat[lat["split"] == "val"].copy()
        val["unique_ID"] = val["filename"].apply(ts._patch_to_uid)
        evals = [("indomain_val", val, ann[["unique_ID", "label"]].rename(columns={"label": "y"}), ())]
        for name, f, gt, cond in [("vinc_control_margaret", "vinc_control_latents.csv", mv, "control"),
                                  ("vinc_ycomp_margaret", "vinc_ycomp_latents.csv", mv, "ycomp"),
                                  ("ppax_control_margaret", "ppax_control_latents.csv", mp, None),
                                  ("pfak_control_margaret", "pfak_control_latents.csv", mf, None)]:
            g = gt[gt["condition"] == cond] if cond else gt
            evals.append((name, pd.read_csv(rd / "blind_test" / f), g.rename(columns={"classification": "y"})[["unique_ID", "y"]], ("Uncertain",)))
        evals.append(("ppax_ernest", pd.read_csv(rd / "blind_test" / "ppax_control_latents.csv"),
                      ern[["unique_ID", "label"]].rename(columns={"label": "y"}), ("Uncertain",)))

        for name, lat_e, gt, excl in evals:
            pred = ts._apply_pipeline(lat_e, stage1, stage2, lo4)
            pdf = lat_e[["unique_ID"]].copy()
            pdf["pred"] = pred.values
            m = gt.merge(pdf, on="unique_ID", how="inner")
            m = m[~m["y"].isin(excl)]
            yt = m["y"].map({c: i for i, c in enumerate(labels)})
            yp = m["pred"].map({c: i for i, c in enumerate(labels)})
            ok = yt.notna() & yp.notna()
            yt, yp = yt[ok].astype(int).values, yp[ok].astype(int).values
            cm = confusion_matrix(yt, yp, labels=range(5))
            present = cm.sum(1) > 0
            bal = float(np.mean(np.diag(cm)[present] / cm.sum(1)[present]))  # recall over classes present in truth
            rows.append(dict(split=split, eval=name, n=len(yt), acc=float((yt == yp).mean()), bal_acc=bal,
                             n_classes_present=int(present.sum())))
            cms[f"{split}/{name}"] = cm.tolist()
            print(rows[-1], flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "twostage_acc_ba.csv", index=False)
    (out / "twostage_confusions.json").write_text(json.dumps(dict(classes=labels, confusions=cms), indent=1) + "\n")


if __name__ == "__main__":
    main()
