#!/usr/bin/env python3
"""Reproduce Gerbin et al.'s local-pattern patch classifier with EfficientNet-B0.

Follows the released training code (fish_morphology_code, local_organization/train):
96x96 crops centred on the annotated coordinates (zero padded at image edges),
each crop divided by its own maximum, Normalize(mean=0.0966, std=0.1153),
flip/rotate(+-90) augmentation, input resized to 224, and a random 80/20 split
of patches with train_test_split(test_size=0.2, random_state=42).
Deviations: EfficientNet-B0 (timm, ImageNet-pretrained) instead of ResNet18, AdamW +
cosine schedule, fewer epochs, no random flips at validation.

Run in an env with torch + timm (e.g. core_env):
    python train_gerbin_patch_cnn.py --split random
    python train_gerbin_patch_cnn.py --split image     # extra: hold out whole images
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import tifffile
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path("/home/lding/lding/data/gerbin_actn2")
CLASSES = ["diffuse_other", "fibers", "disorganized_puncta", "organized_puncta", "organized_z_disks"]
WINDOW = 96
MEAN, STD = 0.0966, 0.1153


def get_crop(image, row, col, window=WINDOW):
    """Faithful port of the released get_crop (zero padded, divided by crop max)."""
    h, w = image.shape
    half = window // 2
    r0, r1 = min(half, row), min(half, h - row)
    c0, c1 = min(half, col), min(half, w - col)
    crop = np.zeros((window, window), dtype=np.float32)
    crop[half - r0:half + r1, half - c0:half + c1] = image[row - r0:row + r1, col - c0:col + c1]
    peak = crop.max()
    return crop / peak if peak > 0 else crop


def load_patches(root):
    stack = tifffile.imread(root / "annotations/DataPath/9e529b4f_data.tif")
    rows = list(csv.DictReader((root / "annotations/annotation_points.csv").open()))
    X, y, img = [], [], []
    for r in rows:
        i = int(float(r["image_index"]))
        # the released loader casts coordinates to integers (truncation)
        X.append(get_crop(stack[i], int(float(r["row"])), int(float(r["column"]))))
        y.append(int(r["class_id"]))
        img.append(i)
    return np.stack(X), np.array(y), np.array(img)


def augment(x, rot_deg=90.0):
    """x: (B,1,H,W) in [0,1]. Random h/v flips and rotation in [-rot,rot], zero fill."""
    b = x.shape[0]
    flip_h = (torch.rand(b, device=x.device) < 0.5).float() * 2 - 1
    flip_v = (torch.rand(b, device=x.device) < 0.5).float() * 2 - 1
    ang = (torch.rand(b, device=x.device) * 2 - 1) * math.radians(rot_deg)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1] = cos * flip_h, -sin * flip_v
    theta[:, 1, 0], theta[:, 1, 1] = sin * flip_h, cos * flip_v
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def prep(x):
    x = (x - MEAN) / STD
    return F.interpolate(x.repeat(1, 3, 1, 1), size=(224, 224), mode="bilinear", align_corners=False)


@torch.no_grad()
def predict(model, X, device, bs=256):
    model.eval()
    out = [model(prep(X[i:i + bs])).argmax(1).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--split", choices=["random", "image"], default="random")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.root / "cnn_repro" / f"effb0_{args.split}_split"
    out.mkdir(parents=True, exist_ok=True)

    X, y, img = load_patches(args.root)
    idx = np.arange(len(y))
    if args.split == "random":
        tr, va = train_test_split(idx, test_size=0.20, random_state=42)
    else:
        tr, va = next(GroupShuffleSplit(1, test_size=0.20, random_state=42).split(idx, y, img))
    print(f"patches {len(y)}  train {len(tr)}  val {len(va)}  "
          f"val images {sorted(set(img[va].tolist())) if args.split == 'image' else 'all'}")
    print("train class counts", np.bincount(y[tr], minlength=5), "val", np.bincount(y[va], minlength=5))

    Xt = torch.from_numpy(X).unsqueeze(1).to(device)
    yt = torch.from_numpy(y).to(device)
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    tr_t = torch.from_numpy(tr).to(device)

    history = []
    for ep in range(args.epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        losses = []
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            if len(b) < 2:
                continue
            loss = F.cross_entropy(model(prep(augment(Xt[b]))), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        pred = predict(model, Xt[torch.from_numpy(va).to(device)], device)
        acc = float((pred == y[va]).mean())
        history.append(dict(epoch=ep + 1, train_loss=float(np.mean(losses)), val_acc=acc,
                            val_bal_acc=float(balanced_accuracy_score(y[va], pred))))
        if (ep + 1) % 5 == 0 or ep == 0:
            print(history[-1])

    pred = predict(model, Xt[torch.from_numpy(va).to(device)], device)
    cm = confusion_matrix(y[va], pred, labels=range(5))
    res = dict(split=args.split, model="efficientnet_b0 (timm, ImageNet pretrained)",
               epochs=args.epochs, lr=args.lr, batch_size=args.bs, seed=args.seed,
               n_train=len(tr), n_val=len(va), classes=CLASSES,
               val_acc_final_epoch=float((pred == y[va]).mean()),
               val_bal_acc_final_epoch=float(balanced_accuracy_score(y[va], pred)),
               best_epoch_val_acc_for_reference=max(h["val_acc"] for h in history),
               confusion_matrix_rows_true_cols_pred=cm.tolist())
    torch.save(model.state_dict(), out / "model_final.pt")
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(CLASSES), comments="")
    np.save(out / "val_indices.npy", va)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for a, m, t in [(ax[0], cm, "counts"), (ax[1], cm / cm.sum(1, keepdims=True), "row-normalised")]:
        a.imshow(m, cmap="Blues")
        a.set_xticks(range(5), CLASSES, rotation=40, ha="right")
        a.set_yticks(range(5), CLASSES)
        a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(f"{args.split} split, {t}")
        for i in range(5):
            for j in range(5):
                a.text(j, i, f"{m[i, j]:.2f}" if t != "counts" else int(m[i, j]), ha="center", va="center",
                       color="white" if m[i, j] > m.max() / 2 else "black", fontsize=9)
    fig.suptitle(f"EfficientNet-B0  val acc {res['val_acc_final_epoch']:.3f}  "
                 f"bal acc {res['val_bal_acc_final_epoch']:.3f}  (n={len(va)})")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=90)
    print(json.dumps({k: v for k, v in res.items() if k != "classes"}, indent=1))


if __name__ == "__main__":
    main()
