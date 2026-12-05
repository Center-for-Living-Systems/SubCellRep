#!/usr/bin/env python3
"""Full-image prediction map with the trained EfficientNet-B0, mimicking the authors' inference.

Sliding 96x96 window (stride 8, zero padded at the edges, each window divided by its own
maximum), four 90-degree rotations averaged (the authors use the raw view plus three random
rotations/flips), 5-way softmax per window. No background class exists in the network.

The authors then mask large empty regions using the Allen Segmenter's vesselness filter and a
64x64 block rule. aicssegmentation is not installed here, so the block / distance-transform rule
is ported unchanged but the structure segmentation is a PROXY: gaussian(sigma=1) > 0.2 * p99.
The masked panel therefore illustrates the rule; it is not the released Frac_Area_Background.

Run in core_env:  python predict_gerbin_fov.py --split image --image-index 1
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import timm
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, zoom
from skimage.measure import block_reduce, label
from skimage.transform import resize

ROOT = Path("/home/lding/lding/data/gerbin_actn2")
CLASSES = ["diffuse/other", "fibers", "disorganized puncta", "organized puncta", "organized Z-disks"]
COLORS = ["#9aa0a6", "#2a7f8e", "#e9a23b", "#8e5572", "#b5203e"]
MEAN, STD, WIN, STRIDE = 0.0966, 0.1153, 96, 8


@torch.no_grad()
def predict_map(model, image, device):
    h, w = image.shape
    pad = torch.zeros(h + WIN, w + WIN, device=device)
    pad[WIN // 2:WIN // 2 + h, WIN // 2:WIN // 2 + w] = torch.from_numpy(image).to(device)
    rs, cs = range(0, h, STRIDE), range(0, w, STRIDE)
    probs = np.zeros((5, len(rs), len(cs)), np.float32)
    for ri, r in enumerate(rs):
        strip = pad[r:r + WIN, :]                                   # (96, W+96)
        wins = strip.unfold(1, WIN, STRIDE)[:, :len(cs)].permute(1, 0, 2)  # (nc, 96, 96)
        peak = wins.amax(dim=(1, 2), keepdim=True)
        wins = torch.where(peak > 0, wins / peak.clamp_min(1e-12), wins)
        x = ((wins - MEAN) / STD).unsqueeze(1)
        p = 0
        for k in range(4):
            xi = torch.rot90(x, k, dims=(2, 3))
            xi = F.interpolate(xi.repeat(1, 3, 1, 1), size=(224, 224), mode="bilinear", align_corners=False)
            p = p + F.softmax(model(xi), dim=1)
        probs[:, ri, :] = (p / 4).cpu().numpy().T
    return probs


def background_mask(img, p99):
    """Port of the authors' block / EDT rule; structure segmentation is a proxy."""
    binary = (gaussian_filter(img, 1.0) > 0.2 * p99).astype(np.uint16)
    bk = 64
    blocks = block_reduce(binary, (bk, bk), np.sum)
    mask = (resize(blocks, binary.shape, order=0, preserve_range=True, anti_aliasing=False, mode="reflect") < bk).astype(np.uint8)
    fine = label(mask)
    coarse = label(edt(mask > 0) > bk)
    for lc in np.unique(coarse):
        if lc > 0:
            yy, xx = np.where(coarse == lc)
            for lf in np.unique(fine[yy, xx]):
                fine[fine == lf] = -1
    return fine < 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "image"], default="image")
    ap.add_argument("--image-index", type=int, default=1)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = ROOT / "cnn_repro" / f"effb0_{args.split}_split"
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=5).to(device)
    model.load_state_dict(torch.load(run / "model_final.pt", map_location=device))
    model.eval()

    stack = tifffile.imread(ROOT / "annotations/DataPath/9e529b4f_data.tif").astype(np.float32)
    img = stack[args.image_index]
    probs = predict_map(model, img, device)
    full = np.stack([zoom(p, STRIDE, order=1)[:img.shape[0], :img.shape[1]] for p in probs])
    pred = full.argmax(0)
    conf = full.max(0)
    p99 = np.percentile(img, 99)
    empty = background_mask(img, p99)

    import csv
    pts = [r for r in csv.DictReader((ROOT / "annotations/annotation_points.csv").open())
           if int(float(r["image_index"])) == args.image_index]
    cmap = ListedColormap(COLORS)
    n = np.clip((img - np.percentile(img, 1)) / (p99 * 1.2 - np.percentile(img, 1)), 0, 1)

    fig, ax = plt.subplots(2, 2, figsize=(16, 16))
    ax[0, 0].imshow(n, cmap="gray"); ax[0, 0].set_title("488 channel with released labels")
    for r in pts:
        ax[0, 0].scatter(float(r["column"]), float(r["row"]), s=6, c=COLORS[int(r["class_id"])])
    ax[0, 1].imshow(n, cmap="gray"); ax[0, 1].imshow(pred, cmap=cmap, vmin=0, vmax=4, alpha=0.6, interpolation="nearest")
    ax[0, 1].set_title("EfficientNet prediction on every window (no background class)")
    shown = np.ma.masked_where(empty, pred)
    ax[1, 0].imshow(n, cmap="gray"); ax[1, 0].imshow(shown, cmap=cmap, vmin=0, vmax=4, alpha=0.6, interpolation="nearest")
    ax[1, 0].set_title("same, large empty regions masked (authors' 64 px rule, proxy segmentation)")
    im = ax[1, 1].imshow(conf, cmap="viridis", vmin=0.2, vmax=1); ax[1, 1].set_title("max softmax probability")
    plt.colorbar(im, ax=ax[1, 1], fraction=0.046)
    for a in ax.ravel():
        a.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(COLORS, CLASSES)], loc="lower center", ncol=5, fontsize=12)
    fig.suptitle(f"image {args.image_index}, model trained with the {args.split} split "
                 f"({'held out' if args.split == 'image' else 'seen in training'} image for the image split: validation images 0, 1, 5, 8)")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out = ROOT / "cnn_repro" / f"prediction_map_{args.split}_img{args.image_index}.png"
    fig.savefig(out, dpi=60)

    dist = lambda m: (np.bincount(pred[m], minlength=5) / max(m.sum(), 1)).round(3).tolist()
    stats = dict(image_index=args.image_index, split=args.split, n_points=len(pts),
                 frac_empty_by_proxy_rule=float(empty.mean()),
                 class_fraction_all_windows=dist(np.ones_like(empty)),
                 class_fraction_in_empty_region=dist(empty), class_fraction_outside_empty=dist(~empty),
                 mean_max_prob_all=float(conf.mean()), mean_max_prob_empty=float(conf[empty].mean()) if empty.any() else None,
                 mean_max_prob_outside_empty=float(conf[~empty].mean()), classes=CLASSES)
    (ROOT / "cnn_repro" / f"prediction_map_{args.split}_img{args.image_index}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
