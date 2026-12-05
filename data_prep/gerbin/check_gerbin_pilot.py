#!/usr/bin/env python3
"""Check axes, channel mapping and cell-mask alignment of the Gerbin pilot TIFFs,
and save a preview PNG per FOV plus a summary JSON.

Run with:  python -I check_gerbin_pilot.py   (needs numpy, tifffile, matplotlib, scipy)
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

DEFAULT_ROOT = Path("/home/lding/lding/data/gerbin_pilot")


def norm(img, lo=1, hi=99.5):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / max(b - a, 1e-9), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--subset", default="2d_segmented_fields_fish_1")
    args = ap.parse_args()
    sub = args.root / args.subset
    chan = json.loads((sub / "supporting_files/channel_defs.json").read_text())
    meta = {Path(r["2D_fov_tiff_path"]).name: r
            for r in csv.DictReader((sub / "metadata.csv").open())}
    out = args.root / "preview"
    out.mkdir(exist_ok=True)

    summary = []
    for f in sorted((sub / "2D_fov_tiff_path").glob("*.tif*")):
        with tifffile.TiffFile(f) as t:
            s = t.series[0]
            arr = s.asarray()
            axes, shape = s.axes, s.shape
            page = t.pages[0]
            res = (page.tags.get("XResolution").value if "XResolution" in page.tags else None)
        assert axes == "CYX" and shape[0] == len(chan), (f.name, axes, shape)
        gfp, nuc = arr[chan["488"]].astype(float), arr[chan["nuc"]].astype(float)
        cell, back = arr[chan["cell"]], arr[chan["backmask"]]
        ids = np.unique(cell)
        ids = ids[ids != 0]
        inside = cell > 0
        # alignment: GFP signal should be higher inside cells than outside, and
        # nuclei (nuc channel) should lie almost entirely inside cell labels
        gfp_ratio = gfp[inside].mean() / max(gfp[~inside].mean(), 1e-9)
        nuc_thr = nuc > np.percentile(nuc, 90)
        nuc_in = (nuc_thr & inside).sum() / nuc_thr.sum()
        # label sanity: one connected component per label, areas
        multi = [int(i) for i in ids if ndi.label(cell == i)[1] != 1]
        areas = [int((cell == i).sum()) for i in ids]
        # alignment: in/out GFP contrast should peak at zero shift of the mask
        def contrast(d):
            m = np.roll(inside, d, (0, 1))
            return gfp[m].mean() / max(gfp[~m].mean(), 1e-9)
        shifts = [(0, 0)] + [(dy, dx) for dy in (-40, 0, 40) for dx in (-40, 0, 40) if (dy, dx) != (0, 0)]
        shift_contrast = {f"{d[0]},{d[1]}": float(contrast(d)) for d in shifts}
        best = max(shifts, key=contrast)
        rec = dict(file=f.name, fov_id=meta.get(f.name, {}).get("fov_id"),
                   axes=axes, shape=list(shape), dtype=str(arr.dtype),
                   n_cells=len(ids), cell_ids_contiguous=bool((ids == np.arange(1, len(ids) + 1)).all()),
                   labels_multi_component=multi, area_min=min(areas), area_median=int(np.median(areas)),
                   area_max=max(areas), bg_fraction=float(1 - inside.mean()),
                   backmask_values=np.unique(back).tolist(),
                   backmask_agrees_with_cell_bg=float(((back == 0) == inside).mean()),
                   gfp_inside_over_outside=float(gfp_ratio), nuc_top10pct_inside_cells=float(nuc_in),
                   best_shift_yx_of_grid=list(best), contrast_by_shift=shift_contrast, xresolution_tag=str(res))
        summary.append(rec)

        fig, ax = plt.subplots(1, 3, figsize=(21, 7))
        ax[0].imshow(norm(gfp), cmap="gray"); ax[0].set_title("488 (alpha-actinin-2 GFP)")
        rgb = np.stack([norm(gfp)] * 3, -1)
        rgb[find_boundaries(cell, mode="inner")] = [1, 0.1, 0.1]
        ax[1].imshow(rgb); ax[1].set_title(f"GFP + cell-label boundaries ({len(ids)} cells)")
        ov = np.stack([norm(nuc), norm(gfp), np.zeros_like(gfp)], -1)
        ov[find_boundaries(cell, mode="inner")] = [1, 1, 1]
        ax[2].imshow(ov); ax[2].set_title("nuc (R) + GFP (G) + boundaries (white)")
        for i in ids:
            cy, cx = ndi.center_of_mass(cell == i)
            ax[1].text(cx, cy, str(i), color="yellow", fontsize=9, ha="center")
        for a in ax:
            a.axis("off")
        fig.suptitle(f.name, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / (f.stem + "_preview.png"), dpi=70)
        plt.close(fig)
        print(rec["file"][:40], rec["n_cells"], "gfp in/out %.2f" % gfp_ratio,
              "nuc in %.3f" % nuc_in, "shift", best)

    (out / "check_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
