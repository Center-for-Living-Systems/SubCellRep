#!/usr/bin/env python3
"""Convert an old patch-filename label CSV into the label-import format of the SubCellRep GUI.

Old format  (filename,label,annotator):   control_f0003x0944y0112ps32.tif,focal adhesion,Annabel
    <group>_f<frame>x<x_c>y<y_c>ps<ps>.tif; the frame number is the position of the image in the sorted list of
    that group's files, x/y are patch centres in the padded frame (patch-prep convention, pad = project pad size).
New format  (image,group,cx,cy,ps,label,annotator,x_c,y_c): what the Label tab exports and imports.

Every converted patch is checked against the project's candidate patch grid; unmatched ones are reported.

    python scripts/convert_patch_labels_to_gui.py <old.csv> <project dir> [--out FILE] [--annotator NAME]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from subcellrep_gui.core.patches import candidate_patches, cell_mask, load_image  # noqa: E402
from subcellrep_gui.core.project import Project  # noqa: E402
from subcellrep_gui.core.scan import group_of, list_files  # noqa: E402


def convert(old_csv: Path, project_dir: Path, annotator: str = "") -> pd.DataFrame:
    p = Project.load(project_dir)
    files = list_files(p.input_dir, p.file_type, p.recursive)
    groups = {}
    for f in files:
        groups.setdefault(group_of(f).lower(), []).append(f)
    d = pd.read_csv(old_csv)
    parts = d["filename"].str.extract(r"^(.+?)[_-]f(\d+)x(\d+)y(\d+)ps(\d+)\.tiff?$")
    if parts.isna().any().any():
        raise ValueError(f"unparsable filenames, e.g. {d['filename'][parts[0].isna()].iloc[0]}")
    d[["group", "frame", "x_c", "y_c", "ps"]] = parts
    d[["frame", "x_c", "y_c", "ps"]] = d[["frame", "x_c", "y_c", "ps"]].astype(int)
    rows, miss, cache = [], 0, {}
    for (grp, frame), sub in d.groupby(["group", "frame"]):
        flist = groups.get(grp.lower())
        if flist is None or frame >= len(flist):
            raise ValueError(f"no image for group {grp!r}, frame {frame} ({len(flist or [])} files in that group)")
        rel = flist[frame]
        if rel not in cache:
            img = load_image(p.input_dir, rel, p.file_type)
            cache[rel] = set(map(tuple, candidate_patches(cell_mask(p, rel, img), p.patch)[["x_c", "y_c"]].to_numpy()))
        miss += sum((x, y) not in cache[rel] for x, y in zip(sub.x_c, sub.y_c))
        rows.append(sub.assign(image=rel))
    out = pd.concat(rows)
    pad = p.patch.pad_size
    out["cx"], out["cy"] = out["x_c"] - pad, out["y_c"] - pad
    out["group"] = out["image"].map(group_of)
    if annotator:
        out["annotator"] = annotator
    print(f"{len(out)} labels, {out['image'].nunique()} images; {miss} not on the project's candidate grid")
    return out[["image", "group", "cx", "cy", "ps", "label", "annotator", "x_c", "y_c"]].sort_values(
        ["image", "cy", "cx"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old_csv", type=Path)
    ap.add_argument("project_dir", type=Path)
    ap.add_argument("--out", type=Path, help="default: <project dir>/labels_import_<old name>.csv")
    ap.add_argument("--annotator", default="", help="override the annotator column")
    a = ap.parse_args()
    out = a.out or a.project_dir / f"labels_import_{a.old_csv.stem}.csv"
    convert(a.old_csv, a.project_dir, a.annotator).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
