#!/usr/bin/env python3
"""Stage everything needed to run the stage-2 sub2k test on a local GPU workstation.

Usage: python scripts/make_local_bundle_sub2k.py OUTDIR      (then tar/scp OUTDIR)
Layout: OUTDIR/code  (repo subset)   OUTDIR/data  (mirrors .../fa_data_analysis; export SUBCELLAE_DATA=OUTDIR/data)
"""
import shutil, sys
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = Path("/net/spaces/clinic/CLS/lding/data/fa_data_analysis")
out = Path(sys.argv[1]).resolve(); code, data = out / "code", out / "data"

# ---- code
for d in ("subcellae",):
    shutil.copytree(REPO / d, code / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"), dirs_exist_ok=True)
for f in ("setup.py", "pyproject.toml", "environment-cuda.yml", "LICENSE"):
    if (REPO / f).exists(): shutil.copy(REPO / f, code / f)
(code / "scripts").mkdir(parents=True, exist_ok=True)
for f in ("run_stage2_rebuild_ae.py", "umap_stage2_rebuild.py", "embed_stage2_rebuild.py", "eval_stage2_sub2k.py",
          "make_pptx_stage2_sub2k.py", "make_pptx_le_benchmark.py", "run_stage2_sub2k_local.sh"):
    shutil.copy(REPO / "scripts" / f, code / "scripts" / f)
(code / "results" / "stage2_rebuild").mkdir(parents=True, exist_ok=True)
for f in ("umap_stage2.png", "umap_stage2_b1.png", "umap_stage2_b2.png"):     # full-pool UMAPs shown next to sub2k in the deck
    shutil.copy(REPO / "results" / "stage2_rebuild" / f, code / "results" / "stage2_rebuild" / f)

# ---- data
def cp(rel):
    dst = data / rel; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(DATA / rel, dst)
for rel in ("labelling/stage2_rebuild/stage2_pool.csv", "labelling/stage2_rebuild/combined_labels.csv",
            "labelling/labels_vinc_20260521.csv", "labelling/vinc_combined_label_Annabel_20260911.csv",
            "ae_results/features/cellprofiler/ds1.csv", "ae_results/features/ilastik/ds1.csv"):
    cp(rel)
for run in ("stage2", "stage2_b1", "stage2_b2"):            # full-pool baselines (latents only, no retraining needed)
    for rel in ("latents.csv", "annotations/labels_used.csv"):
        cp(f"ae_results/contrastive_run/stage2_rebuild_{run}/{rel}")
pool = pd.read_csv(DATA / "labelling/stage2_rebuild/stage2_pool.csv")
n = 0
for cond, g in pool.groupby("condition"):
    src = DATA / "ae_results/patches/cio/vinc" / cond / "tiff_patches32_mr10"
    dst = data / "ae_results/patches/cio/vinc" / cond / "tiff_patches32_mr10"; dst.mkdir(parents=True, exist_ok=True)
    for fn in g.filename: shutil.copy(src / fn, dst / fn); n += 1
print(f"copied {n} pool patches; bundle at {out}")
