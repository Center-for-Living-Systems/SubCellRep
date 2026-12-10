# Stage-2 sub2k test (SLURM)

Question: does training the stage-2 SupCon-AE on all labelled patches + 2,000 random unlabelled patches
(instead of the full 12,571 pool) change held-out FA4 accuracy?

## Design
- Baseline: the stage-2 rebuild runs (`stage2`, `stage2_b1`, `stage2_b2`): pool = predicted adhesion (p>=0.5) U FA4-labelled = 12,571 patches.
- Test: `*_sub2k` modes in `scripts/run_stage2_rebuild_ae.py` keep every FA4-labelled patch of the arm and add 2,000 random unlabelled
  patches from that pool (seed 0). At least one patch per image is kept so the seed-42 image-grouped train/val split is unchanged.
- Everything else (SupCon-AE lat 32 / proj 16, batch 256, 300 epochs) is unchanged. Evaluation = logreg on latents, train-split fit, val-split score;
  CP / ilastik on the same split as reference.
- Caveat: one split and one seed per run, val n = 112-250, so differences of a few points are within noise.
- Result (val acc, sub2k minus full): B1+B2 -0.033, B1 -0.041, B2 +0.070. Mixed and within noise; AE overfits (train acc up to 0.999);
  CP / ilastik remain better. Confound: ~3x fewer optimizer steps per epoch with sub2k (~10 vs ~38 at batch 256).

## Run (cluster)
Env: `conda_env/subcellae-cuda` (torch + umap, no python-pptx); decks are built with `conda_env/core_env`.
`SUBCELLAE_DATA` overrides the data root (cluster: `/net/spaces/clinic/CLS/lding/data/fa_data_analysis`).
```bash
sbatch scripts/sbatch_stage2_sub2k.sh      # array 0-2: stage2_sub2k, stage2_b1_sub2k, stage2_b2_sub2k (1 GPU each)
bash scripts/run_stage2_sub2k_all.sh       # helper that submits the array and the downstream steps
```
Downstream: `scripts/umap_stage2_rebuild.py`, `scripts/umap_stage2_features.py` (CP / ilastik UMAPs),
`scripts/eval_stage2_sub2k.py` -> `results/stage2_sub2k/`, decks via `scripts/make_pptx_stage2_sub2k.py`
(`results/stage2_sub2k.pptx`, and `results/stage2_rebuilt_sub2K.pptx` = original deck + sub2k via `--append-to`).
Confusion-matrix text is 11 pt (`eval_stage2_rebuild_latents.py`, `eval_stage2_sub2k.py`).

The earlier local-GPU bundle path was dropped once the cluster env worked.

## Syncing results
Do not use `rsync --append-verify` for `results/`: it skips regenerated files whose size is the same or smaller. Use plain `rsync -avh --partial`.
