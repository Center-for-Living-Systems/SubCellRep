# Local GPU handoff: stage-2 sub2k test

Question: does training the stage-2 SupCon-AE on all labelled patches + 2,000 random unlabelled patches
(instead of the full 12,571 pool) change held-out FA4 accuracy?

## Design
- Baseline: the stage-2 rebuild runs (`stage2`, `stage2_b1`, `stage2_b2`): pool = predicted adhesion (p>=0.5) U FA4-labelled = 12,571 patches.
- Test: `*_sub2k` modes in `scripts/run_stage2_rebuild_ae.py` keep every FA4-labelled patch of the arm and add 2,000 random unlabelled
  patches from that pool (seed 0). At least one patch per image is kept so the seed-42 image-grouped train/val split is unchanged.
- Everything else (SupCon-AE lat 32 / proj 16, batch 256, 300 epochs) is unchanged. Evaluation = logreg on latents, train-split fit, val-split score;
  CP / ilastik on the same split as reference (`scripts/eval_stage2_sub2k.py`, deck: `scripts/make_pptx_stage2_sub2k.py`).
- Cluster path: `scripts/sbatch_stage2_sub2k.sh` / `scripts/run_stage2_sub2k_all.sh` (not used so far; the cluster env was not ready).
- Caveat: one split and one seed per run, val n = 112-250, so differences of a few points are within noise.

## Bundle
`sub2k_local_bundle.tar.gz` contains `code/` and `data/`:
- `code/`: the `subcellae` package plus the 7 scripts needed (`scripts/run_stage2_sub2k_local.sh` is the entry point)
- `data/`: mirrors `fa_data_analysis` (pool csv, B1/B2 labels, 12.5k patches, CP/ilastik features for DS1,
  full-pool baseline latents for the three arms). It is selected through the `SUBCELLAE_DATA` env var,
  which the run script sets for you.

## Setup
```bash
tar xzf sub2k_local_bundle.tar.gz && cd sub2k_local_bundle/code
conda create -n subcellae_local python=3.10 -y && conda activate subcellae_local
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install numpy scipy pandas matplotlib seaborn scikit-learn scikit-image tifffile pillow tqdm joblib pyyaml umap-learn python-pptx
pip install -e .
python -c "import torch; print(torch.cuda.is_available())"
```
(`phate` is not needed for this test.)

## Run
```bash
bash scripts/run_stage2_sub2k_local.sh 5      # 5-epoch smoke test first
rm -rf ../data/ae_results/contrastive_run/*_sub2k results/stage2_sub2k*
bash scripts/run_stage2_sub2k_local.sh        # 3 AE trainings (300 epochs) -> UMAPs -> eval -> deck
```
Outputs: `data/ae_results/contrastive_run/stage2_rebuild_*_sub2k/`, `code/results/stage2_sub2k/`, `code/results/stage2_sub2k.pptx`.
Send back `code/results/stage2_sub2k*` (and the three `_sub2k` run folders' `latents.csv` if you want them kept).

## Notes
- The three full-pool baselines are not retrained; their latents come from the original cluster runs.
- Same seeds as the cluster setup (split seed 42, sampling seed 0). GPU nondeterminism means AE numbers will not match bit-for-bit.
