#!/bin/bash
#SBATCH --job-name=s2_sub2k
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/stage2_sub2k_%a_%j.log
#SBATCH --array=0-2

# Stage-2 SupCon-AE with all labelled patches + 2000 random unlabelled (instead of the full 12,571 pool).
REPO=/net/projects/CLS/lding/gitcode/SubCellAE
PYTHON=/net/projects/CLS/lding/conda_env/core_env/bin/python
cd "$REPO"; mkdir -p logs
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
MODES=(stage2_sub2k stage2_b1_sub2k stage2_b2_sub2k)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
$PYTHON scripts/run_stage2_rebuild_ae.py --mode ${MODE} --epochs 300 --batch-size 256 \
  && $PYTHON scripts/umap_stage2_rebuild.py --mode ${MODE}
