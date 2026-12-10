#!/bin/bash
# Submit AE training (3 arms), then eval + deck once all finish.  Run from the repo root.
LDING=/net/spaces/clinic/CLS/lding
cd $LDING/gitcode/SubCellAE
PY=$LDING/conda_env/subcellae-cuda/bin/python
J=$(sbatch --parsable scripts/sbatch_stage2_sub2k.sh)
sbatch --dependency=afterok:$J --partition=general --cpus-per-task=4 --mem=24G --time=01:00:00 \
  --output=logs/stage2_sub2k_eval_%j.log --job-name=s2_sub2k_eval \
  --wrap="cd $PWD && export SUBCELLAE_DATA=$LDING/data/fa_data_analysis PYTHONPATH=$PWD && $PY scripts/eval_stage2_sub2k.py && $PY scripts/make_pptx_stage2_sub2k.py"
echo "submitted train array $J + dependent eval/deck"
