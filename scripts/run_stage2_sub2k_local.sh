#!/bin/bash
# Run the stage-2 sub2k test on a local GPU. Usage: bash scripts/run_stage2_sub2k_local.sh [epochs]
# Expects the bundle layout:  <bundle>/code (this repo subset)   <bundle>/data
set -e
cd "$(dirname "$0")/.."                       # code/
export SUBCELLAE_DATA="$(cd ../data && pwd)"
export PYTHONPATH="$PWD:$PYTHONPATH"
EPOCHS=${1:-300}
python -c "import torch; print('cuda:', torch.cuda.is_available())"
for MODE in stage2_sub2k stage2_b1_sub2k stage2_b2_sub2k; do
  python scripts/run_stage2_rebuild_ae.py --mode $MODE --epochs $EPOCHS --batch-size 256
  python scripts/umap_stage2_rebuild.py --mode $MODE
done
python scripts/eval_stage2_sub2k.py
python scripts/make_pptx_stage2_sub2k.py
echo "deck: $PWD/results/stage2_sub2k.pptx"
