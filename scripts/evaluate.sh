#!/usr/bin/env bash
# official BOP scores on the real validation images. First: run_single_view.sh with SPLIT=val. usage: [EVAL_PYTHON=python] evaluate.sh 2d|6d dataset
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; TK=${BOP_TOOLKIT_DIR:-$ROOT/third_party/bop_toolkit}; V=${EVAL_PYTHON:-$PY}; E=$W/eval; mkdir -p "$E"; "$PY" "$P/make_val_targets.py" > /dev/null
export PYTHONPATH=$TK:${PYTHONPATH:-} OMP_NUM_THREADS=1; cd "$TK/scripts"
if [ $1 = 2d ]; then "$V" eval_bop22_coco.py --ann_type bbox --bbox_type amodal --results_path "$W/results" --eval_path "$E" --targets_filename val_targets.json --result_filenames "PoseLoop_$2-val.json"
else "$V" eval_bop24_pose.py --num_workers 4 --results_path "$W/results" --eval_path "$E" --targets_filename val_targets.json --result_filenames "PoseLoop_$2-val.csv"; fi
cat "$E/PoseLoop_$2-val"/scores_bop*.json
