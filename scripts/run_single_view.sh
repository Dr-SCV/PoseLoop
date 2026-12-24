#!/usr/bin/env bash
# PoseLoop (single view): 2D json for Track 9 and 6D csv for Track 8. usage: [SPLIT=test] run_single_view.sh dataset... [-- extra arguments]   (xyzibd ipd itoddmv)
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; sp=${SPLIT:-test}; D=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do D+=("$1"); shift; done; [ $# -gt 0 ] && shift
for ds in "${D[@]}"; do
  case $ds in xyzibd) o="--res 1152 --crops .75 --thr .2";; ipd) o="--res 1536 --crops .75 --thr .2";; itoddmv) o="--res 1152 --crops 0 --thr .1";; *) echo "unknown dataset $ds"; exit 1;; esac
  "$PY" "$P/infer_single_view.py" --ckpt "$W/weights/$ds.pth" --ds $ds --split $sp --name PoseLoop $o "$@"
  [ $sp = test ] || continue
  cp "$W/results/PoseLoop_$ds-test."{json,csv} "$W/submissions/"; "$PY" "$P/check_submission.py" "$W/submissions/PoseLoop_$ds-test.json" $ds
done
