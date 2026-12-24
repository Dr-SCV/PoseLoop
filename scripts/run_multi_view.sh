#!/usr/bin/env bash
# PoseLoop-MV: poses in every listed view, then fusion with the given camera calibration. usage: run_multi_view.sh dataset... [-- extra arguments of infer_views.py]
# ITODD-MV: only one view has depth, so the single-view files are used
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; D=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do D+=("$1"); shift; done; [ $# -gt 0 ] && shift; N=${PARTS:-8}
for ds in "${D[@]}"; do
  case $ds in xyzibd) o="--res 1152 --thr .2 --max 60";; ipd) o="--res 1536 --thr .15 --max 40 --max2 30";;
  itoddmv) for e in json csv; do cp "$W/submissions/PoseLoop_itoddmv-test.$e" "$W/submissions/PoseLoop-MV_itoddmv-test.$e"; done; continue;; *) echo "unknown dataset $ds"; exit 1;; esac
  F=(); for i in $(seq 0 $((N - 1))); do p=mv; [ $N = 1 ] || p=mv-p$i; f=$W/results/${p}_$ds-test.mv.pkl; F+=("$f"); [ -s "$f" ] || "$PY" "$P/infer_views.py" --ckpt "$W/weights/$ds.pth" --ds $ds --split test --name mv $o --part $i/$N "$@"; done
  "$PY" "$P/write_multi_view.py" $ds test "$W/submissions" PoseLoop-MV "${F[@]}"
  "$PY" "$P/check_submission.py" "$W/submissions/PoseLoop-MV_$ds-test.json" $ds
done
