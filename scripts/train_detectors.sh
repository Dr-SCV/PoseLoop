#!/usr/bin/env bash
# RF-DETR Large, one detector per dataset, synthetic images only (real validation images choose the checkpoint). usage: train_detectors.sh xyzibd|ipd|itoddmv
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
train() {  # train DATA NAME resolution batch accumulation epochs extra...
  local d=$1 n=$2 r=$3 b=$4 c=$5 e=$6; shift 6; mkdir -p "$W/runs/$n"; cd "$W/runs/$n"
  "$PY" "$P/train_detector.py" --data "$W/det_split/$d" --out "$W/runs/$n/out" --res $r --bs $b --accum $c --epochs $e --workers 12 "$@"
  cp out/checkpoint_best_ema.pth "$W/weights/$n.pth"; say "TRAINED $n"; }
case $1 in
xyzibd) train xyzibd xyzibd 1152 8 2 6;;          # submitted: EMA weights after the first epoch
ipd) train ipd ipd 1536 4 4 8 --composite "$W/det/ipd/inst" "$W/backgrounds" 2064 1544 0.33 1.0;;      # best after epoch 4 of 8
itoddmv)                                            # three stages: PBR, + randomised backgrounds, + own renders
  train itoddmv itoddmv_a 1152 8 2 5
  train itoddmv itoddmv_b 1152 8 2 4 --init "$W/weights/itoddmv_a.pth" --domain_rand "$W/det/itoddmv/mask" "$W/backgrounds"
  train itoddmvr itoddmv 1152 8 2 4 --init "$W/weights/itoddmv_b.pth" --domain_rand "$W/det/itoddmv/mask" "$W/backgrounds";;
*) sed -n 2p "$0"; exit 1;;
esac
