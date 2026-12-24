#!/usr/bin/env bash
# locations and settings shared by all scripts; every variable can be set before the call
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export BOP_PATH=${BOP_PATH:-$ROOT/bop_data} POSELOOP_WORK=${POSELOOP_WORK:-$ROOT/outputs} WAPR_DIR=${WAPR_DIR:-$ROOT/third_party/WAPR}
export WAPR_RENDERER=${WAPR_RENDERER:-nvdiffrast} WAPR_BACKEND=${WAPR_BACKEND:-torch}
PY=${PYTHON:-python} P=$ROOT/poseloop W=$POSELOOP_WORK; mkdir -p "$W/results" "$W/weights" "$W/submissions"
say() { echo "$(date '+%F %T') $*"; }
