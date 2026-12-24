#!/usr/bin/env bash
# detector training sets from the official PBR images. Expects the extracted BOP archives under BOP_PATH/<dataset>/{models,train_pbr,val,test}.
# usage: prepare_data.sh backgrounds | xyzibd | ipd | itoddmv ITODDMV_TRAIN_PBR.zip | itoddmv_renders
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; D=$W/det
case $1 in
backgrounds)  # COCO val2017 + DTD as gray images, used behind the parts
  mkdir -p "$W/bg_src" "$W/backgrounds"; cd "$W/bg_src"
  [ -s val2017.zip ] || curl -L -o val2017.zip http://images.cocodataset.org/zips/val2017.zip
  [ -s dtd.tar.gz ] || curl -L -o dtd.tar.gz https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz
  unzip -q -n val2017.zip; tar -xzf dtd.tar.gz
  "$PY" "$P/prepare_backgrounds.py" "$W/bg_src" "$W/backgrounds";;
xyzibd)
  "$PY" "$P/build_det_cache.py" "$BOP_PATH/xyzibd/train_pbr" gray "" "$D/xyzibd" train 10
  "$PY" "$P/build_det_cache.py" "$BOP_PATH/xyzibd/val" gray_xyz _xyz "$D/xyzibd" valid 10
  "$PY" "$P/make_det_split.py" "$D/xyzibd" "$W/det_split/xyzibd";;
ipd)  # copy ipd_train_pbr_patch over ipd_train_pbr first
  for c in cam1 cam2 cam3; do "$PY" "$P/build_det_cache.py" "$BOP_PATH/ipd/train_pbr" rgb_$c _$c "$D/ipd" train 4 2560 1 ${c}_; done
  "$PY" "$P/merge_coco.py" "$D/ipd/train" cam1 cam2 cam3
  "$PY" "$P/build_det_cache.py" "$BOP_PATH/ipd/val" rgb_photoneo _photoneo "$D/ipd" valid 4
  "$PY" "$P/build_inst_maps.py" "$BOP_PATH/ipd/train_pbr" "$BOP_PATH/ipd/train_pbr" "$D/ipd/inst" 4 2 cam1 cam2 cam3
  "$PY" "$P/make_det_split.py" "$D/ipd" "$W/det_split/ipd";;
itoddmv)
  f=$(ls "$(find "$BOP_PATH/itoddmv/train_pbr" -mindepth 1 -maxdepth 1 | sort | head -1)" | grep -E '^(gray|rgb)$' | head -1)
  "$PY" "$P/build_det_cache.py" "$BOP_PATH/itoddmv/train_pbr" "$f" "" "$D/itoddmv" train 6
  "$PY" "$P/build_det_cache.py" "$BOP_PATH/itoddmv/val" gray_3dlong _3dlong "$D/itoddmv" valid 6
  "$PY" "$P/build_union_masks.py" "$2" "$D/itoddmv/mask" 4
  "$PY" "$P/make_det_split.py" "$D/itoddmv" "$W/det_split/itoddmv";;
itoddmv_renders)  # 6000 scenes x 5 views rendered from the CAD models with Blender (pip install bpy), + 20000 official PBR images
  O=$W/render_itodd; mkdir -p "$O"; export OPENCV_IO_ENABLE_OPENEXR=1 OMP_NUM_THREADS=2
  seq 0 40 5999 | xargs -P "${WORKERS:-4}" -I{} "${BLENDER_PYTHON:-$PY}" "$P/render_itodd.py" "$O" {} 40 5
  "$PY" "$P/label_itodd.py" "$O" "$W/render_itodd_labels.json"
  "$PY" "$P/build_itodd_mix.py" "$O" "$W/render_itodd_labels.json" "$D/itoddmvr" 20000
  "$PY" "$P/make_det_split.py" "$D/itoddmvr" "$W/det_split/itoddmvr";;
*) sed -n 2,3p "$0"; exit 1;;
esac; say "DATA_READY $1"
