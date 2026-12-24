"""Locations, set by environment variables. The defaults lie inside the repository."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOP_DIR = os.environ.get("BOP_PATH", ROOT + "/bop_data")  # <BOP_PATH>/{ipd,xyzibd,itoddmv}/{models,train_pbr,val,test}
WORK_DIR = os.environ.get("POSELOOP_WORK", ROOT + "/outputs")  # training sets, weights, results
WAPR_DIR = os.environ.get("WAPR_DIR", ROOT + "/third_party/WAPR")
