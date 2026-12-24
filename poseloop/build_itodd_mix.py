"""Training set for ITODD-MV: all rendered images plus a random share of the official PBR images; validation images
unchanged.
usage: build_itodd_mix.py render_dir labels.json out_dir n_pbr"""

from paths import WORK_DIR
import json
import os
import random
import sys

R, L, O, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
random.seed(0)
S = WORK_DIR + "/det/itoddmv"
a = json.load(open(S + "/train/_annotations.coco.json"))
b = json.load(open(L))
assert [c["id"] for c in a["categories"]] == [c["id"] for c in b["categories"]]
pick = {i["id"] for i in random.sample(a["images"], min(n, len(a["images"])))}
I, A = [], []
os.makedirs(O + "/train", exist_ok=True)
for d, src, ok in ((a, S + "/train", pick), (b, R, None)):
    M = {}
    for i in d["images"]:
        if ok is not None and i["id"] not in ok:
            continue
        M[i["id"]] = len(I)
        I.append({**i, "id": len(I)})
        p = f"{O}/train/{i['file_name']}"
        if not os.path.lexists(p):
            os.symlink(f"{src}/{i['file_name']}", p)
    for x in d["annotations"]:
        if x["image_id"] in M:
            A.append({**x, "id": len(A) + 1, "image_id": M[x["image_id"]]})
json.dump(dict(images=I, annotations=A, categories=a["categories"]), open(O + "/train/_annotations.coco.json", "w"))
if not os.path.lexists(O + "/valid"):
    os.symlink(S + "/valid", O + "/valid")
print("DATASET", len(I), "images", len(A), "boxes", len(pick), "from PBR")
