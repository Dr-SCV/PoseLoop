"""Write <root>/<ds>/val_targets.json (every GT image of the real val split) for the official evaluation scripts."""

from paths import BOP_DIR
import collections
import json
import os

for ds, suf in [("xyzibd", "_xyz"), ("itoddmv", "_3dlong"), ("ipd", "_photoneo")]:
    r = f"{BOP_DIR}/{ds}"
    T = []
    for s in sorted(os.listdir(r + "/val")):
        for k, v in json.load(open(f"{r}/val/{s}/scene_gt{suf}.json")).items():
            for o, n in sorted(collections.Counter(g["obj_id"] for g in v).items()):
                T.append(dict(scene_id=int(s), im_id=int(k), obj_id=o, inst_count=n))
    json.dump(T, open(f"{r}/val_targets.json", "w"))
    print(ds, len(T))
