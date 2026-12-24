"""Create an RF-DETR style dataset dir from a cache dir: symlinked images, ignored (<10% visible) boxes removed.
usage: make_det_split.py cache_ds_dir out_dir [n_train] [n_valid]"""

import json
import os
import random
import sys

src, out = sys.argv[1:3]
lim = {"train": int(sys.argv[3]) if len(sys.argv) > 3 else 0, "valid": int(sys.argv[4]) if len(sys.argv) > 4 else 0}
random.seed(0)
cats = None
for sp in ["train", "valid"]:
    d = json.load(open(f"{src}/{sp}/_annotations.coco.json"))
    ims = d["images"]
    if lim[sp] and lim[sp] < len(ims):
        ims = sorted(random.sample(ims, lim[sp]), key=lambda i: i["id"])
    keep = {i["id"] for i in ims}
    cats = cats or d["categories"]
    anns = [
        {k: v for k, v in a.items() if k not in ("ignore", "visib_fract")}
        for a in d["annotations"]
        if a["image_id"] in keep and not a["ignore"]
    ]
    os.makedirs(f"{out}/{sp}", exist_ok=True)
    for i in ims:
        p = f"{out}/{sp}/{i['file_name']}"
        if not os.path.lexists(p):
            os.symlink(f"{src}/{sp}/{i['file_name']}", p)
    json.dump(dict(images=ims, annotations=anns, categories=cats), open(f"{out}/{sp}/_annotations.coco.json", "w"))
    print(out, sp, len(ims), "images", len(anns), "boxes", len(cats), "classes")
