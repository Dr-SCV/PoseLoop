"""Test dump(s) of infer_views.py -> submission files for the first view of every group: 6D csv and 2D json.
usage: write_multi_view.py ds split out_dir method dump.pkl [dump.pkl ...]    time is written as -1 (not available)
  because our dumps were computed next to other GPU jobs"""

import os
import pickle
import sys
from boxes_from_views import *

ds, split, outd, method = sys.argv[1:5]
G = sum((pickle.load(open(p, "rb")) for p in sys.argv[5:]), [])
J, P6, seen = [], [], set()
COMB2 = {"ipd": "or", "xyzibd": "mean"}.get(ds, "mean")  # both chosen on real val
for n, g in enumerate(G):
    v = g["views"][0]
    key = (g["s"], v[1])
    if key in seen:
        continue
    seen.add(key)
    C = {q: camera(ds, split, g["s"], q) for q in g["views"]}
    prep(ds, g, C)
    f = fuse(ds, g, C, [v])
    f2 = f if COMB2 == "mean" else fuse(ds, g, C, [v], comb=COMB2)
    P6 += sorted(f, key=lambda r: -r["score"])[:100]
    for o, s, b in sorted(fused2d(ds, g, v, C, f2, 0.15), key=lambda x: -x[1])[:100]:
        J.append(
            dict(
                scene_id=g["s"],
                image_id=v[1],
                category_id=o,
                score=round(min(1.0, float(s)), 5),
                bbox=[round(x, 2) for x in b],
                time=-1.0,
            )
        )
    if n % 50 == 0:
        print(f"{n + 1}/{len(G)}", flush=True)
os.makedirs(outd, exist_ok=True)
json.dump(J, open(f"{outd}/{method}_{ds}-{split}.json", "w"))
write(f"{outd}/{method}_{ds}-{split}.csv", P6, -1.0)
print(ds, split, len(seen), "images", len(J), "boxes", len(P6), "poses")
