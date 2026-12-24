"""Merge per-camera COCO files into _annotations.coco.json. usage: merge_coco.py split_dir tag [tag ...]"""

import json
import sys

d, tags = sys.argv[1], sys.argv[2:]
I, A, C = [], [], {}
for t in tags:
    j = json.load(open(f"{d}/_annotations.{t}.coco.json"))
    oi = len(I)
    oa = len(A)
    for i in j["images"]:
        I.append({**i, "id": i["id"] + oi, "camera": t})
    for a in j["annotations"]:
        A.append({**a, "id": a["id"] + oa, "image_id": a["image_id"] + oi})
    C.update({c["id"]: c for c in j["categories"]})
json.dump(dict(images=I, annotations=A, categories=[C[k] for k in sorted(C)]), open(f"{d}/_annotations.coco.json", "w"))
print("merged", tags, len(I), "images", len(A), "boxes", sorted(C))
