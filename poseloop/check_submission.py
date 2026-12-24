"""Check a 2D detection submission against the targets file and the BOP format. usage: check_submission.py result.json
dataset"""

from paths import BOP_DIR
import collections
import json
import os
import re
import sys

p, ds = sys.argv[1:3]
R = json.load(open(p))
T = json.load(open(f"{BOP_DIR}/{ds}/test_targets_multiview_bop25.json"))
# entries are [sensor, image id]; single-view methods use the first one
want = {(t["scene_id"], t["im_id"][0][1]) for t in T}
ids = {int(k) for k in json.load(open(f"{BOP_DIR}/{ds}/models/models_info.json"))}
ids = {int(k) for k in json.load(open(f"{BOP_DIR}/{ds}/models/models_info.json"))}
got = collections.defaultdict(list)
err = []
for r in R:
    got[(r["scene_id"], r["image_id"])].append(r)
    if set(r) != {"scene_id", "image_id", "category_id", "score", "bbox", "time"}:
        err.append(("fields", sorted(r)))
    if r["category_id"] not in ids:
        err.append(("category", r["category_id"]))
    if len(r["bbox"]) != 4 or min(r["bbox"][2:]) <= 0:
        err.append(("bbox", r["bbox"]))
    if not 0 <= r["score"] <= 1:
        err.append(("score", r["score"]))
miss, extra = want - set(got), set(got) - want
tm = {k: {r["time"] for r in v} for k, v in got.items()}
if any(len(v) != 1 for v in tm.values()):
    err.append(("time differs within an image", ""))
if any(len(v) > 100 for v in got.values()):
    err.append(("more than 100 detections", ""))
if not re.fullmatch(r"[A-Za-z0-9.-]+_" + ds + r"-test\.json", os.path.basename(p)):
    err.append(("file name", os.path.basename(p)))
t = [next(iter(v)) for v in tm.values()]
print(
    f"{ds}: {len(R)} rows, {len(got)} of {len(want)} images, missing {len(miss)}, extra {len(extra)}, mean time {sum(t)/max(1,len(t)):.3f}s"
)
print("OK" if not (miss or extra or err) else f"PROBLEMS {err[:5]}")
