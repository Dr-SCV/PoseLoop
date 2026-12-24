"""Instance index maps for compositing: one uint16 png per training image (value = gt index + 1) and one pickle with
the gt rows.
usage: build_inst_maps.py masks_scenes_dir json_scenes_dir out_dir workers every cam [cam ...]"""

import glob
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

cv2.setNumThreads(1)
md, jd, out, nw, every = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
cams = sys.argv[6:]
os.makedirs(out, exist_ok=True)


def work(a):
    cam, sc, k, gt, gi = a
    name = f"{cam}_{sc}_{int(k):06d}"
    p = f"{out}/{name}.png"
    rows = []
    inst = None
    for n, (g, i) in enumerate(zip(gt, gi)):
        rows.append([g["obj_id"], *i["bbox_obj"], i["visib_fract"], i["px_count_all"], i["px_count_visib"]])
    if not os.path.exists(p):
        for n, i in enumerate(gi):
            if i["px_count_visib"] <= 0:
                continue
            m = cv2.imread(f"{md}/{sc}/mask_visib_{cam}/{int(k):06d}_{n:06d}.png", cv2.IMREAD_GRAYSCALE)
            if m is None:
                return name, None
            if inst is None:
                inst = np.zeros(m.shape, np.uint16)
            x, y, w, h = [int(v) for v in i["bbox_visib"]]
            s = np.s_[max(y, 0) : y + h + 1, max(x, 0) : x + w + 1]
            inst[s][m[s] > 0] = n + 1
        if inst is None:
            return name, None
        cv2.imwrite(p, inst, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return name, np.asarray(rows, np.float32)


def jobs():
    for cam in cams:
        for d in sorted(glob.glob(jd + "/*")):
            gt = json.load(open(f"{d}/scene_gt_{cam}.json"))
            gi = json.load(open(f"{d}/scene_gt_info_{cam}.json"))
            for k in sorted(gt, key=int)[cams.index(cam) % every :: every]:
                yield cam, os.path.basename(d), k, gt[k], gi[k]


if __name__ == "__main__":
    J = list(jobs())
    lim = int(os.environ.get("LIMIT", 0))
    J = J[:lim] if lim else J
    R = {}
    bad = 0
    print(len(J), "images", flush=True)
    with ProcessPoolExecutor(nw) as ex:
        for c, (n, r) in enumerate(ex.map(work, J, chunksize=4)):
            if r is None:
                bad += 1
            else:
                R[n] = r
            if c % 500 == 499:
                print(c + 1, "done,", bad, "without masks", flush=True)
    pickle.dump(R, open(f"{out}/rows.pkl", "wb"))
    print(len(R), "maps,", bad, "bad")
    print("INST_DONE" if bad < 0.02 * len(J) else "INST_INCOMPLETE")
