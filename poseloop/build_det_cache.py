"""Build the local detector training cache (JPEG + COCO json, amodal boxes) from extracted BOP PBR scenes.
usage: build_det_cache.py scenes_dir img_folder gt_suffix out_dir split [workers] [max_w] [every]
Boxes are the amodal bbox_obj. Instances with visib_fract < 0.1 are written with ignore=1 (BOP protocol)."""

import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

cv2.setNumThreads(1)
src, folder, suf, out, split = sys.argv[1:6]
workers = int(sys.argv[6]) if len(sys.argv) > 6 else 10
max_w = int(sys.argv[7]) if len(sys.argv) > 7 else 0
every = int(sys.argv[8]) if len(sys.argv) > 8 else 1
tag = sys.argv[9] if len(sys.argv) > 9 else ""  # file-name prefix and json suffix, for several cameras of one split
dst = os.path.join(out, split)
os.makedirs(dst, exist_ok=True)


def scene(sc):
    sid = int(os.path.basename(sc))
    gt = json.load(open(os.path.join(sc, f"scene_gt{suf}.json")))
    gi = json.load(open(os.path.join(sc, f"scene_gt_info{suf}.json")))
    res = []
    for k in sorted(gt, key=int)[::every]:
        fs = glob.glob(os.path.join(sc, folder, f"{int(k):06d}.*"))
        if not fs:
            continue
        name = f"{tag}{sid:06d}_{int(k):06d}.jpg"
        p = os.path.join(dst, name)
        im = cv2.imread(fs[0], cv2.IMREAD_UNCHANGED)
        if im is None:
            print("bad image", fs[0], flush=True)
            continue
        if im.dtype != np.uint8:
            im = np.clip(im / 257.0 if im.max() > 255 else im, 0, 255).astype(np.uint8)
        if im.ndim == 3:
            im = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY)
        H, W = im.shape
        s = 1.0
        if max_w and W > max_w:
            s = max_w / W
            im = cv2.resize(im, (max_w, round(H * s)), interpolation=cv2.INTER_AREA)
        if not os.path.exists(p):
            cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 93])
        h, w = im.shape
        anns = []
        for g, i in zip(gt[k], gi[k]):
            x, y, bw, bh = [v * s for v in i["bbox_obj"]]
            if bw <= 1 or bh <= 1:
                continue
            anns.append(
                (g["obj_id"], [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)], round(i["visib_fract"], 4))
            )
        res.append((name, w, h, sid, int(k), anns))
    return res


scenes = sorted(d for d in glob.glob(os.path.join(src, "*")) if os.path.exists(os.path.join(d, f"scene_gt{suf}.json")))
with ProcessPoolExecutor(workers) as ex:
    rows = [r for rs in ex.map(scene, scenes) for r in rs]
cats = sorted({a[0] for r in rows for a in r[5]})
images, anns = [], []
for n, (name, w, h, sid, k, an) in enumerate(rows):
    images.append(dict(id=n, file_name=name, width=w, height=h, scene_id=sid, im_id=k))
    for o, b, v in an:
        anns.append(
            dict(
                id=len(anns) + 1,
                image_id=n,
                category_id=o,
                bbox=b,
                area=b[2] * b[3],
                iscrowd=0,
                ignore=int(v < 0.1),
                visib_fract=v,
            )
        )
json.dump(
    dict(
        images=images,
        annotations=anns,
        categories=[dict(id=c, name=f"obj_{c:06d}", supercategory="object") for c in cats],
    ),
    open(os.path.join(dst, f"_annotations{'.' + tag.strip('_') if tag else ''}.coco.json"), "w"),
)
print(
    f"{out} {split}: {len(images)} images, {len(anns)} boxes ({sum(a['ignore'] for a in anns)} ignored), objects {cats}"
)
