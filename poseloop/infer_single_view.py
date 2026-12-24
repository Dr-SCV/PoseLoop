"""End-to-end inference for BOP-Industrial: RF-DETR (+ Crop & Fuse) -> WAPR pose per box -> amodal box from the
projected CAD model.
Writes the 2D detection json and the 6D detection csv. 'time' is the wall time of the whole chain after image loading
  (only meaningful on an idle GPU).
usage: infer_single_view.py --ckpt X --ds xyzibd --split val|test --name METHOD [--res 1152] [--crops .75] [--thr .1]
  [--max 60] [--limit N] [--every N]"""

from paths import BOP_DIR, WORK_DIR, WAPR_DIR
import argparse
import json
import os
import sys
import time
import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

ap = argparse.ArgumentParser()
[ap.add_argument("--" + k, required=True) for k in ("ckpt", "ds", "name")]
ap.add_argument("--split", default="val")
ap.add_argument("--res", type=int, default=1152)
ap.add_argument("--crops", type=float, default=0.75)
ap.add_argument("--thr", type=float, default=0.1)
ap.add_argument("--max", type=int, default=60)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--chunk", type=int, default=16)
ap.add_argument(
    "--gate",
    type=float,
    default=0.8,
    help="6D: best WBPS score among start poses whose projected box reaches this share of the best IoU with the detected box; 0 = WBPS only",
)
a = ap.parse_args()
sys.path.insert(0, WAPR_DIR)
from torchvision.ops import batched_nms
from rfdetr import RFDETRLarge
from wapr import WAPREstimator, recipe
from wapr.bop import load_mesh_m, write_csv

recipe.visualize = False
F, Z, suf = {
    "xyzibd": ("gray_xyz", "depth_xyz", "_xyz"),
    "itoddmv": ("gray_3dlong", "depth_3dlong", "_3dlong"),
    "ipd": ("rgb_photoneo", "depth_photoneo", "_photoneo"),
}[a.ds]
root = f"{BOP_DIR}/{a.ds}"
cats = [
    c["id"]
    for c in sorted(
        json.load(open(f"{WORK_DIR}/det_split/{a.ds}/train/_annotations.coco.json"))["categories"],
        key=lambda c: c["id"],
    )
]
if a.split == "test":
    # single view: first listed image only
    T = sorted(
        {(t["scene_id"], t["im_id"][0][1]) for t in json.load(open(f"{root}/test_targets_multiview_bop25.json"))}
    )
else:
    T = [
        (int(s), int(k))
        for s in sorted(os.listdir(f"{root}/val"))
        for k in sorted(json.load(open(f"{root}/val/{s}/scene_gt{suf}.json")), key=int)[:: a.every]
    ]
if a.limit:
    T = T[:: max(1, len(T) // a.limit)][: a.limit]
det = RFDETRLarge(
    pretrain_weights=a.ckpt, resolution=a.res, positional_encoding_size=a.res // 16, num_classes=len(cats)
)
est = WAPREstimator(device="cuda:0")
cam = {}
import wapr.estimator as WE

G = recipe.n_view * recipe.n_inplane
REC = dict(p=[], w=[])
_o2c, _last = WE.poses_original_to_centered, [None]


def o2c(p, c):
    _last[0] = p
    return _o2c(p, c)


# keeps the refined start poses so that the box can help to choose
WE.poses_original_to_centered = o2c


class Rec:
    def __init__(s, n):
        s.n = n

    def __getattr__(s, k):
        return getattr(s.n, k)

    def __call__(s, *x, **k):
        REC["p"].append(_last[0].detach().float()[:, :3])
        q = s.n(*x, **k)
        REC["w"].append(q["within_group"].detach().float().reshape(-1))
        return q


est.nets["wbps"] = Rec(est.nets["wbps"])
mesh = {o: load_mesh_m(root + "/..", a.ds, o) for o in cats}
mesh = {o: (est.prepare_meshes([m])[0], d) for o, (m, d) in mesh.items()}
# hull corners give the exact projected box
vert = {
    o: torch.as_tensor(
        np.asarray(trimesh.load(f"{root}/models/obj_{o:06d}.ply", process=False).convex_hull.vertices),
        dtype=torch.float32,
        device="cuda",
    )
    for o in cats
}


def read(d, k):
    return cv2.imread(
        next(f"{d}/{k:06d}{e}" for e in (".png", ".tif", ".jpg") if os.path.exists(f"{d}/{k:06d}{e}")),
        cv2.IMREAD_UNCHANGED,
    )


def load(s, k):
    d = f"{root}/{a.split}/{s:06d}"
    c = cam.setdefault(s, json.load(open(f"{d}/scene_camera{suf}.json")))[str(k)]
    g = read(f"{d}/{F}", k)
    if g.dtype != np.uint8:
        g = np.clip(g / 257.0 if g.max() > 255 else g, 0, 255).astype(np.uint8)
    if g.ndim == 3:
        g = cv2.cvtColor(g[..., :3], cv2.COLOR_BGR2GRAY)
    return (
        np.repeat(g[..., None], 3, 2),
        read(f"{d}/{Z}", k).astype(np.float32) * c["depth_scale"] / 1000,
        np.asarray(c["cam_K"], np.float32).reshape(3, 3),
    )


def detect(g):
    im = Image.fromarray(g)
    d = det.predict(im, threshold=0.001)
    X, C, P = [d.xyxy], [d.class_id], [d.confidence]
    if a.crops:
        W, H = im.size
        w, h = int(W * a.crops), int(H * a.crops)
        for ox, oy in [(0, 0), (W - w, 0), (0, H - h), (W - w, H - h)]:
            e = det.predict(im.crop((ox, oy, ox + w, oy + h)), threshold=0.001)
            b = e.xyxy
            cut = (
                ((b[:, 0] < 3) & (ox > 0))
                | ((b[:, 1] < 3) & (oy > 0))
                | ((b[:, 2] > w - 3) & (ox + w < W))
                | ((b[:, 3] > h - 3) & (oy + h < H))
            )
            X.append(b[~cut] + np.array([ox, oy, ox, oy]))
            C.append(e.class_id[~cut])
            P.append(e.confidence[~cut])
    X, C, P = np.concatenate(X), np.concatenate(C), np.concatenate(P)
    ok = C < len(cats)
    X, C, P = X[ok], C[ok], P[ok]
    k = (
        batched_nms(torch.as_tensor(X).float(), torch.as_tensor(P).float(), torch.as_tensor(C), 0.65).numpy()
        if a.crops
        else np.argsort(-P)
    )
    k = k[np.argsort(-P[k], kind="stable")][:100]
    return [
        dict(o=cats[c], s=float(p), b=[float(x[0]), float(x[1]), float(x[2] - x[0]), float(x[3] - x[1])])
        for x, c, p in zip(X[k], C[k], P[k])
    ]


def iou(p, q):
    w = min(p[0] + p[2], q[0] + q[2]) - max(p[0], q[0])
    h = min(p[1] + p[3], q[1] + q[3]) - max(p[1], q[1])
    i = max(w, 0) * max(h, 0)
    return i / (p[2] * p[3] + q[2] * q[3] - i + 1e-9)


def run(g, z, K):
    D = detect(g)
    Q = []
    for d in D:
        x, y, w, h = d["b"]
        if (
            d["s"] >= a.thr
            and len(Q) < a.max
            and (z[max(0, int(y)) : int(y + h) + 1, max(0, int(x)) : int(x + w) + 1] > 0).sum() >= 20
        ):
            Q.append(d)
    inst = [dict(mesh=mesh[d["o"]][0], diameter_m=mesh[d["o"]][1], bbox_xywh=d["b"], mask=None) for d in Q]
    out = []
    REC["p"], REC["w"] = [], []
    for i in range(0, len(inst), a.chunk):
        out += est.estimate_many_categories_many_instances(g, z, K, inst[i : i + a.chunk])
    Kt = torch.as_tensor(K, device="cuda")
    if a.gate and Q:
        pp, ww = torch.cat(REC["p"]).reshape(len(Q), G, 3, 4), torch.cat(REC["w"]).reshape(len(Q), G)
        for m, d in enumerate(Q):
            c = torch.einsum("nij,kj->nki", pp[m, :, :, :3], vert[d["o"]]) + pp[m, :, None, :, 3] * 1000
            c = c @ Kt.T
            c = c[..., :2] / c[..., 2:].clamp(min=1e-3)
            lo, hi = c.amin(1), c.amax(1)
            q = torch.tensor(d["b"], device="cuda")
            wh = (torch.minimum(hi, q[:2] + q[2:]) - torch.maximum(lo, q[:2])).clamp(min=0)
            it = wh.prod(1)
            u = it / ((hi - lo).prod(1) + q[2:].prod() - it + 1e-9)
            j = int(torch.where(u >= a.gate * u.max(), ww[m], -1e9).argmax())
            P = pp[m, j].cpu().numpy()
            d["R6"], d["t6"], d["u6"] = P[:, :3], P[:, 3], float(u[j])
    for d, q in zip(Q, out):
        d["R"], d["t"], d["s6"] = np.asarray(q["R"], float), np.asarray(q["t_m"], float).ravel(), float(q["score_6d"])
        p = (
            vert[d["o"]] @ torch.as_tensor(d["R"], dtype=torch.float32, device="cuda").T
            + torch.as_tensor(d["t"] * 1000, dtype=torch.float32, device="cuda")
        ) @ Kt.T
        p = p[:, :2] / p[:, 2:]
        lo, hi = p.amin(0), p.amax(0)
        b = [*lo.tolist(), *(hi - lo).tolist()]
        ag = iou(b, d["b"]) > 0.6
        d["f"] = d["s"] * max(d["s6"], 0) * (1 if ag else 0.5) / 1.3
        if ag:
            d["b"] = b
    return D


for _ in range(3):
    run(*load(*T[0]))  # warm-up, not timed
J, C6 = [], []
tm = []
for n, (s, k) in enumerate(T):
    x = load(s, k)
    torch.cuda.synchronize()
    t = time.perf_counter()
    D = run(*x)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    tm.append(dt)
    for d in D:
        J.append(
            dict(
                scene_id=s,
                image_id=k,
                category_id=d["o"],
                score=round(min(1.0, d.get("f", d["s"] * 0.5 / 1.3)), 5),
                bbox=[round(v, 2) for v in d["b"]],
                time=round(dt, 4),
            )
        )
        if "R" in d:
            C6.append(
                dict(
                    scene_id=s,
                    im_id=k,
                    obj_id=d["o"],
                    score_6d=d["s"] * max(d["s6"], 0) * d.get("u6", 1.0),
                    R=d.get("R6", d["R"]),
                    t_m=d.get("t6", d["t"]),
                    time=round(dt, 4),
                )
            )
    if n % 20 == 0:
        print(f"{n + 1}/{len(T)} scene {s} im {k}: {len(D)} boxes {dt:.2f}s", flush=True)
o = f"{WORK_DIR}/results/{a.name}_{a.ds}-{a.split}"
json.dump(J, open(o + ".json", "w"))
write_csv(o + ".csv", C6)
print(f"{len(T)} images, {len(J)} boxes, {len(C6)} poses, mean {np.mean(tm):.2f}s -> {o}.json/.csv")
