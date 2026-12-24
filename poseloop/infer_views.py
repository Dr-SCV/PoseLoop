"""Per-view stage of the multi-view pipeline: detections for every view, WAPR candidate poses for the views with
depth. Saves everything, so that fusion can be tuned offline.
usage: infer_views.py --ckpt X --ds ipd --split val|test --name N [--res 1536] [--thr .2] [--max 60] [--every 1]
  [--box cam1,cam2]   (--box: these sensors give boxes only)
groups: ipd and itoddmv = all sensors at one time step; xyzibd = the listed images of one scene (val: the 5 cached
  images)"""

from paths import BOP_DIR, WORK_DIR, WAPR_DIR
import argparse
import collections
import json
import os
import sys
import time
import cv2
import numpy as np
import torch
from PIL import Image

ap = argparse.ArgumentParser()
[ap.add_argument("--" + k, required=True) for k in ("ckpt", "ds", "name")]
ap.add_argument("--split", default="val")
ap.add_argument("--res", type=int, default=1152)
ap.add_argument("--thr", type=float, default=0.2)
ap.add_argument("--max", type=int, default=60)
ap.add_argument("--max2", type=int, default=0, help="limit of posed boxes in the views after the first")
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--box", default="")
ap.add_argument("--chunk", type=int, default=16)
ap.add_argument("--only", default="", help="use only these sensors")
ap.add_argument("--amp", action="store_true", help="half precision for the pose networks")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--part", default="0/1", help="i/n: groups i, i+n, ... (resumable pieces)")
sys.path.insert(0, WAPR_DIR)
SENS = {"xyzibd": ["xyz"], "ipd": ["photoneo", "cam1", "cam2", "cam3"], "itoddmv": ["3dlong", "cam0", "cam1", "cam2"]}
NODEPTH = {("itoddmv", c) for c in ("cam0", "cam1", "cam2")}


def q4(w, h, f=(0, 0)):
    return [(x, y, w, h) for x in (0, 1 - w) for y in (0, 1 - h)]


FULL = [(0, 0, 1, 1)]
TILES = {
    ("xyzibd", "xyz"): FULL + q4(0.75, 0.75),
    ("ipd", "photoneo"): FULL + q4(0.75, 0.75),
    ("itoddmv", "3dlong"): FULL,
    # 4:3 windows that bring the parts to the size they have in the training images
    **{("ipd", c): FULL + [(0, 0, 0.75, 1), (0.25, 0, 0.75, 1)] + q4(0.56, 0.75) for c in ("cam1", "cam2", "cam3")},
    **{("itoddmv", c): FULL + q4(0.56, 0.63) for c in ("cam0", "cam1", "cam2")},
}


def groups(ds, split, every=1, start=0):
    r = f"{BOP_DIR}/{ds}"
    if split == "test":
        G = [
            (t["scene_id"], [(x[0], x[1]) for x in t["im_id"]])
            for t in json.load(open(r + "/test_targets_multiview_bop25.json"))
        ]
        G = [g for i, g in enumerate(G) if g not in G[:i]]
    elif ds == "xyzibd":
        im = collections.defaultdict(list)
        [
            im[int(i["file_name"][:6])].append(int(i["file_name"][7:13]))
            for i in json.load(open(f"{WORK_DIR}/det_split/xyzibd/valid/_annotations.coco.json"))["images"]
        ]
        G = [(s, [("xyz", k) for k in sorted(v)]) for s, v in sorted(im.items())]
    else:
        G = [
            (s, [(c, k) for c in SENS[ds]])
            for s, k in sorted({(t["scene_id"], t["im_id"]) for t in json.load(open(r + "/val_targets.json"))})
        ]
    return G[start::every]


class Views:
    """detector + WAPR with access to all refined start poses"""

    def __init__(s, ds, split, ckpt, res, thr, mx, chunk=16, amp=False):
        from rfdetr import RFDETRLarge
        from wapr import WAPREstimator, recipe
        from wapr.bop import load_mesh_m
        import wapr.estimator as WE

        recipe.visualize = False
        s.ds, s.split, s.thr, s.max, s.chunk = ds, split, thr, mx, chunk
        s.root = f"{BOP_DIR}/{ds}"
        s.cats = [
            c["id"]
            for c in sorted(
                json.load(open(f"{WORK_DIR}/det_split/{ds}/train/_annotations.coco.json"))["categories"],
                key=lambda c: c["id"],
            )
        ]
        s.det = RFDETRLarge(
            pretrain_weights=ckpt, resolution=res, positional_encoding_size=res // 16, num_classes=len(s.cats)
        )
        s.est = WAPREstimator(device="cuda:0")
        s.cam = {}
        s.G = recipe.n_view * recipe.n_inplane
        s.rp, s.rw = [], []
        o2c, last = WE.poses_original_to_centered, [None]

        def keep(p, c):
            last[0] = p
            return o2c(p, c)

        WE.poses_original_to_centered = keep
        me = s
        # only the networks run in half precision, geometry and rendering stay in float32
        if amp:

            def full(y):
                return (
                    y.float()
                    if torch.is_tensor(y) and y.is_floating_point()
                    else (
                        type(y)(full(z) for z in y)
                        if isinstance(y, (tuple, list))
                        else {k: full(z) for k, z in y.items()} if isinstance(y, dict) else y
                    )
                )

            class Half:
                def __init__(q, n):
                    q.n = n

                def __getattr__(q, k):
                    return getattr(q.n, k)

                def __call__(q, *x, **k):
                    with torch.autocast("cuda", dtype=torch.float16):
                        return full(q.n(*x, **k))

            for k in list(s.est.nets):
                s.est.nets[k] = Half(s.est.nets[k])
        net = s.est.nets["wbps"]

        class Rec:
            def __getattr__(q, k):
                return getattr(net, k)

            def __call__(q, *x, **k):
                me.rp.append(last[0].detach().float()[:, :3])
                y = net(*x, **k)
                me.rw.append(y["within_group"].detach().float().reshape(-1))
                return y

        s.est.nets["wbps"] = Rec()
        m = {o: load_mesh_m(s.root + "/..", ds, o) for o in s.cats}
        s.mesh = {o: (s.est.prepare_meshes([x])[0], d) for o, (x, d) in m.items()}

    def read(s, sc, v, depth=True):
        c, k = v
        d = f"{s.root}/{s.split}/{sc:06d}"
        J = (
            s.cam.setdefault((sc, c), None)
            or s.cam.__setitem__((sc, c), json.load(open(f"{d}/scene_camera_{c}.json")))
            or s.cam[(sc, c)]
        )
        J = J[str(k)]
        f = lambda t: next(
            (
                cv2.imread(f"{d}/{t}_{c}/{k:06d}{e}", cv2.IMREAD_UNCHANGED)
                for e in (".png", ".tif", ".jpg")
                if os.path.exists(f"{d}/{t}_{c}/{k:06d}{e}")
            ),
            None,
        )
        g = f("gray")
        g = f("rgb") if g is None else g
        if g is None:
            raise FileNotFoundError((sc, v))
        if g.dtype != np.uint8:
            g = np.clip(g / 257.0 if g.max() > 255 else g, 0, 255).astype(np.uint8)
        if g.ndim == 3:
            g = cv2.cvtColor(g[..., :3], cv2.COLOR_BGR2GRAY)
        z = f("depth") if depth and (s.ds, c) not in NODEPTH else None
        return (
            np.repeat(g[..., None], 3, 2),
            None if z is None else z.astype(np.float32) * J["depth_scale"] / 1000,
            np.asarray(J["cam_K"], np.float32).reshape(3, 3),
        )

    def detect(s, g, c):
        from torchvision.ops import batched_nms

        im = Image.fromarray(g)
        W, H = im.size
        X, C, P = [], [], []
        for fx, fy, fw, fh in TILES[(s.ds, c)]:
            ox, oy, w, h = int(W * fx), int(H * fy), int(W * fw), int(H * fh)
            e = s.det.predict(im.crop((ox, oy, ox + w, oy + h)) if fw < 1 or fh < 1 else im, threshold=0.02)
            b = e.xyxy
            cut = (
                ((b[:, 0] < 3) & (ox > 0))
                | ((b[:, 1] < 3) & (oy > 0))
                | ((b[:, 2] > w - 3) & (ox + w < W - 1))
                | ((b[:, 3] > h - 3) & (oy + h < H - 1))
            )
            X.append(b[~cut] + np.array([ox, oy, ox, oy]))
            C.append(e.class_id[~cut])
            P.append(e.confidence[~cut])
        X, C, P = np.concatenate(X), np.concatenate(C), np.concatenate(P)
        ok = C < len(s.cats)
        X, C, P = X[ok], C[ok], P[ok]
        k = batched_nms(torch.as_tensor(X).float(), torch.as_tensor(P).float(), torch.as_tensor(C), 0.65).numpy()
        k = k[np.argsort(-P[k], kind="stable")][:100]
        return [
            dict(o=s.cats[c], s2=float(p), b=[float(x[0]), float(x[1]), float(x[2] - x[0]), float(x[3] - x[1])])
            for x, c, p in zip(X[k], C[k], P[k])
        ]

    def pose(s, D, g, z, K, mx):
        """adds P (12x3x4, mm), w (12) and s6 to the detections that get a pose"""
        Q = []
        for d in D:
            x, y, w, h = d["b"]
            if (
                d["s2"] >= s.thr
                and len(Q) < mx
                and (z[max(0, int(y)) : int(y + h) + 1, max(0, int(x)) : int(x + w) + 1] > 0).sum() >= 20
            ):
                Q.append(d)
        out = []
        s.rp, s.rw = [], []
        inst = [dict(mesh=s.mesh[d["o"]][0], diameter_m=s.mesh[d["o"]][1], bbox_xywh=d["b"], mask=None) for d in Q]
        for i in range(0, len(inst), s.chunk):
            out += s.est.estimate_many_categories_many_instances(g, z, K, inst[i : i + s.chunk])
        if not Q:
            return
        P = torch.cat(s.rp).reshape(len(Q), s.G, 3, 4).cpu().numpy().astype(float)
        P[..., 3] *= 1000
        w = torch.cat(s.rw).reshape(len(Q), s.G).cpu().numpy().astype(float)
        for m, (d, q) in enumerate(zip(Q, out)):
            d["P"], d["w"], d["s6"] = P[m], w[m], max(float(q["score_6d"]), 0)


if __name__ == "__main__":
    import pickle

    a = ap.parse_args()
    G = groups(a.ds, a.split, a.every, a.start)
    pi, pn = map(int, a.part.split("/"))
    G = G[pi::pn]
    G = G[: a.limit or None]
    E = Views(a.ds, a.split, a.ckpt, a.res, a.thr, a.max, a.chunk, a.amp)
    box = set(filter(None, a.box.split(",")))
    R = []
    t0 = time.time()
    only = set(filter(None, a.only.split(",")))
    for n, (s, V) in enumerate(G):
        r = dict(s=s, views=V, det={})
        torch.cuda.synchronize()
        tg = time.perf_counter()
        for i, v in enumerate(V):
            if only and v[0] not in only:
                continue
            g, z, K = E.read(s, v, v[0] not in box)
            D = E.detect(g, v[0])
            if z is not None:
                E.pose(D, g, z, K, a.max2 if i and a.max2 else a.max)
            r["det"][v] = D
        torch.cuda.synchronize()
        r["sec"] = time.perf_counter() - tg
        R.append(r)
        if n % 10 == 0:
            print(
                f"{n + 1}/{len(G)} scene {s} {V[0]}: "
                + " ".join(f"{v[0]}:{len(d)}/{sum('P' in x for x in d)}" for v, d in r["det"].items())
                + f" {(time.time() - t0) / (n + 1):.1f}s per group",
                flush=True,
            )
    pickle.dump(R, open(f"{WORK_DIR}/results/{a.name}{'-p%d' % pi if pn > 1 else ''}_{a.ds}-{a.split}.mv.pkl", "wb"))
    print("MV_DUMP_DONE", len(R), "groups")
